# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""[CUSTOM] Proxy forwarder that runs inside a network-isolated Singularity container.

The container has no network but loopback (`--net --network none`). Its proxy variables
point at 127.0.0.1:<port>, where this forwarder listens; every connection is relayed to
a unix socket bound read-only into the container, behind which the host side of
SingularityEnvironment relays to the real proxy.

Standard library only: it runs with whatever python3 the image has, also before the task's
setup.sh has installed anything. Two uses:
- a thread of the exec server (_hbexec.py, `--proxy-forward`), for the whole trial;
- `python3 proxy_forwarder.py <port> <unix socket>`, started by bootstrap.sh only while
  the task's setup.sh runs.
"""

import socket
import sys
import threading


_BUFFER_SIZE = 262144


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    """Copy src to dst until EOF, then half-close dst so the peer sees the EOF too.

    Args:
        src: Socket to read from.
        dst: Socket to write to; shut down for writing at the end.
    """
    try:
        while True:
            data = src.recv(_BUFFER_SIZE)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _relay(client: socket.socket, unix_path: str) -> None:
    """Relay one client connection to the unix socket, in both directions, then close both.

    A client whose upstream cannot be reached is closed without an answer.

    Args:
        client: Accepted TCP connection.
        unix_path: Unix socket of the host's proxy forwarder.
    """
    upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        upstream.connect(unix_path)
    except OSError:
        upstream.close()
        client.close()
        return
    back = threading.Thread(target=_pipe, args=(upstream, client), daemon=True)
    back.start()
    _pipe(client, upstream)
    back.join()
    client.close()
    upstream.close()


def open_listener(port: int) -> socket.socket:
    """Open a listening TCP socket on 127.0.0.1.

    Args:
        port: Port to listen on; 0 picks a free one.

    Returns:
        The listening socket (SO_REUSEADDR set).

    Raises:
        OSError: if the port cannot be bound.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", port))
        listener.listen(128)
    except OSError:
        listener.close()
        raise
    return listener


def serve(listener: socket.socket, unix_path: str) -> None:
    """Accept connections and relay each to unix_path in its own thread.

    Returns when the listener is closed.

    Args:
        listener: Listening TCP socket (see open_listener).
        unix_path: Unix socket of the host's proxy forwarder.
    """
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            return
        threading.Thread(target=_relay, args=(client, unix_path), daemon=True).start()


def start_proxy_forwarder(port: int, unix_path: str) -> socket.socket:
    """Start relaying 127.0.0.1:port to unix_path in a daemon thread.

    Args:
        port: Port to listen on; 0 picks a free one.
        unix_path: Unix socket of the host's proxy forwarder.

    Returns:
        The listening socket: close it to stop accepting connections.

    Raises:
        OSError: if the port cannot be bound.
    """
    listener = open_listener(port)
    threading.Thread(target=serve, args=(listener, unix_path), daemon=True, name="proxy-forwarder").start()
    return listener


if __name__ == "__main__":
    serve(open_listener(int(sys.argv[1])), sys.argv[2])
