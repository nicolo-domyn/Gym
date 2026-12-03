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
"""Network isolation of SingularityEnvironment: proxy path, exec server on an inherited fd."""

import asyncio
import fcntl
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from responses_api_agents.harbor_agent.custom_envs.singularity import proxy_forwarder
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    _PROXY_FORWARDER_PORT,
    SingularityEnvironment,
    _host_proxy,
    _hosts_file,
    _isolated_proxy_env,
    _ProxyForwarder,
)


SINGULARITY_DIR = Path(proxy_forwarder.__file__).parent


@pytest.fixture
def short_tmp():
    """A directory with a short path: unix socket paths are limited to ~107 bytes.

    Yields:
        A new directory under /tmp, removed afterwards.
    """
    with tempfile.TemporaryDirectory(prefix="hbt-", dir="/tmp") as d:
        yield Path(d)


# ----------------------------------------------------------------------------- proxy variables


def test_host_proxy_none_without_variables():
    """Only the SINGULARITYENV_ variables count: without them there is no proxy."""
    assert _host_proxy({"HTTPS_PROXY": "http://ignored:1"}) is None


def test_host_proxy_prefers_https_and_keeps_credentials():
    """The HTTPS proxy is used, with its credentials."""
    proxy = _host_proxy(
        {
            "SINGULARITYENV_HTTPS_PROXY": "http://user:pw@proxy.example:3128",
            "SINGULARITYENV_http_proxy": "http://user:pw@proxy.example:3128",
        }
    )
    assert (proxy.hostname, proxy.port, proxy.username, proxy.password) == ("proxy.example", 3128, "user", "pw")


def test_host_proxy_rejects_different_proxies():
    """One forwarder cannot serve two proxies."""
    with pytest.raises(ValueError, match="differ"):
        _host_proxy(
            {
                "SINGULARITYENV_HTTPS_PROXY": "http://a.example:3128",
                "SINGULARITYENV_HTTP_PROXY": "http://b.example:3128",
            }
        )


def test_host_proxy_needs_a_port():
    """A proxy URL without a port is rejected."""
    with pytest.raises(ValueError, match="port"):
        _host_proxy({"SINGULARITYENV_HTTPS_PROXY": "http://proxy.example"})


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://user:pw@proxy.example:3128", f"http://user:pw@127.0.0.1:{_PROXY_FORWARDER_PORT}"),
        ("http://proxy.example:3128", f"http://127.0.0.1:{_PROXY_FORWARDER_PORT}"),
    ],
)
def test_isolated_proxy_env_points_at_the_forwarder(url, expected):
    """The container's proxy variables name the forwarder, keeping the credentials."""
    env = _isolated_proxy_env(_host_proxy({"SINGULARITYENV_HTTPS_PROXY": url}))
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        assert env[f"SINGULARITYENV_{var}"] == expected
    for var in ("NO_PROXY", "no_proxy"):
        assert env[f"SINGULARITYENV_{var}"] == "localhost,127.0.0.1,::1"


def test_hosts_file():
    """localhost and the node's hostname map to loopback, without duplicates."""
    assert _hosts_file("lrdn0001.leonardo.local") == (
        "127.0.0.1\tlocalhost localhost.localdomain lrdn0001.leonardo.local lrdn0001\n"
        "::1\tlocalhost ip6-localhost ip6-loopback\n"
    )
    assert _hosts_file("node").startswith("127.0.0.1\tlocalhost localhost.localdomain node\n")


def test_can_disable_internet_follows_network_isolation():
    """allow_internet=false is supported only with network isolation."""
    for isolation in (True, False):
        env = SimpleNamespace(_network_isolation=isolation)
        assert SingularityEnvironment.can_disable_internet.fget(env) is isolation


# ----------------------------------------------------------------------------- host forwarder


async def _reply_after_eof(reader, writer):
    """Upstream stand-in: reads until the client half-closes, then answers and closes.

    Args:
        reader: Reader of the forwarded connection.
        writer: Writer of the forwarded connection.
    """
    data = await reader.read()
    writer.write(b"got:" + data)
    await writer.drain()
    writer.close()


def test_proxy_forwarder_relays_both_ways_with_half_close(short_tmp):
    """The host forwarder relays 1 MB each way and passes on the client's EOF."""

    async def run():
        """Body of the test, in an event loop."""
        upstream = await asyncio.start_server(_reply_after_eof, "127.0.0.1", 0)
        port = upstream.sockets[0].getsockname()[1]
        forwarder = _ProxyForwarder(short_tmp / "proxy.sock", "127.0.0.1", port)
        await forwarder.start()
        try:
            reader, writer = await asyncio.open_unix_connection(str(short_tmp / "proxy.sock"))
            writer.write(b"x" * 1_000_000)
            writer.write_eof()
            assert await asyncio.wait_for(reader.read(), 10) == b"got:" + b"x" * 1_000_000
            writer.close()
        finally:
            await forwarder.close()
            upstream.close()
            await upstream.wait_closed()

    asyncio.run(run())


def test_proxy_forwarder_connection_limit(short_tmp):
    """Beyond max_connections a connection is closed and counted."""

    async def run():
        """Body of the test, in an event loop."""
        upstream = await asyncio.start_server(_reply_after_eof, "127.0.0.1", 0)
        port = upstream.sockets[0].getsockname()[1]
        forwarder = _ProxyForwarder(short_tmp / "proxy.sock", "127.0.0.1", port, max_connections=1)
        await forwarder.start()
        try:
            _, held = await asyncio.open_unix_connection(str(short_tmp / "proxy.sock"))
            await asyncio.sleep(0.2)  # the first connection is being relayed
            reader, _ = await asyncio.open_unix_connection(str(short_tmp / "proxy.sock"))
            assert await asyncio.wait_for(reader.read(), 5) == b""
            assert forwarder.refused == 1
            held.close()
        finally:
            await forwarder.close()
            upstream.close()
            await upstream.wait_closed()

    asyncio.run(run())


def test_proxy_forwarder_closes_client_when_proxy_is_down(short_tmp):
    """With the proxy unreachable the container's connection is closed."""

    async def run():
        """Body of the test, in an event loop."""
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nothing listens there
        forwarder = _ProxyForwarder(short_tmp / "proxy.sock", "127.0.0.1", port)
        await forwarder.start()
        try:
            reader, _ = await asyncio.open_unix_connection(str(short_tmp / "proxy.sock"))
            assert await asyncio.wait_for(reader.read(), 5) == b""
        finally:
            await forwarder.close()

    asyncio.run(run())


# ----------------------------------------------------------------------------- container forwarder


def _unix_upstream(path: Path) -> socket.socket:
    """Threaded unix-socket stand-in for the host forwarder: answers after the client's EOF.

    Args:
        path: Unix socket to create.

    Returns:
        The listening socket: close it to stop the stand-in.
    """
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(16)

    def handle(conn):
        """Collect until EOF, answer, close."""
        chunks = []
        while data := conn.recv(65536):
            chunks.append(data)
        conn.sendall(b"got:" + b"".join(chunks))
        conn.close()

    def serve():
        """Accept until the listener is closed."""
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return listener


def _tcp_roundtrip(port: int, payload: bytes) -> bytes:
    """Send payload to 127.0.0.1:port, half-close, and read the answer until EOF.

    Args:
        port: Port of the forwarder.
        payload: Bytes to send.

    Returns:
        Everything received before EOF.
    """
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        c.sendall(payload)
        c.shutdown(socket.SHUT_WR)
        chunks = []
        while data := c.recv(65536):
            chunks.append(data)
    return b"".join(chunks)


def test_container_forwarder_relays_with_half_close(short_tmp):
    """The container forwarder relays 1 MB each way and 40 connections at once."""
    upstream = _unix_upstream(short_tmp / "proxy.sock")
    listener = proxy_forwarder.start_proxy_forwarder(0, str(short_tmp / "proxy.sock"))
    try:
        port = listener.getsockname()[1]
        assert _tcp_roundtrip(port, b"y" * 1_000_000) == b"got:" + b"y" * 1_000_000
        # Many connections at once.
        results = []
        threads = [
            threading.Thread(target=lambda i=i: results.append(_tcp_roundtrip(port, str(i).encode())))
            for i in range(40)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) == sorted(b"got:" + str(i).encode() for i in range(40))
    finally:
        listener.close()
        upstream.close()


def test_container_forwarder_without_upstream_closes_the_client(short_tmp):
    """With no host socket the client is closed without an answer."""
    listener = proxy_forwarder.start_proxy_forwarder(0, str(short_tmp / "missing.sock"))
    try:
        # Closed without an answer: EOF, or a reset since the request was never read.
        try:
            assert _tcp_roundtrip(listener.getsockname()[1], b"hello") == b""
        except ConnectionResetError:
            pass
    finally:
        listener.close()


# ----------------------------------------------------------------------------- server on an inherited fd

# Runs server.main() as in the container, minus the container setup (it writes system paths).
_RUN_SERVER = textwrap.dedent(
    """
    import sys
    import server
    server.setup_singularity_environment = lambda workdir: None
    sys.argv = ["_hbexec.py", *sys.argv[1:]]
    server.main()
    """
)


def test_server_serves_inherited_fd_and_relays_the_proxy(short_tmp):
    """server.py serves an inherited socket, keeps it from its commands, relays the proxy."""
    exec_socket = short_tmp / "exec.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(exec_socket))
    listener.listen(16)
    upstream = _unix_upstream(short_tmp / "proxy.sock")
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    fwd_port = probe.getsockname()[1]
    probe.close()
    # A high fd number, so that it cannot be mistaken for the fds a command opens itself.
    fd = fcntl.fcntl(listener.fileno(), fcntl.F_DUPFD, 40)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _RUN_SERVER,
            "--fd",
            str(fd),
            "--proxy-forward",
            f"{fwd_port}:{short_tmp / 'proxy.sock'}",
            "--workdir",
            str(short_tmp),
        ],
        cwd=SINGULARITY_DIR,
        pass_fds=(fd,),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    listener.close()
    os.close(fd)
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(exec_socket)), base_url="http://harbor") as client:
            deadline = time.monotonic() + 30
            while True:
                try:
                    if client.get("/health", timeout=5).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                assert proc.poll() is None, "server exited"
                assert time.monotonic() < deadline, "server not ready"
                time.sleep(0.2)
            r = client.post("/exec", json={"command": f"ls /proc/self/fd; echo fd={fd}", "cwd": str(short_tmp)}).json()
            assert r["return_code"] == 0
            # Commands the server runs do not inherit the exec socket.
            assert str(fd) not in r["stdout"].split()[:-1]
        assert _tcp_roundtrip(fwd_port, b"through the server") == b"got:through the server"
    finally:
        proc.terminate()
        proc.wait(10)
        upstream.close()
    # Once the server is gone nothing holds the socket: connecting fails at once.
    with pytest.raises(ConnectionRefusedError):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(str(exec_socket))
        finally:
            s.close()


def test_server_needs_port_or_fd():
    """server.py refuses to start without --port or --fd."""
    r = subprocess.run(
        [sys.executable, "-c", _RUN_SERVER, "--workdir", "/tmp"],
        cwd=SINGULARITY_DIR,
        capture_output=True,
        text=True,
        env={**os.environ},
        timeout=60,
    )
    assert r.returncode != 0 and "--port" in r.stderr
