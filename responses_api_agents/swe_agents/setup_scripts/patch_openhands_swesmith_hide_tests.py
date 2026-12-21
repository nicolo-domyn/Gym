#!/usr/bin/env python3
# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWESMITH-HIDE-TESTS 2026-12-18] Hide the files holding a SWE-smith task's F2P tests.

Upstream SWE-smith builds each task branch from two commits, "Bug Patch" and "Remove F2P Tests"
(swesmith/harness/gather.py), so the agent never sees the tests it is graded on. Our
patch_openhands_swesmith_dataset_type.py instead applies the dataset's `patch` (the bug only) to
the image's clean default branch, which left every F2P test in the repo: the agent could run them
and follow them, and edit them (see swesmith_eval_driver.py's CUSTOM-SWESMITH-TEST-FILES, which
now undoes such edits at grading).

This patch deletes the instance's `test_files_to_hide` (repo-relative paths, precomputed by
finer-flows' SWE-smith adapter) right after the bug patch is applied, before
patch_openhands_swesmith_hide_history.py's commit makes that tree the repo's only commit. The
deletion is therefore part of `swebench_baseline` and never shows in the agent's patch. Files the
bug patch touches are never deleted. A row without the key (data built before it existed) hides
nothing, as before.

Must run after patch_openhands_swesmith_dataset_type.py, which introduces the text this one
edits. Only touches evaluation/benchmarks/swe_bench/run_infer.py (not openhands/), so no image
rebuild is needed. Idempotent: skipped once the file carries the marker.
"""

import sys
from pathlib import Path


MARKER = "CUSTOM-SWESMITH-HIDE-TESTS 2026-12-18"
TAG = "[patch_openhands_swesmith_hide_tests]"

OLD = """        action = CmdRunAction(command='git apply --verbose /tmp/swesmith_bug.patch')
        action.set_hard_timeout(600)
        logger.info(action, extra={'msg_type': 'ACTION'})
        obs = runtime.run_action(action)
        logger.info(obs, extra={'msg_type': 'OBSERVATION'})
        assert_and_raise(obs.exit_code == 0, f'Failed to apply SWE-smith bug patch: {str(obs)}')
"""

NEW = (
    OLD
    + """
        # [CUSTOM-SWESMITH-HIDE-TESTS 2026-12-18] Delete the files holding the F2P tests, as
        # upstream SWE-smith's "Remove F2P Tests" commit does. See Gym's
        # setup_scripts/patch_openhands_swesmith_hide_tests.py.
        import json as _swesmith_json
        import re as _swesmith_re
        import shlex as _swesmith_shlex

        _hide = instance.get('test_files_to_hide') if hasattr(instance, 'get') else None
        if hasattr(_hide, 'tolist'):  # list columns come back from pandas as numpy arrays
            _hide = _hide.tolist()
        if isinstance(_hide, str):
            try:
                _hide = _swesmith_json.loads(_hide) if _hide.strip() else []
            except ValueError:
                _hide = None
        if not isinstance(_hide, (list, tuple)):  # missing (older data), null, NaN, a dict, bad JSON
            logger.warning(f'SWE-smith instance {instance["instance_id"]} has no test_files_to_hide: F2P tests stay visible')
            _hide = []
        _bug_files = set()
        for _a_path, _b_path in _swesmith_re.findall(r'^diff --git a/(\\S+) b/(\\S+)', bug_patch, _swesmith_re.M):
            _bug_files.update((_a_path, _b_path))
        # Same rules as swesmith_eval_driver.py: repo-relative, no `..` or `.git`, not `.` itself,
        # never a file the bug patch touches.
        _safe = []
        for p in _hide:
            if not isinstance(p, str) or p.startswith('/'):
                continue
            _parts = [x for x in p.split('/') if x not in ('', '.')]
            if not _parts or '..' in _parts or '.git' in _parts:
                continue
            _path = '/'.join(_parts)
            if _path not in _bug_files and _path not in _safe:
                _safe.append(_path)
        if _safe:
            # Regular files and links only: a directory in the list is skipped, as the eval driver
            # skips it. A hidden Python test's compiled .pyc would still hold its assertions.
            _lines = []
            for _path in _safe:
                _q = _swesmith_shlex.quote(_path)
                _lines.append(f'if [ -f {_q} ] || [ -L {_q} ]; then rm -f -- {_q}; fi')
                if _path.endswith('.py'):
                    _dir, _, _name = _path.rpartition('/')
                    _stem = _name[: -len('.py')]
                    _prefix = f'{_dir}/' if _dir else ''
                    _lines.append(
                        'rm -f -- '
                        + _swesmith_shlex.quote(f'{_prefix}__pycache__/{_stem}.') + '*.pyc '
                        + _swesmith_shlex.quote(f'{_prefix}{_stem}.pyc')
                    )
            action = CmdRunAction(command='\\n'.join(_lines) + '\\ntrue')
            action.set_hard_timeout(600)
            logger.info(action, extra={'msg_type': 'ACTION'})
            obs = runtime.run_action(action)
            logger.info(obs, extra={'msg_type': 'OBSERVATION'})
            assert_and_raise(obs.exit_code == 0, f'Failed to hide SWE-smith F2P test files: {str(obs)}')
"""
)


def patch_file(path: Path) -> bool:
    text = path.read_text()
    if MARKER in text:
        print(f"{TAG} {path} already patched, skipping.")
        return True
    if text.count(OLD) != 1:
        print(
            f"{TAG} ERROR: expected exactly one SWE-smith bug-apply block in {path}, found "
            f"{text.count(OLD)} (patch_openhands_swesmith_dataset_type.py must run first).",
            file=sys.stderr,
        )
        return False
    path.write_text(text.replace(OLD, NEW, 1))
    print(f"{TAG} Patched {path}.")
    return True


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: patch_openhands_swesmith_hide_tests.py <path-to-openhands-dir>", file=sys.stderr)
        sys.exit(1)

    target = Path(sys.argv[1]) / "evaluation" / "benchmarks" / "swe_bench" / "run_infer.py"
    if not target.is_file():
        print(f"{TAG} ERROR: {target} does not exist.", file=sys.stderr)
        sys.exit(1)

    if not patch_file(target):
        sys.exit(1)


if __name__ == "__main__":
    main()
