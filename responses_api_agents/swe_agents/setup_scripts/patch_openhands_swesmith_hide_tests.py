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
            _hide = _swesmith_json.loads(_hide) if _hide.strip() else []
        if not isinstance(_hide, (list, tuple)):  # key missing (older data) or NaN
            logger.warning(f'SWE-smith instance {instance["instance_id"]} has no test_files_to_hide: F2P tests stay visible')
            _hide = []
        _bug_files = set()
        for _a_path, _b_path in _swesmith_re.findall(r'^diff --git a/(\\S+) b/(\\S+)', bug_patch, _swesmith_re.M):
            _bug_files.update((_a_path, _b_path))
        _hide = [
            p
            for p in _hide
            if isinstance(p, str)
            and p
            and not p.startswith('/')
            and '..' not in p.split('/')
            and '.git' not in p.split('/')
            and p not in _bug_files
        ]
        if _hide:
            action = CmdRunAction(command='rm -f -- ' + ' '.join(_swesmith_shlex.quote(p) for p in _hide))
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
