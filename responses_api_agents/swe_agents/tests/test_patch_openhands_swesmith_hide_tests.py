# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWESMITH-HIDE-TESTS] setup_scripts/patch_openhands_swesmith_hide_tests.py."""

import importlib.util
import types
from pathlib import Path

import pytest


_SCRIPT = Path(__file__).parents[1] / "setup_scripts" / "patch_openhands_swesmith_hide_tests.py"
_spec = importlib.util.spec_from_file_location("patch_openhands_swesmith_hide_tests", _SCRIPT)
patch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(patch)

# The SWE-smith branch of run_infer.py's initialize_runtime() as patch_openhands_swesmith_dataset_type.py
# leaves it, reduced to what the patch edits.
RUN_INFER = (
    "def initialize_runtime(instance, runtime, bug_patch, CmdRunAction, logger, assert_and_raise):\n"
    "    if True:\n" + patch.OLD + "        return 'committed'\n"
)

BUG_PATCH = "diff --git a/src/mod.py b/src/mod.py\n--- a/src/mod.py\n+++ b/src/mod.py\n@@ -1 +1 @@\n-a\n+b\n"


class _Action:
    def __init__(self, command):
        self.command = command

    def set_hard_timeout(self, seconds):
        pass


class _Runtime:
    def __init__(self):
        self.commands = []

    def run_action(self, action):
        self.commands.append(action.command)
        return types.SimpleNamespace(exit_code=0)


class _Logger:
    def __init__(self):
        self.warnings = []

    def info(self, *args, **kwargs):
        pass

    def warning(self, message):
        self.warnings.append(message)


class _NumpyLike:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


def _assert_and_raise(condition, message):
    if not condition:
        raise RuntimeError(message)


def _patched(tmp_path) -> str:
    target = tmp_path / "run_infer.py"
    target.write_text(RUN_INFER)
    assert patch.patch_file(target)
    return target.read_text()


def _run(tmp_path, instance):
    namespace = {}
    exec(_patched(tmp_path), namespace)
    runtime, logger = _Runtime(), _Logger()
    namespace["initialize_runtime"](instance, runtime, BUG_PATCH, _Action, logger, _assert_and_raise)
    return runtime.commands, logger.warnings


def test_patch_is_idempotent_and_needs_the_dataset_type_patch(tmp_path):
    target = tmp_path / "run_infer.py"
    target.write_text(RUN_INFER)
    assert patch.patch_file(target)
    once = target.read_text()
    assert patch.MARKER in once
    assert patch.patch_file(target)
    assert target.read_text() == once
    (tmp_path / "other.py").write_text("def f():\n    pass\n")
    assert not patch.patch_file(tmp_path / "other.py")


@pytest.mark.parametrize(
    "value",
    [
        ["tests/test_mod.py", "tests/b c.py"],
        '["tests/test_mod.py", "tests/b c.py"]',
        _NumpyLike(["tests/test_mod.py", "tests/b c.py"]),
    ],
)
def test_hidden_files_are_deleted_after_the_bug_patch(tmp_path, value):
    commands, warnings = _run(tmp_path, {"instance_id": "x", "test_files_to_hide": value})
    assert commands == ["git apply --verbose /tmp/swesmith_bug.patch", "rm -f -- tests/test_mod.py 'tests/b c.py'"]
    assert warnings == []


def test_files_the_bug_patch_touches_and_unsafe_paths_are_kept(tmp_path):
    value = ["src/mod.py", "/etc/passwd", "../x.py", ".git/config", "tests/test_mod.py"]
    commands, _ = _run(tmp_path, {"instance_id": "x", "test_files_to_hide": value})
    assert commands[-1] == "rm -f -- tests/test_mod.py"


@pytest.mark.parametrize("instance", [{"instance_id": "x"}, {"instance_id": "x", "test_files_to_hide": float("nan")}])
def test_missing_list_hides_nothing_and_warns(tmp_path, instance):
    commands, warnings = _run(tmp_path, instance)
    assert commands == ["git apply --verbose /tmp/swesmith_bug.patch"]
    assert len(warnings) == 1


def test_empty_list_hides_nothing_quietly(tmp_path):
    commands, warnings = _run(tmp_path, {"instance_id": "x", "test_files_to_hide": []})
    assert commands == ["git apply --verbose /tmp/swesmith_bug.patch"]
    assert warnings == []
