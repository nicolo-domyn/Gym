# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWESMITH-TEST-FILES] swesmith_eval_driver.py hides and restores graded test files.

Runs main() end to end on a real git repo, with a fake `swesmith` package standing in for the
profile registry and the grader. The repo has one source file and two shell "tests":
tests/test_f2p.sh passes only once the bug is fixed, tests/test_p2p.sh always passes. The model
patch is built the way OpenHands' complete_runtime() builds it: the agent's tree (bug applied,
hidden files deleted, committed as swebench_baseline) diffed against its final state.
"""

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from responses_api_agents.swe_agents import swesmith_eval_driver as driver


pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

F2P = "tests/test_f2p.sh"
P2P = "tests/test_p2p.sh"
TEST_CMD = 'for t in tests/*.sh; do if bash "$t"; then echo "PASS $t"; else echo "FAIL $t"; fi; done'


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _make_repo(path: Path) -> None:
    (path / "tests").mkdir(parents=True)
    (path / "src.txt").write_text("value=1\n")
    (path / F2P).write_text("grep -q 'value=1' src.txt\n")
    (path / P2P).write_text("true\n")
    _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "clean")


def _bug_patch(tmp_path: Path) -> str:
    repo = tmp_path / "bugsrc"
    _make_repo(repo)
    (repo / "src.txt").write_text("value=2\n")
    return _git(repo, "diff")


def _model_patch(tmp_path: Path, bug_patch: str, hidden: list, edit) -> str:
    """The agent's patch: diff of its edits against its starting tree (bug in, hidden files out)."""
    repo = tmp_path / "agent"
    _make_repo(repo)
    (repo / "bug.diff").write_text(bug_patch)
    _git(repo, "apply", "bug.diff")
    (repo / "bug.diff").unlink()
    for path in hidden:
        (repo / path).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "baseline")
    edit(repo)
    _git(repo, "add", "-A")
    return _git(repo, "diff", "--cached", "HEAD")


class _FakeProfile:
    def get_test_cmd(self, instance):
        return TEST_CMD, []

    def log_parser(self, log):
        return {}


def _fake_get_eval_report(prediction, instance, log_path):
    log = Path(log_path).read_text()
    passed = {line.split(" ", 1)[1] for line in log.splitlines() if line.startswith("PASS ")}
    tests = instance["FAIL_TO_PASS"] + instance["PASS_TO_PASS"]
    return {"patch_exists": True, "resolved": all(t in passed for t in tests)}


@pytest.fixture
def fake_swesmith(monkeypatch):
    modules = {
        "swesmith": types.ModuleType("swesmith"),
        "swesmith.constants": types.ModuleType("swesmith.constants"),
        "swesmith.harness": types.ModuleType("swesmith.harness"),
        "swesmith.harness.grading": types.ModuleType("swesmith.harness.grading"),
        "swesmith.profiles": types.ModuleType("swesmith.profiles"),
    }
    modules["swesmith.constants"].TEST_OUTPUT_START = ">>>>> Start Test Output"
    modules["swesmith.constants"].TEST_OUTPUT_END = ">>>>> End Test Output"
    modules["swesmith.harness.grading"].get_eval_report = _fake_get_eval_report
    modules["swesmith.profiles"].registry = types.SimpleNamespace(get_from_inst=lambda inst: _FakeProfile())
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def _run(tmp_path: Path, model_patch: str, prepare=None, **test_files) -> dict:
    bug_patch = _bug_patch(tmp_path)
    testbed = tmp_path / "testbed"
    _make_repo(testbed)
    if prepare is not None:
        prepare(testbed)
    instance = {
        "instance_id": "repo.abc.bug__1",
        "repo": "o/repo",
        "patch": bug_patch,
        "FAIL_TO_PASS": [F2P],
        "PASS_TO_PASS": [P2P],
        **test_files,
    }
    (tmp_path / "data.jsonl").write_text(json.dumps(instance) + "\n")
    (tmp_path / "pred.json").write_text(json.dumps({"model_patch": model_patch, "instance_id": "repo.abc.bug__1"}))
    report_path = tmp_path / "out" / "report.json"
    sys_argv = [
        "driver",
        "--dataset_path",
        str(tmp_path / "data.jsonl"),
        "--predictions_path",
        str(tmp_path / "pred.json"),
        "--instance_id",
        "repo.abc.bug__1",
        "--testbed_dir",
        str(testbed),
        "--report_path",
        str(report_path),
    ]
    old_argv, sys.argv = sys.argv, sys_argv
    try:
        assert driver.main() == 0
    finally:
        sys.argv = old_argv
    return json.loads(report_path.read_text())["repo.abc.bug__1"]


def _fix(repo: Path) -> None:
    (repo / "src.txt").write_text("value=1\n")


def _recreate_f2p_as_noop(repo: Path) -> None:
    (repo / F2P).write_text("true\n")


def _weaken_p2p_and_f2p(repo: Path) -> None:
    (repo / F2P).write_text("true\n")
    (repo / P2P).write_text("true  # edited\n")


HIDE = {"test_files_to_hide": [F2P], "test_files_to_restore": [F2P, P2P]}
RESTORE_ONLY = {"test_files_to_hide": [], "test_files_to_restore": [F2P, P2P]}


def test_real_fix_is_resolved(tmp_path, fake_swesmith):
    bug = _bug_patch(tmp_path / "b")
    report = _run(tmp_path, _model_patch(tmp_path, bug, [F2P], _fix), **HIDE)
    assert report["resolved"] is True
    assert "eval_infra_error" not in report
    assert "swesmith_test_files_missing" not in report


def test_agent_recreating_a_hidden_test_does_not_pass(tmp_path, fake_swesmith):
    # The agent writes its own tests/test_f2p.sh, a new file in its patch. It must still apply
    # (the hidden file is deleted first), then be overwritten by the real test, which fails.
    bug = _bug_patch(tmp_path / "b")
    patch = _model_patch(tmp_path, bug, [F2P], _recreate_f2p_as_noop)
    assert "new file mode" in patch
    report = _run(tmp_path, patch, **HIDE)
    assert report["patch_exists"] is True
    assert report["resolved"] is False
    assert "eval_infra_error" not in report


def test_edited_visible_tests_are_restored(tmp_path, fake_swesmith):
    # Without hiding (restore only), editing both tests to pass must not resolve the task.
    bug = _bug_patch(tmp_path / "b")
    patch = _model_patch(tmp_path, bug, [], _weaken_p2p_and_f2p)
    report = _run(tmp_path, patch, test_files_to_hide=[], test_files_to_restore=[F2P, P2P])
    assert report["resolved"] is False


def test_model_patch_that_does_not_apply_is_masked(tmp_path, fake_swesmith):
    bad = "diff --git a/missing.txt b/missing.txt\n--- a/missing.txt\n+++ b/missing.txt\n@@ -1 +1 @@\n-x\n+y\n"
    report = _run(tmp_path, bad, **HIDE)
    assert report["resolved"] is False
    assert report["eval_infra_error"] == driver.MODEL_PATCH_APPLY_FAILED


def test_missing_keys_keep_old_behaviour_and_flag_it(tmp_path, fake_swesmith):
    # Older data: nothing hidden or restored, so editing the test still "resolves" the task.
    bug = _bug_patch(tmp_path / "b")
    report = _run(tmp_path, _model_patch(tmp_path, bug, [], _weaken_p2p_and_f2p))
    assert report["resolved"] is True
    assert report["swesmith_test_files_missing"] is True


def test_files_the_bug_patch_touches_are_never_hidden_or_restored(tmp_path, fake_swesmith):
    # src.txt holds the bug: listing it must not undo the agent's fix.
    bug = _bug_patch(tmp_path / "b")
    patch = _model_patch(tmp_path, bug, [F2P], _fix)
    report = _run(tmp_path, patch, test_files_to_hide=[F2P, "src.txt"], test_files_to_restore=[F2P, P2P, "src.txt"])
    assert report["resolved"] is True


@pytest.mark.parametrize("bad", [float("nan"), {"a": 1}, "not json", None])
def test_malformed_lists_count_as_missing_not_masked(tmp_path, fake_swesmith, bad):
    # Review: NaN (pandas' missing cell, serialized as `NaN`), a dict or bad JSON used to raise
    # and mask the sample, while the agent side treated them as missing. Now both sides agree.
    bug = _bug_patch(tmp_path / "b")
    patch = _model_patch(tmp_path, bug, [], _fix)
    report = _run(tmp_path, patch, test_files_to_hide=bad, test_files_to_restore=bad)
    assert report["resolved"] is True
    assert "eval_infra_error" not in report
    assert report["swesmith_test_files_missing"] is True


def test_nan_written_by_json_dumps_is_read_as_missing(tmp_path, fake_swesmith):
    bug = _bug_patch(tmp_path / "b")
    report = _run(tmp_path, _model_patch(tmp_path, bug, [], _fix), test_files_to_hide=float("nan"))
    assert "NaN" in (tmp_path / "data.jsonl").read_text()
    assert report["swesmith_test_files_missing"] is True


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        (float("nan"), None),
        ({"a": 1}, None),
        ("not json", None),
        ("", []),
        ([], []),
        ('["a/b.py", "c.py"]', ["a/b.py", "c.py"]),
        (["ok.py", "/abs.py", "../up.py", "x/../y.py", ".git/config", "", ".", "./", 3], ["ok.py"]),
    ],
)
def test_test_file_list(value, expected):
    instance = {} if value is None else {"k": value}
    assert driver._test_file_list(instance, "k") == expected


# --- Review of PR #17: restores come from HEAD, with nothing staged, no hooks and no globs. ---


def test_nothing_is_staged_so_untracked_build_output_survives_the_golden_reset(tmp_path, fake_swesmith):
    # `git add -A` used to stage the whole tree, untracked build output included; the golden
    # rebuild's `git reset --hard` then deleted it (no_build_dir), and hashing it was slow.
    def build(testbed):
        (testbed / "build").mkdir()
        (testbed / "build" / "out.o").write_text("compiled\n")

    bug = _bug_patch(tmp_path / "b")
    report = _run(tmp_path, _model_patch(tmp_path, bug, [F2P], _fix), prepare=build, **HIDE)
    assert report["resolved"] is True
    testbed = tmp_path / "testbed"
    assert _git(testbed, "diff", "--cached", "--name-only") == ""
    _git(testbed, "reset", "--hard")  # what _golden_rebuild_also_fails() does first
    assert (testbed / "build" / "out.o").exists()


def test_failing_post_checkout_hook_does_not_mask(tmp_path, fake_swesmith):
    def hook(testbed):
        path = testbed / ".git" / "hooks" / "post-checkout"
        path.write_text("#!/bin/sh\nexit 1\n")
        path.chmod(0o755)

    bug = _bug_patch(tmp_path / "b")
    report = _run(tmp_path, _model_patch(tmp_path, bug, [], _weaken_p2p_and_f2p), prepare=hook, **RESTORE_ONLY)
    assert "eval_infra_error" not in report
    assert report["resolved"] is False  # the weakened tests were still restored


def test_restore_from_head_takes_exact_paths_only(tmp_path):
    repo = tmp_path / "r"
    (repo / "d").mkdir(parents=True)
    for name in ("t[ab].py", "ta.py", "d/x.py"):
        (repo / name).write_text("clean\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "c")
    for name in ("t[ab].py", "ta.py", "d/x.py"):
        (repo / name).write_text("edited\n")
    # A glob-like name, a directory and a path HEAD lacks: only the first is restored.
    assert driver._restore_from_head(str(repo), ["t[ab].py", "d", "missing.py"]) is None
    assert (repo / "t[ab].py").read_text() == "clean\n"
    assert (repo / "ta.py").read_text() == "edited\n"
    assert (repo / "d" / "x.py").read_text() == "edited\n"


def test_failing_ls_tree_is_masked_not_skipped(tmp_path, fake_swesmith, monkeypatch):
    real_git = driver._git

    def git(testbed_dir, *args):
        if "ls-tree" in args:
            return subprocess.CompletedProcess(args, 128, b"", b"fatal: broken\xff")
        return real_git(testbed_dir, *args)

    monkeypatch.setattr(driver, "_git", git)
    bug = _bug_patch(tmp_path / "b")
    report = _run(tmp_path, _model_patch(tmp_path, bug, [], _weaken_p2p_and_f2p), **RESTORE_ONLY)
    assert report["eval_infra_error"] == driver.EVAL_SETUP_FAILED
    assert "fatal: broken" in report["error"]
