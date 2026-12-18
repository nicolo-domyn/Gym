# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-TEST-PATCH-STRICT] SWE-rebench / swe-bench-ext reset what test_patch touches, then apply
it strictly; [CUSTOM-EVAL-INFRA-ERROR] a sample the eval could not grade is masked."""

import shutil
import subprocess
from pathlib import Path

import pytest

from responses_api_agents.swe_agents.app import (
    TEST_PATCH_APPLY_FAILED,
    _compute_mask_sample,
    _strict_test_patch_apply_cmd,
    _test_patch_failed_report,
    _test_patch_file_changes,
)


APPLY_FLAGS = "--recount --ignore-space-change --whitespace=nowarn"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _repo(path: Path) -> Path:
    (path / "tests").mkdir(parents=True)
    (path / "src.py").write_text("def f():\n    return 1\n")
    (path / "tests" / "test_a.py").write_text("def test_a():\n    assert True\n")
    (path / "tests" / "test_old.py").write_text("def test_old():\n    pass\n")
    _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "base")
    return path


def _test_patch(tmp_path: Path) -> str:
    """test_patch: modifies test_a.py, creates test_new.py, deletes test_old.py."""
    repo = _repo(tmp_path / "upstream")
    (repo / "tests" / "test_a.py").write_text("def test_a():\n    from src import f\n    assert f() == 2\n")
    (repo / "tests" / "test_new.py").write_text("def test_new():\n    pass\n")
    (repo / "tests" / "test_old.py").unlink()
    _git(repo, "add", "-A")
    return _git(repo, "diff", "--cached", "HEAD")


def _run_block(repo: Path, test_patch: str) -> int:
    (repo / "test_patch.diff").write_text(test_patch)
    block = _strict_test_patch_apply_cmd(test_patch, str(repo / "test_patch.diff"), APPLY_FLAGS)
    out = subprocess.run(
        ["bash", "-c", f"set -e\ncd {repo}\n{block}\necho $TEST_PATCH_APPLY_RC"],
        capture_output=True,
        text=True,
        check=True,
    )
    (repo / "test_patch.diff").unlink()
    return int(out.stdout.strip().splitlines()[-1])


def test_file_changes_cover_modify_create_delete_rename_and_mode():
    patch = (
        "diff --git a/m.py b/m.py\nindex 1..2 100644\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/n.py b/n.py\nnew file mode 100644\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1 @@\n+x\n"
        "diff --git a/d.py b/d.py\ndeleted file mode 100644\n--- a/d.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
        "diff --git a/r_old.py b/r_new.py\nsimilarity index 100%\nrename from r_old.py\nrename to r_new.py\n"
        "diff --git a/x.sh b/x.sh\nold mode 100644\nnew mode 100755\n"
        "diff --git a/img.png b/img.png\nnew file mode 100644\nBinary files /dev/null and b/img.png differ\n"
    )
    restore, remove = _test_patch_file_changes(patch)
    assert restore == ["m.py", "d.py", "r_old.py", "x.sh"]
    assert remove == ["n.py", "r_new.py", "img.png"]


def test_empty_test_patch_is_a_no_op():
    assert _strict_test_patch_apply_cmd("  \n", "/root/test_patch.diff", APPLY_FLAGS) == "TEST_PATCH_APPLY_RC=0"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_agent_edits_to_test_patch_files_are_overridden(tmp_path):
    test_patch = _test_patch(tmp_path)
    repo = _repo(tmp_path / "eval")
    # The agent edited the test test_patch rewrites, created the file it adds, deleted the one it removes.
    (repo / "tests" / "test_a.py").write_text("def test_a():\n    pass  # weakened\n")
    (repo / "tests" / "test_new.py").write_text("agent's own file\n")
    (repo / "tests" / "test_old.py").unlink()
    # The old `git apply --reject ... || true` could not apply this cleanly:
    (repo / "probe.diff").write_text(test_patch)
    assert subprocess.run(["git", "apply", "--check", "probe.diff"], cwd=repo, capture_output=True).returncode != 0
    (repo / "probe.diff").unlink()

    assert _run_block(repo, test_patch) == 0
    assert "assert f() == 2" in (repo / "tests" / "test_a.py").read_text()
    assert (repo / "tests" / "test_new.py").read_text() == "def test_new():\n    pass\n"
    assert not (repo / "tests" / "test_old.py").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_edits_to_other_files_are_kept(tmp_path):
    test_patch = _test_patch(tmp_path)
    repo = _repo(tmp_path / "eval")
    (repo / "src.py").write_text("def f():\n    return 2\n")  # the agent's fix
    assert _run_block(repo, test_patch) == 0
    assert "return 2" in (repo / "src.py").read_text()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_test_patch_that_cannot_apply_sets_a_nonzero_rc(tmp_path):
    repo = _repo(tmp_path / "eval")
    broken = "diff --git a/tests/test_a.py b/tests/test_a.py\n--- a/tests/test_a.py\n+++ b/tests/test_a.py\n@@ -1 +1 @@\n-nothing like this\n+x\n"
    assert _run_block(repo, broken) != 0


def test_failed_report_only_when_rc_is_nonzero(tmp_path):
    report_path = tmp_path / "report.json"
    assert _test_patch_failed_report(report_path) is None  # no rc file: older script
    (tmp_path / "test_patch_apply_rc").write_text("0\n")
    assert _test_patch_failed_report(report_path) is None
    (tmp_path / "test_patch_apply_rc").write_text("1\n")
    failed = _test_patch_failed_report(report_path)
    assert failed["resolved"] is False
    assert failed["eval_infra_error"] == TEST_PATCH_APPLY_FAILED


def test_eval_infra_error_masks():
    common = dict(
        resolved_now=False, agent_error_kind=None, eval_timed_out=False, agent_timed_out=False, lost_trajectory=False
    )
    assert _compute_mask_sample(**common) is False
    assert _compute_mask_sample(**common, eval_infra_error=TEST_PATCH_APPLY_FAILED) is True
    assert _compute_mask_sample(**common, eval_infra_error="model_patch_apply_failed") is True
