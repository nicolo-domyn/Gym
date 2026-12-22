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
    _drop_dataless_binary_diffs,
    _strict_test_patch_apply_cmd,
    _test_patch_failed_report,
    _test_patch_file_changes,
    _test_patch_snapshot_cmd,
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
    test_patch = _drop_dataless_binary_diffs(test_patch)  # as get_run_command does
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


def _run_ext(repo: Path, test_patch: str, agent_sh: str) -> str:
    """The swe-bench-ext order: snapshot, model patch (agent_sh), restore from the snapshot and
    apply. Returns TEST_PATCH_APPLY_RC as a string."""
    test_patch = _drop_dataless_binary_diffs(test_patch)
    patch_file = repo.parent / "test_patch.diff"  # outside the tree, like /root/test_patch.diff
    patch_file.write_text(test_patch)
    snapshot = _test_patch_snapshot_cmd(test_patch)
    block = _strict_test_patch_apply_cmd(test_patch, str(patch_file), APPLY_FLAGS, from_snapshot=True)
    out = subprocess.run(
        ["bash", "-c", f"set -e\ncd {repo}\n{snapshot}\n{agent_sh}\n{block}\necho $TEST_PATCH_APPLY_RC $TEST_SNAP"],
        capture_output=True,
        text=True,
        check=True,
    )
    rc, snap = out.stdout.strip().splitlines()[-1].split(" ", 1)
    assert not Path(snap).exists()  # the snapshot is removed
    return rc


def _plain_tree(path: Path) -> Path:
    """The same files as _repo(), without .git (some swe-bench-ext images ship no history)."""
    _repo(path)
    shutil.rmtree(path / ".git")
    return path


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


# --- Review of PR #17: each case below failed (or mis-parsed) before the fix. ---


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_dataless_binary_entry_no_longer_blocks_the_text_parts(tmp_path):
    repo = _repo(tmp_path / "eval")
    (repo / "img.bin").write_bytes(b"\x00\x01")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "bin")
    patch = (
        "diff --git a/img.bin b/img.bin\nindex 1111111..2222222 100644\nBinary files a/img.bin and b/img.bin differ\n"
        + _test_patch(tmp_path)
    )
    assert _test_patch_file_changes(_drop_dataless_binary_diffs(patch))[0] == ["tests/test_a.py", "tests/test_old.py"]
    assert _run_block(repo, patch) == 0
    assert "assert f() == 2" in (repo / "tests" / "test_a.py").read_text()


def test_binary_entry_with_data_is_kept():
    patch = "diff --git a/x.bin b/x.bin\nindex 1..2 100644\nGIT binary patch\nliteral 2\nJcmZQzWB>pF\n\nliteral 0\nKcmV+b0RR6000031\n\n"
    assert _drop_dataless_binary_diffs(patch) == patch


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_escaped_non_ascii_path_is_restored(tmp_path):
    upstream = _repo(tmp_path / "up")
    name = "tests/test_caf\u00e9.py"
    (upstream / name).write_text("def test_c():\n    assert True\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-qm", "c")
    (upstream / name).write_text("def test_c():\n    assert False\n")
    patch = _git(upstream, "diff")
    assert '"a/tests/test_caf\\303\\251.py"' in patch  # git quotes non-ASCII paths
    assert _test_patch_file_changes(patch) == ([name], [])
    repo = _repo(tmp_path / "eval")
    (repo / name).write_text("def test_c():\n    assert True\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "c")
    (repo / name).write_text("def test_c():\n    pass  # agent edit\n")
    assert _run_block(repo, patch) == 0
    assert "assert False" in (repo / name).read_text()


def test_plain_diff_u_without_git_header():
    patch = (
        "--- a/tests/test_a.py\t2024-01-01 00:00:00\n+++ b/tests/test_a.py\t2024-01-02 00:00:00\n"
        "@@ -1,2 +1,2 @@\n def test_a():\n-    assert True\n+    assert False\n"
        "--- /dev/null\n+++ b/tests/new.py\n@@ -0,0 +1 @@\n+x = 1\n"
    )
    assert _test_patch_file_changes(patch) == (["tests/test_a.py"], ["tests/new.py"])


def test_removed_line_that_looks_like_a_header_is_not_a_file():
    # A removed SQL comment `-- x` shows as `--- x`, followed by an added `++ y` line.
    patch = "diff --git a/q.sql b/q.sql\n--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1,2 @@\n--- old comment\n+++ new comment\n select 1;\n"
    assert _test_patch_file_changes(patch) == (["q.sql"], [])


def test_quoted_rename_paths_are_decoded():
    patch = (
        'diff --git "a/t/caf\\303\\251.py" "b/t/new\\303\\251.py"\nsimilarity index 100%\n'
        'rename from "t/caf\\303\\251.py"\nrename to "t/new\\303\\251.py"\n'
    )
    assert _test_patch_file_changes(patch) == (["t/caf\u00e9.py"], ["t/new\u00e9.py"])


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_directory_where_test_patch_creates_a_file_does_not_abort_set_e(tmp_path):
    test_patch = _test_patch(tmp_path)
    repo = _repo(tmp_path / "eval")
    (repo / "tests" / "test_new.py").mkdir()  # the agent made a directory at the created path
    (repo / "tests" / "test_new.py" / "x").write_text("y\n")
    assert _run_block(repo, test_patch) == 0  # _run_block runs under `set -e`
    assert (repo / "tests" / "test_new.py").read_text() == "def test_new():\n    pass\n"


# --- Review of PR #17, restores: hooks, globs, and swe-bench-ext without a usable HEAD. ---


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_repo_hooks_do_not_run(tmp_path):
    test_patch = _test_patch(tmp_path)
    repo = _repo(tmp_path / "eval")
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch {tmp_path}/hook_ran\nexit 1\n")
    hook.chmod(0o755)
    (repo / "tests" / "test_a.py").write_text("def test_a():\n    pass  # weakened\n")
    assert _run_block(repo, test_patch) == 0
    assert "assert f() == 2" in (repo / "tests" / "test_a.py").read_text()
    assert not (tmp_path / "hook_ran").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_glob_characters_in_a_path_match_only_that_path(tmp_path):
    upstream = _repo(tmp_path / "up")
    for name in ("tests/t[ab].py", "tests/ta.py"):
        (upstream / name).write_text("x = 1\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-qm", "glob")
    repo = _repo(tmp_path / "eval")
    for name in ("tests/t[ab].py", "tests/ta.py"):
        (repo / name).write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "glob")
    (upstream / "tests/t[ab].py").write_text("x = 2\n")
    test_patch = _git(upstream, "diff")
    (repo / "tests/t[ab].py").write_text("x = 9  # agent\n")
    (repo / "tests/ta.py").write_text("x = 9  # agent\n")  # not in test_patch: must stay
    assert _run_block(repo, test_patch) == 0
    assert (repo / "tests/t[ab].py").read_text() == "x = 2\n"
    assert (repo / "tests/ta.py").read_text() == "x = 9  # agent\n"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_ext_without_git_restores_agent_edits_far_from_the_hunks(tmp_path):
    # Without .git, `git checkout HEAD` restored nothing: an agent edit that does not overlap a
    # hunk survived next to the applied test_patch (here it turns a failing test into a pass).
    body = "def test_a():\n    assert True\n" + "".join(f"\n\ndef test_{i}():\n    pass\n" for i in range(6))
    body += "\n\ndef test_last():\n    assert False\n"
    upstream = _repo(tmp_path / "up")
    (upstream / "tests" / "test_a.py").write_text(body)
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-qm", "long")
    (upstream / "tests" / "test_a.py").write_text(body.replace("assert True", "assert 1 == 1"))
    test_patch = _git(upstream, "diff")
    expected = (upstream / "tests" / "test_a.py").read_text()
    agent_sh = "sed -i.bak 's/assert False/assert True/' tests/test_a.py && rm tests/test_a.py.bak"

    def fresh(name):
        tree = _plain_tree(tmp_path / name)
        (tree / "tests" / "test_a.py").write_text(body)
        return tree

    old = fresh("old")  # the HEAD restore, as before: no-op without .git
    (old / "tests" / "test_a.py").write_text(body.replace("assert False", "assert True"))
    assert _run_block(old, test_patch) == 0
    assert "assert False" not in (old / "tests" / "test_a.py").read_text()  # the agent's edit survived

    new = fresh("new")
    assert _run_ext(new, test_patch, agent_sh) == "0"
    assert (new / "tests" / "test_a.py").read_text() == expected
    assert not (new / ".git").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_ext_without_git_keeps_the_fix_and_handles_create_and_delete(tmp_path):
    test_patch = _test_patch(tmp_path)
    repo = _plain_tree(tmp_path / "eval")
    agent_sh = "\n".join(
        [
            "printf 'def f():\\n    return 2\\n' > src.py",
            "printf 'weakened\\n' > tests/test_a.py",
            "printf 'own\\n' > tests/test_new.py",
            "rm tests/test_old.py",
        ]
    )
    assert _run_ext(repo, test_patch, agent_sh) == "0"
    assert (repo / "src.py").read_text() == "def f():\n    return 2\n"
    assert "assert f() == 2" in (repo / "tests" / "test_a.py").read_text()
    assert (repo / "tests" / "test_new.py").read_text() == "def test_new():\n    pass\n"
    assert not (repo / "tests" / "test_old.py").exists()
    assert not (repo / ".git").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_ext_snapshot_is_the_pre_patch_tree_not_head(tmp_path):
    # No base_commit: the image's tree can differ from HEAD; test_patch was made against the tree.
    upstream = _repo(tmp_path / "up")
    (upstream / "tests" / "test_a.py").write_text("def test_a():\n    assert 'image'\n")
    (upstream / "probe").write_text("")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-qm", "image state")
    (upstream / "tests" / "test_a.py").write_text("def test_a():\n    assert 'patched'\n")
    test_patch = _git(upstream, "diff", "--", "tests/test_a.py")

    def image(name):
        repo = _repo(tmp_path / name)  # HEAD holds the old test_a.py
        (repo / "tests" / "test_a.py").write_text("def test_a():\n    assert 'image'\n")
        return repo

    assert _run_block(image("old"), test_patch) != 0  # HEAD restore: test_patch no longer applies
    repo = image("new")
    assert _run_ext(repo, test_patch, "printf 'agent\\n' > tests/test_a.py") == "0"
    assert "patched" in (repo / "tests" / "test_a.py").read_text()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_ext_paths_with_spaces_and_globs(tmp_path):
    upstream = _plain_tree(tmp_path / "up")
    for name in ("tests/my test.py", "tests/t[ab].py", "tests/ta.py"):
        (upstream / name).write_text("x = 1\n")
    _git(upstream, "init", "-q")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-qm", "base")
    (upstream / "tests/my test.py").write_text("x = 2\n")
    (upstream / "tests/t[ab].py").write_text("x = 2\n")
    test_patch = _git(upstream, "diff")
    repo = _plain_tree(tmp_path / "eval")
    for name in ("tests/my test.py", "tests/t[ab].py", "tests/ta.py"):
        (repo / name).write_text("x = 1\n")
    agent_sh = "for f in 'tests/my test.py' 'tests/t[ab].py' tests/ta.py; do echo 'x = 9' > \"$f\"; done"
    assert _run_ext(repo, test_patch, agent_sh) == "0"
    assert (repo / "tests/my test.py").read_text() == "x = 2\n"
    assert (repo / "tests/t[ab].py").read_text() == "x = 2\n"
    assert (repo / "tests/ta.py").read_text() == "x = 9\n"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_ext_snapshot_failure_masks(tmp_path):
    test_patch = _test_patch(tmp_path)
    repo = _plain_tree(tmp_path / "eval")
    block = _strict_test_patch_apply_cmd(test_patch, "/nonexistent.diff", APPLY_FLAGS, from_snapshot=True)
    out = subprocess.run(
        ["bash", "-c", f"set -e\ncd {repo}\nTEST_SNAP_RC=1\nTEST_SNAP_FILES=()\n{block}\necho $TEST_PATCH_APPLY_RC"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "snapshot_failed"
    (tmp_path / "test_patch_apply_rc").write_text("snapshot_failed\n")
    failed = _test_patch_failed_report(tmp_path / "report.json")
    assert failed["eval_infra_error"] == TEST_PATCH_APPLY_FAILED
    assert "could not be reset" in failed["error"]
