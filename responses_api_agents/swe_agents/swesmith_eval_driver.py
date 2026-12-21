#!/usr/bin/env python
"""Run SWE-smith's own evaluation primitives locally, without Docker.

SWE-smith's own `swesmith.harness.eval` module (and `RepoProfile.get_container()`) launch a
NEW Docker container internally via `docker.from_env()`. We're already running inside the
one Apptainer container that holds the right pre-built `/testbed` state, so there's nothing to "launch."

Instead, this script calls the same underlying, Docker-independent primitives, directly
against the already-mounted `/testbed`:
  - `swesmith.profiles.registry.get_from_inst(instance)` -- dict lookup by `repo`.
  - `RepoProfile.get_test_cmd(instance)` -- builds the real per-repo test command
  - `RepoProfile.log_parser(log_text)` -- string parsing of raw test output.
  - `swesmith.harness.grading.get_eval_report(prediction, instance, log_path)` -- grading
     against FAIL_TO_PASS/PASS_TO_PASS, reused verbatim.

The one thing we DO reimplement (not vendor) is the container-state setup each instance needs.
SWE-smith's `patch` field in the instance dict contains the bug-injection diff (not the fix,
unlike other SWE-bench-style datasets). TO use it, `git reset --hard` then `git apply` that
`patch` onto the image branch (which is the bug-free default version).
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

# [CUSTOM-SWESMITH-TS-ANSI-DURATION 2026-12-01] vitest/jest color output by default
# (`\x1b[32m✓\x1b[39m ...`), breaking every log parser's `^✓`-anchored regex. Vitest's
# per-test lines also end in a duration ("name 2ms") the dataset's FAIL_TO_PASS/PASS_TO_PASS
# names never carry. Both stripped right before grading (see main()).
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_DURATION_SUFFIX_RE = re.compile(r"\s\(?\d+(?:\.\d+)?\s?m?s\)?$", re.MULTILINE)

# [CUSTOM-SWESMITH-TS-NPM-DASHDASH 2026-12-01] `npm run <script> <flag>` silently drops
# <flag> instead of forwarding it to the test runner -- needs `npm run <script> -- <flag>`.
# `npm test`/`npm t` (npm's own alias for the "test" script) has the SAME problem but is not
# `npm run <script>` syntactically -- without the `-- ` before the flag, npm swallows it as
# its OWN verbose-logging flag instead of forwarding it to the underlying runner (jest/vitest
# never sees it). Confirmed via a real argv probe inside the Homebridge image: `npm test
# --verbose` and `npm run test --verbose` both give the script `ARGV []`; only the `-- ` forms
# forward anything. No-op for other invocation shapes (direct binary, pnpm/yarn, vitest's own
# CLI).
_NPM_RUN_RE = re.compile(r"\bnpm (?:run\s+\S+|test(?:-\S+)?|t)\b")


def _append_test_runner_flag(test_cmd: str, flag: str) -> str:
    if _NPM_RUN_RE.search(test_cmd) and " -- " not in test_cmd:
        return f"{test_cmd} -- {flag}"
    return f"{test_cmd} {flag}"


# [CUSTOM-SWESMITH-TS-CONDITIONAL-REPORTER 2026-12-03] Whether `--verbose`/`--reporter=verbose`
# helps or HURTS depends on the shape of THIS instance's own FAIL_TO_PASS/PASS_TO_PASS names,
# not just which test runner the profile uses:
#   - vitest: many SWE-smith-ts profiles' dataset names are FILE-level (e.g.
#     "src/canvas/Canvas.spec.ts"), which is exactly what vitest's DEFAULT reporter prints.
#     `--reporter=verbose` makes vitest print one line per individual test case instead
#     (e.g. "src/canvas/Canvas.spec.ts > StaticCanvas > toBlob"), so none of the file-level
#     names ever appear in the log again. Confirmed on a real fabric.js run: 150/151 with NO
#     flag, 0/151 with `--reporter=verbose` (same real fix, same image). Only add the flag
#     when the dataset's own names are already per-test-case shaped (contain vitest's
#     `describe > it` nesting separator) -- i.e. when the flag is actually load-bearing.
#   - jest: some SWE-smith-ts profiles' names are genuine per-test descriptions (e.g.
#     "should use `React.findDOMNode` when `nodeRef` is not provided", confirmed on
#     reactjs/react-transition-group, 49 rows in the training mix) -- jest's default reporter
#     never prints these (only "PASS/FAIL <file>"), so `--verbose` is genuinely needed there.
#     Other profiles store `suite::<file>` or synthetic `jest_summary_N` names that NO jest
#     log parser has ever produced (confirmed via `git log -S` on swesmith's parser history
#     across all 212 commits) -- for those, `--verbose` cannot make them resolvable either
#     way, so skip it rather than add npm-arg-forwarding risk for no benefit.
_VITEST_PER_TEST_SEP = " > "
_JEST_FILE_LEVEL_NAME_RE = re.compile(r"^[\w.\-]*::|^(?:jest|vitest)_summary_\d+$")

# [CUSTOM-SWESMITH-TEST-FILES 2026-12-18] The agent never sees the files holding the F2P tests
# (OpenHands' run_infer.py deletes `test_files_to_hide` after the bug patch, see
# setup_scripts/patch_openhands_swesmith_hide_tests.py), and its edits to graded test files must
# not count (upstream swesmith/harness/utils.py reverts F2P + P2P test files after the model
# patch). Both lists come precomputed in the instance (finer-flows' SWE-smith adapter): upstream's
# own get_test_files() would clone the repo's GitHub mirror on every eval. main() therefore:
#   1. applies the bug patch;
#   2. deletes `test_files_to_hide`, rebuilding the exact tree the agent's patch was diffed from;
#   3. applies the model patch -- a failure here is not the agent's (same tree), so it is masked;
#   4. checks `test_files_to_hide` + `test_files_to_restore` out of HEAD, undoing any edit.
# Files the bug patch touches are never deleted or restored: that would remove the bug or undo
# the agent's fix. Every other file is the same in HEAD (the clean commit `git reset --hard` went
# back to) and in the bugged tree, so step 4 needs nothing staged: it costs O(listed files), and
# the golden rebuild's `git reset --hard` has no staged build output to delete. With neither key
# in the instance (older data) steps 2 and 4 are skipped and the report says so
# (swesmith_test_files_missing).
TEST_FILES_TO_HIDE_KEY = "test_files_to_hide"
TEST_FILES_TO_RESTORE_KEY = "test_files_to_restore"
MODEL_PATCH_APPLY_FAILED = "model_patch_apply_failed"
EVAL_SETUP_FAILED = "eval_setup_failed"
_DIFF_FILES_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)
_GIT_PATHSPEC_CHUNK = 500


def _patch_files(patch: str) -> set:
    """Every path a unified git diff names (both sides of each `diff --git` header)."""
    files = set()
    for a_path, b_path in _DIFF_FILES_RE.findall(patch or ""):
        files.update((a_path, b_path))
    return files


def _is_safe_repo_path(path: str) -> bool:
    parts = Path(path).parts
    return bool(parts) and not Path(path).is_absolute() and ".." not in parts and ".git" not in parts


def _test_file_list(instance: dict, key: str):
    """The instance's list of repo-relative paths under `key`, or None if it has none.

    Accepts a list or its JSON encoding (finer-flows may store either); unsafe paths are dropped.
    Anything else -- an absent key, null, NaN (pandas' missing cell), a dict, unparseable JSON --
    counts as missing, exactly as patch_openhands_swesmith_hide_tests.py treats it on the agent
    side: the two sides must agree on what the agent saw.
    """
    value = instance.get(key)
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except ValueError:
            return None
    if not isinstance(value, list):
        return None
    return [p for p in value if isinstance(p, str) and _is_safe_repo_path(p)]


# Restores must not run the repo's hooks (a failing post-checkout hook fails the checkout) nor
# expand globs in paths (`t[ab].py` would also reset `ta.py`).
_GIT_SAFE_ARGS = ("-c", "core.hooksPath=/dev/null", "--literal-pathspecs")


def _git(testbed_dir: str, *args) -> subprocess.CompletedProcess:
    """Run git with bytes I/O: paths need not be UTF-8. Use _stderr() for messages."""
    return subprocess.run(["git", *_GIT_SAFE_ARGS, *args], cwd=testbed_dir, capture_output=True)


def _stderr(result: subprocess.CompletedProcess) -> str:
    return result.stderr.decode("utf-8", errors="replace")


def _restore_from_head(testbed_dir: str, paths: list) -> subprocess.CompletedProcess | None:
    """`git checkout HEAD -- <paths>` for the listed paths that are files in HEAD.

    Returns the first failing git call (ls-tree or checkout), else None. Paths HEAD does not
    hold are skipped: one of them would fail the whole checkout. Only exact matches count, so a
    directory in the list never resets the files under it.
    """
    wanted = {os.fsencode(p) for p in paths}
    tracked = []
    for i in range(0, len(paths), _GIT_PATHSPEC_CHUNK):
        chunk = [os.fsencode(p) for p in paths[i : i + _GIT_PATHSPEC_CHUNK]]
        listed = _git(testbed_dir, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", *chunk)
        if listed.returncode != 0:
            return listed
        tracked += [p for p in listed.stdout.split(b"\0") if p in wanted]
    for i in range(0, len(tracked), _GIT_PATHSPEC_CHUNK):
        result = _git(testbed_dir, "checkout", "HEAD", "--", *tracked[i : i + _GIT_PATHSPEC_CHUNK])
        if result.returncode != 0:
            return result
    return None


def _expected_test_names(instance: dict) -> list:
    return list(instance.get("FAIL_TO_PASS") or []) + list(instance.get("PASS_TO_PASS") or [])


def _vitest_names_need_reporter_flag(instance: dict) -> bool:
    names = _expected_test_names(instance)
    return bool(names) and any(_VITEST_PER_TEST_SEP in n for n in names)


def _jest_names_need_verbose_flag(instance: dict) -> bool:
    names = _expected_test_names(instance)
    return bool(names) and not any(_JEST_FILE_LEVEL_NAME_RE.match(n) for n in names)


def _is_jest_or_vitest_profile(rp) -> bool:
    """Same bytecode-inspection detection _resolve_test_cmd uses for its own flag-patching,
    reused here to gate the ANSI/duration-stripping grading transform -- must independently
    work for every SWE-smith language, not just via dataset_name string matching.
    """
    log_parser_func = getattr(rp.log_parser, "__func__", rp.log_parser)
    called_names = getattr(getattr(log_parser_func, "__code__", None), "co_names", ())
    return "parse_log_jest" in called_names or "parse_log_vitest" in called_names


# [CUSTOM-SWESMITH-CPP-REBUILD 2026-12-01] Capped, not plain `os.cpu_count()`: this container
# can be one of several concurrent rollouts sharing a node, so an uncapped `-j` risks
# oversubscribing the shared CPU set.
_REBUILD_JOBS = str(min(os.cpu_count() or 1, 8))


def _run_build_cmd(argv: list[str], testbed_dir: str, report: dict, timeout: int = 1800) -> bool:
    """Run one rebuild step, recording any failure into `report["rebuild_error"]`.

    Returns True on success, False on failure (timeout, nonzero rc, or the binary not being on
    PATH) -- callers use this to decide whether to try a further step or stop.
    """
    try:
        result = subprocess.run(
            argv, cwd=testbed_dir, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        report["rebuild_error"] = str(e)
        return False
    if result.returncode != 0:
        report["rebuild_error"] = (result.stdout + result.stderr)[-4000:]
        return False
    return True


def _rebuild_cmake(testbed_dir: str, build_dir: Path, report: dict) -> bool:
    """Rebuild a CMake-configured `build/` (`cmake --build build -jN`).

    Projects using FetchContent (e.g. fast_float) trigger a reconfigure that tries to
    re-fetch deps over the network -- unavailable here. If `_deps` exists, reconfigure first
    with `FETCHCONTENT_FULLY_DISCONNECTED=ON` to use what's already on disk.
    """
    if (build_dir / "_deps").is_dir():
        home_dir = None
        try:
            cache_text = (build_dir / "CMakeCache.txt").read_text(errors="replace")
            for line in cache_text.splitlines():
                if line.startswith("CMAKE_HOME_DIRECTORY:"):
                    home_dir = line.split("=", 1)[1]
                    break
        except OSError:
            pass
        if home_dir:
            if not _run_build_cmd(
                ["cmake", "-S", home_dir, "-B", str(build_dir), "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"],
                testbed_dir,
                report,
                timeout=300,
            ):
                return False
    return _run_build_cmd(
        ["cmake", "--build", str(build_dir), "-j", _REBUILD_JOBS], testbed_dir, report
    )


def _rebuild_meson(testbed_dir: str, build_dir: Path, report: dict) -> bool:
    """Rebuild a meson-configured `build/` (`meson compile -C build`, same invocation every
    meson profile's own Dockerfile already uses to build the first time)."""
    return _run_build_cmd(["meson", "compile", "-C", str(build_dir)], testbed_dir, report)


# [CUSTOM-SWESMITH-CPP-BUILDDIR 2026-12-03] Not every profile's build lives at the literal
# path `build/` -- some (Thrift: `cmake-build/`, Descent3: `builds/linux/`) use a different
# name that their OWN test_cmd already `cd`s into before invoking ctest/meson. Confirmed via
# `singularity exec` against the real SIFs: these images have no `build/CMakeCache.txt` at all,
# only `<other-dir>/CMakeCache.txt`. Falling back to whatever directory the test command itself
# targets (rather than only the hardcoded name) recovers these without guessing a build system.
_CD_RE = re.compile(r"\bcd\s+(\S+)")


def _candidate_build_dirs(testbed_dir: str, raw_test_cmd: str) -> list:
    """Directories to check for CMake/meson build state: the conventional `build/`, plus any
    directory the test command's own `cd <path>` targets."""
    candidates = [Path(testbed_dir) / "build"]
    for m in _CD_RE.finditer(raw_test_cmd):
        path = m.group(1).strip("'\"")
        if not path or path in (".", "..") or path.startswith("-") or path.startswith("$"):
            continue
        candidates.append(Path(testbed_dir) / path)
    seen = set()
    out = []
    for c in candidates:
        key = str(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _rebuild_if_needed(testbed_dir: str, raw_test_cmd: str, is_native_profile: bool, report: dict) -> None:
    """Best-effort rebuild for compiled C/C++ profiles.

    The patch flow (`git reset --hard` + `git apply`) is pure source-tree edits, which is
    enough for interpreted languages but not here: the build dir still holds binaries compiled
    from the image's ORIGINAL source, so the test command reruns stale binaries and neither
    the injected bug nor the model's fix ever gets tested.

    CMake and meson get a real, generic rebuild (uniform incremental-build invocation, no
    profile-specific flags needed). Meson only when `test_cmd` disables its own automatic
    pre-test rebuild (`--no-rebuild`). Plain `make`-based profiles are skipped: some already
    rebuild via their own test command's mtime check (e.g. jq); others (e.g. openh264) exec a
    prebuilt binary with no safe generic rebuild command (original build used profile-specific
    flags this driver can't reconstruct) -- recorded as `rebuild_error` rather than guessed,
    which `main()` treats as a hard eval failure instead of silently testing a stale binary.

    The build dir itself is not assumed to be literally named `build/` -- see
    `_candidate_build_dirs` -- since some profiles' own test commands `cd` into a
    differently-named one.

    `is_native_profile` (a real CppProfile/CProfile isinstance check) gates all of this --
    Python/Go/Rust/JS profiles never have this stale-binary failure mode in the first place.
    """
    candidates = _candidate_build_dirs(testbed_dir, raw_test_cmd)
    for build_dir in candidates:
        if (build_dir / "CMakeCache.txt").exists():
            _rebuild_cmake(testbed_dir, build_dir, report)
            if "rebuild_error" in report:
                # Known build dir, command itself failed/timed out -- could be the model's
                # patch (compile error) OR an infra issue (e.g. a reconfigure that still needs
                # the network). See `_golden_rebuild_also_fails` in main().
                report["rebuild_error_kind"] = "build_failed"
            return
    for build_dir in candidates:
        if (build_dir / "build.ninja").exists():
            if "--no-rebuild" in raw_test_cmd:
                _rebuild_meson(testbed_dir, build_dir, report)
                if "rebuild_error" in report:
                    report["rebuild_error_kind"] = "build_failed"
            return
    if not is_native_profile:
        return
    if re.search(r"\bmake\b", raw_test_cmd):
        # e.g. jq's "make check" -- make's own staleness check already covers this.
        return
    report["rebuild_error"] = (
        "native-compiled profile with no known build dir (no CMakeCache.txt or build.ninja "
        f"under build/ or under any `cd <path>` the test_cmd targets: checked {candidates!r}) "
        f"and a test_cmd that does not appear to invoke a build tool itself ({raw_test_cmd!r}); "
        "refusing to guess a generic rebuild command for an unknown build system rather than "
        "risk silently testing a stale or differently-configured binary."
    )
    # Structural, not a one-off command failure: retrying without the model's patch would
    # fail identically, so this is never a candidate for the infra/model-fault distinction
    # below -- always a hard, permanent failure for this profile.
    report["rebuild_error_kind"] = "no_build_dir"


def _catch2_test_cmd(testbed_dir: str, fallback_test_cmd: str, expected_test_names: set) -> str:
    """Build a replacement test command for Catch2-parsed C/C++ profiles (e.g. Crow).

    `parse_log_catch2` needs per-test-case output, but `ctest` runs the Catch2 binary with no
    reporter flag -- its default reporter prints only a terse summary, so the parser falls
    back to synthetic placeholder names that never match FAIL_TO_PASS/PASS_TO_PASS. `ctest`
    has no generic way to forward a reporter flag (`add_test()` bakes the command line in at
    configure time), so this bypasses `ctest` and re-invokes each test binary directly,
    discovered via `ctest --show-only=json-v1`.

    Some instances' FAIL_TO_PASS/PASS_TO_PASS are ctest-level names, not Catch2 `TestCase`
    names (confirmed on CrowCpp/Crow: `template_test`/`crow_test`). For those, attribute the
    whole binary's exit status to the ctest name via a synthetic `"<name> ... PASSED/FAILED"`
    line instead of real Catch2 XML (`-r xml`), which is used otherwise.

    Fail-open: any discovery failure falls back to the original `test_cmd` unmodified.
    """
    # CTest's own config (CTestTestfile.cmake, CMakeCache.txt) lives in the build dir, not
    # the source root -- `--show-only` run from `testbed_dir` itself silently finds nothing
    # (empty/invalid output), which this function's own fail-open would then mask as "no
    # Catch2 fix needed" instead of "discovery failed". Confirmed directly: this was the
    # reason the fix appeared to do nothing on the first attempt.
    build_dir = next(
        (d for d in _candidate_build_dirs(testbed_dir, fallback_test_cmd) if (d / "CMakeCache.txt").exists()),
        None,
    )
    if build_dir is None:
        return fallback_test_cmd
    try:
        discover = subprocess.run(
            ["ctest", "--show-only=json-v1"],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        tests = json.loads(discover.stdout).get("tests", [])
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return fallback_test_cmd
    if not tests:
        return fallback_test_cmd

    ctest_names = {t.get("name") for t in tests if t.get("name")}
    use_ctest_names = bool(expected_test_names) and expected_test_names <= ctest_names

    invocations = []
    for t in tests:
        command = t.get("command") or []
        if not command:
            continue
        name = t.get("name") or ""
        cwd = next(
            (p.get("value") for p in t.get("properties", []) if p.get("name") == "WORKING_DIRECTORY"),
            testbed_dir,
        )
        if use_ctest_names:
            # Attribute the whole invocation's exit status to the ctest-level test name,
            # without emitting any `<TestCase>` XML (that would make parse_log_catch2's
            # XML-first branch win and hide this line entirely -- see docstring above).
            argv = " ".join(shlex.quote(part) for part in command)
            pass_line = shlex.quote(f"{name} ... PASSED")
            fail_line = shlex.quote(f"{name} ... FAILED")
            # Keep the binary's own output in the log for debugging, but prefixed with "[" so
            # it can never accidentally satisfy parse_log_catch2's own regexes (both its XML
            # and text-mode patterns require the line to start with something other than "[").
            invocations.append(
                f"(cd {shlex.quote(cwd)} && out=$({argv} 2>&1); rc=$?; "
                f"printf '%s\\n' \"$out\" | sed 's/^/[raw] /'; "
                f"if [ $rc -eq 0 ]; then echo {pass_line}; else echo {fail_line}; fi)"
            )
        else:
            # `-r xml`: appended regardless of whether this particular test binary is actually
            # a Catch2 executable -- a non-Catch2 binary erroring or ignoring the unknown flag
            # is harmless here, since `parse_log_catch2`'s regex only ever matches genuine
            # `<TestCase>` output; it's a global search over the combined log, so unrelated
            # noise from other tests mixed in does not affect correctness.
            argv = [shlex.quote(part) for part in (*command, "-r", "xml")]
            invocations.append(f"(cd {shlex.quote(cwd)} && {' '.join(argv)} || true)")

    if not invocations:
        return fallback_test_cmd
    return " ; ".join(invocations)


def _resolve_test_cmd(rp, instance: dict, testbed_dir: str, test_cmd: str) -> str:
    """Build the real per-repo test command, conditionally patching in a per-test reporter
    flag that SOME SWE-smith TypeScript/JavaScript repo profiles need -- and that others
    actively need to NOT have.

    `parse_log_jest` can use `--verbose` to get per-test names instead of `PASS/FAIL <file>`
    lines; `parse_log_vitest` can use `--reporter=verbose` to get per-test lines instead of one
    aggregate per-file line. But whether that's actually an improvement depends on the
    INSTANCE's own FAIL_TO_PASS/PASS_TO_PASS name shape -- see `_vitest_names_need_reporter_flag`
    / `_jest_names_need_verbose_flag` for the full story and evidence. Runner detected via
    bytecode inspection of `log_parser` (a bound method per profile subclass) rather than
    `dataset_name` matching, so it works for every SWE-smith language.

    `test_cmd` is the raw command the caller already resolved via `rp.get_test_cmd(instance)`
    -- `main()` needs that same value before this function runs, to decide whether a
    compiled-language rebuild is needed (see `_rebuild_if_needed`).
    """
    log_parser_func = getattr(rp.log_parser, "__func__", rp.log_parser)
    called_names = getattr(getattr(log_parser_func, "__code__", None), "co_names", ())

    if "parse_log_jest" in called_names and "--verbose" not in test_cmd:
        if _jest_names_need_verbose_flag(instance):
            test_cmd = _append_test_runner_flag(test_cmd, "--verbose")
    elif "parse_log_vitest" in called_names and "--reporter=" not in test_cmd:
        # npm/pnpm/yarn script invocations forward trailing args to the underlying test
        # runner's own CLI, so appending to the end of the (possibly multi-command) string
        # reaches vitest's arg parser; verified empirically for `pnpm test:node`.
        if _vitest_names_need_reporter_flag(instance):
            test_cmd = _append_test_runner_flag(test_cmd, "--reporter=verbose")
    elif "parse_log_catch2" in called_names:
        # See _catch2_test_cmd's own docstring: ctest has no generic way to forward a
        # reporter flag to the underlying Catch2 binary, so this bypasses ctest entirely
        # rather than appending to test_cmd -- but only at the granularity (ctest test name
        # vs. real Catch2 TestCase name) this specific instance's own dataset labels expect.
        expected = set(instance.get("FAIL_TO_PASS") or []) | set(instance.get("PASS_TO_PASS") or [])
        test_cmd = _catch2_test_cmd(testbed_dir, test_cmd, expected)

    return test_cmd


# [CUSTOM-SWESMITH-CPP-ISINSTANCE-DUPCLASS 2026-12-03] The vendored SWE-smith source
# (swesmith/profiles/cpp.py) has an upstream bug: it defines `class CppProfile(RepoProfile)`
# once, then later in the SAME module redefines `class CppProfile(CppProfile)` (same name,
# subclassing itself). Only the second (later) class object is importable as
# `swesmith.profiles.cpp.CppProfile` -- so a plain `isinstance(rp, CppProfile)` only matches
# profile classes defined AFTER that second definition in the module; the ~76 profile classes
# defined BEFORE it, which subclass the FIRST (shadowed) CppProfile, fail the check even though
# they are semantically CppProfile subclasses. Walking the MRO by (module, qualified name)
# instead of by class identity is immune to which of the two identically-named class objects
# happened to get imported.
def _is_native_cpp_or_c_profile(rp) -> bool:
    """Equivalent to `isinstance(rp, (CppProfile, CProfile))`, but robust to the duplicate-class
    bug above."""
    for klass in type(rp).__mro__:
        if klass.__module__ == "swesmith.profiles.cpp" and klass.__qualname__ == "CppProfile":
            return True
        if klass.__module__ == "swesmith.profiles.c" and klass.__qualname__ == "CProfile":
            return True
    return False


def _golden_rebuild_also_fails(
    testbed_dir: str, raw_test_cmd: str, is_native_profile: bool, bug_patch: str
) -> bool:
    """Retry the same rebuild against the golden state (bug patch only, no model patch) after a
    rebuild failure with the model's patch applied.

    Returns True if the rebuild ALSO fails without the model's patch (infra problem -- the
    sample should be masked, not scored 0), False if it succeeds there (the model's patch is
    genuinely what broke the build).

    Best-effort: any failure to even get back to a clean, bug-patched state (git reset/apply
    itself failing) is treated as an infra problem too, not attributed to the model.
    """
    reset = subprocess.run(["git", "reset", "--hard"], cwd=testbed_dir, capture_output=True, text=True)
    if reset.returncode != 0:
        return True
    retry_patch_path = Path(testbed_dir) / ".swesmith_bug_retry.diff"
    retry_patch_path.write_text(bug_patch)
    apply_result = subprocess.run(
        ["git", "apply", "--verbose", str(retry_patch_path)], cwd=testbed_dir, capture_output=True, text=True
    )
    retry_patch_path.unlink(missing_ok=True)
    if apply_result.returncode != 0:
        return True
    golden_report: dict = {}
    _rebuild_if_needed(testbed_dir, raw_test_cmd, is_native_profile, golden_report)
    return "rebuild_error" in golden_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", required=True, help="JSONL path, one instance dict per line")
    parser.add_argument("--predictions_path", required=True, help="JSON path, SWE-bench-format prediction dict")
    parser.add_argument("--instance_id", required=True)
    parser.add_argument("--testbed_dir", default="/testbed")
    parser.add_argument("--report_path", required=True)
    parser.add_argument("--timeout", type=int, default=1800, help="test command timeout (seconds)")
    args = parser.parse_args()

    from swesmith.constants import TEST_OUTPUT_END, TEST_OUTPUT_START
    from swesmith.harness.grading import get_eval_report
    from swesmith.profiles import registry

    with open(args.dataset_path) as f:
        instance = json.loads(f.readline())
    with open(args.predictions_path) as f:
        prediction = json.load(f)

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"patch_exists": False, "resolved": False}

    def write_report(d: dict) -> None:
        report_path.write_text(json.dumps({args.instance_id: d}))

    model_patch = prediction.get("model_patch")
    if not model_patch:
        write_report(report)
        return 0

    rp = registry.get_from_inst(instance)
    if rp is None:
        report["error"] = f"No SWE-smith profile registered for repo {instance.get('repo')!r}"
        write_report(report)
        return 0

    reset = subprocess.run(
        ["git", "reset", "--hard"],
        cwd=args.testbed_dir,
        capture_output=True,
        text=True,
    )
    if reset.returncode != 0:
        report["error"] = f"git reset --hard failed: {reset.stderr}"
        write_report(report)
        return 0

    bug_patch = instance.get("patch")
    if not bug_patch:
        report["error"] = f"instance {args.instance_id!r} has no 'patch' field"
        write_report(report)
        return 0
    bug_patch_path = Path(args.testbed_dir) / ".swesmith_bug.diff"
    bug_patch_path.write_text(bug_patch)
    bug_apply = subprocess.run(
        ["git", "apply", "--verbose", str(bug_patch_path)],
        cwd=args.testbed_dir,
        capture_output=True,
        text=True,
    )
    bug_patch_path.unlink(missing_ok=True)
    if bug_apply.returncode != 0:
        report["error"] = f"git apply (bug patch) failed: {bug_apply.stderr}"
        write_report(report)
        return 0

    # [CUSTOM-SWESMITH-TEST-FILES 2026-12-18] See TEST_FILES_TO_HIDE_KEY above.
    to_hide = _test_file_list(instance, TEST_FILES_TO_HIDE_KEY)
    to_restore = _test_file_list(instance, TEST_FILES_TO_RESTORE_KEY)
    test_files_known = to_hide is not None or to_restore is not None
    bug_files = _patch_files(bug_patch)
    to_hide = [p for p in (to_hide or []) if p not in bug_files]
    to_restore = sorted(set(to_hide) | {p for p in (to_restore or []) if p not in bug_files})
    if not test_files_known:
        report["swesmith_test_files_missing"] = True
    else:
        for path in to_hide:
            hidden = Path(args.testbed_dir) / path
            if hidden.is_file() or hidden.is_symlink():
                hidden.unlink()

    # Apply the model's predicted patch. It was diffed against the same tree rebuilt above, so a
    # failure to apply is not the agent's: [CUSTOM-SWESMITH-TEST-FILES 2026-12-18] masked
    # (eval_infra_error) instead of scored 0.
    patch_path = Path(args.testbed_dir) / ".model_patch.diff"
    patch_path.write_text(model_patch)
    apply_result = subprocess.run(
        ["git", "apply", "--verbose", str(patch_path)],
        cwd=args.testbed_dir,
        capture_output=True,
        text=True,
    )
    patch_path.unlink(missing_ok=True)
    if apply_result.returncode != 0:
        report["error"] = f"git apply failed: {apply_result.stderr}"
        report["eval_infra_error"] = MODEL_PATCH_APPLY_FAILED
        write_report(report)
        return 0
    report["patch_exists"] = True

    # [CUSTOM-SWESMITH-TEST-FILES 2026-12-18] Graded test files back to their bugged-repo version.
    if to_restore:
        failed = _restore_from_head(args.testbed_dir, to_restore)
        if failed is not None:
            report["error"] = f"restoring test files failed: {_stderr(failed)}"
            report["eval_infra_error"] = EVAL_SETUP_FAILED
            write_report(report)
            return 0

    raw_test_cmd, _ = rp.get_test_cmd(instance)
    is_native_profile = _is_native_cpp_or_c_profile(rp)
    _rebuild_if_needed(args.testbed_dir, raw_test_cmd, is_native_profile, report)
    if "rebuild_error" in report:
        # A required rebuild failed, timed out, or has no safe generic path for this profile's
        # build system -- the testbed's compiled test artifacts are untrustworthy (stale, not
        # actually rebuilt, or simply absent). Testing them anyway would silently grade the
        # model's patch against the WRONG binary (this masked real pass/fail differences on
        # openh264/pistache/fast_float no-op-patch runs before this fix). Treat it as a hard
        # eval failure instead of a silent pass-through.
        if report.get("rebuild_error_kind") == "build_failed":
            # [CUSTOM-SWESMITH-CPP-REBUILD-INFRA 2026-12-03] A rebuild failure here could be
            # the model's patch (a genuine compile error) OR an infra problem unrelated to the
            # patch (e.g. a reconfigure step that still needs the network, a transient
            # rebuild timeout) -- scoring both as "model got it wrong" would train on noise.
            # Distinguish by retrying the exact same rebuild against the GOLDEN state (bug
            # patch only, no model patch): if it fails there too, the model's patch isn't at
            # fault -- `main()`'s caller (SWESmithDatasetProcessor) masks the sample instead of
            # scoring it 0.
            report["rebuild_infra_suspected"] = _golden_rebuild_also_fails(
                args.testbed_dir, raw_test_cmd, is_native_profile, bug_patch
            )
        report["resolved"] = False
        write_report(report)
        return 0

    test_cmd = _resolve_test_cmd(rp, instance, args.testbed_dir, raw_test_cmd)
    wrapped_test_cmd = "\n".join(
        [
            "set -uxo pipefail",
            f": '{TEST_OUTPUT_START}'",
            test_cmd,
            f": '{TEST_OUTPUT_END}'",
        ]
    )
    log_path = report_path.parent / "test_output.log"
    with open(log_path, "w") as log_f:
        try:
            subprocess.run(
                wrapped_test_cmd,
                shell=True,
                executable="/bin/bash",
                cwd=args.testbed_dir,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            # Fall through -- get_eval_report grades whatever log exists, same as upstream's
            # own timeout handling (see swesmith/harness/eval.py's run_evaluation()).
            pass

    if _is_jest_or_vitest_profile(rp):
        log_text = log_path.read_text(errors="replace")
        log_path.write_text(_DURATION_SUFFIX_RE.sub("", _ANSI_RE.sub("", log_text)))
        for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            if key in instance:
                instance[key] = [_DURATION_SUFFIX_RE.sub("", name) for name in instance[key]]

    # get_eval_report builds its own report dict from scratch (it has no notion of this
    # driver's pre-test diagnostics -- it's shared code also used by swesmith's own Docker-based
    # harness, which doesn't have a rebuild step at all) -- it must not simply replace `report`,
    # or `rebuild_error` (and anything else recorded above) is lost. `report`'s own
    # "patch_exists"/"resolved" are stale placeholders by this point, so let full_report's
    # authoritative grading values win on any key collision; only extra diagnostic keys unique
    # to `report` (rebuild_error) get carried over.
    full_report = get_eval_report(prediction, instance, str(log_path))
    write_report({**report, **full_report})
    return 0


if __name__ == "__main__":
    sys.exit(main())
