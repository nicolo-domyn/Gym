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
"""[CUSTOM-SWESMITH-TS-ANSI-DURATION] Regression coverage for swesmith_eval_driver.py's
ANSI/duration-stripping and npm `--` separator fix. The subprocess-heavy end-to-end path was
validated separately against a real fabric.js production log.
"""

from responses_api_agents.swe_agents.swesmith_eval_driver import (
    _ANSI_RE,
    _DURATION_SUFFIX_RE,
    _append_test_runner_flag,
    _is_jest_or_vitest_profile,
    _jest_names_need_verbose_flag,
    _vitest_names_need_reporter_flag,
)


def _jest_parser(log):
    return parse_log_jest(log)  # noqa: F821 -- never called, only compiled for co_names


def _vitest_parser(log):
    return parse_log_vitest(log)  # noqa: F821


def _catch2_parser(log):
    return parse_log_catch2(log)  # noqa: F821


def _python_parser(log):
    return parse_log_pytest(log)  # noqa: F821


class _FakeProfile:
    def __init__(self, parser_func):
        self.log_parser = parser_func


class TestAnsiAndDurationStripping:
    def test_ansi_re_strips_color_codes(self) -> None:
        raw = "\x1b[32m✓\x1b[39m test_foo 2ms"
        assert _ANSI_RE.sub("", raw) == "✓ test_foo 2ms"

    def test_duration_suffix_re_strips_trailing_ms(self) -> None:
        assert _DURATION_SUFFIX_RE.sub("", "test_foo 2ms") == "test_foo"

    def test_duration_suffix_re_strips_trailing_seconds_with_parens(self) -> None:
        assert _DURATION_SUFFIX_RE.sub("", "test_bar (1.5s)") == "test_bar"

    def test_duration_suffix_re_no_change_without_duration(self) -> None:
        assert _DURATION_SUFFIX_RE.sub("", "test_baz") == "test_baz"

    def test_duration_suffix_re_is_multiline(self) -> None:
        log = "✓ test_a 2ms\n✓ test_b 10ms\nsome other line\n"
        assert _DURATION_SUFFIX_RE.sub("", log) == "✓ test_a\n✓ test_b\nsome other line\n"

    def test_combined_ansi_then_duration_matches_real_vitest_line(self) -> None:
        # Real shape confirmed on fabric.js's production log.
        raw = "  \x1b[32m✓\x1b[39m StylesToArray edge case 2ms"
        cleaned = _DURATION_SUFFIX_RE.sub("", _ANSI_RE.sub("", raw))
        assert cleaned == "  ✓ StylesToArray edge case"


class TestIsJestOrVitestProfile:
    def test_jest_profile_detected(self) -> None:
        assert _is_jest_or_vitest_profile(_FakeProfile(_jest_parser)) is True

    def test_vitest_profile_detected(self) -> None:
        assert _is_jest_or_vitest_profile(_FakeProfile(_vitest_parser)) is True

    def test_catch2_profile_not_detected(self) -> None:
        assert _is_jest_or_vitest_profile(_FakeProfile(_catch2_parser)) is False

    def test_other_language_profile_not_detected(self) -> None:
        assert _is_jest_or_vitest_profile(_FakeProfile(_python_parser)) is False


class TestAppendTestRunnerFlag:
    def test_npm_run_gets_dashdash_separator(self) -> None:
        assert _append_test_runner_flag("npm run test:vitest", "--reporter=verbose") == (
            "npm run test:vitest -- --reporter=verbose"
        )

    def test_direct_binary_call_gets_plain_append(self) -> None:
        assert _append_test_runner_flag("jest", "--verbose") == "jest --verbose"

    def test_pnpm_run_is_not_npm_run_plain_append(self) -> None:
        # Only literal "npm run" needs the separator -- pnpm/yarn forward trailing args to the
        # underlying runner without swallowing them (confirmed empirically on `pnpm test:node`).
        assert _append_test_runner_flag("pnpm test:node", "--reporter=verbose") == (
            "pnpm test:node --reporter=verbose"
        )

    def test_already_has_dashdash_not_duplicated(self) -> None:
        cmd = "npm run test:vitest -- --coverage"
        assert _append_test_runner_flag(cmd, "--reporter=verbose") == f"{cmd} --reporter=verbose"

    def test_npm_test_gets_dashdash_separator(self) -> None:
        # [CUSTOM-SWESMITH-TS-NPM-DASHDASH] `npm test` (not `npm run <script>`) has the same
        # arg-swallowing problem -- confirmed via a real argv probe on the Homebridge image.
        assert _append_test_runner_flag("npm test", "--verbose") == "npm test -- --verbose"

    def test_npm_t_alias_gets_dashdash_separator(self) -> None:
        assert _append_test_runner_flag("npm t", "--verbose") == "npm t -- --verbose"


class TestConditionalReporterFlag:
    """[CUSTOM-SWESMITH-TS-CONDITIONAL-REPORTER] Whether to add the flag at all depends on the
    instance's own expected-name shape, not just the test runner."""

    def test_vitest_file_level_names_do_not_need_flag(self) -> None:
        # Real shape confirmed on fabric.js: "unit-node  src/canvas/Canvas.spec.ts".
        instance = {"FAIL_TO_PASS": ["unit-node  src/canvas/Canvas.spec.ts"], "PASS_TO_PASS": []}
        assert _vitest_names_need_reporter_flag(instance) is False

    def test_vitest_per_test_names_need_flag(self) -> None:
        instance = {"FAIL_TO_PASS": ["src/canvas/Canvas.spec.ts > StaticCanvas > toBlob"], "PASS_TO_PASS": []}
        assert _vitest_names_need_reporter_flag(instance) is True

    def test_vitest_empty_names_do_not_need_flag(self) -> None:
        assert _vitest_names_need_reporter_flag({"FAIL_TO_PASS": [], "PASS_TO_PASS": []}) is False

    def test_jest_genuine_per_test_names_need_flag(self) -> None:
        # Real shape confirmed on reactjs/react-transition-group (49 rows, the profile that
        # originally motivated adding --verbose).
        instance = {
            "FAIL_TO_PASS": ["should use `React.findDOMNode` when `nodeRef` is not provided"],
            "PASS_TO_PASS": [],
        }
        assert _jest_names_need_verbose_flag(instance) is True

    def test_jest_suite_level_names_do_not_need_flag(self) -> None:
        # Real shape confirmed on Homebridge: no jest log parser has ever produced this format.
        instance = {"FAIL_TO_PASS": ["suite::src/pluginManager.spec.ts"], "PASS_TO_PASS": []}
        assert _jest_names_need_verbose_flag(instance) is False

    def test_jest_synthetic_summary_names_do_not_need_flag(self) -> None:
        instance = {"FAIL_TO_PASS": ["jest_summary_3"], "PASS_TO_PASS": []}
        assert _jest_names_need_verbose_flag(instance) is False
