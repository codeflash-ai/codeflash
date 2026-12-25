from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

from codeflash.languages.python.normalizer import VariableNormalizer, normalize_python_code
from codeflash.languages.python.optimizer import prepare_python_module, resolve_python_function_ast
from codeflash.languages.python.parse_xml import parse_python_test_xml
from codeflash.languages.python.test_runner import (
    _calculate_utilization_fraction,
    _ensure_runtime_files,
    execute_test_subprocess,
)
from codeflash.models.function_types import FunctionParent
from codeflash.models.models import TestFile, TestFiles, TestType
from codeflash.verification.verification_utils import TestConfig

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_prepare_python_module_valid_and_callee(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    helper = root / "helper.py"
    helper.write_text("def double(x):\n    return x * 2\n", encoding="utf-8")

    main_file = root / "main.py"
    source = "from helper import double\n\ndef compute(n):\n    return double(n) + 1\n"
    main_file.write_text(source, encoding="utf-8")

    result = prepare_python_module(source, main_file, root)
    assert result is not None
    validated, module_ast = result
    assert main_file in validated
    assert validated[main_file].source_code == source
    assert isinstance(module_ast, ast.Module)
    assert helper in validated
    assert "def double" in validated[helper].normalized_code


def test_prepare_python_module_syntax_error_returns_none(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.py"
    bad_source = "def oops(:\n    pass\n"
    bad_file.write_text(bad_source, encoding="utf-8")

    assert prepare_python_module(bad_source, bad_file, tmp_path) is None


def test_prepare_python_module_callee_syntax_error_returns_none(tmp_path: Path) -> None:
    bad_helper = tmp_path / "bad_helper.py"
    bad_helper.write_text("def broken(:\n    return 1\n", encoding="utf-8")

    main_file = tmp_path / "main.py"
    source = "from bad_helper import broken\n\ndef run():\n    return broken()\n"
    main_file.write_text(source, encoding="utf-8")

    fake_analysis = MagicMock(file_path=bad_helper)
    with patch(
        "codeflash.languages.python.static_analysis.static_analysis.analyze_imported_modules",
        return_value=[fake_analysis],
    ):
        assert prepare_python_module(source, main_file, tmp_path) is None


def test_resolve_python_function_ast_top_level_async_and_method() -> None:
    source = """
def sync_fn(x):
    return x

async def async_fn(x):
    return x

class Greeter:
    def hello(self, name):
        return f"hi {name}"
"""
    tree = ast.parse(source)

    sync_node = resolve_python_function_ast("sync_fn", [], tree)
    assert isinstance(sync_node, ast.FunctionDef)
    assert sync_node.name == "sync_fn"

    async_node = resolve_python_function_ast("async_fn", [], tree)
    assert isinstance(async_node, ast.AsyncFunctionDef)
    assert async_node.name == "async_fn"

    method_node = resolve_python_function_ast("hello", [FunctionParent(name="Greeter", type="ClassDef")], tree)
    assert isinstance(method_node, ast.FunctionDef)
    assert method_node.name == "hello"

    assert resolve_python_function_ast("missing", [], tree) is None


def test_calculate_utilization_fraction_paths(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    _calculate_utilization_fraction("", 1_000_000, "behavioral")
    _calculate_utilization_fraction("!######m:t:f:0:0:500######!", 0, "behavioral")
    assert not caplog.records

    _calculate_utilization_fraction("plain output without markers", 1_000_000, "behavioral")
    assert any("No timing markers found" in rec.message for rec in caplog.records)

    caplog.clear()
    stdout = "!######mod:test_a:fn:0:0:250000######!\n!######mod:test_b:fn:0:1:250000######!\n"
    _calculate_utilization_fraction(stdout, 1_000_000, "performance")
    assert any("50.00%" in rec.message and "num_markers=2" in rec.message for rec in caplog.records)


def test_ensure_runtime_files_handles_unknown_installed_and_fallback(tmp_path: Path) -> None:
    with patch("codeflash.languages.python.test_runner.get_language_support", side_effect=KeyError("unknown")):
        _ensure_runtime_files(tmp_path, language="nonexistent")

    support_installed = MagicMock()
    support_installed.ensure_runtime_environment.return_value = True
    with patch("codeflash.languages.python.test_runner.get_language_support", return_value=support_installed):
        _ensure_runtime_files(tmp_path, language="javascript")
    support_installed.get_runtime_files.assert_not_called()

    src_dir = tmp_path / "src_runtime"
    src_dir.mkdir()
    runtime_file = src_dir / "helper_rt.js"
    runtime_file.write_text("v1", encoding="utf-8")

    project_dir = tmp_path / "project"
    project_dir.mkdir()

    support_fallback = MagicMock()
    support_fallback.ensure_runtime_environment.return_value = False
    support_fallback.get_runtime_files.return_value = [runtime_file]

    with patch("codeflash.languages.python.test_runner.get_language_support", return_value=support_fallback):
        _ensure_runtime_files(project_dir, language="javascript")

    copied = project_dir / "helper_rt.js"
    assert copied.exists()
    assert copied.read_text(encoding="utf-8") == "v1"

    runtime_file.write_text("v2", encoding="utf-8")
    newer_mtime = copied.stat().st_mtime + 10
    os.utime(runtime_file, (newer_mtime, newer_mtime))

    with patch("codeflash.languages.python.test_runner.get_language_support", return_value=support_fallback):
        _ensure_runtime_files(project_dir, language="javascript")

    assert copied.read_text(encoding="utf-8") == "v2"


def test_execute_test_subprocess_runs_command_with_env(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["CODEFLASH_TEST_MARKER"] = "hello-runner"
    result = execute_test_subprocess(
        [sys.executable, "-c", "import os; print(os.environ['CODEFLASH_TEST_MARKER'])"],
        cwd=tmp_path,
        env=env,
        timeout=30,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "hello-runner"


def test_normalize_python_code_preserves_scope_and_docstrings() -> None:
    code = '''"""Module doc."""
import math as m
from os.path import join as path_join

GLOBAL_VAL = 10

class Calc:
    """Class doc."""

    async def run(self, a, *extra, scale=1, **meta):
        """Method doc."""
        global GLOBAL_VAL
        outer_val = a + scale
        def inner():
            nonlocal outer_val
            local_tmp = outer_val + m.floor(1.5)
            return local_tmp
        items = [x * 2 for x in range(3)]
        try:
            res = inner() + len(items)
            del res
        except ValueError as err:
            return str(err)
        return path_join("a", "b")
'''
    normalized_no_docs = normalize_python_code(code, remove_docstrings=True)
    assert "Module doc." not in normalized_no_docs
    assert "Class doc." not in normalized_no_docs
    assert "Method doc." not in normalized_no_docs
    assert "class Calc:" in normalized_no_docs
    assert "async def run(self, a, *extra, scale=1, **meta):" in normalized_no_docs
    assert "global GLOBAL_VAL" in normalized_no_docs
    assert "nonlocal" in normalized_no_docs
    assert "import math as m" in normalized_no_docs
    assert "from os.path import join as path_join" in normalized_no_docs
    assert "var_0" in normalized_no_docs
    assert "local_tmp" not in normalized_no_docs
    assert "res" not in normalized_no_docs
    assert "err" not in normalized_no_docs

    normalized_with_docs = normalize_python_code(code, remove_docstrings=False)
    assert "Module doc." in normalized_with_docs
    assert "Class doc." in normalized_with_docs
    assert "Method doc." in normalized_with_docs

    empty_norm = VariableNormalizer()
    empty_norm.exit_scope()


def make_test_setup(tmp_path: Path) -> tuple[Path, TestFiles, TestConfig]:
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    test_files = TestFiles(
        test_files=[TestFile(instrumented_behavior_file_path=test_file, test_type=TestType.EXISTING_UNIT_TEST)]
    )
    test_config = TestConfig(
        tests_root=tmp_path, project_root_path=tmp_path, test_framework="pytest", tests_project_rootdir=tmp_path
    )
    return test_file, test_files, test_config


def test_parse_python_test_xml_missing_and_corrupt_files(tmp_path: Path) -> None:
    _, test_files, test_config = make_test_setup(tmp_path)
    missing = tmp_path / "missing.xml"

    empty_no_proc = parse_python_test_xml(missing, test_files, test_config)
    assert len(empty_no_proc) == 0

    failed_proc = subprocess.CompletedProcess(args=["pytest"], returncode=2, stdout="out", stderr="err")
    empty_with_proc = parse_python_test_xml(missing, test_files, test_config, run_result=failed_proc)
    assert len(empty_with_proc) == 0

    corrupt = tmp_path / "corrupt.xml"
    corrupt.write_text("<not valid xml", encoding="utf-8")
    assert len(parse_python_test_xml(corrupt, test_files, test_config)) == 0


def test_parse_python_test_xml_failed_loader_and_skips(tmp_path: Path) -> None:
    _, test_files, test_config = make_test_setup(tmp_path)

    loader_xml = tmp_path / "loader_fail.xml"
    loader_xml.write_text(
        f'<testsuites><testsuite file="unittest{os.sep}loader.py" tests="1" errors="1">'
        '<testcase classname="unittest.loader._FailedTest" name="test_bad"><error message="import err"/></testcase>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    proc = subprocess.CompletedProcess(args=["unittest"], returncode=1, stdout="s", stderr="e")
    assert len(parse_python_test_xml(loader_xml, test_files, test_config, run_result=proc)) == 0

    skips_xml = tmp_path / "skips.xml"
    skips_xml.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="pytest.internal" name="test_internal"/>'
        '<testcase classname="test_sample" />'
        '<testcase classname="unregistered_module" name="test_missing"/>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    assert len(parse_python_test_xml(skips_xml, test_files, test_config)) == 0


def test_parse_python_test_xml_markers_timeout_and_no_markers(tmp_path: Path) -> None:
    _, test_files, test_config = make_test_setup(tmp_path)

    xml_path = tmp_path / "results.xml"
    xml_path.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="test_sample.TestSuite" name="test_plain[2]">'
        '<failure message="Failed: Timeout >1.0s"/>'
        "</testcase>"
        '<testcase classname="test_sample" name="test_with_markers">'
        "<system-out>"
        "!$######test_sample:TestSuite.test_with_markers:target_fn:1:iter0######$!\n"
        "first stdout\n"
        "!######test_sample:TestSuite.test_with_markers:target_fn:1:iter0:12345######!"
        "!$######test_sample:test_with_markers:target_fn:2:iter1######$!\n"
        "no runtime stdout"
        "!######test_sample:test_with_markers:target_fn:2:iter1######!"
        "!$######test_sample:test_with_markers:target_fn:3:iter2######$!\n"
        "unclosed first"
        "!$######test_sample:test_with_markers:target_fn:4:iter3######$!\n"
        "unclosed tail"
        "</system-out>"
        "</testcase>"
        "</testsuite></testsuites>",
        encoding="utf-8",
    )

    results = parse_python_test_xml(xml_path, test_files, test_config)
    assert len(results) == 5

    plain_inv = results[0]
    assert plain_inv.did_pass is False
    assert plain_inv.timed_out is True
    assert plain_inv.loop_index == 2
    assert plain_inv.id.test_class_name == "TestSuite"
    assert plain_inv.runtime is None

    timed_inv = results[1]
    assert timed_inv.did_pass is True
    assert timed_inv.runtime == 12345
    assert timed_inv.id.test_class_name == "TestSuite"
    assert timed_inv.id.iteration_id == "iter0"
    assert timed_inv.stdout == "first stdout\n"

    no_rt_inv = results[2]
    assert no_rt_inv.runtime is None
    assert no_rt_inv.id.test_class_name is None
    assert no_rt_inv.stdout == "no runtime stdout"

    unclosed_first = results[3]
    assert unclosed_first.runtime is None
    assert unclosed_first.stdout == "unclosed first"

    unclosed_tail = results[4]
    assert unclosed_tail.runtime is None
    assert unclosed_tail.stdout == "unclosed tail"
