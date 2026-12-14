"""Phase 6: Self-coder tests."""

import tempfile
from pathlib import Path

from brain_engine.self_learning.self_coder import (
    CodeLocation,
    CodeSymbol,
    DefaultPatchGenerator,
    DefaultTestRunner,
    Patch,
    PythonCodeParser,
    SelfCoder,
    Snapshot,
    create_self_coder,
)


def test_python_parser_parse() -> None:
    """PythonCodeParser가 소스 코드를 파싱한다."""
    parser = PythonCodeParser()
    source = '''
def foo(x: int) -> str:
    """Docstring for foo."""
    return str(x)

class Bar:
    """Docstring for Bar."""
    pass
'''
    symbols = parser.parse(source, "test.py")
    funcs = [s for s in symbols if s.kind == "function"]
    classes = [s for s in symbols if s.kind == "class"]
    assert len(funcs) == 1
    assert funcs[0].name == "foo"
    assert funcs[0].docstring == "Docstring for foo."
    assert len(classes) == 1
    assert classes[0].name == "Bar"


def test_python_parser_extract_function_body() -> None:
    """함수 본체 추출이 동작한다."""
    parser = PythonCodeParser()
    source = '''
def hello():
    print("hello")
    return 42

def world():
    return 0
'''
    body = parser.extract_function_body(source, "hello")
    assert body is not None
    assert 'print("hello")' in body
    assert "return 42" in body


def test_python_parser_replace_function_body() -> None:
    """함수 본체 교체가 동작한다."""
    parser = PythonCodeParser()
    source = '''
def add(a, b):
    return a + b

def sub(a, b):
    return a - b
'''
    new_source = parser.replace_function_body(source, "add", "def add(a, b):\n    return a * b\n")
    assert "return a * b" in new_source
    assert "return a - b" in new_source  # sub unchanged


def test_code_symbol_to_dict() -> None:
    """CodeSymbol이 딕셔너리로 변환된다."""
    sym = CodeSymbol(
        name="test_func",
        kind="function",
        location=CodeLocation(
            file_path="test.py", line_start=1, line_end=10,
            col_offset=0, end_col_offset=20,
        ),
        docstring="A test function",
        signature="(x: int) -> str",
        dependencies=["print"],
    )
    d = sym.to_dict()
    assert d["name"] == "test_func"
    assert d["kind"] == "function"
    assert d["docstring"] == "A test function"


def test_patch_to_dict_and_from_dict() -> None:
    """Patch가 직렬화/복원된다."""
    patch = Patch(
        patch_id="abc123",
        description="Test patch",
        target_file="test.py",
        original_code="old code",
        new_code="new code",
        location=CodeLocation(file_path="test.py", line_start=1, line_end=1),
    )
    d = patch.to_dict()
    restored = Patch.from_dict(d)
    assert restored.patch_id == patch.patch_id
    assert restored.description == patch.description
    assert restored.original_code == patch.original_code


def test_snapshot_to_dict_and_from_dict() -> None:
    """Snapshot이 직렬화/복원된다."""
    snap = Snapshot(
        snapshot_id="snap1",
        description="Test snapshot",
        file_path="test.py",
        content_hash="hash123",
        content="print('hello')",
    )
    d = snap.to_dict()
    restored = Snapshot.from_dict(d)
    assert restored.snapshot_id == snap.snapshot_id
    assert restored.content == snap.content


def test_self_coder_create_and_analyze() -> None:
    """SelfCoder가 생성되고 프로젝트를 분석한다."""
    with tempfile.TemporaryDirectory() as td:
        # 테스트용 Python 파일 생성
        test_file = Path(td) / "sample.py"
        test_file.write_text(
            "def meta_learn(data):\n    return data\n", encoding="utf-8"
        )
        coder = SelfCoder(project_root=td)
        syms = coder.analyze_file(test_file)
        assert len(syms) == 1
        assert syms[0].name == "meta_learn"


def test_self_coder_find_improvement_targets() -> None:
    """개선 대상 찾기가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        test_file = Path(td) / "meta.py"
        test_file.write_text(
            "def meta_adapt(params):\n    return params\n", encoding="utf-8"
        )
        coder = SelfCoder(project_root=td)
        targets = coder.find_improvement_targets("meta")
        assert len(targets) >= 1


def test_self_coder_snapshot_and_rollback() -> None:
    """스냅샷 생성과 롤백이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        test_file = Path(td) / "target.py"
        original = "x = 1\n"
        test_file.write_text(original, encoding="utf-8")

        coder = SelfCoder(project_root=td)
        snap = coder.create_snapshot(test_file, "initial")
        assert snap.snapshot_id in coder._snapshots

        # 파일 수정
        test_file.write_text("x = 2\n", encoding="utf-8")

        # 롤백
        assert coder.rollback_to_snapshot(snap.snapshot_id) is True
        assert test_file.read_text(encoding="utf-8") == original


def test_self_coder_generate_and_apply_patch() -> None:
    """패치 생성과 적용이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        test_file = Path(td) / "patch_target.py"
        original = "def foo():\n    return 1\n"
        test_file.write_text(original, encoding="utf-8")

        coder = SelfCoder(project_root=td)
        patch = coder.generate_patch(test_file, "confidence threshold")
        assert patch is not None
        assert patch.target_file == str(test_file)

        result = coder.apply_patch(patch)
        assert result is True
        assert patch.applied is True


def test_self_coder_stats() -> None:
    """통계 조회가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        coder = SelfCoder(project_root=td)
        stats = coder.get_stats()
        assert "snapshots" in stats
        assert "patches" in stats
        assert "max_snapshots" in stats


def test_create_self_coder() -> None:
    """create_self_coder 팩토리 함수가 동작한다."""
    coder = create_self_coder(auto_detect=False)
    assert isinstance(coder, SelfCoder)


def test_default_patch_generator_no_change() -> None:
    """의미 있는 변경이 없으면 None을 반환한다."""
    gen = DefaultPatchGenerator()
    patch = gen.generate_patch("test.py", "unchanged code", "unrelated hint")
    assert patch is None


def test_default_test_runner_parse() -> None:
    """pytest 출력 파싱이 동작한다."""
    runner = DefaultTestRunner()
    output = "15 passed in 10.5s\n"
    assert runner._parse_pytest_output(output) == 15

    output2 = "10 failed, 5 passed in 5.0s\n"
    assert runner._parse_pytest_output(output2) == 5


def test_code_location_to_dict() -> None:
    """CodeLocation이 딕셔너리로 변환된다."""
    loc = CodeLocation(
        file_path="test.py", line_start=10, line_end=20,
        col_offset=4, end_col_offset=12,
    )
    d = loc.to_dict()
    assert d["file_path"] == "test.py"
    assert d["line_start"] == 10
    assert d["line_end"] == 20


def test_self_coder_snapshot_limit() -> None:
    """스냅샷 제한이 적용된다."""
    with tempfile.TemporaryDirectory() as td:
        test_file = Path(td) / "target.py"
        test_file.write_text("x = 1\n", encoding="utf-8")

        coder = SelfCoder(project_root=td, max_snapshots=3)
        for i in range(5):
            coder.create_snapshot(test_file, f"snap {i}")

        assert len(coder._snapshots) <= 3


def test_self_coder_analyze_project() -> None:
    """프로젝트 전체 분석이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "a.py").write_text("def a_func():\n    pass\n", encoding="utf-8")
        (Path(td) / "b.py").write_text("def b_func():\n    pass\n", encoding="utf-8")

        coder = SelfCoder(project_root=td)
        results = coder.analyze_project()
        assert len(results) == 2
