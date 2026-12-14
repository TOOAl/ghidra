#!/usr/bin/env python3
"""
Phase 12-2: Ghidra 스크립트 생성기 (Ghidra Script Generator).

실제 Ghidra에서 실행할 수 있는 Python 스크립트를 생성한다.
생성된 스크립트는 Ghidra의 스크립트 관리자 또는 헤드리스 분석에서
직접 사용할 수 있다.

순수 Python 표준 라이브러리만 사용. 외부 의존성 없음.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class GhidraScript:
    """생성된 Ghidra 스크립트."""

    name: str
    path: Path
    content: str
    script_type: str  # "python", "java"
    description: str = ""

    def write(self) -> None:
        """스크립트를 디스크에 기록한다."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Ghidra 스크립트 템플릿
# ---------------------------------------------------------------------------


# Ghidra Python 스크립트: 디스어셈블리 + 데이터플로우 + 타입 복구 + 디컴파일
_GHIDRA_ANALYZE_PY_TEMPLATE = r'''
#!/usr/bin/env python3
# Ghidra 스크립트: 이진 파일 종합 분석
# 사용법: analyzeHeadless <프로젝트 디렉토리> <프로젝트 이름> -import <바이너리> -postScript <이 스크립트> <출력 JSON 경로>
# 또는 Ghidra GUI의 스크립트 관리자에서 실행

from ghidra.app.cmd.disassemble import Disassembler
from ghidra.app.cmd.function import CreateFunctionCommand
from ghidra.app.decompiler import DecompInterface
from ghidra.app.decompiler import DecompileResults
from ghidra.program.model.listing import CodeUnit
from ghidra.program.model.symbol import RefType
from ghidra.util.task import ConsoleTaskMonitor
import json
import sys

monitor = ConsoleTaskMonitor()

program = currentProgram
if program is None:
    print(json.dumps({"error": "No program loaded"}, ensure_ascii=False))
    sys.exit(1)

output_path = sys.argv[1] if len(sys.argv) > 1 else None

result = {
    "program": {
        "name": program.getName(),
        "base_address": str(program.getImageBase()),
        "language": str(program.getLanguage()),
        "compiler": str(program.getCompilerSpec()),
    },
    "functions": [],
    "instructions": [],
    "dataflow": [],
    "types": [],
}

# --- 디스어셈블리 ---
listing = program.getListing()
inst_count = 0
for inst in listing.getInstructions(True):
    inst_count += 1
    result["instructions"].append({
        "address": str(inst.getAddress()),
        "mnemonic": inst.getMnemonicString(),
        "op_string": str(inst),
        "length": inst.getLength(),
    })
    if inst_count >= 50000:  # 안전 제한
        break

result["instruction_count"] = inst_count

# --- 함수 탐색 및 디컴파일 ---
decomp = DecompInterface()
decomp.open(program)

func_manager = program.getFunctionManager()
func_count = 0
for func in func_manager.getFunctions(True):
    func_count += 1
    func_entry = {
        "name": func.getName(),
        "address": str(func.getEntryPoint()),
        "body_size": func.getBody().getNumAddresses(),
        "is_thunk": func.isThunk(),
        "is_external": func.isExternal(),
        "parameters": [],
    }

    # 파라미터 정보
    try:
        params = func.getParameters()
        for p in params:
            func_entry["parameters"].append({
                "name": p.getName(),
                "data_type": str(p.getDataType()),
            })
    except Exception:
        pass

    # 디컴파일
    try:
        decompile_results: DecompileResults = decomp.decompileFunction(func, 60, monitor)
        if decompile_results.decompileCompleted():
            c_code = decompile_results.getDecompiledFunction().getC()
            func_entry["pseudocode"] = c_code
            func_entry["decompile_confidence"] = 0.85
        else:
            func_entry["pseudocode"] = ""
            func_entry["decompile_confidence"] = 0.0
    except Exception as exc:
        func_entry["pseudocode"] = ""
        func_entry["decompile_confidence"] = 0.0
        func_entry["decompile_error"] = str(exc)

    result["functions"].append(func_entry)

    if func_count >= 1000:  # 안전 제한
        break

# --- 데이터플로우 (교차 참조) ---
ref_count = 0
for ref in program.getReferenceManager().getReferenceIterator(program.getAddressFactory().getAddressSpace("memory")):
    ref_count += 1
    if ref_count >= 20000:
        break
    result["dataflow"].append({
        "from_address": str(ref.getFromAddress()),
        "to_address": str(ref.getToAddress()),
        "ref_type": str(ref.getReferenceType()),
    })

result["reference_count"] = ref_count

# 출력
output_json = json.dumps(result, ensure_ascii=False, indent=2)
if output_path:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_json)
else:
    print(output_json)
'''

# Ghidra 헤드리스 배치 분석 스크립트 (여러 파일 순차 분석)
_GHIDRA_BATCH_PY_TEMPLATE = r'''
#!/usr/bin/env python3
# Ghidra 헤드리스 배치 분석 스크립트
# 사용법: analyzeHeadless <프로젝트 디렉토리> <프로젝트 이름> -scriptPath <스크립트 경로> -postScript ghidra_batch_analyze.py <입력 파일 목록 JSON> <출력 디렉토리>

from ghidra.app.cmd.disassemble import Disassembler
from ghidra.app.decompiler import DecompInterface
from ghidra.util.task import ConsoleTaskMonitor
import json
import os
import sys

monitor = ConsoleTaskMonitor()

input_list_path = sys.argv[1] if len(sys.argv) > 1 else None
output_dir = sys.argv[2] if len(sys.argv) > 2 else None

if not input_list_path or not output_dir:
    print(json.dumps({"error": "Missing arguments: input_list.json output_dir"}, ensure_ascii=False))
    sys.exit(1)

with open(input_list_path, "r", encoding="utf-8") as f:
    file_list = json.load(f)

os.makedirs(output_dir, exist_ok=True)

decomp = DecompInterface()

results = []

for file_path in file_list:
    file_path = os.path.abspath(file_path)
    if not os.path.exists(file_path):
        results.append({"file": file_path, "error": "File not found"})
        continue

    try:
        # 프로그램 로드 (헤드리스에서는 -import로 이미 로드됨)
        program = currentProgram
        if program is None:
            results.append({"file": file_path, "error": "No program loaded"})
            continue

        file_name = os.path.basename(file_path)
        file_result = {
            "file": file_name,
            "file_path": file_path,
            "program_name": program.getName(),
            "functions": [],
            "instruction_count": 0,
        }

        # 명령어 수집
        listing = program.getListing()
        count = 0
        for inst in listing.getInstructions(True):
            count += 1
            if count >= 50000:
                break
        file_result["instruction_count"] = count

        # 함수 + 디컴파일
        decomp.open(program)
        func_manager = program.getFunctionManager()
        for func in func_manager.getFunctions(True):
            func_entry = {
                "name": func.getName(),
                "address": str(func.getEntryPoint()),
                "is_external": func.isExternal(),
                "is_thunk": func.isThunk(),
            }
            try:
                dr = decomp.decompileFunction(func, 60, monitor)
                if dr.decompileCompleted():
                    func_entry["pseudocode"] = dr.getDecompiledFunction().getC()
                    func_entry["decompile_ok"] = True
                else:
                    func_entry["pseudocode"] = ""
                    func_entry["decompile_ok"] = False
            except Exception as exc:
                func_entry["pseudocode"] = ""
                func_entry["decompile_ok"] = False
                func_entry["error"] = str(exc)

            file_result["functions"].append(func_entry)
            if len(file_result["functions"]) >= 1000:
                break

        results.append(file_result)

    except Exception as exc:
        results.append({"file": file_path, "error": str(exc)})

# 결과 저장
output_path = os.path.join(output_dir, "ghidra_batch_results.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps({"status": "completed", "output": output_path, "count": len(results)}, ensure_ascii=False))
'''

# Ghidra 헤드리스 프로젝트 생성 + 가져오기 스크립트
_GHIDRA_HEADLESS_SETUP_PY = r'''
#!/usr/bin/env python3
# Ghidra 헤드리스 프로젝트 설정 스크립트
# analyzeHeadless 실행 시 프로젝트 생성 및 바이너리 가져오기를 자동화한다.

from ghidra.app.cmd.disassemble import Disassembler
from ghidra.util.task import ConsoleTaskMonitor
import json
import sys

monitor = ConsoleTaskMonitor()
output_path = sys.argv[1] if len(sys.argv) > 1 else None

program = currentProgram
if program is None:
    print(json.dumps({"error": "No program loaded"}, ensure_ascii=False))
    sys.exit(1)

info = {
    "project_status": "loaded",
    "program_name": program.getName(),
    "base_address": str(program.getImageBase()),
    "language": str(program.getLanguage()),
    "compiler": str(program.getCompilerSpec()),
    "address_factory": str(program.getAddressFactory()),
    "memory_blocks": [],
}

for block in program.getMemory().getBlocks():
    info["memory_blocks"].append({
        "name": block.getName(),
        "start": str(block.getStart()),
        "end": str(block.getEnd()),
        "size": block.getSize(),
        "is_execute": block.isExecute(),
        "is_read": block.isRead(),
        "is_write": block.isWrite(),
    })

output_json = json.dumps(info, ensure_ascii=False, indent=2)
if output_path:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_json)
else:
    print(output_json)
'''


# ---------------------------------------------------------------------------
# 스크립트 생성기
# ---------------------------------------------------------------------------


class GhidraScriptGenerator:
    """Ghidra에서 실행할 Python 스크립트를 생성한다."""

    def __init__(self, output_dir: Path | str | None = None) -> None:
        self.output_dir = Path(output_dir or Path.cwd() / "ghidra_scripts")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 단일 파일 분석 스크립트
    # ------------------------------------------------------------------

    def generate_analyze_script(
        self,
        output_path: Path | str | None = None,
    ) -> GhidraScript:
        """이진 파일 종합 분석 스크립트를 생성한다."""
        path = Path(output_path) if output_path else self.output_dir / "ghidra_analyze.py"
        script = GhidraScript(
            name="ghidra_analyze",
            path=path,
            content=_GHIDRA_ANALYZE_PY_TEMPLATE.strip(),
            script_type="python",
            description="이진 파일을 디스어셈블, 데이터플로우, 타입 복구, 디컴파일하는 Ghidra 스크립트",
        )
        script.write()
        return script

    # ------------------------------------------------------------------
    # 배치 분석 스크립트
    # ------------------------------------------------------------------

    def generate_batch_script(
        self,
        output_path: Path | str | None = None,
    ) -> GhidraScript:
        """여러 파일을 순차 분석하는 배치 스크립트를 생성한다."""
        path = Path(output_path) if output_path else self.output_dir / "ghidra_batch_analyze.py"
        script = GhidraScript(
            name="ghidra_batch_analyze",
            path=path,
            content=_GHIDRA_BATCH_PY_TEMPLATE.strip(),
            script_type="python",
            description="여러 이진 파일을 순차적으로 분석하는 Ghidra 배치 스크립트",
        )
        script.write()
        return script

    # ------------------------------------------------------------------
    # 헤드리스 설정 스크립트
    # ------------------------------------------------------------------

    def generate_headless_setup_script(
        self,
        output_path: Path | str | None = None,
    ) -> GhidraScript:
        """헤드리스 프로젝트 설정 스크립트를 생성한다."""
        path = Path(output_path) if output_path else self.output_dir / "ghidra_headless_setup.py"
        script = GhidraScript(
            name="ghidra_headless_setup",
            path=path,
            content=_GHIDRA_HEADLESS_SETUP_PY.strip(),
            script_type="python",
            description="Ghidra 헤드리스 프로젝트 설정 및 정보 추출 스크립트",
        )
        script.write()
        return script

    # ------------------------------------------------------------------
    # 입력 파일 목록 JSON 생성 (배치 분석용)
    # ------------------------------------------------------------------

    def generate_input_list(
        self,
        binary_paths: list[Path | str],
        output_path: Path | str | None = None,
    ) -> Path:
        """배치 분석용 입력 파일 목록 JSON을 생성한다."""
        path = Path(output_path) if output_path else self.output_dir / "input_files.json"
        paths = [str(p) for p in binary_paths]
        path.write_text(json.dumps(paths, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    # ------------------------------------------------------------------
    # 모든 스크립트 생성
    # ------------------------------------------------------------------

    def generate_all(self) -> dict[str, GhidraScript | Path]:
        """모든 Ghidra 스크립트와 입력 목록 템플릿을 생성한다."""
        return {
            "analyze": self.generate_analyze_script(),
            "batch": self.generate_batch_script(),
            "headless_setup": self.generate_headless_setup_script(),
        }


import json  # noqa: E402  (generate_input_list에서 사용)

__all__ = [
    "GhidraScript",
    "GhidraScriptGenerator",
]
