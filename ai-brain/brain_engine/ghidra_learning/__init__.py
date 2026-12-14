#!/usr/bin/env python3
"""
Ghidra 핵심 기능 학습 패키지 (Ghidra Feature Learning Package)

미국 국가보안국(NSA) 수준의 리버스 엔지니어링 능력을
ai-brain 자기발전형 두뇌가 순수 Python으로 학습·내재화한다.

학습 대상 (Ghidra 5대 핵심 기능):
  1. Disassembly: 기계어 → x86/x64 opcode 패턴 → memory_system (STM+LTM)
     - PE/ELF 이진 파일 로더 (binary_loader)
     - 가변 길이 명령어 디코더 (x86_disassembler)
     - 함수 경계 탐지 (프롤로그, export 심볼, 진입점)
  2. CFG/Function Graph: 기본 블록 + 분기 에지 → neurogenesis (개념 세포)
  3. BSim: 함수 유사도 벡터 → homeostasis (흥분-억제 균형)
  4. Debugger: 실행 상태 + 브레이크포인트 → memory_system (단기 기억)
  5. Program Diff: 이진 파일 차이 → self_evaluator + meta_learner

제약: CPU-only, 순수 Python, 서버/외부 API 불필요, 자원 효율적 설계.
"""

from brain_engine.ghidra_learning.binary_loader import (
    BinaryInfo,
    ElfParser,
    ExportInfo,
    ImportInfo,
    PeParser,
    SectionInfo,
    SymbolInfo,
    load_binary,
)
from brain_engine.ghidra_learning.bsim_learner import (
    DEFAULT_FEATURE_DIM,
    DEFAULT_SIMILARITY_THRESHOLD,
    BSimLearner,
    FunctionSignature,
    create_bsim_learner,
)
from brain_engine.ghidra_learning.cfg_learner import (
    DEFAULT_MAX_BLOCKS,
    DEFAULT_MAX_EDGES,
    BasicBlock,
    CFGLearner,
    ControlFlowEdge,
    create_cfg_learner,
)
from brain_engine.ghidra_learning.debugger_learner import (
    DEFAULT_MAX_BREAKPOINTS,
    DEFAULT_MAX_TRACE_STEPS,
    Breakpoint,
    DebuggerLearner,
    ExecutionState,
    create_debugger_learner,
)
from brain_engine.ghidra_learning.diff_learner import (
    DEFAULT_DIFF_THRESHOLD,
    DEFAULT_MAX_DIFF_ENTRIES,
    DiffEntry,
    DiffLearner,
    create_diff_learner,
)
from brain_engine.ghidra_learning.disassembly_learner import (
    DEFAULT_MAX_INSTRUCTIONS,
    DEFAULT_OPCODE_WINDOW,
    DisassemblyLearner,
    DisassemblySession,
    FunctionBoundary,
    InstructionPattern,
    X86Disassembler,
    create_disassembly_learner,
)
from brain_engine.ghidra_learning.ghidra_brain_integrator import (
    GhidraBrainIntegrator,
    create_ghidra_brain_integrator,
)
from brain_engine.ghidra_learning.x86_disassembler import (
    MAX_INSTRUCTION_LENGTH,
    DecodeError,
    DisassemblyResult,
    Instruction,
)

__all__ = [
    # binary_loader
    "BinaryInfo",
    "SectionInfo",
    "SymbolInfo",
    "ImportInfo",
    "ExportInfo",
    "PeParser",
    "ElfParser",
    "load_binary",
    # x86_disassembler
    "X86Disassembler",
    "Instruction",
    "DisassemblyResult",
    "DecodeError",
    "MAX_INSTRUCTION_LENGTH",
    # disassembly_learner
    "DisassemblyLearner",
    "InstructionPattern",
    "DisassemblySession",
    "FunctionBoundary",
    "create_disassembly_learner",
    "DEFAULT_OPCODE_WINDOW",
    "DEFAULT_MAX_INSTRUCTIONS",
    # cfg_learner
    "CFGLearner",
    "BasicBlock",
    "ControlFlowEdge",
    "create_cfg_learner",
    "DEFAULT_MAX_BLOCKS",
    "DEFAULT_MAX_EDGES",
    # bsim_learner
    "BSimLearner",
    "FunctionSignature",
    "create_bsim_learner",
    "DEFAULT_FEATURE_DIM",
    "DEFAULT_SIMILARITY_THRESHOLD",
    # debugger_learner
    "DebuggerLearner",
    "ExecutionState",
    "Breakpoint",
    "create_debugger_learner",
    "DEFAULT_MAX_BREAKPOINTS",
    "DEFAULT_MAX_TRACE_STEPS",
    # diff_learner
    "DiffLearner",
    "DiffEntry",
    "create_diff_learner",
    "DEFAULT_DIFF_THRESHOLD",
    "DEFAULT_MAX_DIFF_ENTRIES",
    # integrator
    "GhidraBrainIntegrator",
    "create_ghidra_brain_integrator",
]
