"""
Host PC hardware & external-drive habitat sensor.
Computes real-time workspace comfort ('환경 상태') for Synapsemong using
ONLY Python 3 standard library.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Dict, List


DONOR_BLUEPRINTS: List[Dict[str, Any]] = [
    {
        "id": "donor-qwen-0.8b",
        "name": "Qwen3.5-0.8B 해부 틀",
        "params": "0.8B (24층 · GQA)",
        "fp16_mb": 1620,
        "our_int8_mb": 812,
        "our_int4_mb": 460,
        "ram_needed_gb": 1.1,
        "takeaway": "그룹 쿼리 어텐션(GQA) 비율이 뛰어나 우리 독자 판단 두뇌의 기본 골격으로 최적",
    },
    {
        "id": "donor-gemma4-e2b",
        "name": "Gemma 4 E2B 해부 틀",
        "params": "2.0B (효율형 임베딩)",
        "fp16_mb": 4200,
        "our_int8_mb": 2150,
        "our_int4_mb": 1240,
        "ram_needed_gb": 2.1,
        "takeaway": "다국어·한국어 사전 구조와 로컬 어텐션 창 설계를 참고하기 좋은 중형 골격",
    },
    {
        "id": "custom-synapse-seed",
        "name": "Synapse-Core 독자 초경량 틀",
        "params": "Custom (내 위키 맞춤형)",
        "fp16_mb": 640,
        "our_int8_mb": 325,
        "our_int4_mb": 185,
        "ram_needed_gb": 0.5,
        "takeaway": "불필요한 잡학 상식을 덜어내고 내 위키·강화학습·역공학 시냅스만 남긴 순수 우리 두뇌",
    },
]


def _memory_result(status, method, reason=None, total=None, available=None):
    return {"status": status, "method": method, "reason": reason,
            "total_bytes": total, "available_bytes": available,
            "total_gb": round(total / (1024**3), 3) if total is not None else None,
            "available_gb": round(available / (1024**3), 3) if available is not None else None,
            "unit": "GiB", "runtime_verified": False,
            "availability_basis": ({"proc_meminfo": "MemAvailable",
                                    "sysctl_vm_stat": "free_pages_only",
                                    "GlobalMemoryStatusEx": "ullAvailPhys"}.get(method)
                                   if status == "measured" else None),
            "limitation": "OS-reported snapshot; container limits and runtime fit are not verified"}


def _validated_memory(total, available, method):
    if (type(total) is not int or type(available) is not int or
            total <= 0 or available < 0 or available > total):
        return _memory_result("error", method, "invalid_memory_values")
    return _memory_result("measured", method, total=total, available=available)


def _detect_memory_gb() -> Dict[str, Any]:
    system = platform.system()
    method = {"Linux": "proc_meminfo", "Darwin": "sysctl_vm_stat",
              "Windows": "GlobalMemoryStatusEx"}.get(system, "unsupported_os")
    if method == "unsupported_os":
        return _memory_result("unsupported", method, "no_memory_adapter")
    try:
        if system == "Linux":
            path = Path("/proc/meminfo")
            if not path.exists():
                return _memory_result("unknown", method, "meminfo_missing")
            info = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                match = re.fullmatch(r"(MemTotal|MemAvailable):\s*(\d+)\s+kB\s*", line)
                if match:
                    info[match.group(1)] = int(match.group(2)) * 1024
            # MemFree is not equivalent to MemAvailable; do not silently substitute.
            if "MemTotal" not in info or "MemAvailable" not in info:
                return _memory_result("unknown", method, "memory_fields_missing")
            return _validated_memory(info["MemTotal"], info["MemAvailable"], method)
        if system == "Darwin":
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=2).decode().strip())
            vm_out = subprocess.check_output(["vm_stat"], timeout=2).decode()
            match = re.search(r"page size of (\d+) bytes", vm_out)
            pages = re.search(r"Pages free:\s*(\d+)\.", vm_out)
            if not match or not pages:
                return _memory_result("unknown", method, "vm_stat_fields_missing")
            result = _validated_memory(total, int(match.group(1)) * int(pages.group(1)), method)
            result["limitation"] = "Free pages only; excludes reclaimable pages; not runtime fit proof"
            return result
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        memory = MEMORYSTATUSEX()
        memory.dwLength = ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return _memory_result("error", method, "api_returned_failure")
        return _validated_memory(memory.ullTotalPhys, memory.ullAvailPhys, method)
    except Exception as exc:
        return _memory_result("error", method, type(exc).__name__)


def _detect_cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Linux" and Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], timeout=2
            ).decode().strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Generic CPU"


def _detect_accelerator() -> Dict[str, Any]:
    # Device evidence is not proof of a runtime backend or of model execution.
    result = {"type": "가속기 미확인 · CPU 실행도 별도 검증 필요", "mode": "unknown",
              "status": "unknown", "method": "device_discovery",
              "backend_verified": False, "runtime_verified": False}
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and ("arm" in machine or "aarch64" in machine):
        return {**result, "type": "Apple Silicon · Metal 후보 (미검증)",
                "mode": "metal", "status": "candidate", "method": "platform_architecture"}
    if shutil.which("nvidia-smi"):
        try:
            names = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                timeout=2, stderr=subprocess.DEVNULL).decode().splitlines()
            gpu_name = names[0].strip() if names else ""
            if gpu_name:
                return {**result, "type": f"NVIDIA {gpu_name} · CUDA 후보 (미검증)",
                        "mode": "cuda", "status": "device_observed", "method": "nvidia-smi"}
            return {**result, "reason": "empty_device_list"}
        except Exception as exc:
            return {**result, "status": "error", "method": "nvidia-smi",
                    "reason": type(exc).__name__}
    return {**result, "reason": "no_supported_device_observation"}


def _evaluate_environment(total_ram, avail_ram, cores, drive_free_gb, accel_mode) -> Dict[str, Any]:
    # UI hint only, never a proof of model compatibility or unlimited growth.
    if (total_ram is None or avail_ram is None or drive_free_gb is None or
            total_ram <= 0 or avail_ram < 0 or avail_ram > total_ram):
        return {"score": None, "grade": "unknown", "label": "환경 정보 미확인",
                "ram_free_pct": None, "note": "미관측 값을 추정해 실행 적합성을 판정하지 않습니다.",
                "max_custom_tier": "실행 적합성 미검증", "hot_slot_sub": "환경 관측 확인 필요",
                "runtime_verified": False}
    score = max(0, min(100, min(45, int(avail_ram * 12)) + min(25, cores * 5) +
                       min(20, int(drive_free_gb * 1.5))))
    # No score bonus for unverified backend candidates.
    grade = "optimal" if avail_ram >= 2.5 and drive_free_gb >= 2 else "balanced" if avail_ram >= 1.2 else "tight"
    return {"score": score, "grade": grade, "label": "자원 관측 기반 참고치",
            "ram_free_pct": round(avail_ram / total_ram * 100),
            "note": "관측 시점의 참고 점수입니다. 모델 로드·추론·장기 동작은 별도 검증이 필요합니다.",
            "max_custom_tier": "실행 적합성 미검증", "hot_slot_sub": "모델·실행기별 검증 필요",
            "runtime_verified": False}


def probe_host(brain_root: Path) -> Dict[str, Any]:
    mem = _detect_memory_gb()
    avail = mem["available_gb"]
    total = mem["total_gb"]
    cores = os.cpu_count() or 1
    accel = _detect_accelerator()
    try:
        usage = shutil.disk_usage(brain_root)
        drive_total_gb = round(usage.total / (1024**3), 1)
        drive_free_gb = round(usage.free / (1024**3), 1)
    except Exception:
        drive_total_gb, drive_free_gb = None, None

    env_status = _evaluate_environment(total, avail, cores, drive_free_gb, accel["mode"])

    blueprints: List[Dict[str, Any]] = []
    for bp in DONOR_BLUEPRINTS:
        need = bp["ram_needed_gb"]
        saved_pct = round((1.0 - bp["our_int4_mb"] / bp["fp16_mb"]) * 100)
        if mem["status"] != "measured":
            fit, fit_label = "unknown", "메모리 미확인 · 실행 미검증"
        elif avail >= need * 1.2:
            fit, fit_label = "optimal", "메모리 추정 여유 · 실행 미검증"
        elif avail >= need * 0.85:
            fit, fit_label = "tight", "메모리 추정 경계 · 실행 미검증"
        else:
            fit, fit_label = "heavy", "메모리 추정 부족 · 실행 미검증"
        blueprints.append({**bp, "saved_pct": saved_pct, "fit": fit, "fit_label": fit_label,
                           "fit_basis": "illustrative_ram_estimate_only", "runtime_verified": False})

    host_fingerprint = f"{platform.system()}-{platform.machine()}-{cores}c"
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_name": _detect_cpu_name(),
        "cpu_cores": cores,
        "memory": mem,
        "ram_total_gb": total,
        "ram_available_gb": avail,
        "accelerator_observation": accel,
        "accelerator": accel["type"],
        "accel_mode": accel["mode"],
        "habitat_path": str(brain_root),
        "drive_total_gb": drive_total_gb,
        "drive_free_gb": drive_free_gb,
        "host_fingerprint": host_fingerprint,
        "environment": env_status,
        "blueprints": blueprints,
    }
