# -*- mode: python ; coding: utf-8 -*-
"""OS/architecture-specific PyInstaller onedir build for the portable brain.

Build this spec on the target OS/architecture with requirements-build.txt and
requirements-portable-inference.txt installed. It carries the in-process
Transformers/PyTorch CPU stack; model weights remain in the shared drive-level
models/ directory and are not duplicated in each OS app.
"""

from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_all, collect_submodules
import os

BRAIN_ROOT = os.path.abspath(SPECPATH)
ENTRY_SCRIPT = os.path.join(BRAIN_ROOT, "portable_launcher.py")

# The local Qwen3 loader imports Transformers lazily and resolves the model class
# through AutoModelForCausalLM's dynamic mapping. Explicit collection makes that
# offline import work in a frozen app. PyTorch native CPU libraries are collected
# from the native build runner; no model server or external runtime is shipped.
hiddenimports = collect_submodules("brain_engine")
hiddenimports += collect_submodules("transformers.models.qwen3")
hiddenimports += collect_submodules("tokenizers")
hiddenimports += collect_submodules("safetensors")

datas = []
binaries = []
for package in ("torch", "transformers", "huggingface_hub", "tokenizers", "safetensors"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

optional_heavy_modules = [
    "torchvision",
    "torchaudio",
    "onnx",
    "onnxruntime",
    "sentencepiece",
    "scipy",
    "sklearn",
    "pydantic",
    "fastapi",
    "uvicorn",
    "tkinter",
    "tkinter.filedialog",
    "tkinter.messagebox",
    "tkinter.scrolledtext",
]

analysis = Analysis(
    [ENTRY_SCRIPT],
    pathex=[BRAIN_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=optional_heavy_modules,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="AI_Brain",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="AI_Brain",
)
