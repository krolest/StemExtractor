# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for StemExtractor (one-folder build, windowed).
# Build:  pyinstaller --noconfirm --clean StemExtractor.spec
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

datas, binaries, hiddenimports = [], [], []

# Packages that load code, data files or DLLs dynamically and need to be copied whole.
for pkg in (
    "audio_separator", "librosa", "soundfile", "samplerate", "onnxruntime", "onnx2torch",
    "ml_collections", "rotary_embedding_torch", "tkinterdnd2", "resampy", "lazy_loader",
    "julius", "diffq", "beartype", "einops", "pydub", "yaml", "audioread", "pooch",
    # onnx2torch (used by the MDX-Net models) imports torchvision.ops; without its native
    # extension the frozen app fails with 'operator torchvision::nms does not exist'.
    "torchvision", "onnx",
):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:  # package not installed on this platform: skip it
        print(f"[spec] skipping {pkg}: {exc}")

hiddenimports += collect_submodules("audio_separator")
hiddenimports += ["export_config", "model_registry", "separator", "gpu_runtime"]
datas += collect_data_files("librosa")

# FFmpeg (bin/ffmpeg.exe + bin/ffprobe.exe; downloaded by the build when not committed).
if os.path.isdir("bin"):
    for name in os.listdir("bin"):
        if name.lower().startswith(("ffmpeg", "ffprobe", "uv")):   # uv builds the optional GPU environment
            datas.append((os.path.join("bin", name), "bin"))

# The optional GPU helper runs these sources with a separate Python, so they ship as plain files too.
for src in ("app.py", "export_config.py", "model_registry.py", "separator.py", "gpu_runtime.py"):
    datas.append((src, "worker"))
if os.path.isfile("version.txt"):
    datas.append(("version.txt", "."))
if os.path.isfile("THIRD_PARTY_NOTICES.txt"):
    datas.append(("THIRD_PARTY_NOTICES.txt", "."))

a = Analysis(
    ["app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tensorboard", "IPython", "notebook", "pytest", "matplotlib", "PyQt5", "PyQt6", "PySide2", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StemExtractor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="StemExtractor",
)
