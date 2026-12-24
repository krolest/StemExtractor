# StemExtractor

Windows desktop app that splits songs into stems (vocals, drums, bass ...) on your own PC.

* Local engine: `audio-separator` (MDX-Net, MDX23C, Demucs v4, BS/MelBand RoFormer).
* Optional, off by default: MVSEP cloud adapter (needs your own API token).
* Installer is built on GitHub Actions (`.github/workflows/build-windows-exe.yml`): PyInstaller -> Inno Setup -> `StemExtractor-Setup.exe`.

Headless switches (used by CI): `--selftest`, `--separate FILE --preset ID --out DIR --result FILE.json`.

Files: `requirements.txt`, `model_registry.py`, `export_config.py`, `separator.py`, `app.py`, `StemExtractor.spec`, `installer.iss`, `build_installer.ps1`.

## NVIDIA GPU support (optional)

The installer is processor-only (small). On the **NVIDIA GPU** tab the user can download a ~3 GB GPU pack
(CUDA 12.8 PyTorch + ONNX Runtime GPU) into `%LOCALAPPDATA%\StemExtractor\gpu`, built with the bundled `uv`.
Separation then runs in a helper process (`app.py --worker-serve` in that environment) and falls back to the
processor automatically if the helper fails. Pins live in `gpu_runtime.py`. CI installs the pack on a runner without a
GPU and runs the helper on its CPU; real GPU speed-ups can only be confirmed on an NVIDIA machine.

Extra headless switches: `--install-gpu [--force] [--log F]`, `--remove-gpu`, `--gpu-check`, `--worker-serve`,
`--separate ... [--cpu] [--force-worker]`.
