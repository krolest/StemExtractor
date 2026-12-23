# StemExtractor

Windows desktop app that splits songs into stems (vocals, drums, bass ...) on your own PC.

* Local engine: `audio-separator` (MDX-Net, MDX23C, Demucs v4, BS/MelBand RoFormer).
* Optional, off by default: MVSEP cloud adapter (needs your own API token).
* Installer is built on GitHub Actions (`.github/workflows/build-windows-exe.yml`): PyInstaller -> Inno Setup -> `StemExtractor-Setup.exe`.

Headless switches (used by CI): `--selftest`, `--separate FILE --preset ID --out DIR --result FILE.json`.

Files: `requirements.txt`, `model_registry.py`, `export_config.py`, `separator.py`, `app.py`, `StemExtractor.spec`, `installer.iss`, `build_installer.ps1`.
