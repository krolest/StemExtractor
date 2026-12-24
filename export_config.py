"""Export settings and the FFmpeg-based export step.

The separator always writes lossless WAV. This module turns those WAVs into the
format the user picked (WAV 16/24/32-float, FLAC, MP3), applies the naming
template and keeps only the stems the user ticked.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

APP_NAME = "StemExtractor"

FORMATS: Dict[str, Dict[str, str]] = {
    "WAV 16-bit": {"ext": "wav", "codec": "pcm_s16le"},
    "WAV 24-bit": {"ext": "wav", "codec": "pcm_s24le"},
    "WAV 32-bit float": {"ext": "wav", "codec": "pcm_f32le"},
    "FLAC 24-bit": {"ext": "flac", "codec": "flac", "sample_fmt": "s32", "bits": "24"},
    "FLAC 16-bit": {"ext": "flac", "codec": "flac", "sample_fmt": "s16"},
    "MP3 320 kbps": {"ext": "mp3", "codec": "libmp3lame", "bitrate": "320k"},
    "MP3 192 kbps": {"ext": "mp3", "codec": "libmp3lame", "bitrate": "192k"},
}
DEFAULT_FORMAT = "WAV 24-bit"
DEFAULT_TEMPLATE = "{track} - {stem}"
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    p = Path(base) / APP_NAME
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_output_dir() -> str:
    music = Path(os.path.expanduser("~")) / "Music"
    return str((music if music.exists() else Path(os.path.expanduser("~"))) / "StemExtractor Output")


def safe_name(text: str) -> str:
    cleaned = _BAD_CHARS.sub("_", text).strip().rstrip(".")
    return cleaned or "untitled"


@dataclass
class ExportConfig:
    format_name: str = DEFAULT_FORMAT
    output_dir: str = field(default_factory=default_output_dir)
    name_template: str = DEFAULT_TEMPLATE
    selected_stems: List[str] = field(default_factory=list)   # empty = keep all
    subfolder_per_track: bool = True
    # Settings page
    mvsep_enabled: bool = False          # cloud adapter is OFF by default
    mvsep_token: str = ""
    mvsep_sep_types: Dict[str, int] = field(default_factory=dict)  # preset id -> MVSEP sep_type
    last_preset: str = "vocals-balanced"
    use_gpu: bool = True                 # only has an effect once GPU support is installed

    def validate(self) -> None:
        if self.format_name not in FORMATS:
            raise ValueError(f"Unknown export format: {self.format_name}")
        if "{stem}" not in self.name_template:
            raise ValueError("The file name pattern must contain {stem}.")
        try:
            self.name_template.format(track="t", stem="s", model="m")
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"Bad file name pattern: {exc}") from None
        if not self.output_dir.strip():
            raise ValueError("Choose an output folder.")

    @property
    def ext(self) -> str:
        return FORMATS[self.format_name]["ext"]


def config_path() -> Path:
    return data_dir() / "config.json"


def load_config() -> ExportConfig:
    cfg = ExportConfig()
    try:
        raw = json.loads(config_path().read_text(encoding="utf-8"))
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    except (OSError, ValueError):
        pass
    if cfg.format_name not in FORMATS:
        cfg.format_name = DEFAULT_FORMAT
    return cfg


def save_config(cfg: ExportConfig) -> None:
    try:
        config_path().write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- FFmpeg ----

def find_tool(name: str) -> Optional[str]:
    """Find a bundled helper program (ffmpeg, uv ...): env override, bundled copy, then PATH."""
    override = os.environ.get("STEMEXTRACTOR_" + name.upper())
    if override and Path(override).is_file():
        return override
    exe = f"{name}.exe" if os.name == "nt" else name
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "bin" / exe)
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent / "bin" / exe)
    candidates.append(Path(__file__).resolve().parent / "bin" / exe)
    for c in candidates:
        if c.is_file():
            return str(c)
    from shutil import which
    return which(name)


def find_ffmpeg() -> Optional[str]:
    """Return the ffmpeg executable: bundled copy first, then PATH."""
    return find_tool("ffmpeg")


def _no_window():
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def parse_stem(filename: str) -> str:
    """audio-separator names files like 'Song_(Vocals)_model.wav' -> 'Vocals'."""
    m = re.search(r"\(([^()]+)\)", Path(filename).stem)
    if not m:
        return "Stem"
    name = m.group(1).strip()
    return name[:1].upper() + name[1:]


def export_stem(src_wav: str, dest_dir: str, track: str, stem: str, model: str,
                cfg: ExportConfig, ffmpeg: Optional[str] = None) -> str:
    """Convert one separator WAV into the configured format. Returns the new path."""
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Reinstall StemExtractor.")
    spec = FORMATS[cfg.format_name]
    base = safe_name(cfg.name_template.format(track=track, stem=stem, model=model))
    out = Path(dest_dir) / f"{base}.{spec['ext']}"
    out.parent.mkdir(parents=True, exist_ok=True)
    # never overwrite an earlier result
    n = 2
    while out.exists():
        out = out.with_name(f"{base} ({n}).{spec['ext']}")
        n += 1
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", src_wav, "-vn", "-c:a", spec["codec"]]
    if "sample_fmt" in spec:
        cmd += ["-sample_fmt", spec["sample_fmt"]]
    if "bits" in spec:
        cmd += ["-bits_per_raw_sample", spec["bits"]]
    if "bitrate" in spec:
        cmd += ["-b:a", spec["bitrate"]]
    cmd.append(str(out))
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=_no_window())
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f"FFmpeg could not write {out.name}: {res.stderr.strip()[:300]}")
    return str(out)


def wants_stem(cfg: ExportConfig, stem: str) -> bool:
    if not cfg.selected_stems:
        return True
    wanted = {s.lower() for s in cfg.selected_stems}
    return stem.lower() in wanted
