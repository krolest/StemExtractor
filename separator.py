"""Separation engine: local models via audio-separator, optional MVSEP cloud adapter.

Everything here is GUI-free so it can be run from the command line
(`StemExtractor.exe --separate ...`) and tested without a window.
"""
from __future__ import annotations

import dataclasses
import inspect
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import export_config as ec
import gpu_runtime
import model_registry as mr

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif", ".mp4", ".mkv", ".webm"}
ProgressFn = Callable[[float, str], None]   # fraction 0..1, message


Cancelled = gpu_runtime.Cancelled


class UserError(RuntimeError):
    """A problem with the user's settings or files (never worth retrying on the GPU or CPU)."""


def models_dir() -> Path:
    p = ec.data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepare_environment() -> Optional[str]:
    """Put the bundled ffmpeg on PATH (audio-separator shells out to it)."""
    ff = ec.find_ffmpeg()
    if ff:
        d = str(Path(ff).parent)
        if d not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return ff


class _LogForwarder(logging.Handler):
    def __init__(self, fn: Callable[[str], None]):
        super().__init__(level=logging.INFO)
        self.fn = fn

    def emit(self, record):
        try:
            self.fn(record.getMessage())
        except Exception:
            pass


class StemSeparator:
    """Wraps audio_separator.Separator and keeps the loaded model between files."""

    def __init__(self, cfg: ec.ExportConfig, progress: Optional[ProgressFn] = None,
                 cancel: Optional[threading.Event] = None, gpu: Optional[bool] = None):
        self.cfg = cfg
        # gpu=None follows the Settings checkbox; the GPU helper process itself passes gpu=False
        self.gpu = cfg.use_gpu if gpu is None else gpu
        self._worker: Optional[gpu_runtime.GpuWorker] = None
        self._gpu_disabled = False
        self.last_device = "CPU"
        self.last_via_worker = False
        self.progress = progress or (lambda f, m: None)
        self.cancel = cancel or threading.Event()
        self._sep = None
        self._loaded: Optional[str] = None
        self._work = Path(tempfile.mkdtemp(prefix="stemx_"))
        self.ffmpeg = prepare_environment()

    # ---- helpers -------------------------------------------------------
    def _check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def _make_separator(self):
        from audio_separator.separator import Separator   # heavy import, do it lazily
        wanted = dict(
            output_dir=str(self._work),
            output_format="WAV",
            model_file_dir=str(models_dir()),
            log_level=logging.INFO,
            normalization_threshold=0.9,
        )
        accepted = set(inspect.signature(Separator.__init__).parameters)
        kwargs = {k: v for k, v in wanted.items() if k in accepted}
        return Separator(**kwargs)

    def catalog_files(self) -> set:
        """Model filenames audio-separator can download. Empty set if offline."""
        try:
            sep = self._sep or self._make_separator()
            self._sep = sep
            return mr.flatten_model_names(sep.list_supported_model_files())
        except Exception:
            return set()

    def load_model(self, preset: mr.Preset):
        if self._loaded == preset.model_file and self._sep is not None:
            return
        self.progress(0.02, f"Loading model: {preset.architecture} (first use downloads it)")
        if self._sep is None:
            self._sep = self._make_separator()
        self._sep.load_model(model_filename=preset.model_file)
        self._loaded = preset.model_file

    # ---- main entry ----------------------------------------------------
    def process_file(self, src: str, preset: mr.Preset) -> List[str]:
        """Separate one file. Returns the exported stem paths."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"File not found: {src}")
        self.cfg.validate()
        self.last_device, self.last_via_worker = "CPU", False

        if preset.is_local and self.gpu and not self._gpu_disabled and gpu_runtime.pack_usable():
            self._check_cancel()
            try:
                return self._process_gpu(src_path, preset)
            except Cancelled:
                raise
            except gpu_runtime.GpuError as exc:
                self._drop_worker()
                if not exc.fallback:
                    raise UserError(str(exc)) from None
                if not exc.oom:
                    self._gpu_disabled = True                  # do not keep retrying a broken GPU setup
                why = "the graphics card ran out of memory" if exc.oom else str(exc)[:200]
                self.progress(0.05, f"GPU not used for this song ({why}). Using the processor instead.")
                self.last_device = "CPU (GPU failed)"

        track = ec.safe_name(src_path.stem)
        dest = Path(self.cfg.output_dir)
        if self.cfg.subfolder_per_track:
            dest = dest / track
        dest.mkdir(parents=True, exist_ok=True)

        if not preset.is_local:
            return self._process_cloud(src_path, preset, dest, track)

        self._check_cancel()
        self.load_model(preset)
        self._check_cancel()
        self.progress(0.15, f"Separating {src_path.name} ...")
        for old in self._work.glob("*"):
            try:
                old.unlink()
            except OSError:
                pass
        outputs = self._sep.separate(str(src_path))
        self._check_cancel()
        outs = []
        for o in outputs:
            p = Path(o)
            if not p.is_absolute():
                p = self._work / p.name
            outs.append(p)
        if not outs:
            raise RuntimeError("The model produced no output files.")
        self.progress(0.85, "Exporting stems ...")
        exported = []
        for p in outs:
            stem = ec.parse_stem(p.name)
            if not ec.wants_stem(self.cfg, stem):
                continue
            exported.append(ec.export_stem(str(p), str(dest), track, stem,
                                           preset.id, self.cfg, self.ffmpeg))
        if not exported:
            names = ", ".join(ec.parse_stem(p.name) for p in outs)
            raise UserError(f"None of the stems you ticked were produced (model made: {names}).")
        self.progress(1.0, f"Done: {src_path.name}")
        return exported

    def _process_gpu(self, src_path: Path, preset: mr.Preset) -> List[str]:
        if self._worker is None or not self._worker.alive():
            self.progress(0.01, "Starting the GPU helper ...")
            w = gpu_runtime.GpuWorker()
            w.start()
            self._worker = w
        # The helper runs in another working folder, so it must get absolute paths.
        job_cfg = dataclasses.replace(self.cfg, output_dir=str(Path(self.cfg.output_dir).expanduser().resolve()))
        ev = self._worker.separate(str(src_path.resolve()), preset.id, job_cfg, self.progress)
        files = ev.get("files") or []
        if not files:
            raise gpu_runtime.GpuError("The GPU helper returned no files.")
        self.last_via_worker = True
        self.last_device = f"GPU: {ev.get('gpu') or 'NVIDIA'}" if ev.get("device") == "cuda" else "CPU (via helper)"
        return files

    def _drop_worker(self):
        w, self._worker = self._worker, None
        if w is not None:
            w.close()

    def _process_cloud(self, src: Path, preset: mr.Preset, dest: Path, track: str) -> List[str]:
        if not self.cfg.mvsep_enabled:
            raise RuntimeError("Cloud presets are switched off. Enable MVSEP in Settings first.")
        sep_type = self.cfg.mvsep_sep_types.get(preset.id)
        client = MvsepClient(self.cfg.mvsep_token, progress=self.progress, cancel=self.cancel)
        files = client.separate(src, sep_type, self._work)
        exported = []
        for f in files:
            stem = ec.parse_stem(f.name) if "(" in f.name else f.stem.split("_")[-1]
            if not ec.wants_stem(self.cfg, stem):
                continue
            exported.append(ec.export_stem(str(f), str(dest), track, stem, preset.id, self.cfg, self.ffmpeg))
        return exported

    def close(self):
        self._drop_worker()
        shutil.rmtree(self._work, ignore_errors=True)


def collect_audio_files(paths: List[str]) -> List[str]:
    """Expand folders; keep only audio/video files we can read. De-duplicated, in order."""
    seen, out = set(), []
    for raw in paths:
        p = Path(raw)
        items = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in items:
            if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                key = str(f.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    out.append(str(f))
    return out


# ----------------------------------------------------------- MVSEP cloud ----

class MvsepClient:
    """Optional adapter for https://mvsep.com/api. OFF by default; needs the user's API token.

    Flow: POST /api/separation/create -> poll GET /api/separation/get?hash=... ->
    download every file listed under data.files. The algorithm number (sep_type)
    is supplied by the user because MVSEP assigns it, see mvsep.com/en/algorithms.
    """
    BASE = "https://mvsep.com/api/separation"

    def __init__(self, token: str, progress: Optional[ProgressFn] = None,
                 cancel: Optional[threading.Event] = None, poll_seconds: float = 5.0):
        if not token.strip():
            raise RuntimeError("Paste your MVSEP API token in Settings first.")
        self.token = token.strip()
        self.progress = progress or (lambda f, m: None)
        self.cancel = cancel or threading.Event()
        self.poll = poll_seconds

    def separate(self, src: Path, sep_type: Optional[int], work: Path, timeout: float = 3600) -> List[Path]:
        import requests
        if not sep_type:
            raise RuntimeError("Enter the MVSEP algorithm number for this preset in Settings.")
        self.progress(0.05, "Uploading to MVSEP ...")
        with open(src, "rb") as fh:
            r = requests.post(f"{self.BASE}/create", timeout=600,
                              data={"api_token": self.token, "sep_type": int(sep_type), "output_format": 1},
                              files={"audiofile": (src.name, fh)})
        r.raise_for_status()
        body = r.json()
        if not body.get("success"):
            raise RuntimeError(f"MVSEP refused the job: {body.get('data') or body}")
        job = body["data"]["hash"]
        start = time.time()
        while True:
            if self.cancel.is_set():
                raise Cancelled()
            if time.time() - start > timeout:
                raise RuntimeError("MVSEP did not finish in time.")
            time.sleep(self.poll)
            g = requests.get(f"{self.BASE}/get", params={"hash": job}, timeout=60).json()
            status = g.get("status", "")
            self.progress(0.3, f"MVSEP status: {status}")
            if status == "done":
                break
            if status in ("failed", "error"):
                raise RuntimeError(f"MVSEP job failed: {g}")
        out: List[Path] = []
        for f in g.get("data", {}).get("files", []):
            url = f.get("url")
            if not url:
                continue
            name = ec.safe_name(f.get("download") or f.get("type") or Path(url).name)
            dst = work / (name if "." in name else name + ".wav")
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(dst, "wb") as o:
                    shutil.copyfileobj(resp.raw, o)
            out.append(dst)
        if not out:
            raise RuntimeError("MVSEP returned no files.")
        return out
