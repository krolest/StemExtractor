"""Optional NVIDIA GPU support for StemExtractor.

The installer ships PyTorch for the processor only (small download). When the user presses
"Download GPU support", a separate Python environment is built in
%LOCALAPPDATA%\\StemExtractor\\gpu with CUDA PyTorch and ONNX Runtime GPU (about 3 GB), using
the `uv` program that ships with the installer. Separation then runs in a helper process (that
environment's python running `app.py --worker-serve`). Whenever the helper fails, the app falls
back to the processor, so GPU support can never make the app worse than the CPU version.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import export_config as ec

# ---- what the GPU pack contains (tested together, do not change one without the others) ----
PACK_VERSION = 1
PYTHON_VERSION = "3.11"
CUDA_TAG = "cu128"                 # CUDA 12.8: runs on RTX 20/30/40 and 50 series
TORCH_PIN = "2.11.0"
TORCHVISION_PIN = "0.26.0"
ONNXRUNTIME_GPU_PIN = "1.24.4"     # newest onnxruntime-gpu built for CUDA 12.x (1.28+ need CUDA 13)
AUDIO_SEPARATOR_PIN = "0.49.1"     # keep equal to requirements.txt
EMBED_URL = f"https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"
EMBED_SHA256 = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"
PYPI_INDEX = "https://pypi.org/simple"
PYTORCH_INDEX = f"https://download.pytorch.org/whl/{CUDA_TAG}"
DOWNLOAD_GB = 3.2
NEEDED_FREE_GB = 15
RECOMMENDED_DRIVER = 570           # needed for RTX 50 series; older cards work with older drivers

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


class Cancelled(Exception):
    pass


class GpuError(RuntimeError):
    """Something went wrong with the GPU pack or its helper process.

    fallback=True  -> the caller may retry the same song on the processor.
    oom=True       -> the card ran out of memory (the helper is restarted, GPU stays enabled).
    """

    def __init__(self, msg: str, oom: bool = False, fallback: bool = True):
        super().__init__(msg)
        self.oom = oom
        self.fallback = fallback


# ------------------------------------------------------------------ paths ----

def gpu_root() -> Path:
    return ec.data_dir() / "gpu"


def env_dir() -> Path:
    return gpu_root() / "env"


def pack_file() -> Path:
    return gpu_root() / "pack.json"


def embed_dir() -> Path:
    return gpu_root() / "py"


def site_dir() -> Path:
    return gpu_root() / "site-packages"


def env_python() -> Path:
    override = os.environ.get("STEMEXTRACTOR_GPU_PYTHON")      # used by tests
    if override:
        return Path(override)
    if embed_dir().joinpath("python.exe").is_file():           # Windows: python.org embeddable Python
        return embed_dir() / "python.exe"
    d = env_dir()
    return d / "Scripts" / "python.exe" if os.name == "nt" else d / "bin" / "python"


def worker_script() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:                                                # frozen: sources are shipped as data
        return Path(meipass) / "worker" / "app.py"
    return Path(__file__).resolve().parent / "app.py"


def _clean_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment for child processes: drop what PyInstaller sets for ITS python."""
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("_PYI") or k in ("PYTHONHOME", "PYTHONPATH", "TCL_LIBRARY", "TK_LIBRARY",
                                         "_MEIPASS2", "PYTHONUSERBASE"):
            env.pop(k, None)
    ff = ec.find_ffmpeg()
    if ff:
        env["STEMEXTRACTOR_FFMPEG"] = ff
        env["PATH"] = str(Path(ff).parent) + os.pathsep + env.get("PATH", "")
    if extra:
        env.update(extra)
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=ec._no_window(), timeout=20)
        else:
            proc.kill()
    except Exception:                                          # noqa: BLE001
        try:
            proc.kill()
        except Exception:                                      # noqa: BLE001
            pass


# --------------------------------------------------------- detection/status ----

def _nvidia_smi() -> Optional[str]:
    p = shutil.which("nvidia-smi")
    if p:
        return p
    if os.name == "nt":
        for c in (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
                  Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"):
            if c.is_file():
                return str(c)
    return None


def detect_nvidia() -> Optional[Dict]:
    """First NVIDIA card as {'name','driver','driver_major','memory_mb','count'}, or None."""
    smi = _nvidia_smi()
    if not smi:
        return None
    try:
        res = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=25, creationflags=ec._no_window())
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if res.returncode != 0 or not rows:
        return None
    parts = [p.strip() for p in rows[0].split(",")]
    if len(parts) < 3:
        return None
    try:
        mem = int(float(parts[2]))
    except ValueError:
        mem = 0
    try:
        major = int(parts[1].split(".")[0])
    except ValueError:
        major = 0
    return {"name": parts[0], "driver": parts[1], "driver_major": major, "memory_mb": mem, "count": len(rows)}


def pack_status() -> Dict:
    st = {"installed": False, "cuda_available": False, "device": "", "torch": "", "cuda": "",
          "error": "", "dev_override": False}
    try:
        data = json.loads(pack_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    override = os.environ.get("STEMEXTRACTOR_GPU_PYTHON")
    if data and data.get("ok") and env_python().is_file():
        st.update(installed=True, cuda_available=bool(data.get("cuda_available")),
                  device=data.get("device", ""), torch=data.get("torch", ""), cuda=data.get("cuda", ""),
                  error=data.get("cuda_error", ""))
    elif override and Path(override).is_file():
        st.update(installed=True, dev_override=True)
    return st


def pack_usable() -> bool:
    """True when separation should be sent to the GPU helper."""
    st = pack_status()
    return bool(st["installed"] and (st["cuda_available"] or os.environ.get("STEMEXTRACTOR_FORCE_WORKER") == "1"))


def describe(nv: Optional[Dict], st: Dict) -> Tuple[str, bool, bool]:
    """(status text, can_install, can_remove) for the GPU tab."""
    card = None
    old_driver = ""
    if nv:
        card = f"{nv['name']} ({nv['memory_mb'] / 1024:.0f} GB), driver {nv['driver']}"
        if nv["driver_major"] and nv["driver_major"] < RECOMMENDED_DRIVER:
            old_driver = (f"\nYour driver is older than {RECOMMENDED_DRIVER}. If GPU support does not work, "
                          "update the driver from nvidia.com/drivers (RTX 50 series cards need it).")
    if st["installed"]:
        if st["cuda_available"]:
            return (f"GPU support is installed and working: {st['device']}\n"
                    f"(PyTorch {st['torch']}, CUDA {st['cuda']}). Separation now runs on the graphics card.", False, True)
        why = st["error"] or "PyTorch cannot see an NVIDIA GPU"
        return (f"GPU support is installed, but the card cannot be used: {why}\n"
                f"StemExtractor keeps using the processor.{old_driver}", False, True)
    if nv:
        return (f"Found: {card}.\nGPU support is not installed yet. It is a one-time download of about "
                f"{DOWNLOAD_GB:.0f} GB and needs about {NEEDED_FREE_GB} GB of free disk space.{old_driver}", True, False)
    return ("No NVIDIA graphics card was found (the NVIDIA driver program nvidia-smi is missing).\n"
            "GPU support needs an NVIDIA card (RTX, or GTX 16 series or newer) with its driver installed.", False, False)


# ---------------------------------------------------------------- install ----

def _run_streaming(cmd: List[str], env: Dict[str, str], log: LogFn,
                   cancel: Optional[threading.Event]) -> Tuple[int, List[str]]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=env, cwd=str(ec.data_dir()), creationflags=ec._no_window())
    q: "queue.Queue[Optional[str]]" = queue.Queue()

    def pump():
        try:
            for ln in proc.stdout:                             # type: ignore[union-attr]
                q.put(ln.rstrip())
        finally:
            q.put(None)

    threading.Thread(target=pump, daemon=True).start()
    tail: collections.deque = collections.deque(maxlen=30)
    while True:
        if cancel is not None and cancel.is_set():
            _kill_tree(proc)
            raise Cancelled()
        try:
            ln = q.get(timeout=0.5)
        except queue.Empty:
            continue
        if ln is None:
            break
        if ln:
            tail.append(ln)
            log(ln)
    return proc.wait(), list(tail)


def run_gpu_check(python: Path) -> Dict:
    """Ask the GPU environment what it can do (imports torch, tries a real CUDA operation)."""
    script = worker_script()
    out = Path(tempfile.mkdtemp(prefix="stemx_chk_")) / "check.json"
    try:
        res = subprocess.run([str(python), "-X", "utf8", "-s", "-E", str(script), "--gpu-check", "--result", str(out)],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                             env=_clean_env(), cwd=str(ec.data_dir()), creationflags=ec._no_window())
        if not out.is_file():
            raise GpuError("The GPU environment did not start: " + (res.stderr or res.stdout)[-400:].strip(), fallback=False)
        data = json.loads(out.read_text(encoding="utf-8"))
        if "import_error" in data:
            raise GpuError("The GPU environment is broken: " + data["import_error"], fallback=False)
        return data
    except subprocess.TimeoutExpired:
        raise GpuError("The GPU environment check took too long.", fallback=False) from None
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


def _download(url: str, dest: Path, log: LogFn, cancel: Optional[threading.Event]) -> str:
    """Download url to dest, return its SHA-256. Retries twice."""
    last = ""
    for attempt in (1, 2, 3):
        try:
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "StemExtractor"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    h.update(chunk)
                    fh.write(chunk)
            return h.hexdigest()
        except Cancelled:
            raise
        except Exception as exc:                               # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            log(f"Download attempt {attempt} failed: {last}")
    raise GpuError(f"Could not download {url}: {last}", fallback=False)


def _setup_embedded_python(log: LogFn, cancel: Optional[threading.Event]) -> Path:
    """Unpack python.org's embeddable Python 3.11 (no links or junctions, works under strict Windows rules)."""
    root, d = gpu_root(), embed_dir()
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / "python-embed.zip"
    digest = _download(EMBED_URL, zpath, log, cancel)
    if digest != EMBED_SHA256:
        raise GpuError("The downloaded Python package did not match its checksum. Try again later.", fallback=False)
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(d)
    zpath.unlink(missing_ok=True)
    site_dir().mkdir(parents=True, exist_ok=True)
    pth = next(d.glob("python*._pth"))
    zip_name = next(d.glob("python*.zip")).name
    # sys.path for the embedded Python: its own zip, its folder, our site-packages. No `import site`
    # (it would add the user's other Python packages and could hide conflicts).
    pth.write_text("\n".join([zip_name, ".", "..\\site-packages", ""]), encoding="utf-8")
    py = d / "python.exe"
    if not py.is_file():
        raise GpuError("The embedded Python is incomplete.", fallback=False)
    return py


def install_pack(log: LogFn, progress: ProgressFn, cancel: Optional[threading.Event] = None,
                 require_gpu: bool = True) -> Dict:
    nv = detect_nvidia()
    if require_gpu and not nv:
        raise GpuError("No NVIDIA graphics card was found. Install the latest NVIDIA driver and try again.", fallback=False)
    free = shutil.disk_usage(ec.data_dir()).free
    if free < NEEDED_FREE_GB * 2 ** 30:
        raise GpuError(f"Not enough free disk space: GPU support needs about {NEEDED_FREE_GB} GB, "
                       f"{free / 2 ** 30:.1f} GB is free.", fallback=False)
    uv = ec.find_tool("uv")
    if not uv:
        raise GpuError("The installer helper (uv) is missing. Reinstall StemExtractor.", fallback=False)

    root = gpu_root()
    shutil.rmtree(root, ignore_errors=True)                    # always start clean
    root.mkdir(parents=True, exist_ok=True)
    env = _clean_env({
        "UV_PYTHON_INSTALL_DIR": str(root / "python"),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_CACHE_DIR": str(root / "uv-cache"),
        "UV_LINK_MODE": "copy",
        "UV_NO_PROGRESS": "1",
        "UV_HTTP_TIMEOUT": "300",
        "NO_COLOR": "1",
    })
    try:
        progress(0.03, f"Step 1 of 3: preparing Python {PYTHON_VERSION} ...")
        py: Optional[Path] = None
        target: List[str] = []
        if os.name == "nt":
            try:
                log("Preparing Python 3.11 (python.org embeddable package, about 11 MB)")
                py = _setup_embedded_python(log, cancel)
                target = ["--target", str(site_dir())]
            except Cancelled:
                raise
            except Exception as exc:                           # noqa: BLE001
                log(f"Embedded Python failed ({exc}). Trying the uv-managed Python instead.")
                shutil.rmtree(embed_dir(), ignore_errors=True)
                shutil.rmtree(site_dir(), ignore_errors=True)
                py, target = None, []
        if py is None:
            log(f"Preparing Python {PYTHON_VERSION} with uv (about 30 MB)")
            rc, tail = _run_streaming([uv, "venv", str(env_dir()), "--python", PYTHON_VERSION], env, log, cancel)
            if rc != 0:
                raise GpuError(f"Could not prepare Python (exit {rc}): " + " | ".join(tail[-3:]), fallback=False)
            py = env_python()

        progress(0.10, f"Step 2 of 3: downloading GPU libraries (about {DOWNLOAD_GB:.0f} GB, this takes a while) ...")
        log("Downloading PyTorch with CUDA, ONNX Runtime GPU and the separation library")
        cmd = [uv, "pip", "install", "--python", str(py), *target,
               "--index-url", PYPI_INDEX, "--extra-index-url", PYTORCH_INDEX, "--index-strategy", "unsafe-best-match",
               f"torch=={TORCH_PIN}+{CUDA_TAG}", f"torchvision=={TORCHVISION_PIN}+{CUDA_TAG}",
               f"onnxruntime-gpu=={ONNXRUNTIME_GPU_PIN}", f"audio-separator[gpu]=={AUDIO_SEPARATOR_PIN}", "requests"]
        rc, tail = 1, []
        for attempt in (1, 2):                                 # one retry for network hiccups
            rc, tail = _run_streaming(cmd, env, log, cancel)
            if rc == 0:
                break
            log(f"Download attempt {attempt} failed (exit {rc}).")
        if rc != 0:
            raise GpuError("Could not download the GPU libraries: " + " | ".join(tail[-3:]) +
                           "  Check your internet connection and free disk space.", fallback=False)

        progress(0.92, "Step 3 of 3: testing the graphics card ...")
        log("Testing PyTorch on your graphics card")
        info = run_gpu_check(py)
        record = {"ok": True, "pack_version": PACK_VERSION, **info}
        pack_file().write_text(json.dumps(record, indent=2), encoding="utf-8")
        shutil.rmtree(root / "uv-cache", ignore_errors=True)
        progress(1.0, "GPU support installed.")
        return record
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)                # never leave a half-installed pack
        raise


def recheck_pack(log: LogFn) -> Dict:
    st = pack_status()
    if not st["installed"]:
        raise GpuError("GPU support is not installed.", fallback=False)
    info = run_gpu_check(env_python())
    if not st["dev_override"]:
        pack_file().write_text(json.dumps({"ok": True, "pack_version": PACK_VERSION, **info}, indent=2), encoding="utf-8")
    return info


def remove_pack() -> None:
    shutil.rmtree(gpu_root(), ignore_errors=True)
    if gpu_root().exists():
        raise GpuError("Some GPU files are still in use. Close StemExtractor and delete the folder "
                       f"{gpu_root()} by hand.", fallback=False)


# ----------------------------------------------------- helper process: client ----

_JOB_CFG_FIELDS = ("format_name", "output_dir", "name_template", "selected_stems", "subfolder_per_track")


class GpuWorker:
    """Keeps one helper process alive so a batch of songs loads each model only once."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.info: Dict = {}
        self._stderr: collections.deque = collections.deque(maxlen=60)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        py, script = env_python(), worker_script()
        if not py.is_file():
            raise GpuError(f"The GPU environment is missing ({py}).")
        if not script.is_file():
            raise GpuError(f"The GPU helper script is missing ({script}).")
        cmd = [str(py), "-X", "utf8", "-s", "-E", str(script), "--worker-serve"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1,
                                     env=_clean_env(), cwd=str(ec.data_dir()), creationflags=ec._no_window())
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        ev = self._read_event()
        if ev.get("ev") != "hello":
            raise GpuError("The GPU helper did not start: " + str(ev.get("msg", ev))[:300])
        self.info = ev

    def _drain_stderr(self) -> None:
        proc = self.proc
        logf = None
        try:
            log_dir = ec.data_dir() / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            logf = open(log_dir / "gpu_worker.log", "w", encoding="utf-8", errors="replace")
        except OSError:
            pass
        try:
            for ln in proc.stderr:                             # type: ignore[union-attr]
                self._stderr.append(ln.rstrip()[-300:])
                if logf:
                    logf.write(ln)
                    logf.flush()
        finally:
            if logf:
                logf.close()

    def _tail(self) -> str:
        return " | ".join(list(self._stderr)[-4:])

    def _read_event(self) -> Dict:
        assert self.proc is not None
        while True:
            line = self.proc.stdout.readline()                 # type: ignore[union-attr]
            if not line:
                raise GpuError("The GPU helper stopped unexpectedly. " + self._tail())
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except ValueError:
                continue                                       # stray text from a library

    def separate(self, src: str, preset_id: str, cfg: ec.ExportConfig, progress: ProgressFn) -> Dict:
        if not self.alive():
            raise GpuError("The GPU helper is not running.")
        job = {"cmd": "separate", "src": src, "preset": preset_id, "cfg": {k: getattr(cfg, k) for k in _JOB_CFG_FIELDS}}
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")      # type: ignore[union-attr]
            self.proc.stdin.flush()                            # type: ignore[union-attr]
        except OSError as exc:
            raise GpuError(f"Could not talk to the GPU helper: {exc}") from None
        while True:
            ev = self._read_event()
            kind = ev.get("ev")
            if kind == "progress":
                progress(float(ev.get("f", 0)), str(ev.get("m", "")))
            elif kind == "done":
                return ev
            elif kind == "error":
                raise GpuError(str(ev.get("msg", "unknown error")), oom=bool(ev.get("oom")),
                               fallback=bool(ev.get("fallback", True)))

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")   # type: ignore[union-attr]
                    proc.stdin.flush()                                      # type: ignore[union-attr]
                    proc.wait(timeout=8)
                except Exception:                                           # noqa: BLE001
                    _kill_tree(proc)
        finally:
            for s in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    s.close()                                               # type: ignore[union-attr]
                except Exception:                                           # noqa: BLE001
                    pass


# ----------------------------------------------------- helper process: server ----

def worker_serve() -> int:
    """Runs inside the GPU environment. Reads JSON jobs on stdin, writes JSON events on stdout."""
    out = sys.stdout
    sys.stdout = sys.stderr                                    # libraries must not pollute the event stream

    def emit(**kw):
        out.write(json.dumps(kw) + "\n")
        out.flush()

    try:
        import torch
    except Exception as exc:                                   # noqa: BLE001
        emit(ev="fatal", msg=f"{type(exc).__name__}: {exc}")
        return 1
    cuda, name = False, ""
    try:
        cuda = bool(torch.cuda.is_available())
        name = torch.cuda.get_device_name(0) if cuda else ""
    except Exception:                                          # noqa: BLE001
        pass
    try:                                                       # let ONNX Runtime find torch's CUDA DLLs
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:                                          # noqa: BLE001
        pass
    emit(ev="hello", cuda=cuda, gpu=name, torch=torch.__version__)

    import model_registry as mr
    import separator as sp

    sep = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except ValueError:
            continue
        cmd = job.get("cmd")
        if cmd == "quit":
            break
        if cmd != "separate":
            continue
        try:
            cfg = ec.ExportConfig(**{k: v for k, v in job["cfg"].items() if k in _JOB_CFG_FIELDS})

            def prog(f, m):
                emit(ev="progress", f=float(f), m=str(m))

            if sep is None:
                sep = sp.StemSeparator(cfg, progress=prog, gpu=False)
            else:
                sep.cfg, sep.progress = cfg, prog
            files = sep.process_file(job["src"], mr.get_preset(job["preset"]))
            emit(ev="done", files=files, device="cuda" if cuda else "cpu", gpu=name)
        except Exception as exc:                               # noqa: BLE001
            retryable = not isinstance(exc, (sp.UserError, FileNotFoundError, ValueError))
            msg = f"{type(exc).__name__}: {exc}" if retryable else str(exc)
            oom = "out of memory" in msg.lower()
            emit(ev="error", msg=msg[:500], oom=oom, fallback=retryable,
                 trace=traceback.format_exc()[-1500:])
            if oom:
                try:
                    torch.cuda.empty_cache()
                except Exception:                              # noqa: BLE001
                    pass
    if sep is not None:
        sep.close()
    return 0
