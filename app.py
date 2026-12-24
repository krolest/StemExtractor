"""StemExtractor - desktop app (Tkinter) plus a few headless switches used by the build.

    StemExtractor.exe                       open the window
    StemExtractor.exe --selftest --result r.json
    StemExtractor.exe --separate in.wav --preset vocals-fast --out DIR --result r.json
"""
from __future__ import annotations

import io
import json
import logging
import os
import queue
import sys
import threading
import traceback

if not getattr(sys, "frozen", False):
    # Run by the GPU environment's Python (embedded Python ignores the script folder): find our modules.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _read_version() -> str:
    v = os.environ.get("STEMEXTRACTOR_VERSION")
    if v:
        return v
    here = [getattr(sys, "_MEIPASS", ""), os.path.dirname(os.path.abspath(__file__))]
    for d in here:
        try:
            with open(os.path.join(d, "version.txt"), encoding="utf-8") as fh:
                return fh.read().strip() or "dev"
        except OSError:
            continue
    return "dev"


APP_VERSION = _read_version()


def _fix_std_streams():
    """A windowed (no console) PyInstaller app has sys.stdout/stderr = None; libraries
    such as tqdm and logging then crash. Point them at a log file instead."""
    try:
        import export_config as ec
        log_dir = ec.data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "app.log"
    except Exception:
        log_file = None
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            try:
                stream = open(log_file, "a", encoding="utf-8", buffering=1) if log_file else io.StringIO()
            except OSError:
                stream = io.StringIO()
            setattr(sys, name, stream)
    if log_file:
        logging.basicConfig(filename=str(log_file), level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")


_fix_std_streams()

import export_config as ec          # noqa: E402
import gpu_runtime as gr            # noqa: E402
import model_registry as mr         # noqa: E402
import separator as sp              # noqa: E402


# ------------------------------------------------------------ headless ----

def _arg(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def _write_result(data: dict) -> None:
    path = _arg("--result")
    text = json.dumps(data, indent=2)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)


def run_selftest() -> int:
    """Import everything the real app needs and run ffmpeg, so a broken bundle fails the build."""
    report = {"version": APP_VERSION, "frozen": bool(getattr(sys, "frozen", False)), "checks": {}}
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            report["checks"][name] = {"ok": True, "detail": str(fn())[:300]}
        except Exception as exc:                      # noqa: BLE001
            ok = False
            report["checks"][name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}",
                                      "trace": traceback.format_exc()[-1500:]}

    def imp(mod):
        def _f():
            m = __import__(mod, fromlist=["x"])
            return getattr(m, "__version__", "ok")
        return _f

    for mod in ("torch", "onnxruntime", "librosa", "soundfile", "numpy", "scipy", "yaml",
                "requests", "audio_separator", "onnx2torch", "ml_collections", "einops",
                "rotary_embedding_torch", "samplerate", "pydub", "tkinter"):
        check(f"import {mod}", imp(mod))
    check("import Separator", lambda: __import__("audio_separator.separator", fromlist=["Separator"]).Separator)

    def arch_modules():
        import importlib
        names = ["audio_separator.separator.architectures.mdx_separator",
                 "audio_separator.separator.architectures.mdxc_separator",
                 "audio_separator.separator.architectures.demucs_separator",
                 "audio_separator.separator.architectures.vr_separator"]
        for n in names:
            importlib.import_module(n)
        return f"{len(names)} architectures"
    check("separator architectures", arch_modules)

    def ffmpeg_ok():
        import subprocess
        ff = sp.prepare_environment()
        if not ff:
            raise RuntimeError("ffmpeg not found")
        out = subprocess.run([ff, "-version"], capture_output=True, text=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.splitlines()[0]
        return out
    check("ffmpeg", ffmpeg_ok)

    def tk_ok():
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        root.update()
        root.destroy()
        return f"Tk {tk.TkVersion}"
    check("tk window", tk_ok)
    check("tkinterdnd2 (drag & drop)", lambda: __import__("tkinterdnd2").TkinterDnD)

    def uv_ok():
        import subprocess
        p = ec.find_tool("uv")
        if not p:
            raise RuntimeError("uv (GPU installer helper) not found")
        return subprocess.run([p, "--version"], capture_output=True, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
    check("uv (GPU installer helper)", uv_ok)

    def worker_ok():
        d = gr.worker_script().parent
        missing = [n for n in ("app.py", "export_config.py", "model_registry.py", "separator.py", "gpu_runtime.py")
                   if not (d / n).is_file()]
        if missing:
            raise RuntimeError(f"GPU helper sources missing in {d}: {missing}")
        return str(d)
    check("GPU helper sources", worker_ok)
    report["ok"] = ok
    _write_result(report)
    return 0 if ok else 1


def run_cli_separate() -> int:
    src = _arg("--separate")
    preset = mr.get_preset(_arg("--preset", "vocals-fast"))
    cfg = ec.load_config()
    cfg.output_dir = _arg("--out", cfg.output_dir)
    cfg.format_name = _arg("--format", cfg.format_name)
    cfg.selected_stems = []
    if "--cpu" in sys.argv:
        cfg.use_gpu = False
    if "--force-worker" in sys.argv:                   # test switch: use the GPU helper even without a usable card
        os.environ["STEMEXTRACTOR_FORCE_WORKER"] = "1"
    messages = []
    s = sp.StemSeparator(cfg, progress=lambda f, m: messages.append(m))
    try:
        files = s.process_file(src, preset)
        sizes = {f: os.path.getsize(f) for f in files}
        _write_result({"ok": bool(files) and all(v > 1000 for v in sizes.values()),
                       "preset": preset.id, "files": sizes, "device": s.last_device,
                       "via_worker": s.last_via_worker, "messages": messages[-6:]})
        return 0 if files and all(v > 1000 for v in sizes.values()) else 1
    except Exception as exc:                          # noqa: BLE001
        _write_result({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                       "trace": traceback.format_exc()[-2500:]})
        return 1
    finally:
        s.close()


def run_gpu_check() -> int:
    """Runs INSIDE the GPU environment: what can PyTorch / ONNX Runtime do here?"""
    rep = {"torch": "", "cuda": "", "cuda_available": False, "device": "", "cuda_error": "",
           "ort": "", "ort_providers": []}
    try:
        import torch
        rep["torch"], rep["cuda"] = torch.__version__, torch.version.cuda or ""
        try:
            if torch.cuda.is_available():
                rep["device"] = torch.cuda.get_device_name(0)
                x = torch.ones(4, device="cuda") * 2          # a real operation, not just "is_available"
                torch.cuda.synchronize()
                if float(x.sum()) != 8.0:
                    raise RuntimeError("GPU arithmetic gave a wrong result")
                rep["cuda_available"] = True
            else:
                rep["cuda_error"] = "PyTorch does not see an NVIDIA GPU (driver missing or too old?)"
        except Exception as exc:                          # noqa: BLE001
            rep["cuda_error"] = f"{type(exc).__name__}: {exc}"[:300]
        try:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            rep["ort"], rep["ort_providers"] = ort.__version__, ort.get_available_providers()
        except Exception as exc:                          # noqa: BLE001
            rep["ort_error"] = f"{type(exc).__name__}: {exc}"[:300]
        import onnx2torch, audio_separator.separator      # noqa: F401,E401  (what the models need)
    except Exception as exc:                              # noqa: BLE001
        rep["import_error"] = f"{type(exc).__name__}: {exc}"[:400]
    _write_result(rep)
    return 0


def run_install_gpu() -> int:
    logf = _arg("--log")
    fh = open(logf, "a", encoding="utf-8") if logf else None

    def log(msg):
        print(msg, flush=True)
        if fh:
            fh.write(msg + "\n")
            fh.flush()
    try:
        info = gr.install_pack(log, lambda f, m: log(f"[{int(f * 100):3d}%] {m}"), require_gpu="--force" not in sys.argv)
        _write_result({"ok": True, **info})
        return 0
    except Exception as exc:                              # noqa: BLE001
        log(f"FAILED: {type(exc).__name__}: {exc}")
        _write_result({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        if fh:
            fh.close()


def run_remove_gpu() -> int:
    try:
        gr.remove_pack()
        _write_result({"ok": True, "installed": gr.pack_status()["installed"]})
        return 0
    except Exception as exc:                              # noqa: BLE001
        _write_result({"ok": False, "error": str(exc)})
        return 1


# ----------------------------------------------------------------- GUI ----

def run_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD
        Root = TkinterDnD.Tk
        have_dnd = True
    except Exception:                                 # noqa: BLE001
        Root, DND_FILES, have_dnd = tk.Tk, None, False

    class App(Root):
        def __init__(self):
            super().__init__()
            self.title(f"StemExtractor {APP_VERSION}")
            self.geometry("940x600")
            self.minsize(860, 540)
            self.cfg = ec.load_config()
            self.files: list[str] = []
            self.q: "queue.Queue[tuple]" = queue.Queue()
            self.cancel = threading.Event()
            self.worker: threading.Thread | None = None
            self.catalog: set = set()
            self.stem_vars: dict[str, tk.BooleanVar] = {}
            self.gpu_cancel = threading.Event()
            self.gpu_busy = False
            self._build()
            self.after(100, self._poll)
            threading.Thread(target=self._load_catalog, daemon=True).start()
            self._refresh_gpu_status()

        # -- layout --------------------------------------------------------
        def _build(self):
            style = ttk.Style(self)
            try:
                style.theme_use("vista" if os.name == "nt" else "clam")
            except tk.TclError:
                pass
            nb = ttk.Notebook(self)
            nb.pack(fill="both", expand=True, padx=8, pady=8)
            self.main = ttk.Frame(nb, padding=8)
            self.settings = ttk.Frame(nb, padding=12)
            self.gpu_tab = ttk.Frame(nb, padding=12)
            self.about = ttk.Frame(nb, padding=12)
            nb.add(self.main, text="Separate")
            nb.add(self.settings, text="Settings")
            nb.add(self.gpu_tab, text="NVIDIA GPU")
            nb.add(self.about, text="Models & About")
            self._build_main()
            self._build_settings()
            self._build_gpu()
            self._build_about()

        def _build_main(self):
            f = self.main
            f.columnconfigure(0, weight=1)
            f.columnconfigure(1, weight=1)
            f.rowconfigure(1, weight=1)

            hint = "Drag audio files here, or use the buttons." if have_dnd else "Use the buttons to add audio files."
            ttk.Label(f, text=hint, font=("Segoe UI", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")

            left = ttk.LabelFrame(f, text="1. Your songs", padding=6)
            left.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=6)
            left.rowconfigure(0, weight=1)
            left.columnconfigure(0, weight=1)
            self.listbox = tk.Listbox(left, selectmode="extended", height=8, activestyle="none")
            sb = ttk.Scrollbar(left, command=self.listbox.yview)
            self.listbox.configure(yscrollcommand=sb.set)
            self.listbox.grid(row=0, column=0, sticky="nsew")
            sb.grid(row=0, column=1, sticky="ns")
            row = ttk.Frame(left)
            row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
            ttk.Button(row, text="Add files...", command=self.add_files).pack(side="left")
            ttk.Button(row, text="Add folder...", command=self.add_folder).pack(side="left", padx=4)
            ttk.Button(row, text="Remove", command=self.remove_selected).pack(side="left")
            ttk.Button(row, text="Clear", command=self.clear_files).pack(side="left", padx=4)
            if have_dnd:
                for w in (self.listbox, left, f):
                    w.drop_target_register(DND_FILES)
                    w.dnd_bind("<<Drop>>", self._on_drop)

            right = ttk.LabelFrame(f, text="2. What to extract", padding=6)
            right.grid(row=1, column=1, sticky="nsew", pady=6)
            right.columnconfigure(0, weight=1)
            self.cat_var = tk.StringVar()
            self.cat_combo = ttk.Combobox(right, textvariable=self.cat_var, state="readonly", width=60)
            self.cat_combo.grid(row=0, column=0, sticky="ew", pady=(0, 4))
            self.cat_combo.bind("<<ComboboxSelected>>", lambda e: self._fill_group(first=True))
            self.preset_var = tk.StringVar()
            self.preset_combo = ttk.Combobox(right, textvariable=self.preset_var, state="readonly", width=60)
            self.preset_combo.grid(row=1, column=0, sticky="ew")
            self.preset_combo.bind("<<ComboboxSelected>>", lambda e: self._on_preset())
            self.preset_info = ttk.Label(right, wraplength=380, justify="left")
            self.preset_info.grid(row=2, column=0, sticky="ew", pady=4)
            self.stem_frame = ttk.LabelFrame(right, text="Stems to keep", padding=4)
            self.stem_frame.grid(row=3, column=0, sticky="ew", pady=4)
            fr = ttk.Frame(right)
            fr.grid(row=4, column=0, sticky="ew", pady=2)
            fr.columnconfigure(1, weight=1)
            ttk.Label(fr, text="Save as:").grid(row=0, column=0, sticky="w")
            self.fmt_var = tk.StringVar(value=self.cfg.format_name)
            ttk.Combobox(fr, textvariable=self.fmt_var, values=list(ec.FORMATS), state="readonly", width=18).grid(row=0, column=1, sticky="w", padx=4)
            ttk.Label(fr, text="Folder:").grid(row=1, column=0, sticky="w", pady=4)
            self.out_var = tk.StringVar(value=self.cfg.output_dir)
            ttk.Entry(fr, textvariable=self.out_var).grid(row=1, column=1, sticky="ew", padx=4)
            ttk.Button(fr, text="Browse...", command=self.pick_out).grid(row=1, column=2)
            ttk.Button(fr, text="Open", command=self.open_out).grid(row=1, column=3, padx=(4, 0))

            bottom = ttk.Frame(f)
            bottom.grid(row=2, column=0, columnspan=2, sticky="ew")
            bottom.columnconfigure(0, weight=1)
            self.start_btn = ttk.Button(bottom, text="Start separating", command=self.start)
            self.start_btn.grid(row=0, column=1, padx=4)
            self.cancel_btn = ttk.Button(bottom, text="Stop after this song", command=self.stop, state="disabled")
            self.cancel_btn.grid(row=0, column=2)
            self.bar = ttk.Progressbar(bottom, maximum=1000)
            self.bar.grid(row=0, column=0, sticky="ew", padx=(0, 8))
            self.status = tk.StringVar(value="Ready.")
            ttk.Label(f, textvariable=self.status).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
            self.log = tk.Text(f, height=6, state="disabled", wrap="word")
            self.log.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 0))
            self._fill_presets()

        def _build_settings(self):
            f = self.settings
            f.columnconfigure(1, weight=1)
            ttk.Label(f, text="File name pattern:").grid(row=0, column=0, sticky="w")
            self.tpl_var = tk.StringVar(value=self.cfg.name_template)
            ttk.Entry(f, textvariable=self.tpl_var, width=40).grid(row=0, column=1, sticky="w", padx=6)
            ttk.Label(f, text="Use {track}, {stem}, {model}").grid(row=0, column=2, sticky="w")
            self.sub_var = tk.BooleanVar(value=self.cfg.subfolder_per_track)
            ttk.Checkbutton(f, text="Put each song's stems in its own folder", variable=self.sub_var).grid(row=1, column=0, columnspan=3, sticky="w", pady=6)

            box = ttk.LabelFrame(f, text="Optional: MVSEP cloud (off by default)", padding=8)
            box.grid(row=2, column=0, columnspan=3, sticky="ew", pady=10)
            box.columnconfigure(1, weight=1)
            self.mv_var = tk.BooleanVar(value=self.cfg.mvsep_enabled)
            ttk.Checkbutton(box, text="Enable MVSEP cloud presets (uploads your audio to mvsep.com)", variable=self.mv_var,
                            command=self._fill_presets).grid(row=0, column=0, columnspan=2, sticky="w")
            ttk.Label(box, text="API token:").grid(row=1, column=0, sticky="w", pady=4)
            self.tok_var = tk.StringVar(value=self.cfg.mvsep_token)
            ttk.Entry(box, textvariable=self.tok_var, show="*").grid(row=1, column=1, sticky="ew", padx=6)
            ttk.Label(box, text="Algorithm number (for the preset chosen on the first tab):").grid(row=2, column=0, sticky="w")
            self.sep_var = tk.StringVar()
            ttk.Entry(box, textvariable=self.sep_var, width=8).grid(row=2, column=1, sticky="w", padx=6)
            ttk.Label(box, wraplength=600, justify="left",
                      text="Find your token on mvsep.com (your account page) and the algorithm number next to the "
                           "algorithm on mvsep.com/en/algorithms. MVSEP has its own usage limits and terms.").grid(row=3, column=0, columnspan=2, sticky="w", pady=4)
            ttk.Button(f, text="Save settings", command=self.save_settings).grid(row=3, column=0, sticky="w")

        def _build_gpu(self):
            f = self.gpu_tab
            f.columnconfigure(0, weight=1)
            f.rowconfigure(6, weight=1)
            ttk.Label(f, text="NVIDIA GPU acceleration (optional)", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
            ttk.Label(f, wraplength=820, justify="left",
                      text="Runs the separation models on your NVIDIA graphics card (RTX, or GTX 16 series and newer), "
                           "usually several times faster than the processor. It is a one-time download and only changes "
                           "how fast songs are processed. If anything goes wrong, StemExtractor falls back to the "
                           "processor by itself.").grid(row=1, column=0, sticky="w", pady=(4, 8))
            self.gpu_status = tk.StringVar(value="Checking your graphics card ...")
            ttk.Label(f, textvariable=self.gpu_status, wraplength=820, justify="left").grid(row=2, column=0, sticky="w", pady=4)
            self.use_gpu_var = tk.BooleanVar(value=self.cfg.use_gpu)
            ttk.Checkbutton(f, text="Use my NVIDIA GPU when it is available", variable=self.use_gpu_var,
                            command=self._save_gpu_pref).grid(row=3, column=0, sticky="w", pady=4)
            row = ttk.Frame(f)
            row.grid(row=4, column=0, sticky="w", pady=6)
            self.gpu_install_btn = ttk.Button(row, text=f"Download GPU support (about {gr.DOWNLOAD_GB:.0f} GB)", command=self.install_gpu, state="disabled")
            self.gpu_install_btn.pack(side="left")
            self.gpu_cancel_btn = ttk.Button(row, text="Cancel", command=lambda: self.gpu_cancel.set(), state="disabled")
            self.gpu_cancel_btn.pack(side="left", padx=4)
            self.gpu_check_btn = ttk.Button(row, text="Check again", command=self.check_gpu_again)
            self.gpu_check_btn.pack(side="left", padx=4)
            self.gpu_remove_btn = ttk.Button(row, text="Remove GPU support", command=self.remove_gpu, state="disabled")
            self.gpu_remove_btn.pack(side="left", padx=4)
            self.gpu_bar = ttk.Progressbar(f, mode="indeterminate")
            self.gpu_bar.grid(row=5, column=0, sticky="ew", pady=4)
            self.gpu_log = tk.Text(f, height=10, state="disabled", wrap="word")
            self.gpu_log.grid(row=6, column=0, sticky="nsew", pady=(4, 0))

        def _gpu_log(self, text):
            self.gpu_log.configure(state="normal")
            self.gpu_log.insert("end", text + "\n")
            self.gpu_log.see("end")
            self.gpu_log.configure(state="disabled")

        def _save_gpu_pref(self):
            self.cfg.use_gpu = self.use_gpu_var.get()
            ec.save_config(self.cfg)

        def _refresh_gpu_status(self):
            def job():
                try:
                    self.q.put(("gpu_status", gr.detect_nvidia(), gr.pack_status()))
                except Exception:                              # noqa: BLE001
                    logging.exception("gpu status")
            threading.Thread(target=job, daemon=True).start()

        def check_gpu_again(self):
            if self.gpu_busy:
                return
            self.gpu_status.set("Checking ...")

            def job():
                try:
                    if gr.pack_status()["installed"]:
                        gr.recheck_pack(lambda m: None)
                except Exception as exc:                       # noqa: BLE001
                    self.q.put(("gpu_log", f"Check failed: {exc}"))
                self.q.put(("gpu_status", gr.detect_nvidia(), gr.pack_status()))
            threading.Thread(target=job, daemon=True).start()

        def install_gpu(self):
            if self.gpu_busy:
                return
            if self.worker and self.worker.is_alive():
                messagebox.showinfo("StemExtractor", "Wait until the current separation has finished.")
                return
            if not messagebox.askyesno("Download GPU support",
                                       f"This downloads about {gr.DOWNLOAD_GB:.0f} GB (PyTorch with CUDA and helper libraries) "
                                       f"and needs about {gr.NEEDED_FREE_GB} GB of free disk space.\n\nContinue?"):
                return
            self.gpu_busy = True
            self.gpu_cancel.clear()
            self.gpu_install_btn.configure(state="disabled")
            self.gpu_remove_btn.configure(state="disabled")
            self.gpu_check_btn.configure(state="disabled")
            self.gpu_cancel_btn.configure(state="normal")
            self.gpu_bar.start(12)
            self.gpu_status.set("Downloading GPU support. You can keep this window open or minimized.")

            def job():
                try:
                    info = gr.install_pack(lambda m: self.q.put(("gpu_log", m)),
                                           lambda f, m: self.q.put(("gpu_stage", m)), self.gpu_cancel)
                    self.q.put(("gpu_done", info, None))
                except gr.Cancelled:
                    self.q.put(("gpu_done", None, "cancelled"))
                except Exception as exc:                       # noqa: BLE001
                    logging.exception("gpu install")
                    self.q.put(("gpu_done", None, str(exc)))
            threading.Thread(target=job, daemon=True).start()

        def remove_gpu(self):
            if self.gpu_busy or (self.worker and self.worker.is_alive()):
                messagebox.showinfo("StemExtractor", "Wait until the current work has finished.")
                return
            if not messagebox.askyesno("Remove GPU support", "Delete the downloaded GPU files? You can download them again later."):
                return
            try:
                gr.remove_pack()
                self._gpu_log("GPU support removed.")
            except Exception as exc:                           # noqa: BLE001
                messagebox.showerror("Remove GPU support", str(exc))
            self._refresh_gpu_status()

        def _apply_gpu_status(self, nv, st):
            text, can_install, can_remove = gr.describe(nv, st)
            self.gpu_status.set(text)
            idle = not self.gpu_busy
            self.gpu_install_btn.configure(state="normal" if (can_install and idle) else "disabled")
            self.gpu_remove_btn.configure(state="normal" if (can_remove and idle) else "disabled")
            self.gpu_check_btn.configure(state="normal" if idle else "disabled")

        def _build_about(self):
            f = self.about
            txt = tk.Text(f, wrap="word", height=20)
            txt.pack(fill="both", expand=True)
            lines = [f"StemExtractor {APP_VERSION}", "",
                     "Runs on your PC (CPU). Songs never leave your computer unless you turn on MVSEP cloud.",
                     "The first time you use a model it is downloaded once (about 50-400 MB) and then kept.",
                     "Separating a song on a CPU can take from under a minute (Fast) to 10+ minutes (Best quality).",
                     "With an NVIDIA graphics card, open the NVIDIA GPU tab to download GPU support and speed this up.", "",
                     "Architectures:"]
            for a, where, note in mr.ARCHITECTURE_NOTES:
                lines.append(f" - {a}: {where}. {note}")
            lines += ["", "Cloud-only MVSEP algorithms (not available offline):"]
            lines += [f" - {p.mvsep_name}" for p in mr.CLOUD_PRESETS]
            lines += ["", f"Models are stored in: {sp.models_dir()}", f"Log file: {ec.data_dir() / 'logs' / 'app.log'}",
                      "", "Built with audio-separator, UVR5/MDX-Net, Demucs, RoFormer models, FFmpeg."]
            txt.insert("1.0", "\n".join(lines))
            txt.configure(state="disabled")

        # -- presets -------------------------------------------------------
        def _fill_presets(self):
            self.cloud_on = self.mv_var.get() if hasattr(self, "mv_var") else self.cfg.mvsep_enabled
            # keep whatever is selected now (this also runs when the model list arrives or cloud is toggled)
            keep = None
            if getattr(self, "visible", None) and 0 <= self.preset_combo.current() < len(self.visible):
                keep = self.visible[self.preset_combo.current()].id
            keep = keep or self.cfg.last_preset
            try:
                keep_group = mr.get_preset(keep).group
            except KeyError:
                keep, keep_group = None, None
            cats = mr.groups(include_cloud=self.cloud_on)
            self.cat_combo["values"] = cats
            self.cat_var.set(keep_group if keep_group in cats else cats[0])
            self._fill_group(keep=keep)

        def _fill_group(self, first=False, keep=None):
            self.visible = mr.presets_in_group(self.cat_var.get(), include_cloud=self.cloud_on)
            self.preset_combo["values"] = [self._label(p) for p in self.visible]
            idx = 0
            if keep and not first:
                idx = next((i for i, p in enumerate(self.visible) if p.id == keep), 0)
            self.preset_combo.current(idx)
            self._on_preset()

        def _label(self, p):
            if p.is_local and self.catalog and p.model_file not in self.catalog:
                return p.label + "  [unavailable]"
            return p.label

        def current_preset(self):
            return self.visible[self.preset_combo.current()]

        def _on_preset(self):
            p = self.current_preset()
            self.preset_info.configure(text=f"{p.description}\nEngine: {p.architecture}  |  Speed: {p.speed}  |  Quality: {p.quality}")
            for w in self.stem_frame.winfo_children():
                w.destroy()
            self.stem_vars = {}
            saved = [x.lower() for x in self.cfg.selected_stems]
            # a saved choice that matches none of this preset's stems (different model) means "keep all"
            use_saved = bool(saved) and any(s.lower() in saved for s in p.stems)
            for i, s in enumerate(p.stems):
                v = tk.BooleanVar(value=(not use_saved) or s.lower() in saved)
                self.stem_vars[s] = v
                ttk.Checkbutton(self.stem_frame, text=s, variable=v).grid(row=i // 3, column=i % 3, sticky="w", padx=6)
            if hasattr(self, "sep_var"):
                self.sep_var.set(str(self.cfg.mvsep_sep_types.get(p.id, "")))

        def _load_catalog(self):
            try:
                s = sp.StemSeparator(ec.ExportConfig())
                files = s.catalog_files()
                s.close()
                self.q.put(("catalog", files))
            except Exception:                         # noqa: BLE001
                pass

        # -- files ---------------------------------------------------------
        def _add(self, paths):
            new = sp.collect_audio_files(list(paths))
            have = {os.path.normcase(p) for p in self.files}
            added = 0
            for p in new:
                if os.path.normcase(p) not in have:
                    self.files.append(p)
                    self.listbox.insert("end", p)
                    added += 1
            self.status.set(f"Added {added} file(s). {len(self.files)} in the list." if paths else "")
            if paths and not new:
                messagebox.showinfo("StemExtractor", "No audio files found there (mp3, wav, flac, m4a, ogg ...).")

        def _on_drop(self, event):
            self._add(self.tk.splitlist(event.data))

        def add_files(self):
            ps = filedialog.askopenfilenames(title="Choose songs", filetypes=[("Audio", " ".join("*" + e for e in sorted(sp.AUDIO_EXTS))), ("All files", "*.*")])
            if ps:
                self._add(ps)

        def add_folder(self):
            d = filedialog.askdirectory(title="Choose a folder of songs")
            if d:
                self._add([d])

        def remove_selected(self):
            for i in reversed(self.listbox.curselection()):
                self.listbox.delete(i)
                del self.files[i]

        def clear_files(self):
            self.listbox.delete(0, "end")
            self.files.clear()

        def pick_out(self):
            d = filedialog.askdirectory(title="Where should the stems be saved?", initialdir=self.out_var.get() or None)
            if d:
                self.out_var.set(d)

        def open_out(self):
            d = self.out_var.get()
            os.makedirs(d, exist_ok=True)
            if os.name == "nt":
                os.startfile(d)                       # noqa: S606
            else:
                import subprocess
                subprocess.Popen(["xdg-open", d])

        # -- settings ------------------------------------------------------
        def save_settings(self):
            self._collect()
            try:
                self.cfg.validate()
            except ValueError as exc:
                messagebox.showerror("Settings", str(exc))
                return
            ec.save_config(self.cfg)
            self._fill_presets()
            messagebox.showinfo("Settings", "Saved.")

        def _collect(self):
            self.cfg.format_name = self.fmt_var.get()
            self.cfg.output_dir = self.out_var.get().strip()
            self.cfg.name_template = self.tpl_var.get().strip() or ec.DEFAULT_TEMPLATE
            self.cfg.subfolder_per_track = self.sub_var.get()
            self.cfg.mvsep_enabled = self.mv_var.get()
            self.cfg.mvsep_token = self.tok_var.get().strip()
            p = self.current_preset()
            if not p.is_local and self.sep_var.get().strip().isdigit():
                self.cfg.mvsep_sep_types[p.id] = int(self.sep_var.get())
            chosen = [s for s, v in self.stem_vars.items() if v.get()]
            self.cfg.selected_stems = [] if len(chosen) == len(self.stem_vars) else chosen
            self.cfg.last_preset = p.id
            self.cfg.use_gpu = self.use_gpu_var.get()

        # -- running -------------------------------------------------------
        def start(self):
            if not self.files:
                messagebox.showinfo("StemExtractor", "Add at least one song first.")
                return
            self._collect()
            if self.stem_vars and not any(v.get() for v in self.stem_vars.values()):
                messagebox.showinfo("StemExtractor", "Tick at least one stem to keep.")
                return
            try:
                self.cfg.validate()
            except ValueError as exc:
                messagebox.showerror("Settings", str(exc))
                return
            p = self.current_preset()
            if p.is_local and self.catalog and p.model_file not in self.catalog:
                messagebox.showerror("StemExtractor", "That model is not in the download list of this version. Pick another preset.")
                return
            ec.save_config(self.cfg)
            self.cancel.clear()
            self.start_btn.configure(state="disabled")
            self.cancel_btn.configure(state="normal")
            self.bar["value"] = 0
            self.worker = threading.Thread(target=self._work, args=(list(self.files), p), daemon=True)
            self.worker.start()

        def stop(self):
            self.cancel.set()
            self.status.set("Stopping after the current song ...")

        def _work(self, files, preset):
            ok, failed, outputs = 0, [], []
            s = None
            try:
                total = len(files)
                for i, f in enumerate(files):
                    if self.cancel.is_set():
                        break
                    base = i / total

                    def prog(frac, msg, base=base, total=total):
                        self.q.put(("progress", base + frac / total, msg))
                    if s is None:
                        s = sp.StemSeparator(self.cfg, progress=prog, cancel=self.cancel)
                    s.progress = prog
                    self.q.put(("log", f"[{i + 1}/{total}] {os.path.basename(f)}"))
                    try:
                        outs = s.process_file(f, preset)
                        outputs += outs
                        ok += 1
                        self.q.put(("log", f"    saved {len(outs)} stem(s) - {s.last_device}"))
                    except sp.Cancelled:
                        break
                    except Exception as exc:          # noqa: BLE001
                        logging.exception("separation failed")
                        failed.append((f, str(exc)))
                        self.q.put(("log", f"    FAILED: {exc}"))
            finally:
                if s is not None:
                    s.close()
                self.q.put(("done", ok, failed, len(files)))

        def _poll(self):
            try:
                while True:
                    m = self.q.get_nowait()
                    if m[0] == "progress":
                        self.bar["value"] = int(m[1] * 1000)
                        self.status.set(m[2])
                    elif m[0] == "log":
                        self._log(m[1])
                    elif m[0] == "catalog":
                        self.catalog = m[1]
                        if self.catalog:
                            self._fill_presets()
                    elif m[0] == "gpu_status":
                        self._apply_gpu_status(m[1], m[2])
                    elif m[0] == "gpu_log":
                        self._gpu_log(m[1])
                    elif m[0] == "gpu_stage":
                        self.gpu_status.set(m[1])
                        self._gpu_log("== " + m[1])
                    elif m[0] == "gpu_done":
                        self.gpu_busy = False
                        self.gpu_bar.stop()
                        self.gpu_cancel_btn.configure(state="disabled")
                        _, info, err = m
                        if err == "cancelled":
                            self._gpu_log("Download cancelled. Nothing was kept.")
                        elif err:
                            self._gpu_log("FAILED: " + err)
                            messagebox.showerror("GPU support", err)
                        elif info.get("cuda_available"):
                            messagebox.showinfo("GPU support", f"GPU support is ready: {info.get('device')}.")
                        else:
                            messagebox.showwarning("GPU support", "Installed, but the card cannot be used yet: "
                                                   f"{info.get('cuda_error') or 'unknown reason'}\n\nStemExtractor will keep using the processor.")
                        self._refresh_gpu_status()
                    elif m[0] == "done":
                        _, ok, failed, total = m
                        self.start_btn.configure(state="normal")
                        self.cancel_btn.configure(state="disabled")
                        self.bar["value"] = 1000 if ok == total else self.bar["value"]
                        self.status.set(f"Finished: {ok} of {total} song(s) done" + (f", {len(failed)} failed." if failed else "."))
                        if failed:
                            messagebox.showwarning("Some songs failed", "\n\n".join(f"{os.path.basename(a)}: {b}" for a, b in failed[:5]))
                        elif ok:
                            if messagebox.askyesno("Done", f"All {ok} song(s) finished.\nOpen the output folder?"):
                                self.open_out()
            except queue.Empty:
                pass
            self.after(100, self._poll)

        def _log(self, text):
            self.log.configure(state="normal")
            self.log.insert("end", text + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")

    App().mainloop()
    return 0


def main() -> int:
    if "--worker-serve" in sys.argv:
        return gr.worker_serve()
    if "--gpu-check" in sys.argv:
        return run_gpu_check()
    if "--install-gpu" in sys.argv:
        return run_install_gpu()
    if "--remove-gpu" in sys.argv:
        return run_remove_gpu()
    if "--selftest" in sys.argv:
        return run_selftest()
    if "--separate" in sys.argv:
        return run_cli_separate()
    if "--version" in sys.argv:
        _write_result({"version": APP_VERSION})
        return 0
    return run_gui()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:                                 # noqa: BLE001
        logging.exception("fatal")
        raise
