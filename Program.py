# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 28/12/2569 BE (28 December 2026 CE)
# 2. File     : Program.py
# 3. Version  : 6.4
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project
# 5. Location : Program.py (Project Root Directory)
# 6. Changes  :
#    - v4.5: Enhanced Async Process Guard, Smart Batch Resume & Gradio 4/5 Compatibility.
#    - v4.7: Enforced 6-field header, wired SubprocessManager (register/unregister + Windows
#            taskkill tree) into training subprocesses, replaced legacy Gradio 3 update dicts
#            with gr.update(), added Windows UTF-8/DLL & safe fairseq guards, added _sanitize_path
#            across inference/UVR5/training/ONNX, and aligned UI font/version to standards.
#    - v4.8: Fixed SyntaxWarning (\p escape), integrated SessionBackupManager (auto-save/restore
#            in logs/session_backups), BackgroundJobManager (persistent detached jobs + reconnect),
#            added OpenUtau Voicebank Maker tab (\For OpenUtau VB Making\A Voicebank File,
#            strict Render vs VB folder separation, mandatory oto.ini carry-over), and
#            configured all-day Gradio queue keep-alive.
#    - v6.0: Decoupled Web UI & Data I/O from backend server via staff.py (StaffHub):
#            reuses persistent config/vc/session_mgr/job_mgr/subproc_mgr from staff.get_hub()
#            so live Hot-Reload of Program.py works mid-session without restarting the server
#            or losing VRAM models/jobs; wrapped Gradio layout in build_ui(hub=None) with
#            Staff Backend Control & DiffSinger AI (:20320) Dual-Server companion bar;
#            guarded launch block under if __name__ == "__main__".
#    - v6.1: Enforced AGENTS.md §21 (atomic FAISS <model_name>.index in assets/indices/ only),
#            added 3-Slot Ordered Batch Render Queue (Queue #1 top priority -> #2 -> #3 with
#            numbered headers, clear divider lines, and per-slot model/index pre-selection),
#            added immediate oto.ini export during rendering, restored single-instance training
#            locks + graceful save-and-stop (.stop_training) + vc_single_safe model auto-reload,
#            and auto-refreshed all model/index dropdowns after training/index/stop.
#    - v6.2: Upgraded all WebUI black console boxes (delta-console-box) across every tab
#            with full end-to-end [STP]/[INF]/[PRG]/[OK ]/[WRN]/[ERR] lifecycle & diagnostic
#            reporting via PoliteLogger.web_event (zero CMD spam for UI/model selection);
#            added 1.5s TTL cache on scan_rvc_assets(), sub-second (<1s) instant-yield
#            generators for Single/UVR5/ModelLoader/CKPT/ONNX, queue=False on all lightweight
#            controls, and aligned standalone queue (concurrency=12, status_update_rate=0.1).
#    - v6.3: Added immediate companion file transfer for oto.ini, .ds, and .csv during render;
#            upgraded RVC ONNX Export into 2 modes (1. Standard ONNX, 2. DiffSinger AI Variance
#            ONNX + <singer_name>.emb + full dsconfig.yaml); added Acoustic Model (.ckpt) ->
#            (.pth) converter in CKPT Processing tab with auto dropdown refresh.
# ==============================================================================

import argparse
import asyncio
import atexit
import gc
import importlib
import json
import logging
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from collections import deque
from random import shuffle
from subprocess import Popen
from time import sleep
from typing import List

warnings.filterwarnings("ignore")

# บังคับการเข้ารหัส UTF-8 สำหรับ Console บน Windows ป้องกัน UnicodeEncodeError
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _install_windows_asyncio_guard() -> None:
    """ป้องกัน ConnectionResetError [WinError 10054] จาก _ProactorBasePipeTransport บน Windows เมื่อเบราว์เซอร์ตัดการเชื่อมต่อ"""
    if sys.platform != "win32":
        return
    try:
        if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass
    try:
        from asyncio import proactor_events

        _transport_cls = getattr(proactor_events, "_ProactorBasePipeTransport", None)
        if _transport_cls is not None and not getattr(_transport_cls, "_delta_10054_guarded", False):
            _orig_call_lost = _transport_cls._call_connection_lost

            def _safe_call_connection_lost(self, exc):
                try:
                    return _orig_call_lost(self, exc)
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                    return None
                except OSError as os_err:
                    if getattr(os_err, "winerror", None) in (10053, 10054, 10038):
                        return None
                    raise

            _transport_cls._call_connection_lost = _safe_call_connection_lost
            _transport_cls._delta_10054_guarded = True
    except Exception:
        pass


_install_windows_asyncio_guard()

# 1. Environment & Path Setup
now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)
if now_dir not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = now_dir + os.pathsep + os.environ.get("PATH", "")

# ลงทะเบียน DLL Search Directories สำหรับ Embedded Python บน Windows
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for _dll_rel in ("", "runtime", os.path.join("runtime", "Library", "bin")):
        _dll_dir = os.path.join(now_dir, _dll_rel) if _dll_rel else now_dir
        if os.path.isdir(_dll_dir):
            try:
                os.add_dll_directory(_dll_dir)
            except Exception:
                pass

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,0.0.0.0,::1"

import faiss
import gradio as gr
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

try:
    from dotenv import load_dotenv
except ImportError as _dotenv_err:
    logging.warning(
        f"[WRN] python-dotenv is not installed ({_dotenv_err}). "
        "Suggested action: run Install-File.bat or Install_Missing_Tools.bat. "
        "Using built-in .env fallback."
    )

    def load_dotenv(dotenv_path=None, **_kwargs):
        """Lightweight fallback .env loader when python-dotenv is unavailable."""
        if not dotenv_path or not os.path.isfile(dotenv_path):
            return False
        try:
            with open(dotenv_path, "r", encoding="utf-8") as _env_file:
                for _raw_line in _env_file:
                    _line = _raw_line.strip()
                    if not _line or _line.startswith("#") or "=" not in _line:
                        continue
                    _key, _val = _line.split("=", 1)
                    _key = _key.strip()
                    if _key.startswith("export "):
                        _key = _key[7:].strip()
                    _val = _val.strip().strip('"').strip("'")
                    if _key:
                        os.environ.setdefault(_key, _val)
            return True
        except OSError as _read_err:
            logging.warning(f"[WRN] Failed to read .env file '{dotenv_path}': {_read_err}")
            return False

try:
    import fairseq
except Exception as _fairseq_err:
    fairseq = None
    logging.warning(f"[WRN] fairseq import warning during startup: {_fairseq_err}")

load_dotenv(os.path.join(now_dir, ".env"))

DEFAULT_WEIGHT_ROOT = os.path.join(now_dir, "assets", "weights")
DEFAULT_INDEX_ROOT = os.path.join(now_dir, "assets", "indices")
DEFAULT_UVR5_ROOT = os.path.join(now_dir, "assets", "uvr5_weights")
DEFAULT_RMVPE_ROOT = os.path.join(now_dir, "assets", "rmvpe")

os.environ.setdefault("weight_root", DEFAULT_WEIGHT_ROOT)
os.environ["index_root"] = DEFAULT_INDEX_ROOT
os.environ.setdefault("weight_uvr5_root", DEFAULT_UVR5_ROOT)
os.environ.setdefault("rmvpe_root", DEFAULT_RMVPE_ROOT)


def _sanitize_path(raw_path: str) -> str:
    """ล้างเครื่องหมายคำพูดและช่องว่างส่วนเกินออกจากเส้นทางไฟล์ Windows (Copy as path Safe)"""
    if not raw_path or not isinstance(raw_path, str):
        return ""
    cleaned = raw_path.strip().strip('"').strip("'").strip()
    if len(cleaned) > 3 and cleaned.endswith(("\\", "/")):
        cleaned = cleaned.rstrip("\\/")
    return cleaned


def _parse_cli_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--pycmd", type=str, default=None)
    parser.add_argument("--colab", action="store_true", default=False)
    parser.add_argument("--noparallel", action="store_true", default=False)
    args, _ = parser.parse_known_args()
    return args


cli_args = _parse_cli_args()
BUNDLED_PYTHON = os.path.join(now_dir, "runtime", "python.exe")
PYTHON_EXE = (
    _sanitize_path(cli_args.pycmd)
    if cli_args.pycmd
    else (BUNDLED_PYTHON if os.path.exists(BUNDLED_PYTHON) else sys.executable)
)

from configs.config import Config
from i18n.i18n import I18nAuto
import infer.lib.train.process_ckpt as _process_ckpt_mod
if not hasattr(_process_ckpt_mod, "convert_acoustic_ckpt_to_pth"):
    importlib.reload(_process_ckpt_mod)
from infer.lib.train.process_ckpt import (
    change_info,
    convert_acoustic_ckpt_to_pth,
    extract_small_model,
    merge,
    show_info,
)
from infer.modules.openutau_vb_maker import (
    DEFAULT_VB_SOURCE_REL,
    resolve_vb_source_dir,
    run_openutau_vb_pipeline,
    scan_voicebank_source,
)
from infer.modules.session_manager import BackgroundJobManager, SessionBackupManager
from infer.modules.uvr5.modules import uvr
from infer.modules.vc.modules import VC, export_oto_companions
from infer.modules.vc.utils import get_index_path_from_model
from utils import PoliteLogger
if not hasattr(PoliteLogger, "web_event"):
    import utils as _utils_mod
    importlib.reload(_utils_mod)
    from utils import PoliteLogger

try:
    from fairseq.data.dictionary import Dictionary
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([Dictionary])
except Exception as e:
    logging.warning(f"[INF] Could not register safe globals for fairseq: {e}")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)
for lib in ["numba", "httpx", "gradio", "fairseq"]:
    logging.getLogger(lib).setLevel(logging.ERROR)
logger = logging.getLogger("DELTA_RVC_WEBUI")
torch.manual_seed(114514)

if torch.cuda.is_available():
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("[INF] CUDA TF32 and cuDNN benchmark enabled.")
    except Exception as e:
        logger.warning(f"[WRN] CUDA flags failed: {e}")
else:
    cpu_threads = max(1, min(4, os.cpu_count() or 2))
    torch.set_num_threads(cpu_threads)

# เชื่อมต่อกับ StaffHub กลาง (staff.py) หากเปิดผ่านระบบเซิร์ฟเวอร์แยก เพื่อให้ Hot-Reload ได้โดยไม่สูญเสียโมเดลและงานพื้นหลัง
_staff_hub = None
try:
    import staff as _staff_mod
    _staff_hub = _staff_mod.get_hub()
except Exception:
    _staff_hub = None

tmp = os.path.join(now_dir, "TEMP")
if _staff_hub is None:
    shutil.rmtree(tmp, ignore_errors=True)
for d in [tmp, DEFAULT_INDEX_ROOT, DEFAULT_WEIGHT_ROOT, DEFAULT_UVR5_ROOT, DEFAULT_RMVPE_ROOT]:
    os.makedirs(d, exist_ok=True)
os.environ["TEMP"] = tmp

if _staff_hub is not None and getattr(_staff_hub, "initialized", False):
    config = _staff_hub.config
    vc = _staff_hub.vc
    session_mgr = _staff_hub.session_mgr
    job_mgr = _staff_hub.job_mgr
    i18n = _staff_hub.i18n
    logger.info("[INF] Program.py (v6.0) attached to persistent StaffHub backend (Hot-Reload Safe).")
else:
    config = Config()
    if cli_args.port is not None:
        config.listen_port = cli_args.port
    if cli_args.colab:
        config.iscolab = True
    if cli_args.noparallel:
        config.noparallel = True

    vc = VC(config)
    session_mgr = SessionBackupManager(now_dir)
    job_mgr = BackgroundJobManager(now_dir)

    if config.dml is True and fairseq is not None:
        def forward_dml(ctx, x, scale):
            ctx.scale = scale
            return x.clone().detach()
        fairseq.modules.grad_multiply.GradMultiply.forward = forward_dml

    i18n = I18nAuto()

weight_root = os.getenv("weight_root") or DEFAULT_WEIGHT_ROOT
weight_uvr5_root = os.getenv("weight_uvr5_root") or DEFAULT_UVR5_ROOT
index_root = DEFAULT_INDEX_ROOT


# ==============================================================================
# Helper Classes & Functions
# ==============================================================================
class SubprocessManager:
    """จัดการ Subprocess ป้องกัน Orphaned Processes และ Deadlocks"""
    def __init__(self):
        self.procs: List[Popen] = []
        self._lock = threading.Lock()

    def register(self, p: Popen) -> Popen:
        with self._lock:
            self.procs.append(p)
        return p

    def unregister(self, p: Popen):
        with self._lock:
            if p in self.procs:
                self.procs.remove(p)

    def terminate_all(self):
        with self._lock:
            active_procs = list(self.procs)
            self.procs.clear()
        for p in active_procs:
            if p.poll() is None:
                try:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                            capture_output=True,
                            check=False,
                        )
                    else:
                        p.terminate()
                        sleep(0.2)
                        if p.poll() is None:
                            p.kill()
                except Exception:
                    pass


if _staff_hub is not None and getattr(_staff_hub, "subproc_mgr", None) is not None:
    subproc_mgr = _staff_hub.subproc_mgr
else:
    subproc_mgr = SubprocessManager()
    atexit.register(subproc_mgr.terminate_all)


_ASSET_SCAN_CACHE = {"ts": 0.0, "data": ([], [], [])}
_ASSET_SCAN_TTL_SEC = 1.5


def scan_rvc_assets(force: bool = False):
    now_ts = time.monotonic()
    if not force and (now_ts - _ASSET_SCAN_CACHE["ts"]) < _ASSET_SCAN_TTL_SEC:
        return _ASSET_SCAN_CACHE["data"]
    model_names = (
        [e.name for e in os.scandir(weight_root) if e.is_file() and e.name.endswith(".pth")]
        if os.path.exists(weight_root) else []
    )
    found_indexes = []
    # AGENTS.md §21: สแกนไฟล์ดัชนี .index เฉพาะใน assets/indices/ เท่านั้น (ไม่สแกน logs/)
    if os.path.exists(DEFAULT_INDEX_ROOT):
        for root, _, files in os.walk(DEFAULT_INDEX_ROOT, topdown=False):
            for name in files:
                if name.endswith(".index") and not name.startswith("trained_IVF") and "trained" not in name:
                    found_indexes.append(os.path.join(root, name).replace("\\", "/"))
    uvr_models = (
        [e.name[:-4] if e.name.lower().endswith(".pth") else e.name for e in os.scandir(weight_uvr5_root)
         if e.is_file() and (e.name.lower().endswith(".pth") or e.name.lower().endswith(".onnx"))]
        if os.path.exists(weight_uvr5_root) else []
    )
    result = (sorted(model_names), sorted(found_indexes), sorted(uvr_models))
    _ASSET_SCAN_CACHE["ts"] = now_ts
    _ASSET_SCAN_CACHE["data"] = result
    return result


names, index_paths, uvr5_names = scan_rvc_assets(force=True)


def _tail_log_file(log_path: str, max_lines: int = 120) -> str:
    if not log_path or not os.path.exists(log_path):
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            return "".join(deque(f, maxlen=max_lines))
    except Exception as e:
        return f"⚠️ [WRN] ไม่สามารถอ่านไฟล์ Log ได้: {e}"


def clear_vram():
    t0 = time.perf_counter()
    try:
        if hasattr(vc, "_release_loaded_model"):
            vc._release_loaded_model(release_hubert=True)
        else:
            for attr in ("net_g", "cpt", "pipeline", "hubert_model"):
                if hasattr(vc, attr) and getattr(vc, attr) is not None:
                    setattr(vc, attr, None)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        elapsed = time.perf_counter() - t0
        msg = PoliteLogger.web_event(
            "SUCCESS",
            f"คืนค่าหน่วยความจำ VRAM และ RAM เรียบร้อยแล้ว ({elapsed:.2f} วินาที)",
            "VRAM & RAM cache released cleanly.",
            context="Memory Manager",
            step="1/1",
        )
        return gr.update(value=msg, visible=True)
    except Exception as e:
        msg = PoliteLogger.web_event(
            "WARNING",
            "คืนค่าหน่วยความจำ VRAM ไม่สมบูรณ์",
            "Partial VRAM release",
            context="Memory Manager",
            exc=e,
            cause="หน่วยความจำบางส่วนอาจยังถูกใช้งานโดยงานที่กำลังประมวลผล",
            action="รอให้งานเรนเดอร์หรือเทรนเสร็จก่อน แล้วกดปุ่มคืนค่า VRAM อีกครั้ง",
        )
        return gr.update(value=msg, visible=True)


def vc_single_safe(
    model_name,
    spk_id,
    input_audio_path,
    single_opt_dir,
    vc_transform,
    f0_file,
    f0method,
    file_index,
    file_index2,
    index_rate,
    filter_radius,
    resample_sr,
    rms_mix_rate,
    protect,
):
    """ห่อหุ้ม vc.vc_single แบบ Instant-Yield Generator (<1s): รายงานสถานะครบทุกขั้นตอนบนกล่องดำ WebUI"""
    t_start = time.perf_counter()
    clean_audio = _sanitize_path(input_audio_path)
    clean_opt_dir = _sanitize_path(single_opt_dir)
    clean_idx1 = _sanitize_path(file_index)
    clean_idx2 = _sanitize_path(file_index2) if isinstance(file_index2, str) else file_index2

    logs = [
        PoliteLogger.web_event(
            "STEP",
            f"เริ่มตรวจสอบไฟล์เสียงและเตรียมโมเดล ({model_name or 'ไม่ได้เลือก'})...",
            "Validating audio input & preparing model",
            context="Single Render",
            step="1/3",
        )
    ]
    yield "\n".join(logs), None

    session_mgr.save_fields({
        "input_audio0": clean_audio,
        "single_opt_dir0": clean_opt_dir,
        "vc_transform0": vc_transform,
        "f0method0": f0method,
        "file_index1": clean_idx1,
        "index_rate1": index_rate,
        "filter_radius0": filter_radius,
        "resample_sr0": resample_sr,
        "rms_mix_rate0": rms_mix_rate,
        "protect0": protect,
    })

    if not clean_audio:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "ยังไม่ได้ระบุเส้นทางไฟล์เสียงต้นฉบับ",
                "Missing source audio path",
                context="Single Render",
                cause="ช่องเส้นทางไฟล์เสียงต้นฉบับว่างเปล่า",
                action="กรุณาวางพาธไฟล์ .wav/.flac/.mp3 ในช่อง 'เส้นทางไฟล์เสียงต้นฉบับ' แล้วลองใหม่",
            )
        )
        yield "\n".join(logs), None
        return
    if not os.path.isfile(clean_audio):
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                f"ไม่พบไฟล์เสียงต้นฉบับที่ระบุ: {clean_audio}",
                "Source audio file not found",
                context="Single Render",
                cause="พาธไฟล์ไม่ถูกต้อง ไฟล์ถูกย้าย หรือมีอักขระพิเศษ",
                action="ตรวจสอบว่าไฟล์มีอยู่จริงและลองวางพาธใหม่อีกครั้ง",
            )
        )
        yield "\n".join(logs), None
        return
    if clean_idx1 and not os.path.isfile(clean_idx1):
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                f"ไม่พบไฟล์ดัชนี (.index) ที่ระบุ: {clean_idx1}",
                "Custom index file not found",
                context="Single Render",
                cause="พาธไฟล์ดัชนีระบุเองไม่ถูกต้อง",
                action="ลบช่องระบุเองเพื่อใช้ดัชนีอัตโนมัติ หรือเลือกไฟล์ .index ที่มีอยู่จริงใน assets/indices/",
            )
        )
        yield "\n".join(logs), None
        return

    if hasattr(vc, "ensure_model_loaded"):
        if not vc.ensure_model_loaded(model_name):
            logs.append(
                PoliteLogger.web_event(
                    "ERROR",
                    f"ยังไม่ได้เลือกหรือโหลดโมเดลเสียงเป้าหมายไม่สำเร็จ ({model_name or 'ไม่ได้เลือกโมเดล'})",
                    "Voice model failed to load",
                    context="Single Render",
                    cause="ยังไม่ได้เลือกไฟล์ .pth หรือไฟล์โมเดลเสียหาย",
                    action="กรุณาเลือกโมเดล .pth จากเมนูด้านบน หรือกดปุ่มรีเฟรชรายการโมเดล",
                )
            )
            yield "\n".join(logs), None
            return
    elif getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
        if model_name:
            vc.get_vc(model_name)
        if getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
            logs.append(
                PoliteLogger.web_event(
                    "ERROR",
                    f"โหลดโมเดลเสียงเป้าหมายไม่สำเร็จ: {model_name}",
                    "Voice model failed to load",
                    context="Single Render",
                    cause="โมเดลไม่พร้อมใช้งานในหน่วยความจำ",
                    action="เลือกโมเดลใหม่หรือกดคืนค่า VRAM แล้วลองอีกครั้ง",
                )
            )
            yield "\n".join(logs), None
            return

    logs.append(
        PoliteLogger.web_event(
            "PROGRESS",
            f"กำลังแปลงเสียง '{os.path.basename(clean_audio)}' (Pitch={vc_transform}, F0={f0method}, Index={index_rate})...",
            "Running RVC inference pipeline",
            context="Single Render",
            step="2/3",
        )
    )
    yield "\n".join(logs), None

    try:
        safe_spk = int(spk_id)
    except (TypeError, ValueError):
        safe_spk = 0
    try:
        info, audio_tuple = vc.vc_single(
            safe_spk,
            clean_audio,
            vc_transform,
            f0_file,
            f0method,
            clean_idx1,
            clean_idx2,
            index_rate,
            filter_radius,
            resample_sr,
            rms_mix_rate,
            protect,
        )
        if audio_tuple is not None and clean_opt_dir:
            try:
                import soundfile as _sf

                os.makedirs(clean_opt_dir, exist_ok=True)
                out_sr, out_wav = audio_tuple
                out_wav_path = os.path.join(
                    clean_opt_dir,
                    f"{os.path.splitext(os.path.basename(clean_audio))[0]}.wav",
                )
                _sf.write(out_wav_path, out_wav, out_sr)
                oto_files = export_oto_companions(clean_audio, clean_opt_dir)
                oto_note = (
                    f" | 📄 ส่งออกไฟล์ประกอบ ({', '.join(os.path.basename(p) for p in oto_files)}) เรียบร้อยแล้ว"
                    if oto_files
                    else ""
                )
                info = f"{info}\n💾 บันทึกไฟล์ส่งออกทันที: {out_wav_path}{oto_note}"
            except Exception as save_exc:
                info = f"{info}\n" + PoliteLogger.web_event(
                    "WARNING",
                    "บันทึกไฟล์ส่งออก/oto.ini ไม่สมบูรณ์",
                    context="Single Render",
                    exc=save_exc,
                    cause="ไม่สามารถเขียนไฟล์ไปยังโฟลเดอร์ปลายทางได้",
                    action="ตรวจสอบสิทธิ์เขียนไฟล์และพื้นที่ว่างของโฟลเดอร์ส่งออก",
                )
        elapsed = time.perf_counter() - t_start
        if audio_tuple is not None:
            logs.append(
                PoliteLogger.web_event(
                    "SUCCESS",
                    f"แปลงเสียงเสร็จสมบูรณ์ ({elapsed:.2f} วินาที)",
                    "Single inference completed",
                    context="Single Render",
                    step="3/3",
                )
            )
        if info:
            logs.append(str(info))
        yield "\n".join(logs), audio_tuple
    except Exception as e:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "เกิดข้อผิดพลาดระหว่างแปลงเสียงไฟล์เดี่ยว",
                "Single inference error",
                context="Single Render",
                exc=e,
                include_code=True,
                cause="โมเดล ไฟล์เสียง หรือหน่วยความจำ VRAM/RAM มีปัญหาขณะคำนวณ",
                action="กดปุ่มคืนค่า VRAM ตรวจสอบความสมบูรณ์ของไฟล์เสียง หรือสลับอัลกอริทึม F0",
            )
        )
        yield "\n".join(logs), None
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def uvr_safe(model_name, inp_root, save_root_vocal, paths, save_root_ins, agg, format0):
    """ห่อหุ้ม uvr แบบ Instant-Yield (<1s): รายงานสถานะครบทุกขั้นตอนบนกล่องดำ WebUI พร้อมดักจับปัญหา"""
    t_start = time.perf_counter()
    clean_inp = _sanitize_path(inp_root)
    logs = [
        PoliteLogger.web_event(
            "STEP",
            f"เตรียมเริ่มแยกเสียงด้วยโมเดล UVR5: {model_name or 'ไม่ได้เลือก'}...",
            "Preparing UVR5 separation",
            context="UVR5",
            step="1/3",
        )
    ]
    yield "\n".join(logs)

    if not model_name:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "กรุณาเลือกโมเดล UVR5 ก่อนเริ่มการแยกเสียง",
                "UVR5 model not selected",
                context="UVR5",
                cause="ยังไม่ได้เลือกโมเดลในช่องเลือกโมเดล",
                action="เลือกโมเดลจากรายการ เช่น HP2 / HP5 / VR / MDX แล้วกดเริ่มใหม่",
            )
        )
        yield "\n".join(logs)
        return
    if not clean_inp and not paths:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "กรุณาระบุโฟลเดอร์เสียงต้นฉบับ หรืออัปโหลดไฟล์เสียง",
                "Missing audio input for UVR5",
                context="UVR5",
                cause="ไม่ได้กรอกโฟลเดอร์ต้นฉบับและไม่ได้อัปโหลดไฟล์เสียง",
                action="ระบุพาธโฟลเดอร์หรืออัปโหลดไฟล์เสียงอย่างน้อย 1 ไฟล์",
            )
        )
        yield "\n".join(logs)
        return
    clean_vocal = _sanitize_path(save_root_vocal) or "opt"
    clean_ins = _sanitize_path(save_root_ins) or "opt"
    session_mgr.save_fields({
        "dir_wav_input": clean_inp,
        "opt_vocal_root": clean_vocal,
        "opt_ins_root": clean_ins,
        "format0": format0,
    })
    logs.append(
        PoliteLogger.web_event(
            "PROGRESS",
            f"กำลังประมวลผลแยกเสียง (รูปแบบ: {format0} | เสียงร้อง -> {clean_vocal} | ดนตรี -> {clean_ins})...",
            "Running UVR5 separation",
            context="UVR5",
            step="2/3",
        )
    )
    yield "\n".join(logs)
    try:
        last_msg = ""
        for chunk in uvr(model_name, clean_inp, clean_vocal, paths, clean_ins, agg, format0):
            last_msg = str(chunk)
            yield "\n".join(logs) + "\n" + last_msg
        elapsed = time.perf_counter() - t_start
        done_msg = PoliteLogger.web_event(
            "SUCCESS",
            f"แยกเสียง UVR5 เสร็จสมบูรณ์ ({elapsed:.2f} วินาที)",
            "UVR5 separation finished",
            context="UVR5",
            step="3/3",
        )
        yield ("\n".join(logs) + "\n" + last_msg + "\n" + done_msg).strip()
    except Exception as e:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "เกิดข้อผิดพลาดระหว่างแยกเสียง UVR5",
                "UVR5 separation error",
                context="UVR5",
                exc=e,
                include_code=True,
                cause="โมเดล UVR5 ไฟล์เสียงต้นฉบับ หรือหน่วยความจำมีปัญหา",
                action="ตรวจสอบไฟล์เสียงต้นฉบับ กดคืนค่า VRAM หรือสลับโมเดล UVR5 แล้วลองใหม่",
            )
        )
        yield "\n".join(logs)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _normalize_rendered_filenames(target_folder: str):
    if not target_folder or not os.path.exists(target_folder):
        return
    valid_exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    for entry in os.scandir(target_folder):
        if not entry.is_file():
            continue
        file = entry.name
        full_old = entry.path
        ext = os.path.splitext(file)[1].lower()
        if ext in valid_exts:
            stem = file[:-len(ext)]
            if stem.lower().endswith(ext):
                clean_stem_name = stem[:-len(ext)]
                candidate = os.path.join(target_folder, f"{clean_stem_name}{ext}")
                counter = 1
                while os.path.exists(candidate) and candidate != full_old:
                    candidate = os.path.join(target_folder, f"{clean_stem_name}_{counter}{ext}")
                    counter += 1
                if full_old != candidate:
                    try:
                        os.rename(full_old, candidate)
                    except OSError:
                        pass


_batch_render_lock = threading.Lock()


def batch_render_tracker(
    model_name, spk_id, dir_input, opt_input, inputs, vc_transform,
    f0method, file_index, file_index2, index_rate, filter_radius,
    resample_sr, rms_mix_rate, protect, format1,
):
    if not model_name:
        yield PoliteLogger.input_error("missing_value", "โมเดลเสียงเป้าหมาย (.pth)")
        return

    clean_dir_input = _sanitize_path(dir_input)
    clean_opt_input = _sanitize_path(opt_input)
    clean_idx1 = _sanitize_path(file_index)
    clean_idx2 = _sanitize_path(file_index2) if isinstance(file_index2, str) else file_index2

    session_mgr.save_fields({
        "dir_input": clean_dir_input,
        "opt_input": clean_opt_input,
        "vc_transform1": vc_transform,
        "f0method1": f0method,
        "file_index3": clean_idx1,
        "index_rate2": index_rate,
        "filter_radius1": filter_radius,
        "resample_sr1": resample_sr,
        "rms_mix_rate1": rms_mix_rate,
        "protect1": protect,
        "format1": format1,
    })

    if not clean_dir_input and not inputs:
        yield PoliteLogger.input_error("missing_input", "โฟลเดอร์ต้นฉบับ")
        return
    if clean_dir_input and not os.path.isdir(clean_dir_input):
        yield PoliteLogger.input_error(
            "invalid_input_reason", reason="ไม่พบโฟลเดอร์ต้นฉบับที่ระบุ"
        )
        return
    if not clean_opt_input:
        yield PoliteLogger.input_error("missing_output", "โฟลเดอร์ส่งออก")
        return

    if not _batch_render_lock.acquire(blocking=False):
        yield PoliteLogger.queue_status("working")
        return

    try:
        try:
            safe_spk_id = int(spk_id) if spk_id else 0
        except (TypeError, ValueError):
            safe_spk_id = 0
        if clean_opt_input:
            os.makedirs(clean_opt_input, exist_ok=True)
        if hasattr(vc, "ensure_model_loaded"):
            if not vc.ensure_model_loaded(model_name):
                yield f"❌ [ERR] โหลดโมเดลเสียงเป้าหมายไม่สำเร็จ: {model_name}"
                return
        else:
            if getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
                vc.get_vc(model_name)
            if getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
                yield f"❌ [ERR] โหลดโมเดลเสียงเป้าหมายไม่สำเร็จ: {model_name}"
                return

        generator = vc.vc_multi(
            safe_spk_id, clean_dir_input, clean_opt_input, inputs, vc_transform,
            f0method, clean_idx1, clean_idx2, index_rate, filter_radius,
            resample_sr, rms_mix_rate, protect, format1,
        )
        log_history = deque(maxlen=30)
        file_counter = 0
        prev_window = []

        yield PoliteLogger.render_start()
        for log in generator:
            lines = [ln for ln in str(log).splitlines() if ln.strip()]
            overlap = 0
            if prev_window:
                max_ov = min(len(prev_window), len(lines))
                for k in range(max_ov, 0, -1):
                    if prev_window[-k:] == lines[:k]:
                        overlap = k
                        break
            new_lines = lines[overlap:]
            prev_window = lines

            for ln in new_lines:
                if "->" in ln:
                    file_counter += 1
                    log_history.appendleft(f"🎙️ [{file_counter}] {ln.strip()}")
                else:
                    log_history.appendleft(ln.strip())

            yield "🟢 สถานะการเรนเดอร์แบบชุด (RVC Batch Render Tracker):\n" + "=" * 56 + "\n" + "\n".join(log_history)

        _normalize_rendered_filenames(clean_opt_input)
        log_history.appendleft(f"\n🎉 [INF] เรนเดอร์เสร็จสิ้นทั้งหมด {file_counter} ไฟล์")
        yield "🟢 สถานะการเรนเดอร์แบบชุด (RVC Batch Render Tracker):\n" + "=" * 56 + "\n" + "\n".join(log_history)

    except Exception as e:
        yield f"❌ [ERR] เกิดข้อผิดพลาดระหว่างการเรนเดอร์: {e}\n{traceback.format_exc()}"
    finally:
        _batch_render_lock.release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def start_batch_render_background(
    model_name, spk_id, dir_input, opt_input, vc_transform,
    f0method, file_index, file_index2, index_rate, filter_radius,
    resample_sr, rms_mix_rate, protect, format1,
):
    """รันงาน Batch Render แบบ Background Persistent (ปิดหน้าเว็บได้ งานยังคงเดินต่อจนจบ)"""
    clean_dir_input = _sanitize_path(dir_input)
    clean_opt_input = _sanitize_path(opt_input)
    clean_idx1 = _sanitize_path(file_index)
    clean_idx2 = _sanitize_path(file_index2) if isinstance(file_index2, str) else file_index2

    session_mgr.save_fields({
        "dir_input": clean_dir_input,
        "opt_input": clean_opt_input,
        "vc_transform1": vc_transform,
        "f0method1": f0method,
        "file_index3": clean_idx1,
        "index_rate2": index_rate,
        "filter_radius1": filter_radius,
        "resample_sr1": resample_sr,
        "rms_mix_rate1": rms_mix_rate,
        "protect1": protect,
        "format1": format1,
    })

    if not model_name:
        return "❌ [ERR] กรุณาเลือกโมเดลเสียงเป้าหมาย (.pth) ก่อนเริ่มงานพื้นหลัง"
    if not clean_dir_input or not os.path.isdir(clean_dir_input):
        return f"❌ [ERR] ไม่พบโฟลเดอร์ต้นฉบับ: {clean_dir_input}"

    def _bg_batch_worker(log_cb, cancel_event):
        if not _batch_render_lock.acquire(blocking=False):
            log_cb("⚠️ [WRN] มีงานเรนเดอร์กำลังทำงานอยู่แล้ว กรุณารอสักครู่")
            return
        try:
            _run_bg_batch_inner(log_cb, cancel_event)
        finally:
            _batch_render_lock.release()

    def _run_bg_batch_inner(log_cb, cancel_event):
        if clean_opt_input:
            os.makedirs(clean_opt_input, exist_ok=True)
        try:
            safe_spk = int(spk_id) if spk_id else 0
        except (TypeError, ValueError):
            safe_spk = 0
        if hasattr(vc, "ensure_model_loaded"):
            if not vc.ensure_model_loaded(model_name):
                log_cb(f"❌ [ERR] โหลดโมเดลเสียงเป้าหมายไม่สำเร็จ: {model_name}")
                return
        else:
            if getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
                vc.get_vc(model_name)
            if getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
                log_cb(f"❌ [ERR] โหลดโมเดลเสียงเป้าหมายไม่สำเร็จ: {model_name}")
                return
        gen = vc.vc_multi(
            safe_spk, clean_dir_input, clean_opt_input, None, vc_transform,
            f0method, clean_idx1, clean_idx2, index_rate, filter_radius,
            resample_sr, rms_mix_rate, protect, format1,
        )
        prev_window = []
        for log_msg in gen:
            if cancel_event.is_set():
                if hasattr(vc, "cancel_render"):
                    vc.cancel_render()
                log_cb("🛑 ยกเลิกงานเรนเดอร์พื้นหลังแล้ว")
                break
            lines = [ln for ln in str(log_msg).splitlines() if ln.strip()]
            overlap = 0
            if prev_window:
                max_ov = min(len(prev_window), len(lines))
                for k in range(max_ov, 0, -1):
                    if prev_window[-k:] == lines[:k]:
                        overlap = k
                        break
            for ln in lines[overlap:]:
                log_cb(ln.strip())
            prev_window = lines
        _normalize_rendered_filenames(clean_opt_input)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return job_mgr.start_job(
        job_key="batch_render",
        title=f"RVC Batch Render ({model_name})",
        target_fn=_bg_batch_worker,
    )


def _auto_index_for_queue_model(model_name: str):
    """จับคู่ไฟล์ .index ใน assets/indices/ อัตโนมัติเมื่อเลือกโมเดลล่วงหน้าในแต่ละคิว"""
    if not model_name:
        return gr.update(value="")
    matched = get_index_path_from_model(model_name)
    return gr.update(value=matched if matched else "")


def _collect_ordered_queue_slots(
    fallback_model,
    q1_en, q1_model, q1_dir, q1_opt, q1_pitch, q1_idx, q1_fmt,
    q2_en, q2_model, q2_dir, q2_opt, q2_pitch, q2_idx, q2_fmt,
    q3_en, q3_model, q3_dir, q3_opt, q3_pitch, q3_idx, q3_fmt,
    q1_uploads=None,
):
    """รวบรวมคิวเรนเดอร์แบบหมู่ทั้ง 3 คิวตามลำดับตายตัว (คิวที่ 1 บนสุด -> คิวที่ 2 -> คิวที่ 3)"""
    raw_slots = [
        (1, bool(q1_en), q1_model or fallback_model, q1_dir, q1_opt, q1_pitch, q1_idx, q1_fmt, q1_uploads),
        (2, bool(q2_en), q2_model or fallback_model, q2_dir, q2_opt, q2_pitch, q2_idx, q2_fmt, None),
        (3, bool(q3_en), q3_model or fallback_model, q3_dir, q3_opt, q3_pitch, q3_idx, q3_fmt, None),
    ]
    active_slots = []
    for slot_no, enabled, m_name, s_dir, o_dir, pitch_v, idx_v, fmt_v, uploads in raw_slots:
        if not enabled:
            continue
        clean_src = _sanitize_path(s_dir)
        clean_opt = _sanitize_path(o_dir) or os.path.join(now_dir, f"opt_rvc_q{slot_no}")
        clean_idx = _sanitize_path(idx_v) if isinstance(idx_v, str) else ""
        if not clean_idx and m_name:
            clean_idx = get_index_path_from_model(m_name)
        active_slots.append({
            "slot": slot_no,
            "model": str(m_name or "").strip(),
            "dir_input": clean_src,
            "opt_input": clean_opt,
            "pitch": pitch_v if pitch_v is not None else 0,
            "index_path": clean_idx,
            "format": (str(fmt_v or "wav").strip().lower() or "wav"),
            "uploads": uploads,
        })
    return active_slots


def run_batch_queue_3slots(
    fallback_model, spk_id,
    q1_en, q1_model, q1_dir, q1_opt, q1_pitch, q1_idx, q1_fmt, q1_uploads,
    q2_en, q2_model, q2_dir, q2_opt, q2_pitch, q2_idx, q2_fmt,
    q3_en, q3_model, q3_dir, q3_opt, q3_pitch, q3_idx, q3_fmt,
    f0method, file_index_custom, index_rate, filter_radius, resample_sr, rms_mix_rate, protect,
):
    """รันคิวเรนเดอร์แบบหมู่ 3 คิวตามลำดับ #1 -> #2 -> #3 (คิวที่ 1 ด้านบนสุดเริ่มก่อนเสมอ + ส่งออก oto.ini ทันที)"""
    session_mgr.save_fields({
        "q1_enabled": bool(q1_en), "q1_model": q1_model or "", "dir_input": _sanitize_path(q1_dir), "opt_input": _sanitize_path(q1_opt), "vc_transform1": q1_pitch, "format1": q1_fmt,
        "q2_enabled": bool(q2_en), "q2_model": q2_model or "", "q2_dir_input": _sanitize_path(q2_dir), "q2_opt_input": _sanitize_path(q2_opt), "q2_pitch": q2_pitch, "q2_format": q2_fmt,
        "q3_enabled": bool(q3_en), "q3_model": q3_model or "", "q3_dir_input": _sanitize_path(q3_dir), "q3_opt_input": _sanitize_path(q3_opt), "q3_pitch": q3_pitch, "q3_format": q3_fmt,
        "f0method1": f0method, "file_index3": _sanitize_path(file_index_custom), "index_rate2": index_rate,
        "filter_radius1": filter_radius, "resample_sr1": resample_sr, "rms_mix_rate1": rms_mix_rate, "protect1": protect,
    })

    slots = _collect_ordered_queue_slots(
        fallback_model,
        q1_en, q1_model, q1_dir, q1_opt, q1_pitch, q1_idx, q1_fmt,
        q2_en, q2_model, q2_dir, q2_opt, q2_pitch, q2_idx, q2_fmt,
        q3_en, q3_model, q3_dir, q3_opt, q3_pitch, q3_idx, q3_fmt,
        q1_uploads=q1_uploads,
    )
    if not slots:
        yield "⚠️ [WRN] กรุณาเปิดใช้งานอย่างน้อย 1 คิว (คิวที่ 1, 2 หรือ 3) ก่อนเริ่มเรนเดอร์แบบหมู่"
        return

    if not _batch_render_lock.acquire(blocking=False):
        yield PoliteLogger.queue_status("working")
        return

    try:
        try:
            safe_spk_id = int(spk_id) if spk_id else 0
        except (TypeError, ValueError):
            safe_spk_id = 0
        custom_idx = _sanitize_path(file_index_custom)
        log_history = deque(maxlen=40)
        summary_lines = []
        total_slots = len(slots)

        for order_idx, slot in enumerate(slots, start=1):
            if getattr(vc, "cancel_flag", False):
                summary_lines.append("🛑 ยกเลิกคิวที่เหลือตามคำสั่งผู้ใช้")
                break
            s_no = slot["slot"]
            m_name = slot["model"]
            s_dir = slot["dir_input"]
            o_dir = slot["opt_input"]
            s_uploads = slot["uploads"]

            header_line = f"━━━ 🔢 คิวที่ {s_no} (ลำดับทำงาน {order_idx}/{total_slots}) | โมเดล: {m_name or 'ไม่ได้เลือก'} ━━━"
            log_history.appendleft(header_line)
            yield "🟢 ระบบคิวเรนเดอร์แบบหมู่ 3 คิว (Queue #1 → #2 → #3 | รองรับ oto.ini อัตโนมัติ):\n" + "=" * 64 + "\n" + "\n".join(log_history)

            if not m_name:
                msg = f"❌ [คิวที่ {s_no}] ข้าม — ยังไม่ได้เลือกโมเดลเสียงเป้าหมาย (.pth)"
                summary_lines.append(msg)
                log_history.appendleft(msg)
                continue
            if not s_dir and not s_uploads:
                msg = f"❌ [คิวที่ {s_no}] ข้าม — ยังไม่ได้ระบุโฟลเดอร์ต้นฉบับหรืออัปโหลดไฟล์"
                summary_lines.append(msg)
                log_history.appendleft(msg)
                continue
            if s_dir and not os.path.isdir(s_dir):
                msg = f"❌ [คิวที่ {s_no}] ข้าม — ไม่พบโฟลเดอร์ต้นฉบับ: {s_dir}"
                summary_lines.append(msg)
                log_history.appendleft(msg)
                continue

            os.makedirs(o_dir, exist_ok=True)
            if not vc.ensure_model_loaded(m_name):
                msg = f"❌ [คิวที่ {s_no}] โหลดโมเดลไม่สำเร็จ: {m_name}"
                summary_lines.append(msg)
                log_history.appendleft(msg)
                continue

            slot_idx1 = custom_idx if (s_no == 1 and custom_idx) else ""
            slot_idx2 = slot["index_path"]
            file_counter = 0
            prev_window = []
            gen = vc.vc_multi(
                safe_spk_id, s_dir, o_dir, s_uploads, slot["pitch"],
                f0method, slot_idx1, slot_idx2, index_rate, filter_radius,
                resample_sr, rms_mix_rate, protect, slot["format"],
            )
            for log in gen:
                lines = [ln for ln in str(log).splitlines() if ln.strip()]
                overlap = 0
                if prev_window:
                    max_ov = min(len(prev_window), len(lines))
                    for k in range(max_ov, 0, -1):
                        if prev_window[-k:] == lines[:k]:
                            overlap = k
                            break
                for ln in lines[overlap:]:
                    if "->" in ln:
                        file_counter += 1
                        log_history.appendleft(f"🎙️ [Q{s_no}#{file_counter}] {ln.strip()}")
                    else:
                        log_history.appendleft(f"[Q{s_no}] {ln.strip()}")
                prev_window = lines
                yield "🟢 ระบบคิวเรนเดอร์แบบหมู่ 3 คิว (Queue #1 → #2 → #3 | รองรับ oto.ini อัตโนมัติ):\n" + "=" * 64 + "\n" + "\n".join(log_history)

            _normalize_rendered_filenames(o_dir)
            done_msg = f"✅ [คิวที่ {s_no}] เสร็จสมบูรณ์ ({file_counter} ไฟล์) | โมเดล: {m_name} -> {o_dir}"
            summary_lines.append(done_msg)
            log_history.appendleft(done_msg)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        final_report = (
            "🎉 สรุปผลการเรนเดอร์แบบหมู่ครบตามลำดับคิว (Queue #1 → #2 → #3):\n"
            + "=" * 64 + "\n"
            + "\n".join(summary_lines) + "\n"
            + "-" * 64 + "\n"
            + "\n".join(list(log_history)[:20])
        )
        yield final_report
    except Exception as exc:
        yield f"❌ [ERR] เกิดข้อผิดพลาดในระบบคิว 3 คิว: {exc}\n{traceback.format_exc()}"
    finally:
        _batch_render_lock.release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def start_batch_queue_background(
    fallback_model, spk_id,
    q1_en, q1_model, q1_dir, q1_opt, q1_pitch, q1_idx, q1_fmt,
    q2_en, q2_model, q2_dir, q2_opt, q2_pitch, q2_idx, q2_fmt,
    q3_en, q3_model, q3_dir, q3_opt, q3_pitch, q3_idx, q3_fmt,
    f0method, file_index_custom, index_rate, filter_radius, resample_sr, rms_mix_rate, protect,
):
    """รันคิวเรนเดอร์แบบหมู่ทั้ง 3 คิว (#1 -> #2 -> #3) ในโหมดพื้นหลัง (ปิดหน้าเว็บได้ + ส่งออก oto.ini อัตโนมัติ)"""
    slots = _collect_ordered_queue_slots(
        fallback_model,
        q1_en, q1_model, q1_dir, q1_opt, q1_pitch, q1_idx, q1_fmt,
        q2_en, q2_model, q2_dir, q2_opt, q2_pitch, q2_idx, q2_fmt,
        q3_en, q3_model, q3_dir, q3_opt, q3_pitch, q3_idx, q3_fmt,
    )
    if not slots:
        return "⚠️ [WRN] กรุณาเปิดใช้งานอย่างน้อย 1 คิว (คิวที่ 1, 2 หรือ 3) ก่อนเริ่มงานพื้นหลัง"

    custom_idx = _sanitize_path(file_index_custom)

    def _bg_queue_worker(log_cb, cancel_event):
        if not _batch_render_lock.acquire(blocking=False):
            log_cb("⚠️ [WRN] มีงานเรนเดอร์กำลังทำงานอยู่แล้ว กรุณารอสักครู่")
            return
        try:
            try:
                safe_spk = int(spk_id) if spk_id else 0
            except (TypeError, ValueError):
                safe_spk = 0
            for order_idx, slot in enumerate(slots, start=1):
                if cancel_event.is_set():
                    log_cb("🛑 ยกเลิกคิวที่เหลือตามคำสั่งผู้ใช้")
                    break
                s_no = slot["slot"]
                m_name = slot["model"]
                s_dir = slot["dir_input"]
                o_dir = slot["opt_input"]
                log_cb(f"━━━ 🔢 เริ่มคิวที่ {s_no} (ลำดับ {order_idx}/{len(slots)}) | โมเดล: {m_name} ━━━")
                if not m_name or not s_dir or not os.path.isdir(s_dir):
                    log_cb(f"⚠️ [คิวที่ {s_no}] ข้ามเนื่องจากไม่ได้เลือกโมเดลหรือโฟลเดอร์ต้นฉบับไม่ถูกต้อง")
                    continue
                os.makedirs(o_dir, exist_ok=True)
                if not vc.ensure_model_loaded(m_name):
                    log_cb(f"❌ [คิวที่ {s_no}] โหลดโมเดลไม่สำเร็จ: {m_name}")
                    continue
                gen = vc.vc_multi(
                    safe_spk, s_dir, o_dir, None, slot["pitch"],
                    f0method, custom_idx if s_no == 1 else "", slot["index_path"],
                    index_rate, filter_radius, resample_sr, rms_mix_rate, protect, slot["format"],
                )
                prev_window = []
                for log_msg in gen:
                    if cancel_event.is_set():
                        if hasattr(vc, "cancel_render"):
                            vc.cancel_render()
                        log_cb(f"🛑 ยกเลิกงานพื้นหลังระหว่างคิวที่ {s_no}")
                        break
                    lines = [ln for ln in str(log_msg).splitlines() if ln.strip()]
                    overlap = 0
                    if prev_window:
                        max_ov = min(len(prev_window), len(lines))
                        for k in range(max_ov, 0, -1):
                            if prev_window[-k:] == lines[:k]:
                                overlap = k
                                break
                    for ln in lines[overlap:]:
                        log_cb(f"[Q{s_no}] {ln.strip()}")
                    prev_window = lines
                _normalize_rendered_filenames(o_dir)
                log_cb(f"✅ [คิวที่ {s_no}] เสร็จสมบูรณ์ -> {o_dir}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            _batch_render_lock.release()

    slot_nums = " → ".join(f"#{s['slot']}" for s in slots)
    return job_mgr.start_job(
        job_key="batch_render",
        title=f"RVC 3-Queue Batch ({slot_nums})",
        target_fn=_bg_queue_worker,
    )


def safe_cancel_process():
    subproc_mgr.terminate_all()
    job_mgr.cancel_job("batch_render")
    job_mgr.cancel_job("openutau_vb")
    if hasattr(vc, "cancel_render"):
        vc.cancel_render()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return PoliteLogger.queue_status("cancelled")


def _on_select_model(sid, p0, p1):
    """Instant-Yield (<1s) โหลดโมเดลเสียงและรายงานสถานะเฉพาะบนกล่องดำ WebUI (ไม่สแปม CMD)"""
    t0 = time.perf_counter()
    step_msg = PoliteLogger.web_event(
        "STEP",
        f"กำลังโหลดโมเดลเสียงเป้าหมาย: {sid or '(ยกเลิกการเลือก)'}...",
        "Loading voice model",
        context="Model Loader",
        step="1/2",
    )
    yield gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(value=step_msg, visible=True)
    try:
        res = vc.get_vc(sid, p0, p1)
        ver = getattr(vc, "version", "v2") or "v2"
        idx_val = (
            res[3].get("value", "")
            if isinstance(res, (list, tuple)) and len(res) > 3 and isinstance(res[3], dict)
            else ""
        )
        elapsed = time.perf_counter() - t0
        if sid and getattr(vc, "net_g", None) is not None:
            banner = PoliteLogger.model_status_banner(
                sid, version=ver, index_path=idx_val, status=f"พร้อมใช้งาน ({elapsed:.2f}s)", to_cmd=False
            )
            status_msg = (
                PoliteLogger.web_event(
                    "SUCCESS",
                    f"โหลดโมเดล '{sid}' ({ver}) สำเร็จใน {elapsed:.2f} วินาที",
                    context="Model Loader",
                    step="2/2",
                )
                + "\n"
                + banner
            )
        elif not sid:
            status_msg = PoliteLogger.web_event(
                "INFO",
                "ยกเลิกการเลือกโมเดลเสียงและคืนทรัพยากรแล้ว",
                context="Model Loader",
                step="2/2",
            )
        else:
            status_msg = PoliteLogger.web_event(
                "ERROR",
                f"ไม่สามารถโหลดโมเดล '{sid}' เข้าหน่วยความจำได้",
                context="Model Loader",
                cause="ไฟล์โมเดลอาจเสียหาย ไม่รองรับเวอร์ชัน หรือ VRAM ไม่พอ",
                action="กดปุ่มคืนค่า VRAM แล้วลองเลือกโมเดลใหม่อีกครั้ง",
            )
        yield (*res, gr.update(value=status_msg, visible=True))
    except Exception as e:
        err_msg = PoliteLogger.web_event(
            "ERROR",
            f"เกิดข้อผิดพลาดขณะโหลดโมเดล '{sid}'",
            context="Model Loader",
            exc=e,
            include_code=True,
            cause="โครงสร้างไฟล์ .pth ไม่สมบูรณ์หรือหน่วยความจำไม่เพียงพอ",
            action="ตรวจสอบไฟล์ใน assets/weights/ หรือกดคืนค่า VRAM แล้วลองใหม่",
        )
        yield gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(value=err_msg, visible=True)


def change_choices():
    current_names, current_indexes, _ = scan_rvc_assets(force=True)
    model_upd = gr.update(choices=current_names)
    idx_upd = gr.update(choices=current_indexes)
    return model_upd, idx_upd, model_upd, idx_upd, model_upd, idx_upd, model_upd, idx_upd


def _refresh_choices_with_status():
    t0 = time.perf_counter()
    current_names, current_indexes, _ = scan_rvc_assets(force=True)
    model_upd = gr.update(choices=current_names)
    idx_upd = gr.update(choices=current_indexes)
    elapsed = time.perf_counter() - t0
    msg = PoliteLogger.web_event(
        "SUCCESS",
        f"รีเฟรชรายการสำเร็จ: พบโมเดล {len(current_names)} ไฟล์ | ดัชนี {len(current_indexes)} ไฟล์ ({elapsed:.2f} วินาที)",
        context="Asset Scanner",
        step="1/1",
    )
    return model_upd, idx_upd, model_upd, idx_upd, model_upd, idx_upd, model_upd, idx_upd, gr.update(value=msg, visible=True)


def _ckpt_merge_safe(a, b, al, sr_v, f0_v, inf, nm, ver):
    t0 = time.perf_counter()
    ca, cb = _sanitize_path(a), _sanitize_path(b)
    logs = [PoliteLogger.web_event("STEP", f"กำลังตรวจสอบไฟล์และเตรียมผสานโมเดล -> '{nm or 'merged'}'...", context="CKPT Merge", step="1/2")]
    yield "\n".join(logs)
    if not ca or not cb:
        logs.append(PoliteLogger.web_event("ERROR", "กรุณาระบุเส้นทางโมเดล A และโมเดล B ให้ครบถ้วน", context="CKPT Merge", cause="ช่องเส้นทางโมเดล A หรือ B ว่างเปล่า", action="กรอกพาธไฟล์ .pth ทั้งสองช่องแล้วลองใหม่"))
        yield "\n".join(logs)
        return
    if not nm or not str(nm).strip():
        logs.append(PoliteLogger.web_event("ERROR", "กรุณาระบุชื่อบันทึกไฟล์โมเดลใหม่", context="CKPT Merge", cause="ช่องชื่อบันทึกไฟล์ว่างเปล่า", action="ตั้งชื่อไฟล์ผลลัพธ์ เช่น MyMergedVoice แล้วลองใหม่"))
        yield "\n".join(logs)
        return
    try:
        res = merge(ca, cb, al, sr_v, f0_v, inf, nm, ver)
        elapsed = time.perf_counter() - t0
        logs.append(PoliteLogger.web_event("SUCCESS", f"ผสานโมเดลเสร็จสมบูรณ์ ({elapsed:.2f} วินาที): {res}", context="CKPT Merge", step="2/2"))
        yield "\n".join(logs)
    except Exception as e:
        logs.append(PoliteLogger.web_event("ERROR", "ผสานโมเดลไม่สำเร็จ", context="CKPT Merge", exc=e, include_code=True, cause="เวอร์ชันหรือ Sample Rate ของโมเดล A/B ไม่ตรงกัน", action="ตรวจสอบว่าโมเดลทั้งสองมีเวอร์ชัน (v1/v2) และ Sample Rate ตรงกัน"))
        yield "\n".join(logs)


def _ckpt_modify_safe(p, inf, nm):
    t0 = time.perf_counter()
    cp = _sanitize_path(p)
    logs = [PoliteLogger.web_event("STEP", f"กำลังตรวจสอบและแก้ไขข้อมูลโมเดล '{os.path.basename(cp) if cp else '-'}'...", context="CKPT Modify", step="1/2")]
    yield "\n".join(logs)
    if not cp or not os.path.isfile(cp):
        logs.append(PoliteLogger.web_event("ERROR", f"ไม่พบไฟล์โมเดลที่ระบุ: {cp or '(ว่าง)'}", context="CKPT Modify", cause="พาธไฟล์ไม่ถูกต้องหรือไม่มีไฟล์อยู่จริง", action="ตรวจสอบพาธไฟล์ .pth แล้วลองใหม่"))
        yield "\n".join(logs)
        return
    try:
        res = change_info(cp, inf, nm)
        elapsed = time.perf_counter() - t0
        logs.append(PoliteLogger.web_event("SUCCESS", f"บันทึกการแก้ไขข้อมูลโมเดลเรียบร้อย ({elapsed:.2f} วินาที): {res}", context="CKPT Modify", step="2/2"))
        yield "\n".join(logs)
    except Exception as e:
        logs.append(PoliteLogger.web_event("ERROR", "แก้ไขข้อมูลโมเดลไม่สำเร็จ", context="CKPT Modify", exc=e, include_code=True, cause="ไฟล์โมเดลเสียหายหรือสิทธิ์เขียนไฟล์ถูกจำกัด", action="ตรวจสอบไฟล์ต้นฉบับและลองใหม่อีกครั้ง"))
        yield "\n".join(logs)


def _ckpt_show_safe(p):
    t0 = time.perf_counter()
    cp = _sanitize_path(p)
    logs = [PoliteLogger.web_event("STEP", f"กำลังอ่านเมทาดาต้าของโมเดล '{os.path.basename(cp) if cp else '-'}'...", context="CKPT Inspect", step="1/2")]
    yield "\n".join(logs)
    if not cp or not os.path.isfile(cp):
        logs.append(PoliteLogger.web_event("ERROR", f"ไม่พบไฟล์โมเดลที่ระบุ: {cp or '(ว่าง)'}", context="CKPT Inspect", cause="พาธไฟล์ไม่ถูกต้อง", action="กรอกพาธไฟล์ .pth ที่มีอยู่จริงแล้วกดตรวจสอบใหม่"))
        yield "\n".join(logs)
        return
    try:
        res = show_info(cp)
        elapsed = time.perf_counter() - t0
        logs.append(PoliteLogger.web_event("SUCCESS", f"อ่านข้อมูลโมเดลสำเร็จ ({elapsed:.2f} วินาที)\n{res}", context="CKPT Inspect", step="2/2"))
        yield "\n".join(logs)
    except Exception as e:
        logs.append(PoliteLogger.web_event("ERROR", "ไม่สามารถอ่านข้อมูลโมเดลได้", context="CKPT Inspect", exc=e, include_code=True, cause="ไฟล์อาจไม่ใช่ไฟล์ Checkpoint ของ RVC หรือไฟล์เสียหาย", action="ตรวจสอบนามสกุลและความสมบูรณ์ของไฟล์ .pth"))
        yield "\n".join(logs)


def _ckpt_extract_safe(p, nm, sr_v, f0_v, inf, ver):
    t0 = time.perf_counter()
    cp = _sanitize_path(p)
    logs = [PoliteLogger.web_event("STEP", f"กำลังเตรียมดึงโมเดลย่อย (Extract Small Model) -> '{nm or '-'}'...", context="CKPT Extract", step="1/2")]
    yield "\n".join(logs)
    if not cp or not os.path.isfile(cp):
        logs.append(PoliteLogger.web_event("ERROR", f"ไม่พบไฟล์โมเดลหลัก (G_*.pth): {cp or '(ว่าง)'}", context="CKPT Extract", cause="พาธไฟล์โมเดลหลักไม่ถูกต้อง", action="ระบุพาธไฟล์ G_*.pth ในโฟลเดอร์ logs/<ชื่อโมเดล>/ แล้วลองใหม่"))
        yield "\n".join(logs)
        return
    if not nm or not str(nm).strip():
        logs.append(PoliteLogger.web_event("ERROR", "กรุณาระบุชื่อบันทึกไฟล์โมเดลย่อย", context="CKPT Extract", cause="ช่องชื่อบันทึกไฟล์ว่างเปล่า", action="กรอกชื่อไฟล์ที่ต้องการบันทึกใน assets/weights/ แล้วลองใหม่"))
        yield "\n".join(logs)
        return
    try:
        res = extract_small_model(cp, nm, sr_v, f0_v, inf, ver)
        elapsed = time.perf_counter() - t0
        logs.append(PoliteLogger.web_event("SUCCESS", f"ดึงโมเดลย่อยเสร็จสมบูรณ์ ({elapsed:.2f} วินาที): {res}", context="CKPT Extract", step="2/2"))
        yield "\n".join(logs)
    except Exception as e:
        logs.append(PoliteLogger.web_event("ERROR", "ดึงโมเดลย่อยไม่สำเร็จ", context="CKPT Extract", exc=e, include_code=True, cause="โครงสร้างไฟล์ G_*.pth ไม่ตรงกับเวอร์ชันหรือ Sample Rate ที่เลือก", action="ตรวจสอบเวอร์ชัน (v1/v2) และอัตราสุ่มตัวอย่างให้ตรงกับโมเดลต้นทาง"))
        yield "\n".join(logs)


def _convert_acoustic_ckpt_safe(ckpt_path, save_name, out_dir, sr_v, f0_v, ver, info_txt):
    """Instant-Yield (<1s) แปลงไฟล์ Acoustic Model (.ckpt) เป็นโมเดลสกุล .pth พร้อมรายงานสถานะครบทุกขั้นตอน"""
    t0 = time.perf_counter()
    cp = _sanitize_path(ckpt_path)
    c_out = _sanitize_path(out_dir)
    logs = [
        PoliteLogger.web_event(
            "STEP",
            f"เริ่มตรวจสอบไฟล์ Acoustic Model (.ckpt): {os.path.basename(cp) if cp else '(ไม่ได้ระบุ)'}...",
            "Validating Acoustic Model .ckpt",
            context="Acoustic CKPT->PTH",
            step="1/3",
        )
    ]
    yield "\n".join(logs)
    if not cp or not os.path.isfile(cp):
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                f"ไม่พบไฟล์ Acoustic Model (.ckpt) ที่ระบุ: {cp or '(ว่าง)'}",
                context="Acoustic CKPT->PTH",
                cause="พาธไฟล์ .ckpt ไม่ถูกต้องหรือไม่มีไฟล์อยู่จริง",
                action="ระบุพาธไฟล์ Acoustic Model .ckpt ที่มีอยู่จริงแล้วลองใหม่อีกครั้ง",
            )
        )
        yield "\n".join(logs)
        return
    logs.append(
        PoliteLogger.web_event(
            "PROGRESS",
            f"กำลังแยกน้ำหนักและแปลงโครงสร้างจาก .ckpt เป็น .pth ({sr_v}/{ver})...",
            "Converting Acoustic .ckpt to .pth",
            context="Acoustic CKPT->PTH",
            step="2/3",
        )
    )
    yield "\n".join(logs)
    try:
        res = convert_acoustic_ckpt_to_pth(
            ckpt_path=cp,
            save_name=save_name,
            output_dir=c_out,
            target_sr=sr_v,
            version=ver,
            if_f0=f0_v,
            model_info=info_txt,
        )
        elapsed = time.perf_counter() - t0
        if not res.get("ok"):
            logs.append(
                PoliteLogger.web_event(
                    "ERROR",
                    f"แปลงไฟล์ Acoustic Model ไม่สำเร็จ: {res.get('error', 'ไม่ทราบสาเหตุ')}",
                    context="Acoustic CKPT->PTH",
                    cause="โครงสร้างภายในไฟล์ .ckpt ไม่ใช่ Checkpoint ที่รองรับ",
                    action="ตรวจสอบว่าไฟล์ .ckpt ไม่เสียหายและมี state_dict หรือ weight ภายใน",
                )
            )
            yield "\n".join(logs)
            return
        src_label = (
            "RVC Generator CKPT"
            if res.get("source_type") == "rvc_generator_ckpt"
            else "DiffSinger Acoustic Model CKPT"
        )
        logs.append(
            PoliteLogger.web_event(
                "SUCCESS",
                (
                    f"แปลง {src_label} -> .pth เสร็จสมบูรณ์ ({elapsed:.2f} วินาที)\n"
                    f"📁 ไฟล์ผลลัพธ์: {res['output_path']}\n"
                    f"📊 เทนเซอร์: {res['tensor_count']} รายการ | พารามิเตอร์: {res['param_count']:,} | "
                    f"ขนาด: {res['input_size_mb']:.2f} MB -> {res['output_size_mb']:.2f} MB"
                ),
                "Acoustic CKPT to PTH conversion succeeded",
                context="Acoustic CKPT->PTH",
                step="3/3",
            )
        )
        yield "\n".join(logs)
    except Exception as e:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "เกิดข้อผิดพลาดระหว่างแปลง Acoustic Model (.ckpt) เป็น (.pth)",
                context="Acoustic CKPT->PTH",
                exc=e,
                include_code=True,
                cause="ไฟล์ .ckpt เสียหายหรือหน่วยความจำไม่เพียงพอขณะโหลด",
                action="ตรวจสอบความสมบูรณ์ของไฟล์ .ckpt กดคืนค่า VRAM แล้วลองใหม่",
            )
        )
        yield "\n".join(logs)


ONNX_MODE_STANDARD = "แบบที่ 1: เรนเดอร์มาใช้ธรรมดา (Standard RVC ONNX)"
ONNX_MODE_DS_VARIANCE = "แบบที่ 2: เรนเดอร์ใช้กับ Variance ของ DiffSinger AI + ไฟล์ ชื่อนักร้อง.emb"


def export_onnx(
    ModelPath,
    ExportedPath,
    export_mode=ONNX_MODE_STANDARD,
    singer_name="",
    speaker_id=0,
    hidden_size=256,
):
    """Instant-Yield (<1s) ส่งออกโมเดล .pth เป็น .onnx แบบ 2 รูปแบบ (Standard / DiffSinger AI Variance + .emb)"""
    t0 = time.perf_counter()
    clean_path = _sanitize_path(ModelPath)
    is_ds_var = ("Variance" in str(export_mode or "")) or ("diffsinger" in str(export_mode or "").lower())
    mode_label = "DiffSinger AI Variance + .emb" if is_ds_var else "Standard RVC ONNX"
    logs = [
        PoliteLogger.web_event(
            "STEP",
            f"เริ่มตรวจสอบไฟล์โมเดลต้นทาง [{mode_label}]: {clean_path or '(ไม่ได้ระบุ)'}...",
            f"Validating .pth model ({mode_label})",
            context="ONNX Export",
            step="1/3",
        )
    ]
    yield "\n".join(logs)
    try:
        if not clean_path or not os.path.exists(clean_path):
            logs.append(
                PoliteLogger.web_event(
                    "ERROR",
                    f"ไม่พบไฟล์โมเดล .pth ที่ระบุ: {clean_path or '(ว่าง)'}",
                    "Model file not found",
                    context="ONNX Export",
                    cause="พาธไฟล์ไม่ถูกต้องหรือไฟล์ไม่มีอยู่จริง",
                    action="ตรวจสอบพาธไฟล์ .pth ในช่องที่ 1 แล้วกดเริ่มส่งออกอีกครั้ง",
                )
            )
            yield "\n".join(logs)
            return
        import infer.modules.onnx.export as _onnx_mod
        if not hasattr(_onnx_mod, "export_onnx_with_mode"):
            importlib.reload(_onnx_mod)
        from infer.modules.onnx.export import export_onnx_with_mode

        safe_spk = int(speaker_id) if speaker_id not in (None, "") else 0
        safe_hidden = int(hidden_size) if hidden_size not in (None, "") else 256
        logs.append(
            PoliteLogger.web_event(
                "PROGRESS",
                (
                    f"กำลังแปลงไฟล์ ONNX และสร้างแพ็กเกจ DiffSinger AI Variance + '{singer_name or os.path.splitext(os.path.basename(clean_path))[0]}.emb' (Hidden={safe_hidden})..."
                    if is_ds_var
                    else f"กำลังแปลงและส่งออกไฟล์ ONNX มาตรฐานไปยัง: {ExportedPath or '(โฟลเดอร์เดียวกับต้นทาง)'}..."
                ),
                "Exporting ONNX package",
                context="ONNX Export",
                step="2/3",
            )
        )
        yield "\n".join(logs)
        res = export_onnx_with_mode(
            ModelPath=clean_path,
            ExportedPath=ExportedPath,
            export_mode="diffsinger_variance" if is_ds_var else "standard",
            singer_name=singer_name,
            speaker_id=safe_spk,
            hidden_size=safe_hidden,
        )
        elapsed = time.perf_counter() - t0
        if not res.get("ok"):
            logs.append(
                PoliteLogger.web_event(
                    "ERROR",
                    f"ส่งออกไฟล์ ONNX ไม่สำเร็จ: {res.get('error', 'ไม่ทราบสาเหตุ')}",
                    context="ONNX Export",
                    cause="โครงสร้างไฟล์โมเดลหรือไลบรารี ONNX มีข้อผิดพลาด",
                    action="ตรวจสอบว่าไฟล์ .pth เป็นโมเดล Inference ที่มี emb_g.weight และลองใหม่อีกครั้ง",
                )
            )
            yield "\n".join(logs)
            return
        if is_ds_var:
            summary = (
                f"ส่งออกแพ็กเกจ DiffSinger AI Variance เสร็จสมบูรณ์ ({elapsed:.2f} วินาที)\n"
                f"📦 ไฟล์ ONNX : {res['onnx_path']} ({res['onnx_size_mb']:.2f} MB)\n"
                f"🎙️ ไฟล์ .emb : {res['emb_path']} ({res['emb_bytes']} bytes, float32 {res['emb_dim']}-dim)\n"
                f"⚙️ คอนฟิก DiffSinger : {res['dsconfig_path']} (ครบทุกฟังก์ชัน Variance: dur/pitch/energy/breathiness/voicing/tension)\n"
                f"📋 เมทาดาต้า : {res['manifest_path']}"
            )
        else:
            summary = (
                f"ส่งออกไฟล์ ONNX มาตรฐานเสร็จสมบูรณ์ ({elapsed:.2f} วินาที)\n"
                f"📦 ไฟล์ผลลัพธ์: {res['onnx_path']} ({res['onnx_size_mb']:.2f} MB)"
            )
        logs.append(
            PoliteLogger.web_event(
                "SUCCESS",
                summary,
                "ONNX export succeeded",
                context="ONNX Export",
                step="3/3",
            )
        )
        yield "\n".join(logs)
    except Exception as e:
        logs.append(
            PoliteLogger.web_event(
                "ERROR",
                "ส่งออกไฟล์ ONNX ไม่สำเร็จ",
                "ONNX export failed",
                context="ONNX Export",
                exc=e,
                include_code=True,
                cause="ไฟล์โมเดลไม่รองรับการแปลง ONNX หรือไลบรารี onnx มีข้อผิดพลาด",
                action="ตรวจสอบว่าไฟล์ .pth เป็นโมเดล Inference สมบูรณ์และโฟลเดอร์ปลายทางเขียนได้",
            )
        )
        yield "\n".join(logs)


# 3. RVC Training & Index Helpers / ฟังก์ชันฝึกสอนโมเดลและสร้างดัชนี RVC
sr_dict = {"32k": 32000, "40k": 40000, "48k": 48000}
sr_rev_dict = {"32000": "32k", "40000": "40k", "48000": "48k", "32k": "32k", "40k": "40k", "48k": "48k"}


def get_pretrained_models(path_str, f0_str, sr2):
    """ค้นหาไฟล์ Pretrained G และ D สำหรับการฝึกสอนโมเดล RVC"""
    path = os.path.join(now_dir, "assets", "pretrained_v2" if path_str == "_v2" else "pretrained")
    g_path = os.path.join(path, f"{f0_str}G{sr2}.pth")
    d_path = os.path.join(path, f"{f0_str}D{sr2}.pth")
    g_exist = os.path.exists(g_path)
    d_exist = os.path.exists(d_path)
    if not g_exist:
        PoliteLogger.train_event("WARNING", f"ไม่พบโมเดลพื้นฐาน Pretrained Generator: {g_path}", "Pretrained Generator not found", context="TrainPretrained", include_code=True)
    if not d_exist:
        PoliteLogger.train_event("WARNING", f"ไม่พบโมเดลพื้นฐาน Pretrained Discriminator: {d_path}", "Pretrained Discriminator not found", context="TrainPretrained", include_code=True)
    return (g_path if g_exist else "", d_path if d_exist else "")


def change_sr2(sr2, if_f0_3, version19):
    path_str = "_v2" if version19 == "v2" else ""
    f0_str = "f0" if if_f0_3 else ""
    return get_pretrained_models(path_str, f0_str, sr2)


def change_version19(sr2, if_f0_3, version19):
    path_str = "_v2" if version19 == "v2" else ""
    if sr2 == "32k" and version19 == "v1":
        sr2 = "40k"
    to_return_sr2 = (
        gr.update(choices=["40k", "48k"], value=sr2)
        if version19 == "v1"
        else gr.update(choices=["40k", "48k", "32k"], value=sr2)
    )
    f0_str = "f0" if if_f0_3 else ""
    return (*get_pretrained_models(path_str, f0_str, sr2), to_return_sr2)


def change_f0(if_f0_3, sr2, version19):
    path_str = "_v2" if version19 == "v2" else ""
    return (
        gr.update(visible=bool(if_f0_3)),
        gr.update(visible=bool(if_f0_3)),
        *get_pretrained_models(path_str, "f0" if if_f0_3 else "", sr2),
    )


def change_info_(ckpt_path):
    """อ่านค่า Sample Rate, F0 และ Version จากไฟล์โมเดล .pth อย่างแม่นยำ"""
    clean_ckpt = _sanitize_path(ckpt_path)
    if not clean_ckpt or not os.path.exists(clean_ckpt):
        return gr.update(), gr.update(), gr.update()
    try:
        info = torch.load(clean_ckpt, map_location="cpu", weights_only=False)
        raw_sr = info.get("sr")
        if raw_sr is None:
            cfg = info.get("config", [])
            raw_sr = cfg[-1] if isinstance(cfg, (list, tuple)) and len(cfg) > 0 else "40k"
        sr = sr_rev_dict.get(str(raw_sr), "40k")
        f0 = "1" if info.get("f0", 1) == 1 else "0"
        version = info.get("version", "v1")
        return sr, f0, version
    except Exception:
        return gr.update(), gr.update(), gr.update()


def if_done(done, p):
    """รอโปรเซสย่อยจบการทำงานโดยไม่เปลืองรอบ CPU"""
    p.wait()
    subproc_mgr.unregister(p)
    done[0] = True


def if_done_multi(done, ps):
    """รอโปรเซสย่อยทั้งหมดจบการทำงานอย่างประหยัดทรัพยากร"""
    for p in ps:
        p.wait()
        subproc_mgr.unregister(p)
    done[0] = True


def _clean_stem(filename: str) -> str:
    """ตัดนามสกุล .wav.npy / .npy / .wav ออกให้เหลือชื่อสเต็มเดียวกันทุกโฟลเดอร์"""
    base = os.path.basename(filename)
    low = base.lower()
    if low.endswith(".wav.npy"):
        return base[:-8]
    if low.endswith(".npy"):
        return base[:-4]
    if low.endswith(".wav"):
        return base[:-4]
    return os.path.splitext(base)[0]


_active_train_lock = threading.Lock()
_active_train_proc = None
_active_train_exp_dir = ""
_preprocess_lock = threading.Lock()
_extract_lock = threading.Lock()
_train1key_lock = threading.Lock()
_active_stage_procs_lock = threading.Lock()
_active_stage_procs: List[Popen] = []


def _terminate_proc_tree(proc: Popen) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            proc.terminate()
            sleep(0.2)
            if proc.poll() is None:
                proc.kill()
    except OSError:
        pass
    finally:
        subproc_mgr.unregister(proc)


def stop_active_training() -> str:
    """หยุดโปรเซสฝึกสอนแบบบันทึกโมเดลก่อนหยุด (Graceful Save-and-Stop) พร้อมระบบ Force-Stop สำรอง"""
    global _active_train_proc, _active_train_exp_dir
    with _active_train_lock:
        proc = _active_train_proc
        exp_dir = _active_train_exp_dir

    stopped_stage_pids = []
    with _active_stage_procs_lock:
        stage_procs = [p for p in _active_stage_procs if p is not None and p.poll() is None]
        _active_stage_procs.clear()
    for sp in stage_procs:
        stopped_stage_pids.append(sp.pid)
        _terminate_proc_tree(sp)

    if proc is None or proc.poll() is not None:
        if stopped_stage_pids:
            return f"🛑 [STOP] หยุดโปรเซสเตรียมข้อมูล/สกัดฟีเจอร์ (PID={stopped_stage_pids}) เรียบร้อยแล้ว"
        return "ℹ️ [INF] ขณะนี้ไม่มีโปรเซสฝึกสอน RVC ที่กำลังทำงานอยู่"

    saved_gracefully = False
    if exp_dir and os.path.isdir(exp_dir):
        sig_path = os.path.join(exp_dir, ".stop_training")
        try:
            with open(sig_path, "w", encoding="utf-8") as sf_out:
                sf_out.write("stop_and_save\n")
            for _ in range(40):
                if proc.poll() is not None:
                    saved_gracefully = True
                    break
                sleep(0.25)
        except OSError:
            pass

    if not saved_gracefully and proc.poll() is None:
        _terminate_proc_tree(proc)

    with _active_train_lock:
        if _active_train_proc is proc:
            _active_train_proc = None
            _active_train_exp_dir = ""

    if saved_gracefully:
        return (
            f"✅ [STOP-SAVE] บันทึกโมเดล .pth ล่าสุดลง assets/weights/ และหยุดการฝึกสอน (PID={proc.pid}) อย่างปลอดภัยแล้ว!\n"
            "💡 ระบบได้รีเฟรชรายการโมเดลในแท็บ Inference และคิวเรนเดอร์ทั้ง 3 คิวให้เลือกใช้ทันที"
        )
    return f"🛑 [STOP] บังคับหยุดโปรเซสฝึกสอน RVC (PID={proc.pid}) เรียบร้อยแล้ว"


def _run_logged_subprocess(cmd, log_path: str, cwd: str = None, capture_stdout_to_log: bool = True):
    """เปิดโปรเซสย่อยแบบ unbuffered พร้อมส่งต่อ stdout/stderr ลงไฟล์ Log ทันทีป้องกันหน้าจอนิ่งเงียบ (ประสานงานผ่าน staff.py)"""
    if capture_stdout_to_log and _staff_hub is not None and hasattr(_staff_hub, "run_logged_subprocess"):
        return _staff_hub.run_logged_subprocess(cmd, log_path, cwd=cwd)
    run_cmd = list(cmd)
    if run_cmd and run_cmd[0] == PYTHON_EXE and "-u" not in run_cmd[1:3]:
        run_cmd.insert(1, "-u")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if capture_stdout_to_log:
        popen_stdout = subprocess.PIPE
        popen_stderr = subprocess.STDOUT
    else:
        popen_stdout = subprocess.DEVNULL
        popen_stderr = subprocess.PIPE
    p = subproc_mgr.register(
        Popen(
            run_cmd,
            cwd=cwd or now_dir,
            stdout=popen_stdout,
            stderr=popen_stderr,
            bufsize=1,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
    )
    stream_to_pump = p.stdout if capture_stdout_to_log else p.stderr

    def _pump():
        try:
            if stream_to_pump is None:
                return
            with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                for line in stream_to_pump:
                    lf.write(line)
                    lf.flush()
        except OSError:
            pass
        finally:
            if stream_to_pump is not None:
                try:
                    stream_to_pump.close()
                except OSError:
                    pass

    threading.Thread(target=_pump, daemon=True).start()
    return p


def clean_dataset_folder(dataset_dir):
    """ตรวจสอบและนับจำนวนไฟล์ที่ไม่ใช่ไฟล์เสียงหรือไฟล์คำอธิบายโดยไม่ลบไฟล์ต้นฉบับของผู้ใช้"""
    valid_exts = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".aiff"}
    skipped = 0
    if dataset_dir and os.path.exists(dataset_dir):
        for _, _, files in os.walk(dataset_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext not in valid_exts and ext != ".txt":
                    skipped += 1
    return skipped


def preprocess_dataset(trainset_dir, exp_dir, sr, n_p):
    """เตรียมและคัดกรองชุดข้อมูลเสียงสำหรับฝึกสอนโมเดล RVC"""
    clean_trainset = _sanitize_path(trainset_dir)
    session_mgr.save_fields({
        "trainset_dir4": clean_trainset,
        "exp_dir1": exp_dir.strip() if exp_dir else "",
        "sr2": sr,
        "np7": n_p,
    })
    if not clean_trainset or not os.path.exists(clean_trainset):
        yield f"❌ [ERR] ไม่พบโฟลเดอร์ชุดข้อมูลต้นฉบับ: {trainset_dir}"
        return
    if not exp_dir or not exp_dir.strip():
        yield "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนดำเนินการ"
        return

    if not _preprocess_lock.acquire(blocking=False):
        yield "⚠️ [WRN] กำลังประมวลผลชุดข้อมูลเสียง (Preprocess) อยู่แล้ว — กรุณารอให้รอบปัจจุบันเสร็จสิ้นเพื่อป้องกันไฟล์ชนกัน (WinError 5)"
        return

    try:
        sr_val = sr_dict.get(sr, 40000)
        exp_path = os.path.join(now_dir, "logs", exp_dir.strip())
        os.makedirs(exp_path, exist_ok=True)
        log_path = os.path.join(exp_path, "preprocess.log")

        skipped_count = clean_dataset_folder(clean_trainset)
        with open(log_path, "w", encoding="utf-8") as f:
            if skipped_count > 0:
                f.write(
                    f"ℹ️ [INF] พบไฟล์ที่ไม่ใช่ไฟล์เสียง {skipped_count} ไฟล์ (ระบบจะข้ามโดยไม่ลบไฟล์ต้นฉบับ)\n"
                )
            else:
                f.write("✅ [INF] ชุดข้อมูลเสียงพร้อมสำหรับการประมวลผล RVC\n")

        per = getattr(config, "preprocess_per", 3.7 if config.is_half else 3.0)
        cmd = [
            PYTHON_EXE,
            "infer/modules/train/preprocess.py",
            clean_trainset,
            str(sr_val),
            str(max(1, int(n_p or 1))),
            exp_path,
            str(config.noparallel),
            f"{per:.1f}",
        ]
        PoliteLogger.train_event("TRAIN_START", f"เริ่มเตรียมข้อมูลและคลีนเสียงสตูดิโอ (Preprocess): โปรเจกต์ {exp_dir} | SR={sr} | Threads={n_p}", f"CMD: {cmd}", context="TrainPreprocess")
        p = _run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False)
        with _active_stage_procs_lock:
            _active_stage_procs.append(p)
        done = [False]
        threading.Thread(target=if_done, args=(done, p), daemon=True).start()
        try:
            while not done[0]:
                yield _tail_log_file(log_path)
                sleep(1)
        finally:
            with _active_stage_procs_lock:
                if p in _active_stage_procs:
                    _active_stage_procs.remove(p)
        final_log = _tail_log_file(log_path)
        if p.returncode not in (0, None):
            final_log += f"\n❌ [ERR] กระบวนการย่อยสิ้นสุดด้วยรหัสข้อผิดพลาด (Preprocess Exit Code: {p.returncode})"
        yield final_log
    finally:
        _preprocess_lock.release()


def extract_f0_feature(gpus, n_p, f0method, if_f0, exp_dir, version19, gpus_rmvpe):
    """สกัดระดับเสียง (F0) และคุณลักษณะเสียง (HuBERT Features) สำหรับฝึกสอน RVC"""
    session_mgr.save_fields({
        "exp_dir1": exp_dir.strip() if exp_dir else "",
        "f0method8": f0method,
        "if_f0_3": if_f0,
        "version19": version19,
    })
    if not exp_dir or not exp_dir.strip():
        yield "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนสกัดคุณลักษณะ"
        return

    if not _extract_lock.acquire(blocking=False):
        yield "⚠️ [WRN] กำลังสกัดระดับเสียงและคุณลักษณะ (F0/HuBERT) อยู่แล้ว — กรุณารอให้รอบปัจจุบันเสร็จสิ้น"
        return

    try:
        gpu_list = [g.strip() for g in str(gpus or "").split("-") if g.strip()] or ["0"]
        exp_path = os.path.join(now_dir, "logs", exp_dir.strip())
        os.makedirs(exp_path, exist_ok=True)
        log_path = os.path.join(exp_path, "extract_f0_feature.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("")

        f0_procs = []
        if if_f0:
            if f0method != "rmvpe_gpu":
                cmd = [
                    PYTHON_EXE,
                    "infer/modules/train/extract/extract_f0_print.py",
                    exp_path,
                    str(max(1, int(n_p or 1))),
                    str(f0method),
                ]
                PoliteLogger.train_event("TRAIN_STAGE", f"เริ่มสกัดระดับเสียง Pitch ({f0method}) สำหรับโปรเจกต์ {exp_dir}", f"CMD: {cmd}", context="TrainExtractF0")
                p = _run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False)
                f0_procs = [p]
                done = [False]
                threading.Thread(target=if_done, args=(done, p), daemon=True).start()
            else:
                rmvpe_gpus = [g.strip() for g in str(gpus_rmvpe or "").split("-") if g.strip()]
                if rmvpe_gpus:
                    leng = len(rmvpe_gpus)
                    ps = []
                    for idx, n_g in enumerate(rmvpe_gpus):
                        cmd = [
                            PYTHON_EXE,
                            "infer/modules/train/extract/extract_f0_rmvpe.py",
                            str(leng),
                            str(idx),
                            str(n_g),
                            exp_path,
                            str(config.is_half),
                        ]
                        PoliteLogger.train_event("TRAIN_STAGE", f"เริ่มสกัดระดับเสียง RMVPE (GPU) สำหรับ {exp_dir}", f"CMD: {cmd}", context="TrainExtractF0")
                        ps.append(_run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False))
                    f0_procs = ps
                    done = [False]
                    threading.Thread(target=if_done_multi, args=(done, ps), daemon=True).start()
                else:
                    cmd = [
                        PYTHON_EXE,
                        "infer/modules/train/extract/extract_f0_rmvpe_dml.py",
                        exp_path,
                    ]
                    PoliteLogger.train_event("TRAIN_STAGE", f"เริ่มสกัดระดับเสียง RMVPE (DirectML) สำหรับ {exp_dir}", f"CMD: {cmd}", context="TrainExtractF0")
                    p = _run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False)
                    f0_procs = [p]
                    done = [False]
                    threading.Thread(target=if_done, args=(done, p), daemon=True).start()

            with _active_stage_procs_lock:
                _active_stage_procs.extend(f0_procs)
            try:
                while not done[0]:
                    yield _tail_log_file(log_path)
                    sleep(1)
            finally:
                with _active_stage_procs_lock:
                    for fp in f0_procs:
                        if fp in _active_stage_procs:
                            _active_stage_procs.remove(fp)
            f0_log = _tail_log_file(log_path)
            bad_f0 = [proc.returncode for proc in f0_procs if proc.returncode not in (0, None)]
            if bad_f0:
                yield f0_log + f"\n❌ [ERR] กระบวนการสกัด F0 สิ้นสุดด้วยรหัสข้อผิดพลาด (Exit Code: {bad_f0})"
                return
            yield f0_log

        leng = len(gpu_list)
        ps = []
        for idx, n_g in enumerate(gpu_list):
            cmd = [
                PYTHON_EXE,
                "infer/modules/train/extract_feature_print.py",
                str(config.device),
                str(leng),
                str(idx),
                str(n_g),
                exp_path,
                str(version19),
            ]
            PoliteLogger.train_event("TRAIN_STAGE", f"เริ่มสกัดคุณลักษณะเสียง HuBERT ({version19}) สำหรับโปรเจกต์ {exp_dir}", f"CMD: {cmd}", context="TrainExtractFeature")
            ps.append(_run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False))

        with _active_stage_procs_lock:
            _active_stage_procs.extend(ps)
        done = [False]
        threading.Thread(target=if_done_multi, args=(done, ps), daemon=True).start()
        try:
            while not done[0]:
                yield _tail_log_file(log_path)
                sleep(1)
        finally:
            with _active_stage_procs_lock:
                for fp in ps:
                    if fp in _active_stage_procs:
                        _active_stage_procs.remove(fp)

        feat_log = _tail_log_file(log_path)
        bad_feat = [proc.returncode for proc in ps if proc.returncode not in (0, None)]
        if bad_feat:
            feat_log += f"\n❌ [ERR] กระบวนการสกัด Feature สิ้นสุดด้วยรหัสข้อผิดพลาด (Exit Code: {bad_feat})"
        yield feat_log
    finally:
        _extract_lock.release()


def click_train(
    exp_dir1,
    sr2,
    if_f0_3,
    spk_id5,
    save_epoch10,
    total_epoch11,
    batch_size12,
    if_save_latest13,
    pretrained_G14,
    pretrained_D15,
    gpus16,
    if_cache_gpu17,
    if_save_every_weights18,
    version19,
):
    """เริ่มการฝึกสอนโมเดล RVC และติดตามบันทึกการทำงาน"""
    session_mgr.save_fields({
        "exp_dir1": exp_dir1.strip() if exp_dir1 else "",
        "sr2": sr2,
        "if_f0_3": if_f0_3,
        "save_epoch10": save_epoch10,
        "total_epoch11": total_epoch11,
        "batch_size12": batch_size12,
        "version19": version19,
    })
    if not exp_dir1 or not exp_dir1.strip():
        yield "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนเริ่มฝึกสอน"
        return

    exp_name = exp_dir1.strip()
    try:
        safe_spk_id = int(spk_id5) if spk_id5 is not None else 0
    except (TypeError, ValueError):
        safe_spk_id = 0
    exp_dir = os.path.join(now_dir, "logs", exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    gt_wavs_dir = os.path.join(exp_dir, "0_gt_wavs")
    feature_dir = os.path.join(exp_dir, "3_feature256" if version19 == "v1" else "3_feature768")

    if not os.path.exists(gt_wavs_dir) or not os.path.exists(feature_dir):
        yield "❌ [ERR] ไม่พบข้อมูลที่เตรียมไว้หรือคุณลักษณะเสียง กรุณารันขั้นตอนที่ 1 และ 2 ก่อน"
        return

    gt_stems = {_clean_stem(n) for n in os.listdir(gt_wavs_dir) if n.lower().endswith(".wav")}
    fea_stems = {_clean_stem(n) for n in os.listdir(feature_dir) if n.lower().endswith(".npy")}
    if if_f0_3:
        f0_dir = os.path.join(exp_dir, "2a_f0")
        f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")
        if not os.path.exists(f0_dir) or not os.path.exists(f0nsf_dir):
            yield "❌ [ERR] ไม่พบไฟล์ระดับเสียง (F0) กรุณารันขั้นตอนสกัดคุณลักษณะเสียงก่อน"
            return
        f0_stems = {_clean_stem(n) for n in os.listdir(f0_dir) if n.lower().endswith(".npy")}
        f0nsf_stems = {_clean_stem(n) for n in os.listdir(f0nsf_dir) if n.lower().endswith(".npy")}
        common_names = gt_stems & fea_stems & f0_stems & f0nsf_stems
        if not common_names:
            msg = (
                f"❌ [ERR] ไม่พบคู่ไฟล์เสียงที่ครบทั้ง 4 โฟลเดอร์สำหรับ '{exp_name}' "
                f"(0_gt_wavs={len(gt_stems)}, 3_feature={len(fea_stems)}, "
                f"2a_f0={len(f0_stems)}, 2b-f0nsf={len(f0nsf_stems)}) — "
                "กรุณารันขั้นตอนที่ 1 (Preprocess) และ 2 (สกัด F0/Feature) หรือเช็คว่าเลือก v1/v2 ตรงกัน"
            )
            PoliteLogger.train_event("ERROR", msg, context="TrainModel")
            yield msg
            return
    else:
        common_names = gt_stems & fea_stems
        if not common_names:
            msg = (
                f"❌ [ERR] ไม่พบคู่ไฟล์เสียงระหว่าง 0_gt_wavs ({len(gt_stems)}) และ "
                f"3_feature ({len(fea_stems)}) สำหรับ '{exp_name}' — กรุณารันขั้นตอนที่ 1 และ 2 ก่อน"
            )
            PoliteLogger.train_event("ERROR", msg, context="TrainModel")
            yield msg
            return

    opt = []
    gt_posix = gt_wavs_dir.replace("\\", "/")
    fea_posix = feature_dir.replace("\\", "/")
    if if_f0_3:
        f0_posix = f0_dir.replace("\\", "/")
        f0nsf_posix = f0nsf_dir.replace("\\", "/")
        for name in sorted(common_names):
            opt.append(
                f"{gt_posix}/{name}.wav|{fea_posix}/{name}.npy|{f0_posix}/{name}.wav.npy|{f0nsf_posix}/{name}.wav.npy|{safe_spk_id}"
            )
    else:
        for name in sorted(common_names):
            opt.append(f"{gt_posix}/{name}.wav|{fea_posix}/{name}.npy|{safe_spk_id}")

    fea_dim = 256 if version19 == "v1" else 768
    mute_base = now_dir.replace("\\", "/")
    if if_f0_3:
        for _ in range(2):
            opt.append(
                f"{mute_base}/logs/mute/0_gt_wavs/mute{sr2}.wav|{mute_base}/logs/mute/3_feature{fea_dim}/mute.npy|{mute_base}/logs/mute/2a_f0/mute.wav.npy|{mute_base}/logs/mute/2b-f0nsf/mute.wav.npy|{safe_spk_id}"
            )
    else:
        for _ in range(2):
            opt.append(
                f"{mute_base}/logs/mute/0_gt_wavs/mute{sr2}.wav|{mute_base}/logs/mute/3_feature{fea_dim}/mute.npy|{safe_spk_id}"
            )

    shuffle(opt)
    filelist_path = os.path.join(exp_dir, "filelist.txt")
    with open(filelist_path, "w", encoding="utf-8") as f:
        f.write("\n".join(opt))

    config_path = f"v1/{sr2}.json" if version19 == "v1" or sr2 == "40k" else f"v2/{sr2}.json"
    if config_path not in config.json_config:
        config_path = "v2/40k.json" if "v2/40k.json" in config.json_config else next(iter(config.json_config))
    config_save_path = os.path.join(exp_dir, "config.json")
    if not pathlib.Path(config_save_path).exists():
        with open(config_save_path, "w", encoding="utf-8") as f:
            json.dump(config.json_config[config_path], f, ensure_ascii=False, indent=4, sort_keys=True)
            f.write("\n")

    cmd = [
        PYTHON_EXE,
        "infer/modules/train/train.py",
        "-e", exp_name,
        "-sr", str(sr2),
        "-f0", "1" if if_f0_3 else "0",
        "-bs", str(max(1, int(batch_size12 or 1))),
        "-te", str(max(2, int(total_epoch11 or 2))),
        "-se", str(max(1, int(save_epoch10 or 1))),
        "-l", "1" if if_save_latest13 == "Yes" else "0",
        "-c", "1" if if_cache_gpu17 == "Yes" else "0",
        "-sw", "1" if if_save_every_weights18 == "Yes" else "0",
        "-v", str(version19),
    ]
    if gpus16:
        cmd.extend(["-g", str(gpus16)])
    if pretrained_G14:
        cmd.extend(["-pg", _sanitize_path(pretrained_G14)])
    if pretrained_D15:
        cmd.extend(["-pd", _sanitize_path(pretrained_D15)])

    PoliteLogger.train_event("TRAIN_START", f"เริ่มฝึกสอนโมเดล RVC เต็มระบบ: {exp_dir1} | SR={sr2} | {version19} | Epochs={total_epoch11} | Batch={batch_size12}", f"CMD: {cmd}", context="TrainModel")

    log_file = os.path.join(exp_dir, "train.log")
    init_banner = (
        f"🚀 [START] เริ่มฝึกสอนโมเดล '{exp_name}' | คู่เสียงจริง {len(common_names)} ไฟล์ | "
        f"{version19} {sr2} | Epochs={total_epoch11} | Batch={batch_size12}\n"
        "⏳ [INIT] กำลังเปิดโปรเซสฝึกสอนและโหลด PyTorch/Pretrained Model..."
    )
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(init_banner + "\n")
    yield init_banner

    global _active_train_proc, _active_train_exp_dir
    with _active_train_lock:
        prev_proc = _active_train_proc
    if prev_proc is not None and prev_proc.poll() is None:
        stop_active_training()
        sleep(0.3)

    p = _run_logged_subprocess(cmd, log_file, cwd=now_dir)
    with _active_train_lock:
        _active_train_proc = p
        _active_train_exp_dir = exp_dir
    done = [False]
    threading.Thread(target=if_done, args=(done, p), daemon=True).start()

    elapsed_sec = 0
    try:
        while not done[0]:
            sleep(1)
            elapsed_sec += 1
            live_text = _tail_log_file(log_file, max_lines=150).strip()
            if not live_text:
                live_text = init_banner
            # แสดงเวลาทำงานปัจจุบันทุกวินาทีเพื่อให้เห็นความคืบหน้าชัดเจนแม้ช่วงกำลังโหลดโมเดล
            status_footer = f"\n⏱️ [ALIVE] โปรเซสกำลังทำงาน (PID={p.pid} | ผ่านไปแล้ว {elapsed_sec} วินาที)..."
            yield live_text + status_footer
    finally:
        with _active_train_lock:
            if _active_train_proc is p:
                _active_train_proc = None
                _active_train_exp_dir = ""

    # รอให้ pipe thread flush บรรทัดสุดท้ายลง train.log
    sleep(0.3)
    final_log = _tail_log_file(log_file, max_lines=150).strip()
    if p.returncode not in (0, None):
        err_tail = f"❌ [ERR] การฝึกสอนโมเดล RVC ล้มเหลว (Train Exit Code: {p.returncode})"
        PoliteLogger.train_event("ERROR", err_tail, final_log[-300:] if final_log else "", context="TrainModel")
        yield (final_log + "\n\n" + err_tail) if final_log else err_tail
    else:
        done_msg = f"🟢 [INF] การฝึกสอนโมเดล RVC '{exp_name}' เสร็จสมบูรณ์ (RVC Training Finished | ใช้เวลา {elapsed_sec} วินาที)"
        PoliteLogger.train_event("TRAIN_DONE", done_msg, context="TrainModel")
        yield (final_log + "\n\n" + done_msg) if final_log else done_msg

def train_index(exp_dir1, version19):
    """สร้างไฟล์ดัชนีคุณลักษณะ (.index) สำหรับโมเดล RVC"""
    if not exp_dir1 or not exp_dir1.strip():
        yield "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนสร้างดัชนี"
        return
    exp_name = exp_dir1.strip()
    exp_dir = os.path.join(now_dir, "logs", exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    feature_dir = os.path.join(exp_dir, "3_feature256" if version19 == "v1" else "3_feature768")
    if not os.path.exists(feature_dir):
        yield "❌ [ERR] กรุณาสกัดคุณลักษณะเสียงก่อนสร้างดัชนี (Please extract features first!)"
        return
    listdir_res = sorted(f for f in os.listdir(feature_dir) if f.lower().endswith(".npy"))
    if not listdir_res:
        yield "❌ [ERR] ไม่พบไฟล์คุณลักษณะเสียงในโฟลเดอร์ กรุณาสกัดคุณลักษณะเสียงก่อน!"
        return

    infos, npys = [], []
    for name in listdir_res:
        npys.append(np.load(os.path.join(feature_dir, name)))
    big_npy = np.concatenate(npys, 0)
    del npys
    big_npy_idx = np.arange(big_npy.shape[0])
    np.random.shuffle(big_npy_idx)
    big_npy = big_npy[big_npy_idx]

    if big_npy.shape[0] > 2e5:
        infos.append(f"⏳ [INF] กำลังลดขนาดข้อมูลด้วย KMeans ({big_npy.shape[0]} rows -> 10k centers)...")
        yield "\n".join(infos)
        try:
            big_npy = (
                MiniBatchKMeans(
                    n_clusters=10000,
                    verbose=False,
                    batch_size=256 * max(1, config.n_cpu),
                    compute_labels=False,
                    init="random",
                )
                .fit(big_npy)
                .cluster_centers_
            )
        except Exception:
            info = traceback.format_exc()
            PoliteLogger.train_event("ERROR", info, context="TrainIndex", include_code=True)
            infos.append(info)
            yield "\n".join(infos)
            return

    big_npy = np.ascontiguousarray(big_npy, dtype=np.float32)
    np.save(os.path.join(exp_dir, "total_fea.npy"), big_npy)
    n_ivf = min(int(16 * np.sqrt(big_npy.shape[0])), max(1, big_npy.shape[0] // 39))
    n_ivf = max(1, min(n_ivf, big_npy.shape[0]))
    infos.append(f"📊 [INF] Feature shape: {big_npy.shape}, n_ivf: {n_ivf}")
    yield "\n".join(infos)

    dim = 256 if version19 == "v1" else 768
    index = faiss.index_factory(dim, f"IVF{n_ivf},Flat")
    infos.append("📈 [INF] กำลังฝึกสอนดัชนี FAISS (Training index)...")
    yield "\n".join(infos)

    index_ivf = faiss.extract_index_ivf(index)
    index_ivf.nprobe = 1
    index.train(big_npy)

    infos.append("💾 [INF] กำลังเพิ่มข้อมูลลงดัชนี (Adding data to index)...")
    yield "\n".join(infos)
    batch_size_add = 8192
    for i in range(0, big_npy.shape[0], batch_size_add):
        index.add(big_npy[i : i + batch_size_add])

    # AGENTS.md §21: ตั้งชื่อไฟล์ <model_name>.index ให้ตรงกับ .pth 100% และจัดเก็บใน assets/indices/ แบบ Atomic Write เสมอ
    os.makedirs(DEFAULT_INDEX_ROOT, exist_ok=True)
    target_index_path = os.path.join(DEFAULT_INDEX_ROOT, f"{exp_name}.index")
    fd_idx, tmp_index_path = tempfile.mkstemp(prefix=f".{exp_name}_", suffix=".tmp.index", dir=DEFAULT_INDEX_ROOT)
    os.close(fd_idx)
    try:
        try:
            faiss.write_index(index, tmp_index_path)
        except Exception:
            # รองรับพาธภาษาไทย/Unicode บน Windows ผ่าน serialize_index
            serialized = faiss.serialize_index(index)
            with open(tmp_index_path, "wb") as f_idx:
                f_idx.write(serialized.tobytes())
        os.replace(tmp_index_path, target_index_path)
    except Exception:
        if os.path.exists(tmp_index_path):
            try:
                os.remove(tmp_index_path)
            except OSError:
                pass
        raise
    del big_npy
    gc.collect()
    infos.append(f"✅ [INF] สร้างดัชนีมาตรฐาน AGENTS.md §21 เสร็จสมบูรณ์: {target_index_path}")
    yield "\n".join(infos)


def train1key(
    exp_dir1,
    sr2,
    if_f0_3,
    trainset_dir4,
    spk_id5,
    np7,
    f0method8,
    save_epoch10,
    total_epoch11,
    batch_size12,
    if_save_latest13,
    pretrained_G14,
    pretrained_D15,
    gpus16,
    if_cache_gpu17,
    if_save_every_weights18,
    version19,
    gpus_rmvpe,
):
    """รันกระบวนการฝึกสอนโมเดล RVC แบบครบวงจรตั้งแต่ต้นจนจบโดยไม่ทำ Log ซ้ำซ้อน"""
    stage_history = []
    _last_cmd_stage = [""]

    def render_state(current_stage: str, live_detail: str = "") -> str:
        if current_stage != _last_cmd_stage[0]:
            _last_cmd_stage[0] = current_stage
            PoliteLogger.train_event("TRAIN_STAGE", f"[One-Click] {current_stage}", live_detail[:180] if live_detail else "", context="TrainOneClick")
        header = "\n".join(stage_history + [current_stage])
        if live_detail:
            return f"{header}\n\n--- 📊 สถานะปัจจุบัน (Live Log) ---\n{live_detail}"
        return header

    stage_1 = "🚀 [INF] ขั้นตอนที่ 1/4: กำลังประมวลผลและคัดกรองชุดข้อมูลเสียง..."
    yield render_state(stage_1)
    last_prep_log = ""
    for log in preprocess_dataset(trainset_dir4, exp_dir1, sr2, np7):
        last_prep_log = log
        yield render_state(stage_1, log)
    if "❌ [ERR]" in str(last_prep_log):
        stage_history.append("❌ [HALT] ขั้นตอนที่ 1/4 ล้มเหลว — หยุดกระบวนการฝึกสอน")
        yield "\n".join(stage_history) + f"\n\n{last_prep_log}"
        return
    stage_history.append("✅ [INF] ขั้นตอนที่ 1/4: ประมวลผลชุดข้อมูลเสร็จสมบูรณ์")

    stage_2 = "🎶 [INF] ขั้นตอนที่ 2/4: กำลังสกัดระดับเสียงและคุณลักษณะเสียง..."
    yield render_state(stage_2)
    last_feat_log = ""
    for log in extract_f0_feature(gpus16, np7, f0method8, if_f0_3, exp_dir1, version19, gpus_rmvpe):
        last_feat_log = log
        yield render_state(stage_2, log)
    if "❌ [ERR]" in str(last_feat_log):
        stage_history.append("❌ [HALT] ขั้นตอนที่ 2/4 ล้มเหลว — หยุดกระบวนการฝึกสอน")
        yield "\n".join(stage_history) + f"\n\n{last_feat_log}"
        return
    stage_history.append("✅ [INF] ขั้นตอนที่ 2/4: สกัดระดับเสียงและคุณลักษณะเสร็จสมบูรณ์")

    stage_3 = "🧠 [INF] ขั้นตอนที่ 3/4: กำลังฝึกสอนโมเดล RVC..."
    yield render_state(stage_3)
    last_train_log = ""
    for log in click_train(
        exp_dir1,
        sr2,
        if_f0_3,
        spk_id5,
        save_epoch10,
        total_epoch11,
        batch_size12,
        if_save_latest13,
        pretrained_G14,
        pretrained_D15,
        gpus16,
        if_cache_gpu17,
        if_save_every_weights18,
        version19,
    ):
        last_train_log = log
        yield render_state(stage_3, log)

    # Anti-Phantom Indexing Gate: หากการฝึกสอนล้มเหลว ให้หยุดทันทีไม่สร้างดัชนีหลอก
    if "❌ [ERR]" in str(last_train_log):
        stage_history.append("❌ [HALT] ขั้นตอนที่ 3/4 ล้มเหลว — ระงับการสร้างดัชนีอัตโนมัติ")
        yield "\n".join(stage_history) + f"\n\n{last_train_log}"
        return

    stage_history.append("✅ [INF] ขั้นตอนที่ 3/4: ฝึกสอนโมเดล RVC เสร็จสมบูรณ์")

    stage_4 = "📈 [INF] ขั้นตอนที่ 4/4: กำลังสร้างไฟล์ดัชนีคุณลักษณะ (.index)..."
    yield render_state(stage_4)
    for log in train_index(exp_dir1, version19):
        yield render_state(stage_4, log)
    stage_history.append("🎉 [INF] เสร็จสิ้นกระบวนการฝึกสอน RVC ทั้งหมดเรียบร้อยแล้ว!")

    yield "\n".join(stage_history)


# 4. Hardware Detection & Theme / ตรวจสอบฮาร์ดแวร์และตั้งค่าธีมหน้าเว็บ
F0GPUVisible = config.dml is False

ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
gpu_infos = []
mem = []
if_gpu_ok = False

if torch.cuda.is_available() and ngpu > 0:
    for i in range(ngpu):
        dev_name = torch.cuda.get_device_name(i)
        if any(
            x in dev_name.upper()
            for x in [
                "10", "16", "20", "30", "40", "50", "A2", "A3", "A4", "P4", "A50",
                "500", "A60", "70", "80", "90", "M40", "T4", "TITAN", "L4", "L40",
            ]
        ):
            if_gpu_ok = True
            gpu_infos.append(f"{i}\t{dev_name}")
            mem.append(
                int(torch.cuda.get_device_properties(i).total_memory / 1024 / 1024 / 1024 + 0.4)
            )

if if_gpu_ok and len(gpu_infos) > 0:
    gpu_info = "\n".join(gpu_infos)
    default_batch_size = max(1, min(mem) // 2)
    gpus = "-".join([item.split("\t")[0] for item in gpu_infos])
else:
    gpu_info = f"0\t{getattr(config, 'gpu_name', 'CPU')}"
    default_batch_size = 2
    gpus = "0"


def change_f0_method(f0method8):
    return gr.update(visible=(F0GPUVisible if f0method8 == "rmvpe_gpu" else False))


def _is_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
            return True
    except OSError:
        return False


def _find_available_port(preferred_port: int) -> int:
    """ตรวจสอบพอร์ตที่ต้องการ หากถูกใช้งานอยู่ให้เลือกพอร์ตว่างถัดไปอัตโนมัติ"""
    if _is_port_free(preferred_port):
        return preferred_port
    for candidate in range(preferred_port + 1, preferred_port + 50):
        if _is_port_free(candidate):
            logger.warning(f"[WRN] Port {preferred_port} is in use, switching to {candidate}")
            return candidate
    return preferred_port


# ธีม DELTA SYNTH Dark Mode แบบ Offline 100% (โหลดทันที ไม่ง้ออินเทอร์เน็ต)
custom_theme_css = """
.delta-console-box textarea {
    background-color: #0B0B0B !important;
    color: #E8F5E9 !important;
    font-family: 'Consolas', 'Leelawadee UI', monospace !important;
    border: 1px solid #3A3A3A !important;
    line-height: 1.45 !important;
}

body, .gradio-container {
    font-family: 'Leelawadee UI', 'Leelawadee', Tahoma, sans-serif !important;
    background: radial-gradient(circle at top right, #2a1010 0%, #1A1A1A 45%, #111114 100%) !important;
    color: #F0F0F0 !important;
}
.gr-box, div.gradio-container > div {
    background-color: rgba(26, 26, 26, 0.92) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #F0F0F0 !important;
}
button.primary, .gr-button-primary {
    background: linear-gradient(90deg, #991100 0%, #CC2200 100%) !important;
    border: none !important;
    color: #F0F0F0 !important;
    box-shadow: 0 3px 12px rgba(204, 34, 0, 0.35) !important;
    transition: all 0.2s ease !important;
}
button.primary:hover, .gr-button-primary:hover {
    background: linear-gradient(90deg, #CC2200 0%, #FF4422 100%) !important;
    box-shadow: 0 5px 16px rgba(255, 68, 34, 0.55) !important;
    transform: translateY(-1px);
}
/* WCAG AA/AAA Accessibility: Tap Targets (>=48px), High-Contrast Focus & Reduced Motion */
button, .gr-button, .tab-nav button {
    min-height: 48px !important;
    min-width: 48px !important;
}
.delta-queue-divider {
    border: none !important;
    height: 3px !important;
    background: linear-gradient(90deg, #CC2200 0%, #FF4422 50%, #3A3A3A 100%) !important;
    margin: 18px 0 !important;
    border-radius: 2px !important;
}
.delta-queue-badge {
    border-left: 5px solid #CC2200 !important;
    padding: 6px 12px !important;
    background-color: #201616 !important;
    border-radius: 4px !important;
    margin-bottom: 6px !important;
}
button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible, a:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid #FF8866 !important;
    outline-offset: 2px !important;
}
::placeholder {
    color: #B8B8C8 !important;
    opacity: 1 !important;
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
        transform: none !important;
    }
}
"""

# 5. RVC WebUI Builder / ฟังก์ชันสร้างหน้าเว็บ Gradio (รองรับ Hot-Reload กลางคันผ่าน staff.py)
def build_ui(hub=None):
    """สร้างและคืนค่า Gradio Blocks UI โดยแยกจากวงจรชีวิตเซิร์ฟเวอร์ (เรียกซ้ำได้ทันทีเมื่อแก้ไข Program.py)"""
    global _staff_hub, config, vc, session_mgr, job_mgr, i18n, subproc_mgr
    if hub is not None and getattr(hub, 'initialized', False):
        _staff_hub = hub
        config = hub.config
        vc = hub.vc
        session_mgr = hub.session_mgr
        job_mgr = hub.job_mgr
        i18n = hub.i18n
        if getattr(hub, 'subproc_mgr', None) is not None:
            subproc_mgr = hub.subproc_mgr

    # 5. RVC WebUI Layout / โครงสร้างหน้าเว็บ Gradio เฉพาะระบบ RVC
    with gr.Blocks(title="DELTA RVC Studio v6.1 (3-Queue Batch + oto.ini + Staff Hub)", css=custom_theme_css) as app:
        gr.Markdown("# DELTA RVC Studio v6.1 (3-Queue Batch + oto.ini Export + Staff Hub)")
        gr.Markdown(
            value="ระบบประมวลผลและฝึกสอนเสียง RVC โดยเฉพาะ พร้อมระบบบันทึก/กู้คืนเซสชันอัตโนมัติ ทำงานพื้นหลังต่อเนื่องแม้ปิดหน้าเว็บ และแท็บจัดเตรียมคลังเสียง OpenUtau <br>This software is open-source under the MIT license. The user holds sole responsibility for all generated and distributed content."
        )

        def _ui_staff_banner():
            active_hub = hub or _staff_hub
            if active_hub is not None and hasattr(active_hub, "format_status_banner"):
                return active_hub.format_status_banner()
            return "ℹ️ โหมด Standalone UI (แนะนำเปิดผ่าน staff.py หรือ Start-The-Program.bat เพื่อใช้งาน Hot-Reload และศูนย์ควบคุมหลังบ้าน)"

        def _ui_trigger_hot_reload():
            active_hub = hub or _staff_hub
            if active_hub is None:
                return "⚠️ ไม่พบศูนย์ควบคุม staff.py — กรุณาเปิดโปรแกรมผ่าน staff.py หรือ Start-The-Program.bat"
            res = active_hub.request_ui_reload()
            if res.get("ok"):
                return f"✅ รีโหลด Program.py สำเร็จ (v{res.get('reload_count', '?')}) โดยไม่รีสตาร์ทเซิร์ฟเวอร์! กรุณากด Refresh เบราว์เซอร์ (F5) เพื่อแสดงหน้า UI ใหม่"
            return f"❌ รีโหลดไม่สำเร็จ (เซิร์ฟเวอร์ยังทำงานด้วย UI เดิม): {res.get('error', 'unknown')}"

        def _ui_start_diffsinger():
            active_hub = hub or _staff_hub
            if active_hub is None:
                return "⚠️ กรุณาเปิดผ่าน staff.py เพื่อควบคุม DiffSinger AI ควบคู่กัน"
            res = active_hub.start_diffsinger()
            return f"{'✅' if res.get('ok') else '❌'} {res.get('message', '')} | {active_hub.format_status_banner()}"

        def _ui_stop_diffsinger():
            active_hub = hub or _staff_hub
            if active_hub is None:
                return "⚠️ กรุณาเปิดผ่าน staff.py เพื่อควบคุม DiffSinger AI"
            res = active_hub.stop_diffsinger()
            return f"{'🛑' if res.get('ok') else '❌'} {res.get('message', '')} | {active_hub.format_status_banner()}"

        with gr.Row():
            staff_status_bar = gr.Textbox(
                label="🧭 ศูนย์ควบคุมหลังบ้าน & DiffSinger AI (Staff Backend Hub — แก้ไข Program.py กลางคันได้โดยไม่ต้องรีสตาร์ทเซิร์ฟเวอร์)",
                value=_ui_staff_banner(),
                lines=2,
                interactive=False,
                elem_classes=["delta-console-box"],
            )
            with gr.Column(scale=0, min_width=240):
                btn_hot_reload_ui = gr.Button("⚡ รีโหลดหน้า UI ทันที (Hot-Reload)", variant="primary")
                with gr.Row():
                    btn_ds_start = gr.Button("🎵 เปิด DiffSinger (:20320)", size="sm")
                    btn_ds_stop = gr.Button("🛑 ปิด DiffSinger", size="sm")
        gr.Markdown(
            "🔗 **ทางลัดระบบคู่ขนาน:** "
            "[🧭 เปิดหน้าศูนย์แจ้งสถานะหลังบ้าน (/staff)](/staff) | "
            "[🎵 เปิดหน้าเว็บ DiffSinger AI (Port 20320)](http://127.0.0.1:20320)"
        )
        btn_hot_reload_ui.click(_ui_trigger_hot_reload, [], [staff_status_bar], queue=False)
        btn_ds_start.click(_ui_start_diffsinger, [], [staff_status_bar], queue=False)
        btn_ds_stop.click(_ui_stop_diffsinger, [], [staff_status_bar], queue=False)

        with gr.Row():
            global_job_bar = gr.Textbox(
                label="🛡️ สถานะงานพื้นหลังทั้งหมด & เซสชันสำรอง (Persistent Background Jobs — ปิดหน้าเว็บได้ งานยังเดินต่อจนจบ)",
                value=(job_mgr.list_active_jobs_summary() if job_mgr is not None else "พร้อมทำงาน"),
                lines=2,
                interactive=False,
                elem_classes=["delta-console-box"],
            )
            btn_global_refresh = gr.Button("🔄 รีเฟรชสถานะงานทั้งหมด (Reconnect)", scale=0)
        btn_global_refresh.click(
            lambda: (_ui_staff_banner(), job_mgr.list_active_jobs_summary() if job_mgr is not None else "พร้อมทำงาน"),
            [],
            [staff_status_bar, global_job_bar],
            queue=False,
        )

        with gr.Tabs():
            with gr.TabItem("📖 คู่มือสอนใช้งาน & กรณีศึกษา (User Guide & Case Studies)"):
                gr.Markdown(r"""
    ## 📖 คู่มือสอนใช้งาน DELTA RVC Studio v4.8 พร้อมกรณีศึกษาการกรอกค่าที่ถูกต้อง

    ระบบมาพร้อมโมดูล **Studio Vocal Clean** อัตโนมัติ (ตัดเสียงเป่าไมค์ ลมพัด เสียงช๊อต และนอยส์พื้นหลัง พร้อมคงอารมณ์ร้องและลมหายใจ)

    ### 🎤 ขั้นตอนการแปลงเสียงร้อง (Inference Workflow)
    1. **เลือกโมเดลเสียง (`.pth`):** ในแท็บ *การอนุมานโมเดล* เลือกโมเดลเป้าหมาย แล้วเลือกไฟล์ `.index` คู่กัน
    2. **ใส่พาธไฟล์เสียงต้นฉบับ:** เช่น `E:\Thai_RVC_WebUI_v.1.1\dataset\vocal_clean.wav` (แนะนำแยกเสียงร้องด้วยแท็บ UVR5 ก่อน)
    3. **กรอกค่าพารามิเตอร์ตามกรณีศึกษา (หรือกดปุ่มโหลดกรณีศึกษา 1 คลิกด้านล่างแท็บ Inference):**

    | กรณีศึกษาการแปลงเสียง | Pitch | Algorithm | Index Rate | Protect | Filter Radius | RMS Mix | ผลลัพธ์ที่ได้ |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
    | **เคส 1: เสียงร้องอารมณ์เต็ม (เพศเดียวกัน)** | `0` | `rmvpe` | `0.75` | `0.40` | `3` | `0.25` | เนื้อเสียงสมจริง มีลมหายใจและลูกคอครบ |
    | **เคส 2: นักร้องชาย ➡️ โมเดลหญิง** | `+12` | `rmvpe` | `0.72` | `0.38` | `3` | `0.25` | เสียงหญิงใสเป็นธรรมชาติ ไม่แหลมแตก |
    | **เคส 3: นักร้องหญิง ➡️ โมเดลชาย** | `-12` | `rmvpe` | `0.70` | `0.42` | `3` | `0.30` | เสียงชายทุ้มนุ่ม ไม่บวมไม่พร่า |
    | **เคส 4: เสียงต้นฉบับมีลม/เสียงซ่า** | `0` | `rmvpe` | `0.60` | `0.33` | `5` | `0.20` | ลดเสียงแทรกและลมหายใจแรงเกินไป |

    ### 🧩 สถาปัตยกรรมและเนื้อหาการใช้งาน Thai RVC ฉบับสมบูรณ์ (Restored Ecosystem Reference)
    1. **ระบบ Dual-Server & Embedded Runtime:**
      - **Thai RVC WebUI (`Program.py`):** พอร์ต `9378` (`http://127.0.0.1:9378`) | **DiffSinger WebUI (`DiffSinger/app.py`):** พอร์ต `20320` (`http://127.0.0.1:20320`, DDP `9379`)
      - ใช้ `runtime\\python.exe` (Python `3.12.10`, ล้าง `PYTHONHOME`/`PYTHONPATH`, `PYTHONNOUSERSITE=1`) รองรับ CPU, NVIDIA CUDA, AMD DirectML และ Intel IPEX
    2. **กลไก Smart Batch Resume, Session Auto-Save & Background Persistence:**
      - **Session Auto-Save:** บันทึกข้อมูลที่กรอกทั้งหมดลง `logs\session_backups\` อัตโนมัติ และกู้คืนค่าชุดเดิมทันทีเมื่อเปิดหน้าเว็บใหม่
      - **Background Persistence:** งานเรนเดอร์และสร้างคลังเสียง OpenUtau ทำงานต่อเนื่องในพื้นหลังแม้ปิดเบราว์เซอร์ สามารถเปิดเว็บเดิมกลับมาเชื่อมต่อเพื่อดูสถานะต่อได้ทันที
    3. **การเชื่อมต่อ DiffSinger + RVC Bridge และการใช้งานใน Thai OpenUtau:**
      - นำเสียงสังเคราะห์จาก DiffSinger ผ่าน `diffsinger_to_rvc_bridge.py` หรือใช้แท็บ **🎙️ จัดเตรียมคลังเสียง OpenUtau** เพื่อแยกโฟลเดอร์เรนเดอร์และสร้างชุดคลังเสียงพร้อม `oto.ini` อัตโนมัติ

    ### 🏋️ ตารางกรณีศึกษาการฝึกสอนโมเดล (Training Case Studies)

    | กรณีศึกษาการเทรน | ชื่อการทดลอง (ตัวอย่าง) | Sample Rate | Version | Batch Size | Save Freq | Total Epochs | เหมาะสำหรับเครื่อง |
    | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
    | **เคส A: เทรนมาตรฐานเสียงไทย** | `KochujangAI_v3` | `40k` | `v2` | `6` | `40` | `200` | การ์ดจอ NVIDIA VRAM 6–8 GB |
    | **เคส B: เครื่อง CPU / DirectML / แรมน้อย** | `Andromeda_CPU` | `40k` | `v2` | `2` | `25` | `150` | CPU ทั่วไป หรือ GPU VRAM 4 GB |
    | **เคส C: คุณภาพสตูดิโอสูงสุด** | `DeltaVocal_48k` | `48k` | `v2` | `8` | `50` | `300` | การ์ดจอ NVIDIA VRAM 12 GB+ |
                """)

            with gr.TabItem("การอนุมานโมเดล (Model Inference)"):
                with gr.Row():
                    sid0 = gr.Dropdown(label="เลือกเสียงเป้าหมาย (Select Target Voice)", choices=names)
                    with gr.Column():
                        refresh_button = gr.Button(
                            "รีเฟรชข้อมูลเสียงและดัชนี (Refresh Voice & Index Data)", variant="primary"
                        )
                        clean_button = gr.Button(
                            "คืนค่าหน่วยความจำ VRAM (Clear VRAM)", variant="primary"
                        )
                    spk_item = gr.Slider(
                        minimum=0,
                        maximum=2333,
                        step=1,
                        label="โปรดระบุหมายเลขผู้พูด (Please Select Speaker ID)",
                        value=0,
                        visible=False,
                        interactive=True,
                    )
                    vram_status_box = gr.Textbox(
                        label="สถานะโมเดลและหน่วยความจำ (Model & VRAM Console)",
                        value=PoliteLogger.web_event(
                            "INFO",
                            f"พร้อมใช้งาน | พบโมเดล {len(names)} ไฟล์ และดัชนี {len(index_paths)} ไฟล์ (เลือกโมเดลหรือกดรีเฟรชด้านบน)",
                            context="Model & VRAM",
                        ),
                        lines=4,
                        interactive=False,
                        visible=True,
                        elem_classes=["delta-console-box"],
                    )
                    clean_button.click(fn=clear_vram, inputs=[], outputs=[vram_status_box], api_name="infer_clean", queue=False)

                with gr.Tabs():
                    with gr.TabItem("การประมวลผลไฟล์เดี่ยว (Single File Processing)"):
                        with gr.Group():
                            with gr.Row():
                                with gr.Column():
                                    vc_transform0 = gr.Number(
                                        label="ปรับระดับเสียง (Pitch Shifting: Semitones, +12 Octave Up, -12 Octave Down)",
                                        value=session_mgr.get_value("vc_transform0", 0),
                                    )
                                    input_audio0 = gr.Textbox(
                                        label="เส้นทางไฟล์เสียงต้นฉบับ (Source Audio Path)",
                                        placeholder=os.path.join(now_dir, "Test.wav"),
                                        value=session_mgr.get_value("input_audio0", ""),
                                    )
                                    single_opt_dir0 = gr.Textbox(
                                        label="โฟลเดอร์ส่งออกไฟล์เดี่ยว + โอน oto.ini / .ds / .csv อัตโนมัติ (Optional Single Export Dir)",
                                        placeholder="เว้นว่างหากฟังตัวอย่างอย่างเดียว หรือระบุโฟลเดอร์เพื่อบันทึกไฟล์ + โอน oto.ini / .ds / .csv ทันที",
                                        value=session_mgr.get_value("single_opt_dir0", ""),
                                        interactive=True,
                                    )
                                    file_index1 = gr.Textbox(
                                        label="เส้นทางไฟล์ดัชนีระบุเอง (Custom Feature Index Path)",
                                        placeholder="assets/indices/model.index",
                                        value=session_mgr.get_value("file_index1", ""),
                                        interactive=True,
                                    )
                                    file_index2 = gr.Dropdown(
                                        label="เลือกไฟล์ดัชนีอัตโนมัติ (Auto-Select Index Path)",
                                        choices=index_paths,
                                        interactive=True,
                                    )
                                    f0method0 = gr.Radio(
                                        label="อัลกอริทึมวิเคราะห์ระดับเสียง (Pitch Extraction Algorithm)",
                                        choices=(
                                            ["pm", "harvest", "crepe", "rmvpe"]
                                            if config.dml is False
                                            else ["pm", "harvest", "rmvpe"]
                                        ),
                                        value=session_mgr.get_value("f0method0", "rmvpe"),
                                        interactive=True,
                                    )

                                with gr.Column():
                                    resample_sr0 = gr.Slider(
                                        minimum=0,
                                        maximum=48000,
                                        step=1,
                                        label="ปรับอัตราสุ่มตัวอย่างซ้ำ (Resampling Rate, 0 = Off)",
                                        value=session_mgr.get_value("resample_sr0", 0),
                                        interactive=True,
                                    )
                                    rms_mix_rate0 = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        label="ความเข้มข้นของการผสานระดับเสียง (Volume Envelope Mix Rate)",
                                        value=session_mgr.get_value("rms_mix_rate0", 0.25),
                                        interactive=True,
                                    )
                                    protect0 = gr.Slider(
                                        minimum=0,
                                        maximum=0.5,
                                        step=0.01,
                                        label="การปกป้องพยัญชนะและเสียงหายใจ (Breath & Consonant Protection, 0.5 = Off)",
                                        value=session_mgr.get_value("protect0", 0.40),
                                        interactive=True,
                                    )
                                    filter_radius0 = gr.Slider(
                                        minimum=0,
                                        maximum=7,
                                        step=1,
                                        label="รัศมีตัวกรองเสียงรบกวน (Median Filter Radius)",
                                        value=session_mgr.get_value("filter_radius0", 3),
                                        interactive=True,
                                    )
                                    index_rate1 = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        label="สัดส่วนการใช้อิทธิพลดัชนี (Index Influence Ratio)",
                                        value=session_mgr.get_value("index_rate1", 0.75),
                                        interactive=True,
                                    )
                                    f0_file = gr.File(
                                        label="ไฟล์เส้นโค้งระดับเสียง (F0 Curve File, Optional)",
                                        visible=False,
                                    )

                        with gr.Accordion("💡 ตัวอย่างการกรอกค่าที่ถูกต้อง & ปุ่มโหลดกรณีศึกษา (Inference Case Studies)", open=False):
                            gr.Markdown(
                                "คลิกปุ่มกรณีศึกษาด้านล่างเพื่อเติมค่า Pitch, Algorithm, Index Rate, Protect, Filter Radius และ RMS Mix ที่ถูกต้องทันที:"
                            )
                            with gr.Row():
                                btn_rvc_case1 = gr.Button("📋 เคส 1: เสียงร้องอารมณ์เต็ม (เพศเดียวกัน: Pitch 0)")
                                btn_rvc_case2 = gr.Button("📋 เคส 2: ชาย ➡️ หญิง (Pitch +12)")
                                btn_rvc_case3 = gr.Button("📋 เคส 3: หญิง ➡️ ชาย (Pitch -12)")
                                btn_rvc_case4 = gr.Button("📋 เคส 4: ต้นฉบับมีลม/นอยส์ (Filter 5)")

                        with gr.Group():
                            with gr.Column():
                                with gr.Row():
                                    but0 = gr.Button("▶️ เริ่มประมวลผล (Start Rendering)", variant="primary")
                                    cancel_single_btn = gr.Button("🛑 ยกเลิกคิวการเรนเดอร์ (Cancel Render Queue)", variant="stop")
                                with gr.Row():
                                    vc_output1 = gr.Textbox(
                                        label="สถานะการเรนเดอร์และโค้ดวิเคราะห์ (Render Status & Code Diagnostics)",
                                        value=PoliteLogger.web_event("INFO", "พร้อมรับคำสั่งแปลงเสียงไฟล์เดี่ยว — เลือกโมเดลและระบุไฟล์เสียงแล้วกดเริ่มประมวลผล", context="Single Render"),
                                        lines=8,
                                        interactive=False,
                                        elem_classes=["delta-console-box"],
                                    )
                                    vc_output2 = gr.Audio(
                                        label="ผลลัพธ์เสียงที่สมบูรณ์แบบ (Perfect-Length Output Audio)"
                                    )

                                single_render_event = but0.click(
                                    vc_single_safe,
                                    [
                                        sid0,
                                        spk_item,
                                        input_audio0,
                                        single_opt_dir0,
                                        vc_transform0,
                                        f0_file,
                                        f0method0,
                                        file_index1,
                                        file_index2,
                                        index_rate1,
                                        filter_radius0,
                                        resample_sr0,
                                        rms_mix_rate0,
                                        protect0,
                                    ],
                                    [vc_output1, vc_output2],
                                    api_name="infer_convert",
                                )
                                cancel_single_btn.click(
                                    fn=safe_cancel_process,
                                    inputs=[],
                                    outputs=[vc_output1],
                                    cancels=[single_render_event],
                                    queue=False,
                                )
                                btn_rvc_case1.click(
                                    lambda: (0, "rmvpe", 0.75, 0.40, 3, 0.25, PoliteLogger.web_event("INFO", "โหลดเคส 1: เสียงร้องอารมณ์เต็ม (Pitch=0, rmvpe, Index=0.75, Protect=0.40, Filter=3, RMS=0.25)", context="Preset")),
                                    [],
                                    [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                                    queue=False,
                                )
                                btn_rvc_case2.click(
                                    lambda: (12, "rmvpe", 0.72, 0.38, 3, 0.25, PoliteLogger.web_event("INFO", "โหลดเคส 2: ชาย -> หญิง (Pitch=+12, rmvpe, Index=0.72, Protect=0.38, Filter=3, RMS=0.25)", context="Preset")),
                                    [],
                                    [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                                    queue=False,
                                )
                                btn_rvc_case3.click(
                                    lambda: (-12, "rmvpe", 0.70, 0.42, 3, 0.30, PoliteLogger.web_event("INFO", "โหลดเคส 3: หญิง -> ชาย (Pitch=-12, rmvpe, Index=0.70, Protect=0.42, Filter=3, RMS=0.30)", context="Preset")),
                                    [],
                                    [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                                    queue=False,
                                )
                                btn_rvc_case4.click(
                                    lambda: (0, "rmvpe", 0.60, 0.33, 5, 0.20, PoliteLogger.web_event("INFO", "โหลดเคส 4: ต้นฉบับมีลม/นอยส์ (Pitch=0, rmvpe, Index=0.60, Protect=0.33, Filter=5, RMS=0.20)", context="Preset")),
                                    [],
                                    [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                                    queue=False,
                                )

                    with gr.TabItem("การประมวลผลแบบชุด — คิวเรนเดอร์ 3 คิว (3-Slot Ordered Batch Queue)"):
                        gr.Markdown(
                            "### 🔢 ระบบคิวเรนเดอร์แบบหมู่ 3 คิวตามลำดับ (Queue #1 บนสุดเริ่มเรนเดอร์ก่อนเสมอ → คิวที่ 2 → คิวที่ 3)\n"
                            "- เลือก **โมเดลเสียง (`.pth`)** และ **ไฟล์ดัชนี (`.index` จาก `assets/indices/`)** ล่วงหน้าแยกได้อิสระในแต่ละคิว\n"
                            "- รองรับการ **โอนไฟล์ `oto.ini`, ไฟล์สกุล `.ds` และ `.csv`** (รวมถึงเมทาดาต้า UTAU/OpenUtau/DiffSinger) จากโฟลเดอร์ต้นฉบับไปยังพื้นที่เป้าหมายโดยอัตโนมัติทันที"
                        )

                        # --- คิวที่ 1 (บนสุด — เรนเดอร์ก่อนเสมอ) ---
                        with gr.Group():
                            gr.HTML("<div class='delta-queue-badge'><b>🥇 คิวที่ 1 (Queue #1 — คิวบนสุด ได้รับการเรนเดอร์ก่อนเสมอ / Top Priority)</b></div>")
                            with gr.Row():
                                q1_enabled = gr.Checkbox(
                                    label="เปิดใช้งานคิวที่ 1 (Enable Queue #1)",
                                    value=session_mgr.get_value("q1_enabled", True),
                                    interactive=True,
                                )
                                q1_model = gr.Dropdown(
                                    label="1. เลือกโมเดลล่วงหน้า คิวที่ 1 (Queue #1 Model .pth)",
                                    choices=names,
                                    value=session_mgr.get_value("q1_model", names[0] if names else None),
                                    interactive=True,
                                )
                                file_index4 = gr.Dropdown(
                                    label="ดัชนีคิวที่ 1 อัตโนมัติ (Queue #1 Index — assets/indices/)",
                                    choices=index_paths,
                                    interactive=True,
                                )
                            with gr.Row():
                                dir_input = gr.Textbox(
                                    label="โฟลเดอร์ต้นฉบับ คิวที่ 1 (Queue #1 Source Dir — รองรับ oto.ini)",
                                    value=session_mgr.get_value("dir_input", ""),
                                    placeholder=os.path.join(now_dir, "dataset"),
                                )
                                opt_input = gr.Textbox(
                                    label="โฟลเดอร์ส่งออก คิวที่ 1 (Queue #1 Output Dir + oto.ini)",
                                    value=session_mgr.get_value("opt_input", os.path.join(now_dir, "opt_rvc")),
                                )
                            with gr.Row():
                                vc_transform1 = gr.Number(
                                    label="ปรับระดับเสียง คิวที่ 1 (Pitch #1)",
                                    value=session_mgr.get_value("vc_transform1", 0),
                                )
                                format1 = gr.Radio(
                                    label="รูปแบบไฟล์ คิวที่ 1 (Format #1)",
                                    choices=["wav", "flac", "mp3", "m4a"],
                                    value=session_mgr.get_value("format1", "wav"),
                                    interactive=True,
                                )
                                inputs = gr.File(
                                    file_count="multiple", label="หรือ อัปโหลดไฟล์เข้า คิวที่ 1 (รวม oto.ini ได้)"
                                )

                        gr.HTML("<hr class='delta-queue-divider' />")

                        # --- คิวที่ 2 (ลำดับที่ 2) ---
                        with gr.Group():
                            gr.HTML("<div class='delta-queue-badge'><b>🥈 คิวที่ 2 (Queue #2 — เรนเดอร์ลำดับที่ 2 หลังจบคิวที่ 1)</b></div>")
                            with gr.Row():
                                q2_enabled = gr.Checkbox(
                                    label="เปิดใช้งานคิวที่ 2 (Enable Queue #2)",
                                    value=session_mgr.get_value("q2_enabled", False),
                                    interactive=True,
                                )
                                q2_model = gr.Dropdown(
                                    label="2. เลือกโมเดลล่วงหน้า คิวที่ 2 (Queue #2 Model .pth)",
                                    choices=names,
                                    value=session_mgr.get_value("q2_model", None),
                                    interactive=True,
                                )
                                q2_index = gr.Dropdown(
                                    label="ดัชนีคิวที่ 2 อัตโนมัติ (Queue #2 Index — assets/indices/)",
                                    choices=index_paths,
                                    interactive=True,
                                )
                            with gr.Row():
                                q2_dir_input = gr.Textbox(
                                    label="โฟลเดอร์ต้นฉบับ คิวที่ 2 (Queue #2 Source Dir — รองรับ oto.ini)",
                                    value=session_mgr.get_value("q2_dir_input", ""),
                                    placeholder=os.path.join(now_dir, "dataset_q2"),
                                )
                                q2_opt_input = gr.Textbox(
                                    label="โฟลเดอร์ส่งออก คิวที่ 2 (Queue #2 Output Dir + oto.ini)",
                                    value=session_mgr.get_value("q2_opt_input", os.path.join(now_dir, "opt_rvc_q2")),
                                )
                            with gr.Row():
                                q2_pitch = gr.Number(
                                    label="ปรับระดับเสียง คิวที่ 2 (Pitch #2)",
                                    value=session_mgr.get_value("q2_pitch", 0),
                                )
                                q2_format = gr.Radio(
                                    label="รูปแบบไฟล์ คิวที่ 2 (Format #2)",
                                    choices=["wav", "flac", "mp3", "m4a"],
                                    value=session_mgr.get_value("q2_format", "wav"),
                                    interactive=True,
                                )

                        gr.HTML("<hr class='delta-queue-divider' />")

                        # --- คิวที่ 3 (ลำดับที่ 3) ---
                        with gr.Group():
                            gr.HTML("<div class='delta-queue-badge'><b>🥉 คิวที่ 3 (Queue #3 — เรนเดอร์ลำดับที่ 3 หลังจบคิวที่ 2)</b></div>")
                            with gr.Row():
                                q3_enabled = gr.Checkbox(
                                    label="เปิดใช้งานคิวที่ 3 (Enable Queue #3)",
                                    value=session_mgr.get_value("q3_enabled", False),
                                    interactive=True,
                                )
                                q3_model = gr.Dropdown(
                                    label="3. เลือกโมเดลล่วงหน้า คิวที่ 3 (Queue #3 Model .pth)",
                                    choices=names,
                                    value=session_mgr.get_value("q3_model", None),
                                    interactive=True,
                                )
                                q3_index = gr.Dropdown(
                                    label="ดัชนีคิวที่ 3 อัตโนมัติ (Queue #3 Index — assets/indices/)",
                                    choices=index_paths,
                                    interactive=True,
                                )
                            with gr.Row():
                                q3_dir_input = gr.Textbox(
                                    label="โฟลเดอร์ต้นฉบับ คิวที่ 3 (Queue #3 Source Dir — รองรับ oto.ini)",
                                    value=session_mgr.get_value("q3_dir_input", ""),
                                    placeholder=os.path.join(now_dir, "dataset_q3"),
                                )
                                q3_opt_input = gr.Textbox(
                                    label="โฟลเดอร์ส่งออก คิวที่ 3 (Queue #3 Output Dir + oto.ini)",
                                    value=session_mgr.get_value("q3_opt_input", os.path.join(now_dir, "opt_rvc_q3")),
                                )
                            with gr.Row():
                                q3_pitch = gr.Number(
                                    label="ปรับระดับเสียง คิวที่ 3 (Pitch #3)",
                                    value=session_mgr.get_value("q3_pitch", 0),
                                )
                                q3_format = gr.Radio(
                                    label="รูปแบบไฟล์ คิวที่ 3 (Format #3)",
                                    choices=["wav", "flac", "mp3", "m4a"],
                                    value=session_mgr.get_value("q3_format", "wav"),
                                    interactive=True,
                                )

                        gr.HTML("<hr class='delta-queue-divider' />")

                        # --- การตั้งค่าร่วมของระบบเรนเดอร์แบบหมู่ ---
                        with gr.Accordion("⚙️ พารามิเตอร์ร่วมสำหรับการเรนเดอร์แบบหมู่ทั้ง 3 คิว (Shared Batch Parameters)", open=True):
                            with gr.Row():
                                with gr.Column():
                                    file_index3 = gr.Textbox(
                                        label="เส้นทางไฟล์ดัชนีระบุเองสำหรับคิวที่ 1 (Optional Custom Index Path)",
                                        value=session_mgr.get_value("file_index3", ""),
                                        interactive=True,
                                    )
                                    f0method1 = gr.Radio(
                                        label="อัลกอริทึมวิเคราะห์ระดับเสียง (Pitch Extraction Algorithm)",
                                        choices=(
                                            ["pm", "harvest", "crepe", "rmvpe"]
                                            if config.dml is False
                                            else ["pm", "harvest", "rmvpe"]
                                        ),
                                        value=session_mgr.get_value("f0method1", "rmvpe"),
                                        interactive=True,
                                    )
                                with gr.Column():
                                    resample_sr1 = gr.Slider(
                                        minimum=0,
                                        maximum=48000,
                                        step=1,
                                        label="ปรับอัตราสุ่มตัวอย่างซ้ำ (Resampling Rate)",
                                        value=session_mgr.get_value("resample_sr1", 0),
                                        interactive=True,
                                    )
                                    rms_mix_rate1 = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        label="ความเข้มข้นของการผสานระดับเสียง (Volume Envelope Mix Rate)",
                                        value=session_mgr.get_value("rms_mix_rate1", 0.25),
                                        interactive=True,
                                    )
                                    protect1 = gr.Slider(
                                        minimum=0,
                                        maximum=0.5,
                                        step=0.01,
                                        label="การปกป้องพยัญชนะและเสียงหายใจ (Breath Protection)",
                                        value=session_mgr.get_value("protect1", 0.45),
                                        interactive=True,
                                    )
                                    filter_radius1 = gr.Slider(
                                        minimum=0,
                                        maximum=7,
                                        step=1,
                                        label="รัศมีตัวกรองเสียงรบกวน (Median Filter Radius)",
                                        value=session_mgr.get_value("filter_radius1", 1),
                                        interactive=True,
                                    )
                                    index_rate2 = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        label="สัดส่วนการใช้อิทธิพลดัชนี (Index Influence Ratio)",
                                        value=session_mgr.get_value("index_rate2", 0.75),
                                        interactive=True,
                                    )

                        with gr.Row():
                            but1 = gr.Button(
                                "▶️ เริ่มเรนเดอร์ตามลำดับคิว 1 → 2 → 3 (Start Ordered Batch Queue)", variant="primary"
                            )
                            but1_bg = gr.Button(
                                "🛡️ รันคิว 1 → 2 → 3 แบบพื้นหลัง (Background — ปิดหน้าเว็บได้)", variant="primary"
                            )
                            but1_reconnect = gr.Button("🔄 ดึงสถานะงานพื้นหลังล่าสุด")
                            cancel_btn = gr.Button("🛑 ยกเลิกคิวทั้งหมด (Cancel All Queues)", variant="stop")
                        vc_output3 = gr.Textbox(
                            label="สถานะคิวการเรนเดอร์แบบหมู่ทั้ง 3 คิวและการส่งออก oto.ini (3-Queue Batch & oto.ini Status)",
                            value=job_mgr.get_status_text("batch_render"),
                            lines=12,
                            elem_classes=["delta-console-box"],
                        )

                        q1_model.change(_auto_index_for_queue_model, [q1_model], [file_index4], queue=False)
                        q2_model.change(_auto_index_for_queue_model, [q2_model], [q2_index], queue=False)
                        q3_model.change(_auto_index_for_queue_model, [q3_model], [q3_index], queue=False)

                        render_event = but1.click(
                            run_batch_queue_3slots,
                            [
                                sid0,
                                spk_item,
                                q1_enabled, q1_model, dir_input, opt_input, vc_transform1, file_index4, format1, inputs,
                                q2_enabled, q2_model, q2_dir_input, q2_opt_input, q2_pitch, q2_index, q2_format,
                                q3_enabled, q3_model, q3_dir_input, q3_opt_input, q3_pitch, q3_index, q3_format,
                                f0method1, file_index3, index_rate2, filter_radius1, resample_sr1, rms_mix_rate1, protect1,
                            ],
                            [vc_output3],
                            api_name="infer_convert_batch",
                        )
                        but1_bg.click(
                            start_batch_queue_background,
                            [
                                sid0,
                                spk_item,
                                q1_enabled, q1_model, dir_input, opt_input, vc_transform1, file_index4, format1,
                                q2_enabled, q2_model, q2_dir_input, q2_opt_input, q2_pitch, q2_index, q2_format,
                                q3_enabled, q3_model, q3_dir_input, q3_opt_input, q3_pitch, q3_index, q3_format,
                                f0method1, file_index3, index_rate2, filter_radius1, resample_sr1, rms_mix_rate1, protect1,
                            ],
                            [vc_output3],
                            queue=False,
                        )
                        but1_reconnect.click(
                            lambda: job_mgr.get_status_text("batch_render"),
                            [],
                            [vc_output3],
                            queue=False,
                        )
                        cancel_btn.click(
                            fn=safe_cancel_process,
                            inputs=[],
                            outputs=[vc_output3],
                            cancels=[render_event],
                            queue=False,
                        )

                refresh_button.click(
                    fn=_refresh_choices_with_status,
                    inputs=[],
                    outputs=[sid0, file_index2, q1_model, file_index4, q2_model, q2_index, q3_model, q3_index, vram_status_box],
                    api_name="infer_refresh",
                    queue=False,
                )
                sid0.change(
                    fn=_on_select_model,
                    inputs=[sid0, protect0, protect1],
                    outputs=[spk_item, protect0, protect1, file_index2, file_index4, vram_status_box],
                    api_name="infer_change_voice",
                )

            with gr.TabItem("🎙️ จัดเตรียมคลังเสียง OpenUtau (OpenUtau VB Maker)"):
                gr.Markdown(
                    "### 🎙️ ระบบจัดเตรียมคลังเสียง OpenUtau\n"
                    "- อ่านไฟล์ต้นฉบับจาก `\\For OpenUtau VB Making\\A Voicebank File`\n"
                    "- แยกโฟลเดอร์ **ไฟล์เสียงที่เรนเดอร์** ออกจาก **โฟลเดอร์ชุดคลังเสียง OpenUtau** อย่างชัดเจน\n"
                    "- คัดลอกไฟล์ **`oto.ini`** จากจุดที่เรนเดอร์/ต้นทางมาด้วยเสมอเมื่อเริ่มงาน และทำงานต่อในพื้นหลังแม้ปิดหน้าเว็บ"
                )
                with gr.Row():
                    ou_vb_name = gr.Textbox(
                        label="ชื่อคลังเสียง OpenUtau (Voicebank Name)",
                        value=session_mgr.get_value("ou_vb_name", "DELTA_OpenUtau_VB"),
                    )
                    ou_source_dir = gr.Textbox(
                        label=f"โฟลเดอร์ต้นฉบับ (ค่าเริ่มต้น: \\{DEFAULT_VB_SOURCE_REL})",
                        value=session_mgr.get_value("ou_source_dir", resolve_vb_source_dir(now_dir)),
                    )
                with gr.Row():
                    ou_render_dir = gr.Textbox(
                        label="1. โฟลเดอร์เก็บไฟล์เสียงที่เรนเดอร์ (แยกเฉพาะไฟล์เสียงเรนเดอร์)",
                        value=session_mgr.get_value(
                            "ou_render_dir",
                            os.path.join(now_dir, "opt", "OpenUtau_Rendered_Audio"),
                        ),
                    )
                    ou_vb_out_dir = gr.Textbox(
                        label="2. โฟลเดอร์ปลายทางชุดคลังเสียง OpenUtau (Voicebank Package พร้อม oto.ini)",
                        value=session_mgr.get_value(
                            "ou_vb_out_dir",
                            os.path.join(now_dir, "UTAU_Export"),
                        ),
                    )
                with gr.Row():
                    ou_scan_btn = gr.Button("🔎 สแกนไฟล์ต้นฉบับ & oto.ini")
                    ou_start_btn = gr.Button("🚀 เริ่มจัดเตรียมคลังเสียง (Background Mode)", variant="primary")
                    ou_refresh_btn = gr.Button("🔄 ดึงสถานะงานล่าสุด (Reconnect)")
                    ou_cancel_btn = gr.Button("🛑 ยกเลิกงาน", variant="stop")

                ou_status_box = gr.Textbox(
                    label="สถานะการจัดเตรียมคลังเสียง OpenUtau (Persistent Log)",
                    value=job_mgr.get_status_text("openutau_vb"),
                    lines=12,
                    interactive=False,
                    elem_classes=["delta-console-box"],
                )

                def _ou_scan_action(vb_name, src_dir, rnd_dir, vb_dir):
                    session_mgr.save_fields({
                        "ou_vb_name": vb_name,
                        "ou_source_dir": src_dir,
                        "ou_render_dir": rnd_dir,
                        "ou_vb_out_dir": vb_dir,
                    })
                    info = scan_voicebank_source(resolve_vb_source_dir(now_dir, src_dir))
                    return info["summary"]

                def _ou_start_action(vb_name, src_dir, rnd_dir, vb_dir):
                    session_mgr.save_fields({
                        "ou_vb_name": vb_name,
                        "ou_source_dir": src_dir,
                        "ou_render_dir": rnd_dir,
                        "ou_vb_out_dir": vb_dir,
                    })
                    return job_mgr.start_job(
                        job_key="openutau_vb",
                        title=f"OpenUtau VB: {vb_name}",
                        target_fn=run_openutau_vb_pipeline,
                        kwargs={
                            "project_root": now_dir,
                            "vb_name": vb_name,
                            "source_dir": src_dir,
                            "render_output_dir": rnd_dir,
                            "vb_package_dir": vb_dir,
                        },
                    )

                ou_scan_btn.click(
                    _ou_scan_action,
                    [ou_vb_name, ou_source_dir, ou_render_dir, ou_vb_out_dir],
                    [ou_status_box],
                    queue=False,
                )
                ou_start_btn.click(
                    _ou_start_action,
                    [ou_vb_name, ou_source_dir, ou_render_dir, ou_vb_out_dir],
                    [ou_status_box],
                    queue=False,
                )
                ou_refresh_btn.click(
                    lambda: job_mgr.get_status_text("openutau_vb"),
                    [],
                    [ou_status_box],
                    queue=False,
                )
                ou_cancel_btn.click(
                    lambda: job_mgr.cancel_job("openutau_vb"),
                    [],
                    [ou_status_box],
                    queue=False,
                )

            with gr.TabItem("เครื่องมือแยกเสียง (UVR5 Separation)"):
                with gr.Group():
                    gr.Markdown(
                        "ระบบแยกเสียงร้องและเสียงดนตรีด้วยโมเดล UVR5 เพื่อเตรียมไฟล์เสียงก่อนเข้าสู่กระบวนการ RVC"
                    )
                    with gr.Row():
                        with gr.Column():
                            dir_wav_input = gr.Textbox(
                                label="โฟลเดอร์เสียงต้นฉบับ (Input Audio Directory)",
                                placeholder=os.path.join(now_dir, "Input_UVR"),
                                value=session_mgr.get_value("dir_wav_input", ""),
                            )
                            wav_inputs = gr.File(
                                file_count="multiple",
                                label="หรือ อัปโหลดไฟล์เสียง (Or Upload Audio Files)",
                            )
                        with gr.Column():
                            model_choose = gr.Dropdown(
                                label="เลือกโมเดล (Select Model)", choices=uvr5_names
                            )
                            agg = gr.Slider(
                                minimum=0,
                                maximum=20,
                                step=1,
                                label="ความดุดันในการสกัดเสียง (Aggressiveness)",
                                value=10,
                                interactive=True,
                                visible=False,
                            )
                            opt_vocal_root = gr.Textbox(
                                label="โฟลเดอร์สำหรับเสียงหลัก (Output Vocal Directory)",
                                value=session_mgr.get_value("opt_vocal_root", "opt"),
                            )
                            opt_ins_root = gr.Textbox(
                                label="โฟลเดอร์สำหรับเสียงดนตรี (Output Instrument Directory)",
                                value=session_mgr.get_value("opt_ins_root", "opt"),
                            )
                            format0 = gr.Radio(
                                label="รูปแบบไฟล์ (Export Format)",
                                choices=["wav", "flac", "mp3", "m4a"],
                                value=session_mgr.get_value("format0", "flac"),
                                interactive=True,
                            )
                    but2 = gr.Button("▶️ เริ่มการแยกเสียง (Start Separation)", variant="primary")
                    vc_output4 = gr.Textbox(
                        label="สถานะการแยกเสียง UVR5 (UVR5 Operation Console)",
                        value=PoliteLogger.web_event("INFO", "พร้อมแยกเสียงร้อง/ดนตรีด้วย UVR5 — เลือกโมเดลและระบุไฟล์แล้วกดเริ่มการแยกเสียง", context="UVR5"),
                        lines=8,
                        interactive=False,
                        elem_classes=["delta-console-box"],
                    )
                    but2.click(
                        uvr_safe,
                        [
                            model_choose,
                            dir_wav_input,
                            opt_vocal_root,
                            wav_inputs,
                            opt_ins_root,
                            agg,
                            format0,
                        ],
                        [vc_output4],
                        api_name="uvr_convert",
                    )

            with gr.TabItem("การฝึกสอนโมเดล RVC (Training)"):
                gr.Markdown("ตั้งค่าและดำเนินการฝึกสอนโมเดลเสียง RVC ของคุณ (Setup and execute RVC voice model training).")
                with gr.Accordion("💡 ตัวอย่างการกรอกค่าที่ถูกต้อง & ปุ่มโหลดกรณีศึกษาการเทรน (Training Case Studies)", open=False):
                    gr.Markdown(
                        "- **ชื่อการทดลอง:** ใช้ภาษาอังกฤษไม่มีเว้นวรรค เช่น `KochujangAI_v3`\n"
                        "- **โฟลเดอร์ชุดข้อมูล:** วางไฟล์เสียงร้องสะอาด `.wav` ความยาวรวม 5–15 นาที ใน `dataset/<ชื่อนักร้อง>`\n"
                        "- กดปุ่มกรณีศึกษาด้านล่างเพื่อเติมค่าที่เหมาะสมกับสเปกเครื่องของคุณทันที:"
                    )
                    with gr.Row():
                        btn_tr_case_std = gr.Button("📋 เคส A: เทรนมาตรฐาน GPU 6–8GB (40k / v2 / Batch 6 / 200 รอบ)")
                        btn_tr_case_cpu = gr.Button("📋 เคส B: เครื่อง CPU หรือ VRAM 4GB (40k / v2 / Batch 2 / 150 รอบ)")
                        btn_tr_case_hq = gr.Button("📋 เคส C: สตูดิโอสูงสุด GPU 12GB+ (48k / v2 / Batch 8 / 300 รอบ)")
                with gr.Row():
                    exp_dir1 = gr.Textbox(
                        label="ชื่อการทดลอง (Experiment Name)",
                        value=session_mgr.get_value("exp_dir1", "RVC_Model"),
                    )
                    sr2 = gr.Radio(
                        label="อัตราการสุ่มตัวอย่างเป้าหมาย (Target Sample Rate)",
                        choices=["40k", "48k"],
                        value=session_mgr.get_value("sr2", "40k"),
                        interactive=True,
                    )
                    if_f0_3 = gr.Radio(
                        label="ใช้การชี้นำระดับเสียงหรือไม่? (Use Pitch Guidance?)",
                        choices=[True, False],
                        value=session_mgr.get_value("if_f0_3", True),
                        interactive=True,
                    )
                    version19 = gr.Radio(
                        label="เวอร์ชันของโมเดล (Model Version)",
                        choices=["v1", "v2"],
                        value=session_mgr.get_value("version19", "v2"),
                        interactive=True,
                    )
                    np7 = gr.Slider(
                        minimum=1,
                        maximum=max(1, config.n_cpu),
                        step=1,
                        label="เธรด CPU ที่ใช้ (CPU Threads Used)",
                        value=session_mgr.get_value("np7", max(1, int(np.ceil(config.n_cpu / 1.5)))),
                        interactive=True,
                    )

                with gr.Group():
                    with gr.Row():
                        trainset_dir4 = gr.Textbox(
                            label="โฟลเดอร์ชุดข้อมูล (Dataset Directory)",
                            value=session_mgr.get_value("trainset_dir4", os.path.join(now_dir, "dataset")),
                        )
                        spk_id5 = gr.Slider(
                            minimum=0, maximum=4, step=1, label="หมายเลขผู้พูด (Speaker ID)", value=0, interactive=True
                        )
                        but_prep = gr.Button("⚙️ ประมวลผลข้อมูล (Process Data)", variant="primary")
                        info1 = gr.Textbox(
                            label="สถานะการเตรียมข้อมูลเต็มระบบ (Preprocess Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมเตรียมและตัดแบ่งชุดข้อมูลเสียง (Step 1/3)", context="Preprocess"),
                            lines=6,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                        but_prep.click(
                            preprocess_dataset,
                            [trainset_dir4, exp_dir1, sr2, np7],
                            [info1],
                            api_name="train_preprocess",
                        )

                with gr.Group():
                    with gr.Row():
                        with gr.Column():
                            gpus6 = gr.Textbox(
                                label="หมายเลข GPU (GPU IDs)",
                                value=gpus,
                                interactive=True,
                                visible=F0GPUVisible,
                            )
                            gpu_info9 = gr.Textbox(
                                label="ข้อมูลระบบฮาร์ดแวร์ (Hardware Info)",
                                value=gpu_info,
                                visible=F0GPUVisible,
                            )
                        with gr.Column():
                            f0method8 = gr.Radio(
                                label="อัลกอริทึมสกัดระดับเสียง (Pitch Extraction Algorithm)",
                                choices=["pm", "harvest", "dio", "rmvpe", "rmvpe_gpu"],
                                value=session_mgr.get_value("f0method8", "rmvpe"),
                                interactive=True,
                            )
                            gpus_rmvpe = gr.Textbox(
                                label="GPU สำหรับ RMVPE (GPUs for RMVPE)",
                                value=gpus,
                                interactive=True,
                                visible=F0GPUVisible,
                            )
                        but_feat = gr.Button("⚙️ สกัดคุณลักษณะเสียง (Extract Features)", variant="primary")
                        info2 = gr.Textbox(
                            label="สถานะการสกัดคุณลักษณะเต็มระบบ (Feature Extraction Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมสกัดระดับเสียง F0 และคุณลักษณะ HuBERT (Step 2/3)", context="Feature Extract"),
                            lines=8,
                            max_lines=12,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                        f0method8.change(fn=change_f0_method, inputs=[f0method8], outputs=[gpus_rmvpe], queue=False)
                        but_feat.click(
                            extract_f0_feature,
                            [gpus6, np7, f0method8, if_f0_3, exp_dir1, version19, gpus_rmvpe],
                            [info2],
                            api_name="train_extract_f0_feature",
                        )

                with gr.Group():
                    with gr.Row():
                        save_epoch10 = gr.Slider(
                            minimum=1,
                            maximum=50,
                            step=1,
                            label="ความถี่ในการบันทึก / รอบ (Save Frequency)",
                            value=session_mgr.get_value("save_epoch10", 40),
                            interactive=True,
                        )
                        total_epoch11 = gr.Slider(
                            minimum=2,
                            maximum=1000,
                            step=1,
                            label="จำนวนรอบทั้งหมด (Total Epochs)",
                            value=session_mgr.get_value("total_epoch11", 200),
                            interactive=True,
                        )
                        batch_size12 = gr.Slider(
                            minimum=1,
                            maximum=40,
                            step=1,
                            label="ขนาดแบทช์ต่อ GPU (Batch Size per GPU)",
                            value=session_mgr.get_value("batch_size12", default_batch_size),
                            interactive=True,
                        )
                        if_save_latest13 = gr.Radio(
                            label="บันทึกเฉพาะโมเดลล่าสุด? (Save only latest?)", choices=["Yes", "No"], value="Yes", interactive=True
                        )
                        if_cache_gpu17 = gr.Radio(
                            label="แคชข้อมูลลง VRAM? (Cache to VRAM?)", choices=["Yes", "No"], value="Yes" if if_gpu_ok else "No", interactive=True
                        )
                        if_save_every_weights18 = gr.Radio(
                            label="บันทึกไฟล์น้ำหนักเป็นระยะ? (Save weights periodically?)", choices=["Yes", "No"], value="Yes", interactive=True
                        )

                    _init_ver = session_mgr.get_value("version19", "v2")
                    _init_f0 = session_mgr.get_value("if_f0_3", True)
                    _init_sr = session_mgr.get_value("sr2", "40k")
                    default_g, default_d = get_pretrained_models(
                        "_v2" if _init_ver == "v2" else "",
                        "f0" if _init_f0 else "",
                        _init_sr,
                    )
                    with gr.Row():
                        pretrained_G14 = gr.Textbox(
                            label="โมเดลพื้นฐาน G (Pretrained G)", value=default_g, interactive=True
                        )
                        pretrained_D15 = gr.Textbox(
                            label="โมเดลพื้นฐาน D (Pretrained D)", value=default_d, interactive=True
                        )

                        sr2.change(change_sr2, [sr2, if_f0_3, version19], [pretrained_G14, pretrained_D15], queue=False)
                        version19.change(
                            change_version19, [sr2, if_f0_3, version19], [pretrained_G14, pretrained_D15, sr2], queue=False
                        )
                        if_f0_3.change(
                            change_f0, [if_f0_3, sr2, version19], [f0method8, gpus_rmvpe, pretrained_G14, pretrained_D15], queue=False
                        )
                        gpus16 = gr.Textbox(
                            label="GPU สำหรับฝึกสอน (GPUs for Training)", value=gpus, interactive=True
                        )

                        but3 = gr.Button("🚀 เริ่มฝึกสอนโมเดล (Train Model)", variant="primary")
                        but_stop_train = gr.Button("🛑 หยุดและบันทึกโมเดล (Stop & Save)", variant="stop")
                        but4 = gr.Button("📈 ฝึกสอนดัชนีคุณลักษณะ (Train Feature Index)", variant="primary")
                        but5 = gr.Button("⚡ ฝึกสอนอัตโนมัติแบบครบวงจร (One-Click Training)", variant="primary")
                        info3 = gr.Textbox(
                            label="สถานะการเทรนโมเดลเต็มระบบ (Full-System Training Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมเริ่มการฝึกสอนโมเดล RVC และสร้างดัชนี FAISS (Step 3/3) — ผลเทรนทุกขั้นตอนจะแสดงทั้งที่นี่และใน CMD", context="Training"),
                            lines=10,
                            max_lines=16,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )

                        _all_choice_outputs = [sid0, file_index2, q1_model, file_index4, q2_model, q2_index, q3_model, q3_index]
                        but_stop_train.click(
                            fn=stop_active_training,
                            inputs=[],
                            outputs=[info3],
                            queue=False,
                        ).then(
                            fn=change_choices,
                            inputs=[],
                            outputs=_all_choice_outputs,
                            queue=False,
                        )
                        but3.click(
                            click_train,
                            [
                                exp_dir1,
                                sr2,
                                if_f0_3,
                                spk_id5,
                                save_epoch10,
                                total_epoch11,
                                batch_size12,
                                if_save_latest13,
                                pretrained_G14,
                                pretrained_D15,
                                gpus16,
                                if_cache_gpu17,
                                if_save_every_weights18,
                                version19,
                            ],
                            info3,
                            api_name="train_start",
                        ).then(
                            fn=change_choices,
                            inputs=[],
                            outputs=_all_choice_outputs,
                            queue=False,
                        )
                        but4.click(train_index, [exp_dir1, version19], info3, api_name="train_index").then(
                            fn=change_choices,
                            inputs=[],
                            outputs=_all_choice_outputs,
                            queue=False,
                        )
                        but5.click(
                            train1key,
                            [
                                exp_dir1,
                                sr2,
                                if_f0_3,
                                trainset_dir4,
                                spk_id5,
                                np7,
                                f0method8,
                                save_epoch10,
                                total_epoch11,
                                batch_size12,
                                if_save_latest13,
                                pretrained_G14,
                                pretrained_D15,
                                gpus16,
                                if_cache_gpu17,
                                if_save_every_weights18,
                                version19,
                                gpus_rmvpe,
                            ],
                            info3,
                            api_name="train_start_all",
                        ).then(
                            fn=change_choices,
                            inputs=[],
                            outputs=_all_choice_outputs,
                            queue=False,
                        )
                        btn_tr_case_std.click(
                            lambda: ("KochujangAI_v3", "40k", True, "v2", 40, 200, 6, PoliteLogger.web_event("INFO", "โหลดเคส A (มาตรฐาน 40k/v2/Batch=6/200 รอบ) เรียบร้อยแล้ว", context="Training Preset")),
                            [],
                            [exp_dir1, sr2, if_f0_3, version19, save_epoch10, total_epoch11, batch_size12, info3],
                            queue=False,
                        )
                        btn_tr_case_cpu.click(
                            lambda: ("Andromeda_CPU", "40k", True, "v2", 25, 150, 2, PoliteLogger.web_event("INFO", "โหลดเคส B (CPU/DirectML ประหยัดแรม 40k/v2/Batch=2/150 รอบ) เรียบร้อยแล้ว", context="Training Preset")),
                            [],
                            [exp_dir1, sr2, if_f0_3, version19, save_epoch10, total_epoch11, batch_size12, info3],
                            queue=False,
                        )
                        btn_tr_case_hq.click(
                            lambda: ("DeltaVocal_48k", "48k", True, "v2", 50, 300, 8, PoliteLogger.web_event("INFO", "โหลดเคส C (สตูดิโอ 48k/v2/Batch=8/300 รอบ) เรียบร้อยแล้ว", context="Training Preset")),
                            [],
                            [exp_dir1, sr2, if_f0_3, version19, save_epoch10, total_epoch11, batch_size12, info3],
                            queue=False,
                        )

            with gr.TabItem("การจัดการจุดตรวจสอบ RVC (CKPT Processing)"):
                with gr.Group():
                    gr.Markdown("การผสานโมเดล RVC (Model Fusion/Merging)")
                    with gr.Row():
                        ckpt_a = gr.Textbox(label="เส้นทางโมเดล A (Model A Path)", value="", interactive=True)
                        ckpt_b = gr.Textbox(label="เส้นทางโมเดล B (Model B Path)", value="", interactive=True)
                        alpha_a = gr.Slider(
                            minimum=0, maximum=1, label="น้ำหนักโมเดล A (Model A Weight)", value=0.5, interactive=True
                        )
                    with gr.Row():
                        sr_ = gr.Radio(
                            label="อัตราสุ่มตัวอย่าง (Target Sample Rate)", choices=["40k", "48k"], value="40k", interactive=True
                        )
                        if_f0_ = gr.Radio(
                            label="มีระดับเสียงนำทางหรือไม่? (Pitch Guidance?)", choices=["Yes", "No"], value="Yes", interactive=True
                        )
                        info__ = gr.Textbox(label="ข้อมูลโมเดล (Model Info)", value="", max_lines=8, interactive=True)
                        name_to_save0 = gr.Textbox(label="ชื่อบันทึกไฟล์ (Save Name)", value="", max_lines=1, interactive=True)
                        version_2 = gr.Radio(
                            label="เวอร์ชันโมเดล (Model Version)", choices=["v1", "v2"], value="v2", interactive=True
                        )
                    with gr.Row():
                        but6 = gr.Button("🔗 ผสานโมเดล (Merge Models)", variant="primary")
                        info4 = gr.Textbox(
                            label="สถานะการผสานโมเดล (Merge Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมผสานโมเดล RVC (Model A + Model B)", context="CKPT Merge"),
                            lines=5,
                            max_lines=10,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                    but6.click(
                        _ckpt_merge_safe,
                        [ckpt_a, ckpt_b, alpha_a, sr_, if_f0_, info__, name_to_save0, version_2],
                        info4,
                        api_name="ckpt_merge",
                    )

                with gr.Group():
                    gr.Markdown("แก้ไขข้อมูลโมเดล RVC (Modify Model Information)")
                    with gr.Row():
                        ckpt_path0 = gr.Textbox(label="เส้นทางไฟล์โมเดล (Model Path)", value="", interactive=True)
                        info_ = gr.Textbox(
                            label="ข้อมูลที่ต้องการปรับปรุง (Info to modify)", value="", max_lines=8, interactive=True
                        )
                        name_to_save1 = gr.Textbox(
                            label="ชื่อไฟล์ใหม่ (New File Name)", value="", max_lines=8, interactive=True
                        )
                    with gr.Row():
                        but7 = gr.Button("💾 บันทึกการแก้ไข (Modify & Save)", variant="primary")
                        info5 = gr.Textbox(
                            label="สถานะการแก้ไขข้อมูลโมเดล (Modify Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมแก้ไขเมทาดาต้าของไฟล์โมเดล .pth", context="CKPT Modify"),
                            lines=5,
                            max_lines=10,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                    but7.click(
                        _ckpt_modify_safe,
                        [ckpt_path0, info_, name_to_save1],
                        info5,
                        api_name="ckpt_modify",
                    )

                with gr.Group():
                    gr.Markdown("ตรวจสอบข้อมูลโมเดล RVC (View Model Information)")
                    with gr.Row():
                        ckpt_path1 = gr.Textbox(label="เส้นทางไฟล์โมเดล (Model Path)", value="", interactive=True)
                        but8 = gr.Button("🔎 ตรวจสอบ (Check Info)", variant="primary")
                        info6 = gr.Textbox(
                            label="รายละเอียดโมเดล (Inspect Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมตรวจสอบข้อมูลภายในไฟล์โมเดล .pth", context="CKPT Inspect"),
                            lines=5,
                            max_lines=10,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                    but8.click(
                        _ckpt_show_safe,
                        [ckpt_path1],
                        info6,
                        api_name="ckpt_show",
                    )

                with gr.Group():
                    gr.Markdown("การดึงโมเดลย่อย RVC (Extract Small Model)")
                    with gr.Row():
                        ckpt_path2 = gr.Textbox(label="เส้นทางโมเดลหลัก (Large Model Path)", value="", interactive=True)
                        save_name = gr.Textbox(label="ชื่อบันทึกไฟล์ (Save Name)", value="", interactive=True)
                        sr__ = gr.Radio(
                            label="อัตราสุ่มตัวอย่าง (Sample Rate)", choices=["32k", "40k", "48k"], value="40k", interactive=True
                        )
                        if_f0__ = gr.Radio(
                            label="ชี้นำระดับเสียง? (Pitch Guidance?)", choices=["1", "0"], value="1", interactive=True
                        )
                        version_1 = gr.Radio(
                            label="เวอร์ชัน (Version)", choices=["v1", "v2"], value="v2", interactive=True
                        )
                        info___ = gr.Textbox(label="ข้อมูลโมเดล (Model Info)", value="", max_lines=8, interactive=True)
                        but9 = gr.Button("📥 ดึงโมเดล (Extract)", variant="primary")
                        info7 = gr.Textbox(
                            label="สถานะการดึงโมเดลย่อย (Extract Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมดึงโมเดล Inference ย่อยจากไฟล์ G_*.pth", context="CKPT Extract"),
                            lines=5,
                            max_lines=10,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                        ckpt_path2.change(change_info_, [ckpt_path2], [sr__, if_f0__, version_1], queue=False)
                    but9.click(
                        _ckpt_extract_safe,
                        [ckpt_path2, save_name, sr__, if_f0__, info___, version_1],
                        info7,
                        api_name="ckpt_extract",
                    )

                with gr.Group():
                    gr.Markdown("### 🔄 แปลงไฟล์ Acoustic Model (.ckpt) เป็นโมเดลสกุล (.pth)")
                    gr.Markdown("รองรับทั้งไฟล์ **DiffSinger Acoustic Model (`.ckpt`)** และ **RVC Generator (`.ckpt`)** โดยตัดข้อมูลเทรนส่วนเกินและบันทึกเป็น `.pth` แบบ Atomic พร้อมรีเฟรชรายการโมเดลให้อัตโนมัติ")
                    with gr.Row():
                        acoustic_ckpt_path = gr.Textbox(
                            label="เส้นทางไฟล์ Acoustic Model (.ckpt)",
                            placeholder="เช่น DiffSinger/checkpoints/MySinger/model_ckpt_steps_10000.ckpt",
                            value="",
                            interactive=True,
                        )
                        acoustic_save_name = gr.Textbox(
                            label="ชื่อบันทึกไฟล์โมเดล (.pth)",
                            placeholder="เว้นว่างเพื่อใช้ชื่อเดียวกับไฟล์ .ckpt ต้นฉบับ",
                            value="",
                            interactive=True,
                        )
                        acoustic_out_dir = gr.Textbox(
                            label="โฟลเดอร์ปลายทาง (เว้นว่าง = assets/weights)",
                            placeholder="assets/weights",
                            value="",
                            interactive=True,
                        )
                    with gr.Row():
                        acoustic_sr = gr.Radio(
                            label="อัตราสุ่มตัวอย่าง (Sample Rate)",
                            choices=["32k", "40k", "44.1k", "48k"],
                            value="44.1k",
                            interactive=True,
                        )
                        acoustic_f0 = gr.Radio(
                            label="ชี้นำระดับเสียง? (Pitch Guidance?)",
                            choices=["1", "0"],
                            value="1",
                            interactive=True,
                        )
                        acoustic_ver = gr.Radio(
                            label="เวอร์ชัน (Version)",
                            choices=["v2", "v1"],
                            value="v2",
                            interactive=True,
                        )
                        acoustic_info = gr.Textbox(
                            label="คำอธิบายโมเดล (Model Info)",
                            value="",
                            interactive=True,
                        )
                    with gr.Row():
                        but_acoustic_ckpt = gr.Button("🔄 แปลง Acoustic Model (.ckpt) -> (.pth)", variant="primary")
                        info_acoustic_ckpt = gr.Textbox(
                            label="สถานะการแปลง Acoustic Model (.ckpt -> .pth Console)",
                            value=PoliteLogger.web_event("INFO", "พร้อมแปลงไฟล์ Acoustic Model (.ckpt) เป็นโมเดลสกุล .pth", context="Acoustic CKPT->PTH"),
                            lines=6,
                            max_lines=12,
                            interactive=False,
                            elem_classes=["delta-console-box"],
                        )
                    but_acoustic_ckpt.click(
                        _convert_acoustic_ckpt_safe,
                        [acoustic_ckpt_path, acoustic_save_name, acoustic_out_dir, acoustic_sr, acoustic_f0, acoustic_ver, acoustic_info],
                        info_acoustic_ckpt,
                        api_name="ckpt_acoustic_to_pth",
                    ).then(
                        fn=change_choices,
                        inputs=[],
                        outputs=_all_choice_outputs,
                        queue=False,
                    )

            with gr.TabItem("ส่งออก ONNX สำหรับ RVC (ONNX Export)"):
                gr.Markdown("## การแปลงและเรนเดอร์โมเดล RVC เป็นไฟล์ ONNX (2 รูปแบบ)")
                gr.Markdown(
                    "- **แบบที่ 1:** เรนเดอร์มาใช้ธรรมดา (ได้ไฟล์ `.onnx` มาตรฐานสำหรับ RVC / ONNX Runtime)\n"
                    "- **แบบที่ 2:** เรนเดอร์เพื่อนำไปใช้กับ **Variance ของ DiffSinger AI** พร้อมสร้างไฟล์ **`<ชื่อนักร้อง>.emb`** และ **`dsconfig.yaml`** ที่มีฟังก์ชัน DiffSinger AI ครบครัน"
                )
                with gr.Row():
                    onnx_export_mode = gr.Radio(
                        label="เลือกรูปแบบการส่งออก ONNX (Export Mode)",
                        choices=[ONNX_MODE_STANDARD, ONNX_MODE_DS_VARIANCE],
                        value=ONNX_MODE_STANDARD,
                        interactive=True,
                    )
                with gr.Row():
                    ckpt_dir = gr.Textbox(label="1. เส้นทางโมเดล RVC (.pth)", value="", interactive=True)
                    onnx_dir = gr.Textbox(label="2. พาทส่งออกไฟล์ (.onnx) หรือโฟลเดอร์ปลายทาง", value="", interactive=True)
                with gr.Row(visible=False) as ds_variance_opts_row:
                    onnx_singer_name = gr.Textbox(
                        label="ชื่อนักร้องสำหรับไฟล์ .emb (เช่น ชื่อนักร้อง -> ชื่อนักร้อง.emb)",
                        placeholder="ระบุชื่อนักร้อง (เว้นว่างจะใช้ชื่อไฟล์ .pth ต้นทาง)",
                        value="",
                        interactive=True,
                    )
                    onnx_speaker_id = gr.Number(
                        label="หมายเลขผู้พูด (Speaker ID)",
                        value=0,
                        precision=0,
                        interactive=True,
                    )
                    onnx_hidden_size = gr.Dropdown(
                        label="ขนาดมิติเวกเตอร์ .emb (DiffSinger Hidden Size)",
                        choices=[256, 384, 512],
                        value=256,
                        interactive=True,
                    )
                onnx_export_mode.change(
                    fn=lambda m: gr.update(visible=("Variance" in str(m or ""))),
                    inputs=[onnx_export_mode],
                    outputs=[ds_variance_opts_row],
                    queue=False,
                )
                with gr.Row():
                    infoOnnx = gr.Textbox(
                        label="สถานะการส่งออก ONNX (ONNX Export Console)",
                        value=PoliteLogger.web_event("INFO", "พร้อมส่งออกโมเดล RVC (.pth) เป็นไฟล์ ONNX — เลือกรูปแบบที่ 1 (ธรรมดา) หรือรูปแบบที่ 2 (DiffSinger AI Variance + .emb)", context="ONNX Export"),
                        lines=7,
                        max_lines=14,
                        interactive=False,
                        elem_classes=["delta-console-box"],
                    )
                with gr.Row():
                    butOnnx = gr.Button("🚀 เริ่มส่งออกโมเดล ONNX (Export Model)", variant="primary")
                butOnnx.click(
                    export_onnx,
                    [ckpt_dir, onnx_dir, onnx_export_mode, onnx_singer_name, onnx_speaker_id, onnx_hidden_size],
                    infoOnnx,
                    api_name="export_onnx",
                )

        # กู้คืนข้อมูลที่กรอกชุดล่าสุด + ดึงสถานะงานพื้นหลังทั้งหมดอัตโนมัติเมื่อเปิดหน้าเว็บใหม่
        def _restore_session_and_jobs():
            return (
                _ui_staff_banner(),
                job_mgr.list_active_jobs_summary(),
                session_mgr.get_value("input_audio0", ""),
                session_mgr.get_value("single_opt_dir0", ""),
                session_mgr.get_value("dir_input", ""),
                session_mgr.get_value("opt_input", os.path.join(now_dir, "opt_rvc")),
                session_mgr.get_value("q2_dir_input", ""),
                session_mgr.get_value("q2_opt_input", os.path.join(now_dir, "opt_rvc_q2")),
                session_mgr.get_value("q3_dir_input", ""),
                session_mgr.get_value("q3_opt_input", os.path.join(now_dir, "opt_rvc_q3")),
                job_mgr.get_status_text("batch_render"),
                session_mgr.get_value("ou_vb_name", "DELTA_OpenUtau_VB"),
                session_mgr.get_value("ou_source_dir", resolve_vb_source_dir(now_dir)),
                session_mgr.get_value("ou_render_dir", os.path.join(now_dir, "opt", "OpenUtau_Rendered_Audio")),
                session_mgr.get_value("ou_vb_out_dir", os.path.join(now_dir, "UTAU_Export")),
                job_mgr.get_status_text("openutau_vb"),
                session_mgr.get_value("exp_dir1", "RVC_Model"),
                session_mgr.get_value("trainset_dir4", os.path.join(now_dir, "dataset")),
            )

        app.load(
            _restore_session_and_jobs,
            inputs=[],
            outputs=[
                staff_status_bar,
                global_job_bar,
                input_audio0,
                single_opt_dir0,
                dir_input,
                opt_input,
                q2_dir_input,
                q2_opt_input,
                q3_dir_input,
                q3_opt_input,
                vc_output3,
                ou_vb_name,
                ou_source_dir,
                ou_render_dir,
                ou_vb_out_dir,
                ou_status_box,
                exp_dir1,
                trainset_dir4,
            ],
            queue=False,
        )


    return app


def _launch_standalone_ui():
    """เปิดหน้า UI แบบ Standalone (ใช้เฉพาะกรณีไม่มี staff.py หรือระบุ --standalone-ui)"""
    app = build_ui(_staff_hub)
    try:
        queued_app = app.queue(default_concurrency_limit=12, max_size=64, status_update_rate=0.1)
    except TypeError:
        try:
            queued_app = app.queue(concurrency_count=12, max_size=64, status_update_rate=0.1)
        except TypeError:
            try:
                queued_app = app.queue(concurrency_count=12, max_size=64)
            except TypeError:
                try:
                    queued_app = app.queue(max_size=64)
                except TypeError:
                    queued_app = app.queue()

    target_port = _find_available_port(int(getattr(config, "listen_port", 9378) or 9378))
    logger.info(f"[INF] Launching RVC WebUI v6.2 (Standalone) on port {target_port}...")

    if config.iscolab:
        queued_app.launch(share=True)
    else:
        preferred_host = os.getenv("RVC_SERVER_NAME", "127.0.0.1")
        try:
            queued_app.launch(
                server_name=preferred_host,
                inbrowser=not config.noautoopen,
                server_port=target_port,
                quiet=True,
            )
        except ValueError as e:
            if "localhost is not accessible" in str(e) and preferred_host != "127.0.0.1":
                logger.warning(f"[WRN] {preferred_host} localhost check failed, retrying launch with 127.0.0.1...")
                queued_app.launch(
                    server_name="127.0.0.1",
                    inbrowser=not config.noautoopen,
                    server_port=target_port,
                    quiet=True,
                )
            else:
                raise e


if __name__ == "__main__":
    staff_py_path = os.path.join(now_dir, "staff.py")
    if "--standalone-ui" not in sys.argv and os.path.isfile(staff_py_path):
        logger.info("[INF] Found staff.py — delegating server startup to Staff Backend Hub (use --standalone-ui to bypass).")
        import staff as _staff_launcher
        _staff_launcher.main()
    else:
        _launch_standalone_ui()
