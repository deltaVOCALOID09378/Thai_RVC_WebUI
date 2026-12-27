# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 27/12/2569 BE (27 December 2026 CE)
# 2. File     : Program.py
# 3. Version  : 6.3
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project
# 5. Location : Program.py (Project Root Directory)
# 6. Changes  :
#    - v6.3: Set default Median Filter Radius (filter_radius0/filter_radius1) and all 4
#            quick presets to 0 to preserve natural pronunciation and opening breaths
#            without medfilt-induced breath artifacts, and sync launch log to v6.3.
#    - v6.2: Guard Windows asyncio _ProactorBasePipeTransport._call_connection_lost against
#            benign client-disconnect ConnectionResetError [WinError 10054] / 10053 / 10058
#            (prevents ERROR log spam during long-running WebUI sessions when browser tabs
#            close/refresh/reset), and sync launch log version to v6.2.
#    - v6.1: Added runtime\bin to PATH and Windows DLL search directories so consolidated
#            ffmpeg.exe/ffprobe.exe binaries resolve automatically from any entry point.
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
#    - v5.3: Fixed batch_render_tracker & background batch log freeze after 40 files (sliding-window diff),
#            added auto-load model guard when vc.net_g is None, and fixed _on_select_model false ready banner.
#    - v5.1: Fixed logging.basicConfig order (force=True), added atexit subprocess
#            cleanup, preserved ::1 in NO_PROXY, guarded _batch_render_lock in
#            background mode, fixed DirectML F0 live log polling, clamped np7/spk_id,
#            added Step 1/2 error gates in train1key, hardened FAISS float32/npy
#            filtering, and improved _find_available_port bind check.
#    - v5.2: Guarded optional python-dotenv import with actionable warning and
#            lightweight built-in .env fallback so missing dotenv never aborts boot.
#    - v5.5: Prevent duplicate/zombie training subprocesses with active train tracker and Stop Training
#            button, auto-sync logs/<exp>/config.json on SR/version changes, eliminate duplicate log lines
#            in preprocess/extract logs while keeping stderr capture, and sync startup Pretrained G/D
#            defaults with restored session settings.
#    - v5.6: Add single-instance stage locks for preprocess/extract/train1key (eliminates duplicate
#            concurrent runs and Windows WinError 5 collisions), wire graceful save-and-stop signal
#            (.stop_training) into Stop Training, pass sid0 into vc_single_safe + ensure_model_loaded()
#            for immediate use of freshly trained/updated .pth models, auto-refresh Inference model/index
#            dropdowns after training/index/stop, and optimize WebUI CSS paint for faster LCP.
#    - v5.7: Enable full dual-channel CMD + WebUI real-time mirroring for all RVC training stages
#            (Preprocess, F0, HuBERT, Train, FAISS Index, One-Click, and Stop) without duplicating
#            log file lines, with rich elapsed time, file count, and output size telemetry.
#    - v5.8: Fix ConnectionResetError (WinError 10054) in Windows asyncio proactor event loop
#            caused by taskkill /F /T closing subprocess stdout/stderr Pipe abruptly while daemon
#            reader threads are still blocked on for line in p.stdout:. Close Pipe handles before
#            terminate/kill in both _terminate_proc_tree() and SubprocessManager.terminate_all(),
#            and try graceful proc.terminate() before forceful proc.kill()/taskkill fallback.
#    - v5.9: Add pre-flight disk-space guard & stale *.tmp.pth cleanup in click_train() before
#            launching train.py, and surface actionable DISK-FULL diagnostics on training failure.
# ==============================================================================

import argparse
import asyncio
import atexit
import errno
import gc
import json
import logging
import os
import pathlib
import shutil
import socket
import subprocess
import sys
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

# 1. Environment & Path Setup
now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)
_runtime_bin_dir = os.path.join(now_dir, "runtime", "bin")
_path_entries = os.environ.get("PATH", "").split(os.pathsep)
for _extra_path in (now_dir, _runtime_bin_dir):
    if os.path.isdir(_extra_path) and _extra_path not in _path_entries:
        _path_entries.insert(0, _extra_path)
os.environ["PATH"] = os.pathsep.join(_path_entries)

# ลงทะเบียน DLL Search Directories สำหรับ Embedded Python บน Windows
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for _dll_rel in ("", "runtime", os.path.join("runtime", "bin"), os.path.join("runtime", "Library", "bin")):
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
DEFAULT_INDEX_ROOT = os.path.join(now_dir, "logs")
DEFAULT_UVR5_ROOT = os.path.join(now_dir, "assets", "uvr5_weights")
DEFAULT_RMVPE_ROOT = os.path.join(now_dir, "assets", "rmvpe")

os.environ.setdefault("weight_root", DEFAULT_WEIGHT_ROOT)
os.environ.setdefault("index_root", DEFAULT_INDEX_ROOT)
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
from infer.lib.train.process_ckpt import change_info, extract_small_model, merge, show_info
from infer.modules.openutau_vb_maker import (
    DEFAULT_VB_SOURCE_REL,
    resolve_vb_source_dir,
    run_openutau_vb_pipeline,
    scan_voicebank_source,
)
from infer.modules.session_manager import BackgroundJobManager, SessionBackupManager
from infer.modules.uvr5.modules import uvr
from infer.modules.vc.modules import VC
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


def _install_windows_asyncio_connection_reset_guard() -> None:
    """Suppress benign Windows ProactorEventLoop WinError 10054/10053/10058 noise
    raised inside _ProactorBasePipeTransport._call_connection_lost when a browser tab,
    WebSocket, or HTTP keep-alive client closes/resets a socket abruptly."""
    if os.name != "nt":
        return
    try:
        from asyncio import proactor_events

        transport_cls = getattr(proactor_events, "_ProactorBasePipeTransport", None)
        if transport_cls is None:
            return
        orig_call_connection_lost = getattr(transport_cls, "_call_connection_lost", None)
        if orig_call_connection_lost is None or getattr(
            orig_call_connection_lost, "_delta_win10054_guarded", False
        ):
            return

        _benign_winerrors = {10053, 10054, 10058}
        _benign_errnos = {
            getattr(errno, "ECONNRESET", -1),
            getattr(errno, "ECONNABORTED", -1),
            getattr(errno, "EPIPE", -1),
        }

        def _guarded_call_connection_lost(self, exc):
            try:
                return orig_call_connection_lost(self, exc)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                logger.debug("[NET] Ignored benign client disconnect during Proactor transport teardown.")
                return None
            except OSError as os_err:
                if (
                    getattr(os_err, "winerror", None) in _benign_winerrors
                    or getattr(os_err, "errno", None) in _benign_errnos
                ):
                    logger.debug(f"[NET] Ignored benign socket reset ({os_err}) during Proactor teardown.")
                    return None
                raise

        _guarded_call_connection_lost._delta_win10054_guarded = True
        transport_cls._call_connection_lost = _guarded_call_connection_lost
        logger.info("[INF] Windows asyncio Proactor WinError 10054 disconnect guard enabled.")
    except Exception as guard_err:
        logger.warning(f"[WRN] Could not install asyncio Proactor disconnect guard: {guard_err}")


_install_windows_asyncio_connection_reset_guard()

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

tmp = os.path.join(now_dir, "TEMP")
shutil.rmtree(tmp, ignore_errors=True)
for d in [tmp, DEFAULT_INDEX_ROOT, DEFAULT_WEIGHT_ROOT, DEFAULT_UVR5_ROOT, DEFAULT_RMVPE_ROOT]:
    os.makedirs(d, exist_ok=True)
os.environ["TEMP"] = tmp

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
index_root = os.getenv("index_root") or DEFAULT_INDEX_ROOT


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
                    # ปิด Pipe stdout/stderr ก่อนเพื่อป้องกัน ConnectionResetError
                    # (WinError 10054) บน Windows asyncio proactor เมื่อถูก taskkill
                    try:
                        if p.stdout is not None:
                            p.stdout.close()
                    except (OSError, ValueError):
                        pass
                    try:
                        if p.stderr is not None:
                            p.stderr.close()
                    except (OSError, ValueError):
                        pass

                    if os.name == "nt":
                        p.terminate()
                        sleep(0.3)
                        if p.poll() is None:
                            p.kill()
                        sleep(0.2)
                        if p.poll() is None:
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


subproc_mgr = SubprocessManager()
atexit.register(subproc_mgr.terminate_all)


def scan_rvc_assets():
    model_names = (
        [e.name for e in os.scandir(weight_root) if e.is_file() and e.name.endswith(".pth")]
        if os.path.exists(weight_root) else []
    )
    found_indexes = []
    if os.path.exists(index_root):
        for root, _, files in os.walk(index_root, topdown=False):
            for name in files:
                if name.endswith(".index") and "trained" not in name:
                    found_indexes.append(os.path.join(root, name).replace("\\", "/"))
    uvr_models = (
        [e.name[:-4] if e.name.lower().endswith(".pth") else e.name for e in os.scandir(weight_uvr5_root)
         if e.is_file() and (e.name.lower().endswith(".pth") or e.name.lower().endswith(".onnx"))]
        if os.path.exists(weight_uvr5_root) else []
    )
    return sorted(model_names), sorted(found_indexes), sorted(uvr_models)


names, index_paths, uvr5_names = scan_rvc_assets()


def _tail_log_file(log_path: str, max_lines: int = 120) -> str:
    if not log_path or not os.path.exists(log_path):
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            return "".join(deque(f, maxlen=max_lines))
    except Exception as e:
        return f"⚠️ [WRN] ไม่สามารถอ่านไฟล์ Log ได้: {e}"


def clear_vram():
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
        return gr.update(value="✅ คืนค่า VRAM และ RAM เรียบร้อยแล้ว", visible=True)
    except Exception as e:
        return gr.update(value=f"⚠️ คืนค่า VRAM ไม่สมบูรณ์: {e}", visible=True)


def vc_single_safe(
    model_name,
    spk_id,
    input_audio_path,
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
    """ห่อหุ้ม vc.vc_single เพื่อล้างเครื่องหมายคำพูดออกจากพาธ โหลด/รีโหลดโมเดลล่าสุดอัตโนมัติ และคืน VRAM"""
    clean_audio = _sanitize_path(input_audio_path)
    clean_idx1 = _sanitize_path(file_index)
    clean_idx2 = _sanitize_path(file_index2) if isinstance(file_index2, str) else file_index2

    session_mgr.save_fields({
        "input_audio0": clean_audio,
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
        return PoliteLogger.input_error("missing_input", "ไฟล์เสียงต้นฉบับ"), None
    if not os.path.isfile(clean_audio):
        return (
            PoliteLogger.input_error(
                "invalid_input_reason", reason=f"ไม่พบไฟล์ที่ {clean_audio}"
            ),
            None,
        )
    if clean_idx1 and not os.path.isfile(clean_idx1):
        return PoliteLogger.input_error("invalid_index"), None

    if hasattr(vc, "ensure_model_loaded"):
        if not vc.ensure_model_loaded(model_name):
            return (
                f"❌ [ERR] ยังไม่ได้เลือกหรือโหลดโมเดลเสียงเป้าหมายไม่สำเร็จ ({model_name or 'ไม่ได้เลือกโมเดล'}) — กรุณาเลือกไฟล์ .pth ที่ช่องด้านบน",
                None,
            )
    elif getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
        if model_name:
            vc.get_vc(model_name)
        if getattr(vc, "net_g", None) is None or getattr(vc, "pipeline", None) is None:
            return f"❌ [ERR] โหลดโมเดลเสียงเป้าหมายไม่สำเร็จ: {model_name}", None

    try:
        safe_spk = int(spk_id)
    except (TypeError, ValueError):
        safe_spk = 0
    try:
        return vc.vc_single(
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
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def uvr_safe(model_name, inp_root, save_root_vocal, paths, save_root_ins, agg, format0):
    """ห่อหุ้ม uvr เพื่อล้างเครื่องหมายคำพูดออกจากพาธโฟลเดอร์ บันทึกเซสชัน และคืน VRAM หลังแยกเสียง"""
    clean_inp = _sanitize_path(inp_root)
    if not model_name:
        yield "❌ [ERR] กรุณาเลือกโมเดล UVR5 ก่อนเริ่มการแยกเสียง"
        return
    if not clean_inp and not paths:
        yield "❌ [ERR] กรุณาระบุโฟลเดอร์เสียงต้นฉบับ หรืออัปโหลดไฟล์เสียง"
        return
    clean_vocal = _sanitize_path(save_root_vocal) or "opt"
    clean_ins = _sanitize_path(save_root_ins) or "opt"
    session_mgr.save_fields({
        "dir_wav_input": clean_inp,
        "opt_vocal_root": clean_vocal,
        "opt_ins_root": clean_ins,
        "format0": format0,
    })
    try:
        yield from uvr(model_name, clean_inp, clean_vocal, paths, clean_ins, agg, format0)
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
    res = vc.get_vc(sid, p0, p1)
    ver = getattr(vc, "version", "v2") or "v2"
    idx_val = (
        res[3].get("value", "")
        if isinstance(res, (list, tuple)) and len(res) > 3 and isinstance(res[3], dict)
        else ""
    )
    if sid and getattr(vc, "net_g", None) is not None:
        PoliteLogger.model_status_banner(
            sid, version=ver, index_path=idx_val, status="พร้อมใช้งาน", to_cmd=True
        )
    return res


def change_choices():
    current_names, current_indexes, _ = scan_rvc_assets()
    idx_upd = gr.update(choices=current_indexes)
    return gr.update(choices=current_names), idx_upd, idx_upd


def export_onnx(ModelPath, ExportedPath):
    try:
        clean_path = _sanitize_path(ModelPath)
        if not clean_path or not os.path.exists(clean_path):
            return "❌ [ERR] ไม่พบไฟล์โมเดล .pth กรุณาตรวจสอบเส้นทาง"
        from infer.modules.onnx.export import export_onnx as eo

        out_path = _sanitize_path(ExportedPath) if ExportedPath else clean_path.replace(".pth", ".onnx")
        if os.path.isdir(out_path):
            stem = os.path.splitext(os.path.basename(clean_path))[0]
            out_path = os.path.join(out_path, f"{stem}.onnx")
        elif not out_path.lower().endswith(".onnx"):
            out_path += ".onnx"

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        eo(clean_path, out_path)
        return f"✅ ส่งออกไฟล์สำเร็จ: {out_path}"
    except Exception as e:
        return f"❌ ส่งออกไม่สำเร็จ: {e}"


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
    """หยุดโปรเซสย่อยอย่างปลอดภัย: ปิด stdout/stderr Pipe ก่อนจึงค่อยสั่งหยุดโปรเซส
    ป้องกัน ConnectionResetError (WinError 10054) บน Windows asyncio proactor
    ที่เกิดจาก taskkill /F /T ปิดโปรเซสกะทันหันขณะที่ daemon thread ยังอ่าน Pipe ค้างอยู่"""
    if proc is None or proc.poll() is not None:
        return
    try:
        # ปิด Pipe stdout/stderr ก่อนเพื่อให้ daemon thread ที่อ่าน
        # (for line in p.stdout:) หลุดจากบล็อกและจบอย่างปลอดภัย
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except (OSError, ValueError):
            pass
        try:
            if proc.stderr is not None:
                proc.stderr.close()
        except (OSError, ValueError):
            pass

        if os.name == "nt":
            # พยายาม terminate แบบ graceful ก่อน (ส่ง CTRL-C / terminate signal)
            proc.terminate()
            sleep(0.3)
            if proc.poll() is None:
                proc.kill()
            sleep(0.2)
            # Fallback เฉพาะกรณีโปรเซสยังค้างอยู่เท่านั้น
            if proc.poll() is None:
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
            msg = f"🛑 [STOP] หยุดโปรเซสเตรียมข้อมูล/สกัดฟีเจอร์ (PID={stopped_stage_pids}) เรียบร้อยแล้ว"
            PoliteLogger.train_event("CANCELLED", msg, context="TrainStop")
            return msg
        msg = "ℹ️ [INF] ขณะนี้ไม่มีโปรเซสฝึกสอน RVC ที่กำลังทำงานอยู่"
        PoliteLogger.train_event("INFO", msg, context="TrainStop")
        return msg

    # ส่งสัญญาณให้ train.py บันทึก Checkpoint + ไฟล์ .pth พร้อมใช้งานก่อนปิดตัวอย่างปลอดภัย
    saved_gracefully = False
    if exp_dir and os.path.isdir(exp_dir):
        sig_path = os.path.join(exp_dir, ".stop_training")
        try:
            with open(sig_path, "w", encoding="utf-8") as sf_out:
                sf_out.write("stop_and_save\n")
            for _ in range(40):  # รอสูงสุด 10 วินาทีให้จบ step ปัจจุบันและเซฟ .pth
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
        msg = (
            f"✅ [STOP-SAVE] บันทึกโมเดล .pth ล่าสุดลง assets/weights/ และหยุดการฝึกสอน (PID={proc.pid}) อย่างปลอดภัยแล้ว!\n"
            "💡 ระบบได้รีเฟรชรายการโมเดลในแท็บ Inference ให้เลือกใช้งานได้ทันที"
        )
        PoliteLogger.train_event("TRAIN_DONE", f"บันทึกโมเดลล่าสุดและหยุดการฝึกสอน (PID={proc.pid}) อย่างปลอดภัยแล้ว", context="TrainStop")
        return msg
    msg = f"🛑 [STOP] บังคับหยุดโปรเซสฝึกสอน RVC (PID={proc.pid}) เรียบร้อยแล้ว (หากกำลังรัน step ยาวบน CPU สามารถกดเริ่มฝึกสอนต่อจาก Checkpoint ล่าสุดได้)"
    PoliteLogger.train_event("CANCELLED", msg, context="TrainStop")
    return msg


_cmd_print_lock = threading.Lock()


def _emit_cmd_line(line: str, is_err: bool = False) -> None:
    """แสดงข้อความความคืบหน้าการฝึกสอนบนหน้าต่าง CMD ทันทีแบบ Thread-Safe รองรับ UTF-8"""
    if not line:
        return
    stream = sys.stderr if is_err else sys.stdout
    if stream is None:
        return
    text = line if line.endswith("\n") else (line + "\n")
    with _cmd_print_lock:
        try:
            stream.write(text)
            stream.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass


def _fmt_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _run_logged_subprocess(
    cmd,
    log_path: str,
    cwd: str = None,
    capture_stdout_to_log: bool = True,
    mirror_to_cmd: bool = True,
    cmd_prefix: str = "",
):
    """เปิดโปรเซสย่อยแบบ unbuffered พร้อมส่งต่อความคืบหน้าออกทั้งไฟล์ Log (WebUI) และหน้าต่าง CMD แบบเรียลไทม์"""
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
        popen_stdout = subprocess.PIPE if mirror_to_cmd else subprocess.DEVNULL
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

    if capture_stdout_to_log:
        def _pump_combined():
            try:
                if p.stdout is None:
                    return
                with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                    for line in p.stdout:
                        lf.write(line)
                        lf.flush()
                        if mirror_to_cmd:
                            _emit_cmd_line(f"{cmd_prefix}{line}" if cmd_prefix else line)
            except OSError:
                pass
            finally:
                if p.stdout is not None:
                    try:
                        p.stdout.close()
                    except OSError:
                        pass

        threading.Thread(target=_pump_combined, daemon=True).start()
    else:
        if mirror_to_cmd and p.stdout is not None:
            def _pump_stdout_cmd():
                try:
                    for line in p.stdout:
                        _emit_cmd_line(f"{cmd_prefix}{line}" if cmd_prefix else line)
                except OSError:
                    pass
                finally:
                    try:
                        p.stdout.close()
                    except OSError:
                        pass

            threading.Thread(target=_pump_stdout_cmd, daemon=True).start()

        def _pump_stderr():
            try:
                if p.stderr is None:
                    return
                with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                    for line in p.stderr:
                        lf.write(line)
                        lf.flush()
                        if mirror_to_cmd:
                            _emit_cmd_line(f"{cmd_prefix}{line}" if cmd_prefix else line, is_err=True)
            except OSError:
                pass
            finally:
                if p.stderr is not None:
                    try:
                        p.stderr.close()
                    except OSError:
                        pass

        threading.Thread(target=_pump_stderr, daemon=True).start()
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
        err_msg = f"❌ [ERR] ไม่พบโฟลเดอร์ชุดข้อมูลต้นฉบับ: {trainset_dir}"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainPreprocess")
        yield err_msg
        return
    if not exp_dir or not exp_dir.strip():
        err_msg = "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนดำเนินการ"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainPreprocess")
        yield err_msg
        return

    if not _preprocess_lock.acquire(blocking=False):
        wrn_msg = "⚠️ [WRN] กำลังประมวลผลชุดข้อมูลเสียง (Preprocess) อยู่แล้ว — กรุณารอให้รอบปัจจุบันเสร็จสิ้นเพื่อป้องกันไฟล์ชนกัน (WinError 5)"
        PoliteLogger.train_event("WARNING", wrn_msg, context="TrainPreprocess")
        yield wrn_msg
        return

    try:
        stage_t0 = time.perf_counter()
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
        PoliteLogger.train_event(
            "TRAIN_START",
            f"ขั้นตอน 1/4 เตรียมข้อมูลเสียง (Preprocess): โปรเจกต์ '{exp_dir.strip()}' | ต้นทาง={clean_trainset} | SR={sr} | Threads={n_p}",
            f"CMD: {cmd}",
            context="TrainPreprocess",
        )
        p = _run_logged_subprocess(
            cmd, log_path, cwd=now_dir, capture_stdout_to_log=False, mirror_to_cmd=True, cmd_prefix="[PREPROCESS] "
        )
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
        sleep(0.2)
        final_log = _tail_log_file(log_path)
        elapsed_str = _fmt_duration(time.perf_counter() - stage_t0)
        gt_dir = os.path.join(exp_path, "0_gt_wavs")
        gt_cnt = len([x for x in os.listdir(gt_dir) if x.lower().endswith(".wav")]) if os.path.isdir(gt_dir) else 0
        if p.returncode not in (0, None):
            err_tail = f"❌ [ERR] กระบวนการย่อยสิ้นสุดด้วยรหัสข้อผิดพลาด (Preprocess Exit Code: {p.returncode} | ใช้เวลา {elapsed_str})"
            PoliteLogger.train_event("ERROR", err_tail, context="TrainPreprocess")
            final_log += f"\n{err_tail}"
        else:
            ok_msg = f"เตรียมชุดข้อมูลเสียง (Preprocess) โปรเจกต์ '{exp_dir.strip()}' เสร็จสมบูรณ์ | สร้างชิ้นเสียง {gt_cnt} ไฟล์ | ใช้เวลา {elapsed_str}"
            PoliteLogger.train_event("TRAIN_DONE", ok_msg, context="TrainPreprocess")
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
        err_msg = "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนสกัดคุณลักษณะ"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainExtractF0")
        yield err_msg
        return

    if not _extract_lock.acquire(blocking=False):
        wrn_msg = "⚠️ [WRN] กำลังสกัดระดับเสียงและคุณลักษณะ (F0/HuBERT) อยู่แล้ว — กรุณารอให้รอบปัจจุบันเสร็จสิ้นเพื่อป้องกันโปรเซสซ้อนทับ"
        PoliteLogger.train_event("WARNING", wrn_msg, context="TrainExtractF0")
        yield wrn_msg
        return

    try:
        stage_t0 = time.perf_counter()
        gpu_list = [g.strip() for g in str(gpus or "").split("-") if g.strip()] or ["0"]
        exp_path = os.path.join(now_dir, "logs", exp_dir.strip())
        os.makedirs(exp_path, exist_ok=True)
        log_path = os.path.join(exp_path, "extract_f0_feature.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("")

        f0_procs = []
        if if_f0:
            f0_t0 = time.perf_counter()
            if f0method != "rmvpe_gpu":
                cmd = [
                    PYTHON_EXE,
                    "infer/modules/train/extract/extract_f0_print.py",
                    exp_path,
                    str(max(1, int(n_p or 1))),
                    str(f0method),
                ]
                PoliteLogger.train_event("TRAIN_STAGE", f"ขั้นตอน 2a/4 สกัดระดับเสียง Pitch ({f0method}) โปรเจกต์ '{exp_dir.strip()}' | Threads={n_p}", f"CMD: {cmd}", context="TrainExtractF0")
                p = _run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False, mirror_to_cmd=True, cmd_prefix="[F0] ")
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
                        PoliteLogger.train_event("TRAIN_STAGE", f"ขั้นตอน 2a/4 สกัดระดับเสียง RMVPE (GPU {n_g}) โปรเจกต์ '{exp_dir.strip()}'", f"CMD: {cmd}", context="TrainExtractF0")
                        ps.append(_run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False, mirror_to_cmd=True, cmd_prefix="[F0] "))
                    f0_procs = ps
                    done = [False]
                    threading.Thread(target=if_done_multi, args=(done, ps), daemon=True).start()
                else:
                    cmd = [
                        PYTHON_EXE,
                        "infer/modules/train/extract/extract_f0_rmvpe_dml.py",
                        exp_path,
                    ]
                    PoliteLogger.train_event("TRAIN_STAGE", f"ขั้นตอน 2a/4 สกัดระดับเสียง RMVPE (DirectML) โปรเจกต์ '{exp_dir.strip()}'", f"CMD: {cmd}", context="TrainExtractF0")
                    p = _run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False, mirror_to_cmd=True, cmd_prefix="[F0] ")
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
            sleep(0.2)
            f0_log = _tail_log_file(log_path)
            f0_elapsed = _fmt_duration(time.perf_counter() - f0_t0)
            bad_f0 = [proc.returncode for proc in f0_procs if proc.returncode not in (0, None)]
            if bad_f0:
                err_f0 = f"❌ [ERR] กระบวนการสกัด F0 สิ้นสุดด้วยรหัสข้อผิดพลาด (Exit Code: {bad_f0} | ใช้เวลา {f0_elapsed})"
                PoliteLogger.train_event("ERROR", err_f0, context="TrainExtractF0")
                yield f0_log + f"\n{err_f0}"
                return
            f0_dir = os.path.join(exp_path, "2a_f0")
            f0_cnt = len([x for x in os.listdir(f0_dir) if x.lower().endswith(".npy")]) if os.path.isdir(f0_dir) else 0
            PoliteLogger.train_event("SUCCESS", f"สกัดระดับเสียง Pitch ({f0method}) เสร็จสมบูรณ์ | ไฟล์ F0={f0_cnt} | ใช้เวลา {f0_elapsed}", context="TrainExtractF0")
            yield f0_log

        feat_t0 = time.perf_counter()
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
            PoliteLogger.train_event("TRAIN_STAGE", f"ขั้นตอน 2b/4 สกัดคุณลักษณะเสียง HuBERT ({version19}) โปรเจกต์ '{exp_dir.strip()}' | Device={config.device}", f"CMD: {cmd}", context="TrainExtractFeature")
            ps.append(_run_logged_subprocess(cmd, log_path, cwd=now_dir, capture_stdout_to_log=False, mirror_to_cmd=True, cmd_prefix="[HUBERT] "))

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

        sleep(0.2)
        feat_log = _tail_log_file(log_path)
        feat_elapsed = _fmt_duration(time.perf_counter() - feat_t0)
        total_elapsed = _fmt_duration(time.perf_counter() - stage_t0)
        bad_feat = [proc.returncode for proc in ps if proc.returncode not in (0, None)]
        if bad_feat:
            err_feat = f"❌ [ERR] กระบวนการสกัด Feature สิ้นสุดด้วยรหัสข้อผิดพลาด (Exit Code: {bad_feat} | ใช้เวลา {feat_elapsed})"
            PoliteLogger.train_event("ERROR", err_feat, context="TrainExtractFeature")
            feat_log += f"\n{err_feat}"
        else:
            fea_dir = os.path.join(exp_path, "3_feature256" if version19 == "v1" else "3_feature768")
            fea_cnt = len([x for x in os.listdir(fea_dir) if x.lower().endswith(".npy")]) if os.path.isdir(fea_dir) else 0
            PoliteLogger.train_event(
                "TRAIN_DONE",
                f"สกัดระดับเสียงและคุณลักษณะ HuBERT ({version19}) โปรเจกต์ '{exp_dir.strip()}' เสร็จสมบูรณ์ | ไฟล์ Feature={fea_cnt} | รวมเวลา {total_elapsed}",
                context="TrainExtractFeature",
            )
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
        err_msg = "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนเริ่มฝึกสอน"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainModel")
        yield err_msg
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
        err_msg = "❌ [ERR] ไม่พบข้อมูลที่เตรียมไว้หรือคุณลักษณะเสียง กรุณารันขั้นตอนที่ 1 และ 2 ก่อน"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainModel")
        yield err_msg
        return

    gt_stems = {_clean_stem(n) for n in os.listdir(gt_wavs_dir) if n.lower().endswith(".wav")}
    fea_stems = {_clean_stem(n) for n in os.listdir(feature_dir) if n.lower().endswith(".npy")}
    if if_f0_3:
        f0_dir = os.path.join(exp_dir, "2a_f0")
        f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")
        if not os.path.exists(f0_dir) or not os.path.exists(f0nsf_dir):
            err_msg = "❌ [ERR] ไม่พบไฟล์ระดับเสียง (F0) กรุณารันขั้นตอนสกัดคุณลักษณะเสียงก่อน"
            PoliteLogger.train_event("ERROR", err_msg, context="TrainModel")
            yield err_msg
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

    # ล้างไฟล์ *.tmp.pth ที่อาจตกค้างจากการบันทึกล้มเหลวรอบก่อน และตรวจพื้นที่ว่างบนดิสก์ก่อนเริ่มฝึกสอน
    for _clean_dir in (exp_dir, weight_root):
        if _clean_dir and os.path.isdir(_clean_dir):
            try:
                for _fn in os.listdir(_clean_dir):
                    if _fn.lower().endswith(".tmp.pth"):
                        _fp = os.path.join(_clean_dir, _fn)
                        if os.path.isfile(_fp):
                            try:
                                os.remove(_fp)
                            except OSError:
                                pass
            except OSError:
                pass

    min_req_mb = 750.0 if if_save_latest13 == "Yes" else 1500.0
    for _check_dir in (exp_dir, weight_root):
        if _check_dir and os.path.isdir(_check_dir):
            try:
                _free_mb = shutil.disk_usage(_check_dir).free / (1024 * 1024)
            except OSError:
                _free_mb = -1.0
            if 0.0 <= _free_mb < min_req_mb:
                _drive = os.path.splitdrive(os.path.abspath(_check_dir))[0] or _check_dir
                err_msg = (
                    f"❌ [DISK-FULL] พื้นที่ว่างบนไดรฟ์ {_drive} ไม่เพียงพอสำหรับเริ่มฝึกสอนโมเดล '{exp_name}' "
                    f"(เหลือ {_free_mb:.1f} MB / ต้องการอย่างน้อย {min_req_mb:.0f} MB สำหรับ Checkpoint G/D และไฟล์ .pth) — "
                    f"กรุณาลบไฟล์ที่ไม่ใช้งานหรือย้ายไฟล์เก่าออกจากไดรฟ์ {_drive} อย่างน้อย 1.5–2 GB แล้วลองใหม่อีกครั้ง"
                )
                PoliteLogger.train_event("ERROR", err_msg, context="TrainModel")
                yield err_msg
                return

    filelist_path = os.path.join(exp_dir, "filelist.txt")
    with open(filelist_path, "w", encoding="utf-8") as f:
        f.write("\n".join(opt))

    config_path = f"v1/{sr2}.json" if version19 == "v1" or sr2 == "40k" else f"v2/{sr2}.json"
    if config_path not in config.json_config:
        config_path = "v2/40k.json" if "v2/40k.json" in config.json_config else next(iter(config.json_config))
    selected_cfg = config.json_config[config_path]
    config_save_path = os.path.join(exp_dir, "config.json")
    need_write_cfg = not pathlib.Path(config_save_path).exists()
    if not need_write_cfg:
        try:
            with open(config_save_path, "r", encoding="utf-8") as f:
                existing_cfg = json.load(f)
            if (
                existing_cfg.get("data", {}).get("sampling_rate") != selected_cfg.get("data", {}).get("sampling_rate")
                or existing_cfg.get("model", {}).get("upsample_rates") != selected_cfg.get("model", {}).get("upsample_rates")
            ):
                need_write_cfg = True
        except (OSError, ValueError, TypeError):
            need_write_cfg = True
    if need_write_cfg:
        with open(config_save_path, "w", encoding="utf-8") as f:
            json.dump(selected_cfg, f, ensure_ascii=False, indent=4, sort_keys=True)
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

    PoliteLogger.train_event(
        "TRAIN_START",
        f"ขั้นตอน 3/4 ฝึกสอนโมเดล RVC เต็มระบบ: '{exp_name}' | คู่เสียงจริง {len(common_names)} ไฟล์ | {version19} {sr2} | f0={int(bool(if_f0_3))} | Epochs={total_epoch11} | Saveทุก={save_epoch10} | Batch={batch_size12}",
        f"CMD: {cmd}",
        context="TrainModel",
    )

    log_file = os.path.join(exp_dir, "train.log")
    init_banner = (
        f"🚀 [START] เริ่มฝึกสอนโมเดล '{exp_name}' | คู่เสียงจริง {len(common_names)} ไฟล์ | "
        f"{version19} {sr2} | Epochs={total_epoch11} | Batch={batch_size12}\n"
        "⏳ [INIT] กำลังเปิดโปรเซสฝึกสอนและโหลด PyTorch/Pretrained Model..."
    )
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(init_banner + "\n")
    yield init_banner

    # ป้องกันโปรเซสฝึกสอนเดิมค้างและแย่งทรัพยากร/เขียนทับ train.log
    global _active_train_proc, _active_train_exp_dir
    with _active_train_lock:
        prev_proc = _active_train_proc
    if prev_proc is not None and prev_proc.poll() is None:
        stop_active_training()
        sleep(0.3)

    # train.py เขียน train.log เองผ่าน FileHandler และออก stdout ผ่าน StreamHandler -> mirror ออก CMD โดยไม่เขียนซ้ำลง train.log
    p = _run_logged_subprocess(
        cmd, log_file, cwd=now_dir, capture_stdout_to_log=False, mirror_to_cmd=True, cmd_prefix="[TRAIN] "
    )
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
            status_footer = f"\n⏱️ [ALIVE] โปรเซสกำลังทำงาน (PID={p.pid} | ผ่านไปแล้ว {_fmt_duration(elapsed_sec)})..."
            yield live_text + status_footer
    finally:
        with _active_train_lock:
            if _active_train_proc is p:
                _active_train_proc = None
                _active_train_exp_dir = ""

    # รอให้ pipe thread flush บรรทัดสุดท้ายลง train.log
    sleep(0.3)
    final_log = _tail_log_file(log_file, max_lines=150).strip()
    elapsed_fmt = _fmt_duration(elapsed_sec)
    if p.returncode not in (0, None):
        _low_log = (final_log or "").lower()
        _is_disk_err = any(
            _sig in _low_log
            for _sig in (
                "file write failed",
                "unexpected pos",
                "no space left",
                "disk-full",
                "enospc",
                "พื้นที่ดิสก์",
            )
        )
        if _is_disk_err:
            _drive = os.path.splitdrive(os.path.abspath(exp_dir))[0] or exp_dir
            try:
                _rem_mb = shutil.disk_usage(exp_dir).free / (1024 * 1024)
                _rem_str = f"{_rem_mb:.1f} MB"
            except OSError:
                _rem_str = "ไม่ทราบ"
            err_tail = (
                f"❌ [DISK-FULL] การฝึกสอนโมเดล RVC ล้มเหลวเนื่องจากพื้นที่ดิสก์บนไดรฟ์ {_drive} เต็ม "
                f"(เหลือ {_rem_str} | Train Exit Code: {p.returncode} | ใช้เวลา {elapsed_fmt}) — "
                f"กรุณาเพิ่มพื้นที่ว่างบนไดรฟ์ {_drive} อย่างน้อย 1.5–2 GB แล้วกดฝึกสอนต่อ (ระบบจะ Resume จากจุดพักล่าสุดให้อัตโนมัติ)"
            )
        else:
            err_tail = f"❌ [ERR] การฝึกสอนโมเดล RVC ล้มเหลว (Train Exit Code: {p.returncode} | ใช้เวลา {elapsed_fmt})"
        PoliteLogger.train_event("ERROR", err_tail, final_log[-300:] if final_log else "", context="TrainModel")
        yield (final_log + "\n\n" + err_tail) if final_log else err_tail
    else:
        final_pth = os.path.join(weight_root, f"{exp_name}.pth")
        size_note = (
            f" | ไฟล์โมเดล: {final_pth} ({os.path.getsize(final_pth) / (1024 * 1024):.1f} MB)"
            if os.path.isfile(final_pth)
            else ""
        )
        done_msg = f"🟢 [INF] การฝึกสอนโมเดล RVC '{exp_name}' เสร็จสมบูรณ์ (RVC Training Finished | ใช้เวลา {elapsed_fmt}{size_note})"
        PoliteLogger.train_event("TRAIN_DONE", done_msg, context="TrainModel")
        yield (final_log + "\n\n" + done_msg) if final_log else done_msg

def train_index(exp_dir1, version19):
    """สร้างไฟล์ดัชนีคุณลักษณะ (.index) สำหรับโมเดล RVC พร้อมแสดงสถานะครบทั้ง WebUI และ CMD"""
    if not exp_dir1 or not exp_dir1.strip():
        err_msg = "❌ [ERR] กรุณาระบุชื่อการทดลอง (Experiment Name) ก่อนสร้างดัชนี"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainIndex")
        yield err_msg
        return
    exp_name = exp_dir1.strip()
    exp_dir = os.path.join(now_dir, "logs", exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    feature_dir = os.path.join(exp_dir, "3_feature256" if version19 == "v1" else "3_feature768")
    if not os.path.exists(feature_dir):
        err_msg = "❌ [ERR] กรุณาสกัดคุณลักษณะเสียงก่อนสร้างดัชนี (Please extract features first!)"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainIndex")
        yield err_msg
        return
    listdir_res = sorted(f for f in os.listdir(feature_dir) if f.lower().endswith(".npy"))
    if not listdir_res:
        err_msg = "❌ [ERR] ไม่พบไฟล์คุณลักษณะเสียงในโฟลเดอร์ กรุณาสกัดคุณลักษณะเสียงก่อน!"
        PoliteLogger.train_event("ERROR", err_msg, context="TrainIndex")
        yield err_msg
        return

    idx_t0 = time.perf_counter()
    PoliteLogger.train_event(
        "TRAIN_START",
        f"ขั้นตอน 4/4 สร้างดัชนี FAISS (.index): โปรเจกต์ '{exp_name}' | {version19} | ไฟล์ฟีเจอร์ {len(listdir_res)} ไฟล์",
        context="TrainIndex",
    )

    infos, npys = [], []
    msg_load = f"📂 [INF] กำลังโหลดไฟล์คุณลักษณะเสียง {len(listdir_res)} ไฟล์ ({version19})..."
    infos.append(msg_load)
    _emit_cmd_line(f"[INDEX] {msg_load}")
    yield "\n".join(infos)

    for name in listdir_res:
        npys.append(np.load(os.path.join(feature_dir, name)))
    big_npy = np.concatenate(npys, 0)
    del npys
    big_npy_idx = np.arange(big_npy.shape[0])
    np.random.shuffle(big_npy_idx)
    big_npy = big_npy[big_npy_idx]

    if big_npy.shape[0] > 2e5:
        msg_km = f"⏳ [INF] กำลังลดขนาดข้อมูลด้วย KMeans ({big_npy.shape[0]} rows -> 10k centers)..."
        infos.append(msg_km)
        _emit_cmd_line(f"[INDEX] {msg_km}")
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
    msg_shape = f"📊 [INF] Feature shape: {big_npy.shape}, n_ivf: {n_ivf}"
    infos.append(msg_shape)
    _emit_cmd_line(f"[INDEX] {msg_shape}")
    yield "\n".join(infos)

    dim = 256 if version19 == "v1" else 768
    index = faiss.index_factory(dim, f"IVF{n_ivf},Flat")
    msg_trn = "📈 [INF] กำลังฝึกสอนดัชนี FAISS (Training index)..."
    infos.append(msg_trn)
    _emit_cmd_line(f"[INDEX] {msg_trn}")
    yield "\n".join(infos)

    index_ivf = faiss.extract_index_ivf(index)
    index_ivf.nprobe = 1
    index.train(big_npy)
    trained_path = os.path.join(exp_dir, f"trained_IVF{n_ivf}_Flat_nprobe_{index_ivf.nprobe}_{exp_name}_{version19}.index")
    faiss.write_index(index, trained_path)

    msg_add = f"💾 [INF] กำลังเพิ่มเวกเตอร์ {big_npy.shape[0]} แถวลงดัชนี (Adding data to index)..."
    infos.append(msg_add)
    _emit_cmd_line(f"[INDEX] {msg_add}")
    yield "\n".join(infos)
    batch_size_add = 8192
    for i in range(0, big_npy.shape[0], batch_size_add):
        index.add(big_npy[i : i + batch_size_add])

    added_path = os.path.join(
        exp_dir, f"added_IVF{n_ivf}_Flat_nprobe_{index_ivf.nprobe}_{exp_name}_{version19}.index"
    )
    faiss.write_index(index, added_path)
    del big_npy
    gc.collect()
    idx_elapsed = _fmt_duration(time.perf_counter() - idx_t0)
    idx_mb = (os.path.getsize(added_path) / (1024 * 1024)) if os.path.isfile(added_path) else 0.0
    msg_done = f"✅ [INF] สร้างดัชนีเสร็จสมบูรณ์: {added_path} ({idx_mb:.2f} MB | ใช้เวลา {idx_elapsed})"
    infos.append(msg_done)
    PoliteLogger.train_event("TRAIN_DONE", msg_done, context="TrainIndex")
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
    if not _train1key_lock.acquire(blocking=False):
        wrn_msg = "⚠️ [WRN] กำลังรัน One-Click Training อยู่แล้ว — กรุณารอให้รอบปัจจุบันจบหรือกดหยุดก่อนเริ่มใหม่"
        PoliteLogger.train_event("WARNING", wrn_msg, context="TrainOneClick")
        yield wrn_msg
        return
    try:
        oneclick_t0 = time.perf_counter()
        PoliteLogger.train_event(
            "TRAIN_START",
            f"เริ่มต้น One-Click Training ครบวงจร 4 ขั้นตอน: โปรเจกต์ '{exp_dir1}' | {version19} {sr2} | F0={f0method8} | Epochs={total_epoch11} | Batch={batch_size12}",
            context="TrainOneClick",
        )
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
            halt_1 = "❌ [HALT] ขั้นตอนที่ 1/4 ล้มเหลว — หยุดกระบวนการฝึกสอน"
            PoliteLogger.train_event("ERROR", f"[One-Click] {halt_1}", context="TrainOneClick")
            stage_history.append(halt_1)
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
            halt_2 = "❌ [HALT] ขั้นตอนที่ 2/4 ล้มเหลว — หยุดกระบวนการฝึกสอน"
            PoliteLogger.train_event("ERROR", f"[One-Click] {halt_2}", context="TrainOneClick")
            stage_history.append(halt_2)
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
            halt_3 = "❌ [HALT] ขั้นตอนที่ 3/4 ล้มเหลว — ระงับการสร้างดัชนีอัตโนมัติ"
            PoliteLogger.train_event("ERROR", f"[One-Click] {halt_3}", context="TrainOneClick")
            stage_history.append(halt_3)
            yield "\n".join(stage_history) + f"\n\n{last_train_log}"
            return

        stage_history.append("✅ [INF] ขั้นตอนที่ 3/4: ฝึกสอนโมเดล RVC เสร็จสมบูรณ์")

        stage_4 = "📈 [INF] ขั้นตอนที่ 4/4: กำลังสร้างไฟล์ดัชนีคุณลักษณะ (.index)..."
        yield render_state(stage_4)
        for log in train_index(exp_dir1, version19):
            yield render_state(stage_4, log)
        total_oneclick = _fmt_duration(time.perf_counter() - oneclick_t0)
        done_all = f"🎉 [INF] เสร็จสิ้นกระบวนการฝึกสอน RVC ทั้งหมดเรียบร้อยแล้ว! (รวมเวลาทั้งหมด {total_oneclick} | รายการโมเดลและดัชนีพร้อมใช้ในแท็บ Inference ทันที)"
        PoliteLogger.train_event("TRAIN_DONE", f"[One-Click] {done_all}", context="TrainOneClick")
        stage_history.append(done_all)

        yield "\n".join(stage_history)
    finally:
        _train1key_lock.release()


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


# ธีม DELTA SYNTH Dark Mode แบบ Offline 100% (ลด Repaint / เร่ง First Paint & LCP)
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
    background-color: #141418 !important;
    background-image: linear-gradient(180deg, #221010 0%, #1A1A1A 240px, #121216 100%) !important;
    color: #F0F0F0 !important;
}
.gr-box, div.gradio-container > div {
    background-color: #1A1A1A !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #F0F0F0 !important;
}
.tabitem[style*="display: none"] {
    content-visibility: hidden !important;
}
button.primary, .gr-button-primary {
    background: linear-gradient(90deg, #991100 0%, #CC2200 100%) !important;
    border: none !important;
    color: #F0F0F0 !important;
    box-shadow: 0 2px 8px rgba(204, 34, 0, 0.32) !important;
    transition: background-color 0.15s ease, transform 0.15s ease !important;
}
button.primary:hover, .gr-button-primary:hover {
    background: linear-gradient(90deg, #CC2200 0%, #FF4422 100%) !important;
    box-shadow: 0 4px 12px rgba(255, 68, 34, 0.5) !important;
    transform: translateY(-1px);
}
/* WCAG AA/AAA Accessibility: Tap Targets (>=48px), High-Contrast Focus & Reduced Motion */
button, .gr-button, .tab-nav button {
    min-height: 48px !important;
    min-width: 48px !important;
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

# 5. RVC WebUI Layout / โครงสร้างหน้าเว็บ Gradio เฉพาะระบบ RVC
with gr.Blocks(title="DELTA RVC Studio (Thai RVC Master v5.6)", css=custom_theme_css) as app:
    gr.Markdown("# DELTA RVC Studio (AI Voice Conversion System - v5.6)")
    gr.Markdown(
        value="ระบบประมวลผลและฝึกสอนเสียง RVC โดยเฉพาะ พร้อมระบบบันทึก/กู้คืนเซสชันอัตโนมัติ ทำงานพื้นหลังต่อเนื่องแม้ปิดหน้าเว็บ และแท็บจัดเตรียมคลังเสียง OpenUtau <br>This software is open-source under the MIT license. The user holds sole responsibility for all generated and distributed content."
    )

    with gr.Row():
        global_job_bar = gr.Textbox(
            label="🛡️ สถานะงานพื้นหลังทั้งหมด & เซสชันสำรอง (Persistent Background Jobs — ปิดหน้าเว็บได้ งานยังเดินต่อจนจบ)",
            value=job_mgr.list_active_jobs_summary(),
            lines=2,
            interactive=False,
            elem_classes=["delta-console-box"],
        )
        btn_global_refresh = gr.Button("🔄 รีเฟรชสถานะงานทั้งหมด (Reconnect)", scale=0)
    btn_global_refresh.click(lambda: job_mgr.list_active_jobs_summary(), [], [global_job_bar], queue=False)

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
                    label="สถานะหน่วยความจำ (VRAM Status)",
                    value="",
                    interactive=False,
                    visible=False,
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
                                file_index1 = gr.Textbox(
                                    label="เส้นทางไฟล์ดัชนีระบุเอง (Custom Feature Index Path)",
                                    placeholder="logs/model.index",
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
                                    value=session_mgr.get_value("filter_radius0", 0),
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
                                vc_output1 = gr.Textbox(label="สถานะการเรนเดอร์และโค้ดวิเคราะห์ (Render Status & Code Diagnostics)", lines=8, elem_classes=["delta-console-box"])
                                vc_output2 = gr.Audio(
                                    label="ผลลัพธ์เสียงที่สมบูรณ์แบบ (Perfect-Length Output Audio)"
                                )

                            single_render_event = but0.click(
                                vc_single_safe,
                                [
                                    sid0,
                                    spk_item,
                                    input_audio0,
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
                                lambda: (0, "rmvpe", 0.75, 0.40, 0, 0.25, "📋 โหลดเคส 1: เสียงร้องอารมณ์เต็ม (Pitch=0, rmvpe, Index=0.75, Protect=0.40, Filter=0, RMS=0.25)"),
                                [],
                                [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                            )
                            btn_rvc_case2.click(
                                lambda: (12, "rmvpe", 0.72, 0.38, 0, 0.25, "📋 โหลดเคส 2: ชาย -> หญิง (Pitch=+12, rmvpe, Index=0.72, Protect=0.38, Filter=0, RMS=0.25)"),
                                [],
                                [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                            )
                            btn_rvc_case3.click(
                                lambda: (-12, "rmvpe", 0.70, 0.42, 0, 0.30, "📋 โหลดเคส 3: หญิง -> ชาย (Pitch=-12, rmvpe, Index=0.70, Protect=0.42, Filter=0, RMS=0.30)"),
                                [],
                                [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                            )
                            btn_rvc_case4.click(
                                lambda: (0, "rmvpe", 0.60, 0.33, 0, 0.20, "📋 โหลดเคส 4: ต้นฉบับมีลม/นอยส์ (Pitch=0, rmvpe, Index=0.60, Protect=0.33, Filter=0, RMS=0.20)"),
                                [],
                                [vc_transform0, f0method0, index_rate1, protect0, filter_radius0, rms_mix_rate0, vc_output1],
                            )

                with gr.TabItem("การประมวลผลแบบชุด (Batch Processing)"):
                    gr.Markdown(
                        "นำเข้าโฟลเดอร์ไฟล์เสียง หรืออัปโหลดหลายไฟล์เพื่อเรนเดอร์ด้วย RVC แบบต่อเนื่อง (รองรับโหมด Background ทำงานต่อแม้ปิดหน้าเว็บ)"
                    )
                    with gr.Row():
                        with gr.Column():
                            vc_transform1 = gr.Number(
                                label="ปรับระดับเสียง (Pitch Shifting)",
                                value=session_mgr.get_value("vc_transform1", 0),
                            )
                            opt_input = gr.Textbox(
                                label="ไดเรกทอรีส่งออก (Output Directory)",
                                value=session_mgr.get_value("opt_input", os.path.join(now_dir, "opt_rvc")),
                            )
                            file_index3 = gr.Textbox(
                                label="เส้นทางไฟล์ดัชนี (Feature Index Path)",
                                value=session_mgr.get_value("file_index3", ""),
                                interactive=True,
                            )
                            file_index4 = gr.Dropdown(
                                label="เลือกไฟล์ดัชนีอัตโนมัติ (Auto-Select Index)",
                                choices=index_paths,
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
                            format1 = gr.Radio(
                                label="รูปแบบไฟล์ปลายทาง (Export Format)",
                                choices=["wav", "flac", "mp3", "m4a"],
                                value=session_mgr.get_value("format1", "wav"),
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
                                value=session_mgr.get_value("filter_radius1", 0),
                                interactive=True,
                            )
                            index_rate2 = gr.Slider(
                                minimum=0,
                                maximum=1,
                                label="สัดส่วนการใช้อิทธิพลดัชนี (Index Influence Ratio)",
                                value=session_mgr.get_value("index_rate2", 0),
                                interactive=True,
                            )

                    with gr.Row():
                        dir_input = gr.Textbox(
                            label="เส้นทางโฟลเดอร์ต้นฉบับ (Source Directory Path)",
                            value=session_mgr.get_value("dir_input", ""),
                            placeholder=os.path.join(now_dir, "dataset"),
                        )
                        inputs = gr.File(
                            file_count="multiple", label="หรือ อัปโหลดไฟล์เสียงหลายไฟล์ (Or Upload Multiple Files)"
                        )

                    with gr.Row():
                        but1 = gr.Button(
                            "▶️ เริ่มประมวลผลแบบชุด (Start Batch Render)", variant="primary"
                        )
                        but1_bg = gr.Button(
                            "🛡️ รันแบบพื้นหลัง (Background — ปิดหน้าเว็บได้)", variant="primary"
                        )
                        but1_reconnect = gr.Button("🔄 ดึงสถานะงานพื้นหลังล่าสุด")
                        cancel_btn = gr.Button("🛑 ยกเลิกคำสั่ง (Cancel Render)", variant="stop")
                    vc_output3 = gr.Textbox(
                        label="สถานะคิวการเรนเดอร์แบบชุดและการยกเลิกคิว (Batch Render Queue & Cancel Status)",
                        value=job_mgr.get_status_text("batch_render"),
                        lines=10,
                        elem_classes=["delta-console-box"],
                    )

                    render_event = but1.click(
                        batch_render_tracker,
                        [
                            sid0,
                            spk_item,
                            dir_input,
                            opt_input,
                            inputs,
                            vc_transform1,
                            f0method1,
                            file_index3,
                            file_index4,
                            index_rate2,
                            filter_radius1,
                            resample_sr1,
                            rms_mix_rate1,
                            protect1,
                            format1,
                        ],
                        [vc_output3],
                        api_name="infer_convert_batch",
                    )
                    but1_bg.click(
                        start_batch_render_background,
                        [
                            sid0,
                            spk_item,
                            dir_input,
                            opt_input,
                            vc_transform1,
                            f0method1,
                            file_index3,
                            file_index4,
                            index_rate2,
                            filter_radius1,
                            resample_sr1,
                            rms_mix_rate1,
                            protect1,
                            format1,
                        ],
                        [vc_output3],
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
                fn=change_choices,
                inputs=[],
                outputs=[sid0, file_index2, file_index4],
                api_name="infer_refresh",
                queue=False,
            )
            sid0.change(
                fn=_on_select_model,
                inputs=[sid0, protect0, protect1],
                outputs=[spk_item, protect0, protect1, file_index2, file_index4],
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
            )
            ou_start_btn.click(
                _ou_start_action,
                [ou_vb_name, ou_source_dir, ou_render_dir, ou_vb_out_dir],
                [ou_status_box],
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
                vc_output4 = gr.Textbox(label="สถานะการทำงาน (Operation Log)", lines=8, elem_classes=["delta-console-box"])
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
                    info1 = gr.Textbox(label="สถานะการเตรียมข้อมูลเต็มระบบ (Preprocess Console)", value="", lines=6, elem_classes=["delta-console-box"])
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
                    info2 = gr.Textbox(label="สถานะการสกัดคุณลักษณะเต็มระบบ (Feature Extraction Console)", value="", lines=8, max_lines=12, elem_classes=["delta-console-box"])
                    f0method8.change(fn=change_f0_method, inputs=[f0method8], outputs=[gpus_rmvpe])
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

                    sr2.change(change_sr2, [sr2, if_f0_3, version19], [pretrained_G14, pretrained_D15])
                    version19.change(
                        change_version19, [sr2, if_f0_3, version19], [pretrained_G14, pretrained_D15, sr2]
                    )
                    if_f0_3.change(
                        change_f0, [if_f0_3, sr2, version19], [f0method8, gpus_rmvpe, pretrained_G14, pretrained_D15]
                    )
                    gpus16 = gr.Textbox(
                        label="GPU สำหรับฝึกสอน (GPUs for Training)", value=gpus, interactive=True
                    )

                    but3 = gr.Button("🚀 เริ่มฝึกสอนโมเดล (Train Model)", variant="primary")
                    but_stop_train = gr.Button("🛑 หยุดการฝึกสอน (Stop Training)", variant="stop")
                    but4 = gr.Button("📈 ฝึกสอนดัชนีคุณลักษณะ (Train Feature Index)", variant="primary")
                    but5 = gr.Button("⚡ ฝึกสอนอัตโนมัติแบบครบวงจร (One-Click Training)", variant="primary")
                    info3 = gr.Textbox(label="สถานะการเทรนโมเดลเต็มระบบ (Full-System Training Console)", value="", lines=10, max_lines=16, elem_classes=["delta-console-box"])

                    but_stop_train.click(
                        fn=stop_active_training,
                        inputs=[],
                        outputs=[info3],
                        queue=False,
                    ).then(
                        fn=change_choices,
                        inputs=[],
                        outputs=[sid0, file_index2, file_index4],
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
                        outputs=[sid0, file_index2, file_index4],
                        queue=False,
                    )
                    but4.click(train_index, [exp_dir1, version19], info3, api_name="train_index").then(
                        fn=change_choices,
                        inputs=[],
                        outputs=[sid0, file_index2, file_index4],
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
                        outputs=[sid0, file_index2, file_index4],
                        queue=False,
                    )
                    btn_tr_case_std.click(
                        lambda: ("KochujangAI_v3", "40k", True, "v2", 40, 200, 6, "📋 โหลดเคส A (มาตรฐาน 40k/v2/Batch=6/200 รอบ) เรียบร้อยครับ"),
                        [],
                        [exp_dir1, sr2, if_f0_3, version19, save_epoch10, total_epoch11, batch_size12, info3],
                    )
                    btn_tr_case_cpu.click(
                        lambda: ("Andromeda_CPU", "40k", True, "v2", 25, 150, 2, "📋 โหลดเคส B (CPU/DirectML ประหยัดแรม 40k/v2/Batch=2/150 รอบ) เรียบร้อยครับ"),
                        [],
                        [exp_dir1, sr2, if_f0_3, version19, save_epoch10, total_epoch11, batch_size12, info3],
                    )
                    btn_tr_case_hq.click(
                        lambda: ("DeltaVocal_48k", "48k", True, "v2", 50, 300, 8, "📋 โหลดเคส C (สตูดิโอ 48k/v2/Batch=8/300 รอบ) เรียบร้อยครับ"),
                        [],
                        [exp_dir1, sr2, if_f0_3, version19, save_epoch10, total_epoch11, batch_size12, info3],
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
                    info4 = gr.Textbox(label="สถานะการทำงาน (Operation Log)", value="", max_lines=8)
                but6.click(
                    lambda a, b, al, sr_v, f0_v, inf, nm, ver: merge(
                        _sanitize_path(a), _sanitize_path(b), al, sr_v, f0_v, inf, nm, ver
                    ),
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
                    info5 = gr.Textbox(label="สถานะ (Status)", value="", max_lines=8)
                but7.click(
                    lambda p, inf, nm: change_info(_sanitize_path(p), inf, nm),
                    [ckpt_path0, info_, name_to_save1],
                    info5,
                    api_name="ckpt_modify",
                )

            with gr.Group():
                gr.Markdown("ตรวจสอบข้อมูลโมเดล RVC (View Model Information)")
                with gr.Row():
                    ckpt_path1 = gr.Textbox(label="เส้นทางไฟล์โมเดล (Model Path)", value="", interactive=True)
                    but8 = gr.Button("🔎 ตรวจสอบ (Check Info)", variant="primary")
                    info6 = gr.Textbox(label="รายละเอียด (Details)", value="", max_lines=8)
                but8.click(
                    lambda p: show_info(_sanitize_path(p)),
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
                    info7 = gr.Textbox(label="สถานะ (Status)", value="", max_lines=8)
                    ckpt_path2.change(change_info_, [ckpt_path2], [sr__, if_f0__, version_1])
                but9.click(
                    lambda p, nm, sr_v, f0_v, inf, ver: extract_small_model(
                        _sanitize_path(p), nm, sr_v, f0_v, inf, ver
                    ),
                    [ckpt_path2, save_name, sr__, if_f0__, info___, version_1],
                    info7,
                    api_name="ckpt_extract",
                )

        with gr.TabItem("ส่งออก ONNX สำหรับ RVC (ONNX Export)"):
            gr.Markdown("## การแปลงโมเดล RVC เป็นไฟล์ ONNX")
            gr.Markdown("แปลงไฟล์โมเดล `.pth` ของ RVC เป็น `.onnx` เพื่อนำไปใช้งานภายนอกได้ทันที")
            with gr.Row():
                ckpt_dir = gr.Textbox(label="1. เส้นทางโมเดล RVC (.pth)", value="", interactive=True)
            with gr.Row():
                onnx_dir = gr.Textbox(label="2. พาทส่งออกไฟล์ (.onnx)", value="", interactive=True)
            with gr.Row():
                infoOnnx = gr.Label(label="สถานะ (Status)")
            with gr.Row():
                butOnnx = gr.Button("🚀 เริ่มส่งออกโมเดล ONNX (Export Model)", variant="primary")
            butOnnx.click(export_onnx, [ckpt_dir, onnx_dir], infoOnnx, api_name="export_onnx")

    # กู้คืนข้อมูลที่กรอกชุดล่าสุด + ดึงสถานะงานพื้นหลังทั้งหมดอัตโนมัติเมื่อเปิดหน้าเว็บใหม่
    def _restore_session_and_jobs():
        return (
            job_mgr.list_active_jobs_summary(),
            session_mgr.get_value("input_audio0", ""),
            session_mgr.get_value("dir_input", ""),
            session_mgr.get_value("opt_input", os.path.join(now_dir, "opt_rvc")),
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
            global_job_bar,
            input_audio0,
            dir_input,
            opt_input,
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

    try:
        queued_app = app.queue(default_concurrency_limit=8, max_size=64)
    except TypeError:
        try:
            queued_app = app.queue(concurrency_count=8, max_size=64)
        except TypeError:
            try:
                queued_app = app.queue(max_size=64)
            except TypeError:
                queued_app = app.queue()

    target_port = _find_available_port(int(getattr(config, "listen_port", 9378) or 9378))
    logger.info(f"[INF] Launching RVC WebUI v6.3 on port {target_port}...")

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