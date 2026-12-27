# -*- coding: utf-8 -*-
# ==============================================================================
# File: extract_f0_print.py
# Path: infer\modules\train\extract\extract_f0_print.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 2.8
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# Original by RVC-Project
# ==============================================================================
# Date: 27/12/2569 BE (27 December 2026 CE)
# Changes:
#   - v2.5: Basic multi-method F0 extraction (pm, harvest, dio, rmvpe).
#   - v2.6: Fix negative pad_size crash in pm, add atomic .npy saving, NaN/Inf guard
#           in coarse_f0 (int64/float32), lazy imports for parselmouth/pyworld,
#           filter .wav only, browser-disconnect pipe protection, auto logs/mute F0
#           creation, and safe Windows multiprocessing logging.
#   - v2.7: Move CLI parsing and shared multiprocessing.Lock into __main__ worker
#           bootstrap for safe Windows spawn, guard short clips in pm (PraatError),
#           empty-array/np.clip guard in coarse_f0, empty target_dir guard in
#           _atomic_save_npy, rmvpe_root env support, and torch.no_grad() for rmvpe.
#   - v2.8: Re-extract F0 automatically whenever source 16k WAV is newer than cached
#           .npy and add Windows PermissionError retry in _atomic_save_npy.

import logging
import math
import multiprocessing
import os
import signal
import sys
import tempfile
import time
import traceback
import warnings
from multiprocessing import Process

warnings.filterwarnings("ignore")
logging.getLogger("numba").setLevel(logging.ERROR)

# ป้องกันโพรเซสหยุดทำงานเมื่อปิดหน้าเว็บเบราว์เซอร์
if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

import numpy as np

from infer.lib.audio import load_audio

_LOG_PATH = ""
_LOG_LOCK = None


def _configure_logging(exp_dir_path: str, lock=None) -> None:
    global _LOG_PATH, _LOG_LOCK
    if exp_dir_path:
        os.makedirs(exp_dir_path, exist_ok=True)
        _LOG_PATH = os.path.join(exp_dir_path, "extract_f0_feature.log")
    else:
        _LOG_PATH = ""
    if lock is not None:
        _LOG_LOCK = lock


def _write_log_line(msg: str) -> None:
    try:
        print(msg, flush=True)
    except (BrokenPipeError, OSError):
        pass
    if _LOG_PATH:
        try:
            with open(_LOG_PATH, "a+", encoding="utf-8") as lf:
                lf.write(f"{msg}\n")
                lf.flush()
        except OSError:
            pass


def printt(strr) -> None:
    msg = str(strr)
    if _LOG_LOCK is not None:
        with _LOG_LOCK:
            _write_log_line(msg)
    else:
        _write_log_line(msg)


def _atomic_save_npy(target_base_or_npy: str, array: np.ndarray) -> None:
    """บันทึกไฟล์ .npy แบบ Atomic ป้องกันไฟล์เสียครึ่งทางหากหยุดทำงานกะทันหัน"""
    target_path = (
        target_base_or_npy
        if target_base_or_npy.endswith(".npy")
        else f"{target_base_or_npy}.npy"
    )
    target_dir = os.path.dirname(target_path)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp.npy", dir=target_dir or ".")
    os.close(fd)
    try:
        np.save(tmp_path, array, allow_pickle=False)
        last_err = None
        for attempt in range(6):
            try:
                os.replace(tmp_path, target_path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if attempt < 5:
                    time.sleep(0.1 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _resolve_rmvpe_path() -> str:
    rmvpe_root = os.environ.get("rmvpe_root", "").strip()
    if rmvpe_root:
        candidate = os.path.join(rmvpe_root, "rmvpe.pt")
        if os.path.isfile(candidate):
            return candidate
    return os.path.join("assets", "rmvpe", "rmvpe.pt")


def _ensure_mute_f0_assets(exp_dir_path: str) -> None:
    """สร้างไฟล์อ้างอิง logs/mute/2a_f0 และ 2b-f0nsf อัตโนมัติหากยังไม่มี"""
    if not exp_dir_path:
        return
    logs_root = os.path.dirname(os.path.abspath(exp_dir_path))
    mute_root = os.path.join(logs_root, "mute")
    num_frames = 150  # 3 seconds @ 50Hz

    mute_f0 = os.path.join(mute_root, "2a_f0", "mute.wav.npy")
    if not os.path.isfile(mute_f0):
        _atomic_save_npy(mute_f0, np.ones(num_frames, dtype=np.int64))

    mute_f0nsf = os.path.join(mute_root, "2b-f0nsf", "mute.wav.npy")
    if not os.path.isfile(mute_f0nsf):
        _atomic_save_npy(mute_f0nsf, np.zeros(num_frames, dtype=np.float32))


class FeatureInput(object):
    def __init__(self, samplerate: int = 16000, hop_size: int = 160):
        self.fs = samplerate
        self.hop = hop_size

        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)

    def compute_f0(self, path: str, f0_method: str) -> np.ndarray:
        x = load_audio(path, self.fs)
        if x is None or len(x) == 0:
            raise ValueError(f"Empty or unreadable audio file: {path}")
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        p_len = max(1, x.shape[0] // self.hop)
        if f0_method == "pm":
            import parselmouth

            min_samples = int(math.ceil(self.fs * 3.0 / self.f0_min)) + 16
            x_pm = x if x.shape[0] >= min_samples else np.pad(x, (0, min_samples - x.shape[0]))
            time_step = 160 / 16000 * 1000
            f0 = (
                parselmouth.Sound(x_pm, self.fs)
                .to_pitch_ac(
                    time_step=time_step / 1000,
                    voicing_threshold=0.6,
                    pitch_floor=self.f0_min,
                    pitch_ceiling=self.f0_max,
                )
                .selected_array["frequency"]
            )
            if len(f0) > p_len:
                f0 = f0[:p_len]
            elif len(f0) < p_len:
                pad_left = (p_len - len(f0) + 1) // 2
                pad_right = max(0, p_len - len(f0) - pad_left)
                f0 = np.pad(f0, [[pad_left, pad_right]], mode="constant")
        elif f0_method == "harvest":
            import pyworld

            f0, t = pyworld.harvest(
                x.astype(np.double),
                fs=self.fs,
                f0_ceil=self.f0_max,
                f0_floor=self.f0_min,
                frame_period=1000 * self.hop / self.fs,
            )
            f0 = pyworld.stonemask(x.astype(np.double), f0, t, self.fs)
        elif f0_method == "dio":
            import pyworld

            f0, t = pyworld.dio(
                x.astype(np.double),
                fs=self.fs,
                f0_ceil=self.f0_max,
                f0_floor=self.f0_min,
                frame_period=1000 * self.hop / self.fs,
            )
            f0 = pyworld.stonemask(x.astype(np.double), f0, t, self.fs)
        elif f0_method == "rmvpe":
            if not hasattr(self, "model_rmvpe"):
                rmvpe_path = _resolve_rmvpe_path()
                if not os.path.isfile(rmvpe_path):
                    raise FileNotFoundError(
                        f"ไม่พบไฟล์โมเดล RMVPE ที่ {rmvpe_path} กรุณาตรวจสอบโฟลเดอร์ assets/rmvpe/"
                    )
                from infer.lib.rmvpe import RMVPE

                printt("📦 [F0] กำลังโหลดโมเดล RMVPE (Loading rmvpe model on cpu)...")
                self.model_rmvpe = RMVPE(rmvpe_path, is_half=False, device="cpu")
            try:
                import torch

                with torch.no_grad():
                    f0 = self.model_rmvpe.infer_from_audio(x, thred=0.03)
            except ImportError:
                f0 = self.model_rmvpe.infer_from_audio(x, thred=0.03)
        else:
            raise ValueError(f"Unsupported f0_method: {f0_method}")

        f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
        f0 = np.maximum(f0, 0.0).astype(np.float32)
        if f0.size == 0:
            f0 = np.zeros(p_len, dtype=np.float32)
        return f0

    def coarse_f0(self, f0: np.ndarray) -> np.ndarray:
        safe_f0 = np.maximum(np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        if safe_f0.size == 0:
            return np.ones(1, dtype=np.int64)
        f0_mel = 1127 * np.log(1 + safe_f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - self.f0_mel_min) * (
            self.f0_bin - 2
        ) / (self.f0_mel_max - self.f0_mel_min) + 1

        # คงช่วงค่าให้อยู่ใน [1, 255] อย่างปลอดภัย
        f0_mel = np.clip(f0_mel, 1.0, float(self.f0_bin - 1))
        f0_coarse = np.clip(np.rint(f0_mel), 1, self.f0_bin - 1).astype(np.int64)
        return f0_coarse

    def go(self, paths: list, f0_method: str) -> None:
        if len(paths) == 0:
            printt("no-f0-todo")
            return

        printt(f"todo-f0-{len(paths)}")
        n = max(len(paths) // 5, 1)
        processed = 0
        skipped = 0

        for idx, (inp_path, opt_path1, opt_path2) in enumerate(paths):
            try:
                if idx % n == 0:
                    printt(f"f0ing,now-{idx},all-{len(paths)},-{inp_path}")
                p1_npy = f"{opt_path1}.npy"
                p2_npy = f"{opt_path2}.npy"
                src_mtime = os.path.getmtime(inp_path)
                if (
                    os.path.isfile(p1_npy)
                    and os.path.getsize(p1_npy) > 128
                    and os.path.getmtime(p1_npy) >= src_mtime
                    and os.path.isfile(p2_npy)
                    and os.path.getsize(p2_npy) > 128
                    and os.path.getmtime(p2_npy) >= src_mtime
                ):
                    skipped += 1
                    continue

                featur_pit = self.compute_f0(inp_path, f0_method)
                _atomic_save_npy(p2_npy, featur_pit)  # nsf (float32)
                coarse_pit = self.coarse_f0(featur_pit)
                _atomic_save_npy(p1_npy, coarse_pit)  # ori (int64)
                processed += 1
            except Exception:
                printt(f"f0fail-{idx}-{inp_path}-{traceback.format_exc()}")

        printt(
            f"✅ [F0 DONE] สกัดระดับเสียง ({f0_method}) สำเร็จ (ใหม่: {processed}, ข้ามที่มีอยู่แล้ว: {skipped})"
        )


def _worker_run(sub_paths: list, f0_method: str, exp_dir_path: str, log_lock) -> None:
    _configure_logging(exp_dir_path, log_lock)
    FeatureInput().go(sub_paths, f0_method)


if __name__ == "__main__":
    exp_dir = sys.argv[1].strip().strip('"').strip("'") if len(sys.argv) > 1 else ""
    try:
        n_p = max(1, int(sys.argv[2])) if len(sys.argv) > 2 else 1
    except ValueError:
        n_p = 1
    f0method = sys.argv[3].strip().lower() if len(sys.argv) > 3 else "pm"

    shared_lock = multiprocessing.Lock()
    _configure_logging(exp_dir, shared_lock)
    printt(sys.argv)

    if not exp_dir:
        printt("❌ [ERR] ไม่ได้ระบุโฟลเดอร์โปรเจกต์ (exp_dir)")
        sys.exit(1)

    _ensure_mute_f0_assets(exp_dir)
    inp_root = os.path.join(exp_dir, "1_16k_wavs")
    opt_root1 = os.path.join(exp_dir, "2a_f0")
    opt_root2 = os.path.join(exp_dir, "2b-f0nsf")

    if not os.path.isdir(inp_root):
        printt(f"❌ [ERR] ไม่พบโฟลเดอร์ไฟล์เสียง 16kHz: {inp_root}")
        sys.exit(1)

    os.makedirs(opt_root1, exist_ok=True)
    os.makedirs(opt_root2, exist_ok=True)

    paths = []
    for name in sorted(os.listdir(inp_root)):
        if not name.lower().endswith(".wav") or "spec" in name.lower():
            continue
        inp_path = os.path.join(inp_root, name)
        if not os.path.isfile(inp_path):
            continue
        opt_path1 = os.path.join(opt_root1, name)
        opt_path2 = os.path.join(opt_root2, name)
        paths.append([inp_path, opt_path1, opt_path2])

    if n_p <= 1:
        FeatureInput().go(paths, f0method)
    else:
        ps = []
        for i in range(n_p):
            sub_paths = paths[i::n_p]
            if sub_paths:
                p = Process(
                    target=_worker_run,
                    args=(sub_paths, f0method, exp_dir, shared_lock),
                )
                ps.append(p)
                p.start()
        for p in ps:
            p.join()
            p.close()
