# -*- coding: utf-8 -*-
# ==============================================================================
# File: extract_f0_rmvpe.py
# Path: infer\modules\train\extract\extract_f0_rmvpe.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 2.8
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# Original by RVC-Project
# ==============================================================================
# Date: 27/12/2569 BE (27 December 2026 CE)
# Changes:
#   - v2.5: GPU RMVPE F0 extraction with CUDA/CPU fallback.
#   - v2.6: Remove unused parselmouth/pyworld imports, add atomic .npy saving,
#           NaN/Inf guard in coarse_f0 (int64/float32), filter .wav only, auto
#           logs/mute F0 creation, browser-disconnect pipe guard, and VRAM cleanup.
#   - v2.7: Set CUDA_VISIBLE_DEVICES before importing torch, move CLI arg parsing
#           and log file handle into __main__, validate argv/i_part bounds, wrap
#           RMVPE inference in torch.no_grad(), empty-array/np.clip guard in
#           coarse_f0, empty target_dir guard in _atomic_save_npy, and rmvpe_root env.
#   - v2.8: Re-extract RMVPE F0 automatically whenever source 16k WAV is newer than
#           cached .npy and add Windows PermissionError retry in _atomic_save_npy.

import logging
import os
import signal
import sys
import tempfile
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("numba").setLevel(logging.ERROR)

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

import numpy as np

from infer.lib.audio import load_audio

_LOG_FILE = None


def _init_log(exp_dir_path: str) -> None:
    global _LOG_FILE
    if exp_dir_path:
        os.makedirs(exp_dir_path, exist_ok=True)
        _LOG_FILE = open(
            os.path.join(exp_dir_path, "extract_f0_feature.log"),
            "a+",
            encoding="utf-8",
        )


def _close_log() -> None:
    global _LOG_FILE
    if _LOG_FILE is not None and not _LOG_FILE.closed:
        try:
            _LOG_FILE.close()
        except OSError:
            pass
    _LOG_FILE = None


def printt(strr) -> None:
    msg = str(strr)
    try:
        print(msg, flush=True)
    except (BrokenPipeError, OSError):
        pass
    if _LOG_FILE is not None and not _LOG_FILE.closed:
        try:
            _LOG_FILE.write(f"{msg}\n")
            _LOG_FILE.flush()
        except OSError:
            pass


def _atomic_save_npy(target_base_or_npy: str, array: np.ndarray) -> None:
    """บันทึกไฟล์ .npy แบบ Atomic ป้องกันไฟล์เสียหากหยุดทำงานกลางคัน"""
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
    num_frames = 150

    mute_f0 = os.path.join(mute_root, "2a_f0", "mute.wav.npy")
    if not os.path.isfile(mute_f0):
        _atomic_save_npy(mute_f0, np.ones(num_frames, dtype=np.int64))

    mute_f0nsf = os.path.join(mute_root, "2b-f0nsf", "mute.wav.npy")
    if not os.path.isfile(mute_f0nsf):
        _atomic_save_npy(mute_f0nsf, np.zeros(num_frames, dtype=np.float32))


class FeatureInput(object):
    def __init__(
        self,
        samplerate: int = 16000,
        hop_size: int = 160,
        is_half: bool = False,
        i_part: int = 0,
        n_part: int = 1,
    ):
        self.fs = samplerate
        self.hop = hop_size
        self.is_half = is_half
        self.i_part = i_part
        self.n_part = n_part

        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)

    def compute_f0(self, path: str, f0_method: str = "rmvpe") -> np.ndarray:
        import torch

        x = load_audio(path, self.fs)
        if x is None or len(x) == 0:
            raise ValueError(f"Empty or unreadable audio file: {path}")
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if f0_method != "rmvpe":
            raise ValueError(f"extract_f0_rmvpe only supports rmvpe, got: {f0_method}")

        if not hasattr(self, "model_rmvpe"):
            rmvpe_path = _resolve_rmvpe_path()
            if not os.path.isfile(rmvpe_path):
                raise FileNotFoundError(
                    f"ไม่พบไฟล์โมเดล RMVPE ที่ {rmvpe_path} กรุณาตรวจสอบโฟลเดอร์ assets/rmvpe/"
                )
            from infer.lib.rmvpe import RMVPE

            device = "cuda" if torch.cuda.is_available() else "cpu"
            use_half = self.is_half and device == "cuda"
            printt(
                f"📦 [F0] กำลังโหลดโมเดล RMVPE บนอุปกรณ์ {device} (FP16={use_half})..."
            )
            self.model_rmvpe = RMVPE(rmvpe_path, is_half=use_half, device=device)

        with torch.no_grad():
            f0 = self.model_rmvpe.infer_from_audio(x, thred=0.03)
        f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
        f0 = np.maximum(f0, 0.0).astype(np.float32)
        if f0.size == 0:
            f0 = np.zeros(max(1, x.shape[0] // self.hop), dtype=np.float32)
        return f0

    def coarse_f0(self, f0: np.ndarray) -> np.ndarray:
        safe_f0 = np.maximum(np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        if safe_f0.size == 0:
            return np.ones(1, dtype=np.int64)
        f0_mel = 1127 * np.log(1 + safe_f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - self.f0_mel_min) * (
            self.f0_bin - 2
        ) / (self.f0_mel_max - self.f0_mel_min) + 1

        f0_mel = np.clip(f0_mel, 1.0, float(self.f0_bin - 1))
        f0_coarse = np.clip(np.rint(f0_mel), 1, self.f0_bin - 1).astype(np.int64)
        return f0_coarse

    def go(self, paths: list, f0_method: str = "rmvpe") -> None:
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
            f"✅ [F0 DONE] สกัดระดับเสียง RMVPE (Part {self.i_part + 1}/{self.n_part}) สำเร็จ (ใหม่: {processed}, ข้ามที่มีอยู่แล้ว: {skipped})"
        )


if __name__ == "__main__":
    torch = None
    try:
        if len(sys.argv) < 6:
            printt(
                "❌ [ERR] พารามิเตอร์ไม่ครบ (ต้องระบุ: n_part i_part i_gpu exp_dir is_half)"
            )
            sys.exit(1)

        n_part = max(1, int(sys.argv[1]))
        i_part = int(sys.argv[2])
        if i_part < 0 or i_part >= n_part:
            printt(f"❌ [ERR] ค่า i_part ({i_part}) อยู่นอกช่วง [0, {n_part - 1}]")
            sys.exit(1)

        i_gpu = str(sys.argv[3]).strip()
        os.environ["CUDA_VISIBLE_DEVICES"] = i_gpu
        exp_dir = sys.argv[4].strip().strip('"').strip("'")

        import torch as _torch

        torch = _torch
        is_half = str(sys.argv[5]).strip().lower() == "true" and torch.cuda.is_available()

        _init_log(exp_dir)
        printt(sys.argv)
        if not exp_dir:
            printt("❌ [ERR] ไม่ได้ระบุโฟลเดอร์โปรเจกต์ (exp_dir)")
            sys.exit(1)

        if i_part == 0:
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

        featureInput = FeatureInput(is_half=is_half, i_part=i_part, n_part=n_part)
        featureInput.go(paths[i_part::n_part], "rmvpe")
    except Exception:
        printt(f"f0_all_fail-{traceback.format_exc()}")
    finally:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _close_log()
