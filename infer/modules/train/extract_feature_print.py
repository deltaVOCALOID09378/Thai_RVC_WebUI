# -*- coding: utf-8 -*-
# ==============================================================================
# File: extract_feature_print.py
# Path: infer\modules\train\extract_feature_print.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 3.1
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# Date: 27/12/2569 BE (27 December 2026 CE)
# Changes:
#   - v2.5: HuBERT v1/v2 feature extraction with CUDA/MPS/DirectML/CPU support.
#   - v2.7: Add atomic .npy writing, clean_stem alignment, browser-disconnect survival,
#           and comprehensive bilingual progress/error notifications.
#   - v2.8: Auto-ensure shared logs/mute HuBERT feature and F0 reference arrays exist
#           to prevent FileNotFoundError during training.
#   - v2.9: Allowlist fairseq Dictionary in torch.serialization.add_safe_globals for
#           PyTorch 2.6+ weights_only=True compatibility when loading hubert_base.pt.
#   - v3.0: Move CLI parsing and log handle into main() for import safety, guard empty
#           target_dir in _atomic_save_npy, keep DirectML in FP32 to prevent HuBERT NaNs
#           with periodic gc.collect(), and allowlist argparse.Namespace for PyTorch 2.6+.
#   - v3.1: Guard broken DirectML DLL import with safe CPU FP32 fallback, re-extract
#           whenever source 16k WAV is newer than cached .npy, and add Windows retry.

import argparse
import gc
import logging
import os
import signal
import sys
import tempfile
import time
import traceback
import warnings
from typing import Optional

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore")
logging.getLogger("fairseq").setLevel(logging.ERROR)

# ป้องกันโพรเซสหยุดทำงานเมื่อปิดหน้าเว็บเบราว์เซอร์
if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import numpy as np
import soundfile as sf

_log_file = None


def _init_log(exp_dir_path: str) -> None:
    global _log_file
    os.makedirs(exp_dir_path, exist_ok=True)
    if _log_file is not None and not _log_file.closed:
        _log_file.close()
    _log_file = open(
        os.path.join(exp_dir_path, "extract_f0_feature.log"), "a+", encoding="utf-8"
    )


def _close_log() -> None:
    global _log_file
    if _log_file is not None and not _log_file.closed:
        _log_file.close()
    _log_file = None


def printt(strr: str) -> None:
    try:
        print(strr, flush=True)
    except (BrokenPipeError, OSError):
        pass
    if _log_file is not None and not _log_file.closed:
        _log_file.write(f"{strr}\n")
        _log_file.flush()


def clean_stem(filename: str) -> str:
    """ตัดนามสกุลซ้ำซ้อน (.wav.npy, .npy, .wav) เพื่อให้จับคู่ไฟล์ตรงกัน 100%"""
    base = os.path.basename(filename)
    for ext in (".wav.npy", ".npy", ".wav"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    return base


def _atomic_save_npy(target_path: str, array: np.ndarray) -> None:
    """บันทึกไฟล์ .npy แบบ Atomic ป้องกันไฟล์เสียหากเกิดไฟดับหรือหยุดกลางคัน"""
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp.npy", dir=target_dir)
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


def _ensure_mute_feature_assets(exp_dir_path: str, ver: str) -> None:
    """สร้างไฟล์อ้างอิง logs/mute สำหรับ HuBERT และ F0 อัตโนมัติหากยังไม่มี"""
    logs_root = os.path.dirname(os.path.abspath(exp_dir_path))
    mute_root = os.path.join(logs_root, "mute")
    feat_dim = 256 if str(ver).lower() == "v1" else 768
    feat_dir = os.path.join(mute_root, f"3_feature{feat_dim}")
    f0_dir = os.path.join(mute_root, "2a_f0")
    f0nsf_dir = os.path.join(mute_root, "2b-f0nsf")
    num_frames = 150  # 3 seconds @ 50Hz

    mute_feat = os.path.join(feat_dir, "mute.npy")
    if not os.path.isfile(mute_feat):
        _atomic_save_npy(mute_feat, np.zeros((num_frames, feat_dim), dtype=np.float32))

    mute_f0 = os.path.join(f0_dir, "mute.wav.npy")
    if not os.path.isfile(mute_f0):
        _atomic_save_npy(mute_f0, np.ones(num_frames, dtype=np.int64))

    mute_f0nsf = os.path.join(f0nsf_dir, "mute.wav.npy")
    if not os.path.isfile(mute_f0nsf):
        _atomic_save_npy(mute_f0nsf, np.zeros(num_frames, dtype=np.float32))


def readwave(wav_path: str, normalize: bool = False):
    import torch
    import torch.nn.functional as F

    wav, sr = sf.read(wav_path)
    assert sr == 16000, f"Expected 16000Hz audio, got {sr}Hz"
    feats = torch.from_numpy(wav).float()
    if feats.dim() == 2:
        feats = feats.mean(-1)
    assert feats.dim() == 1, feats.dim()
    if normalize:
        with torch.no_grad():
            feats = F.layer_norm(feats, feats.shape)
    feats = feats.view(1, -1)
    return feats


def _parse_cli_args(argv):
    if len(argv) < 6:
        raise ValueError(
            "Usage: extract_feature_print.py <device> <n_part> <i_part> [i_gpu] <exp_dir> <version> [is_half]"
        )
    device_arg = argv[1]
    n_part = max(1, int(argv[2]))
    i_part = int(argv[3])
    i_gpu: Optional[str] = None
    is_half_arg: Optional[str] = None
    if len(argv) == 6:
        exp_dir = argv[4].strip().strip('"').strip("'")
        version = argv[5]
    else:
        i_gpu = argv[4]
        exp_dir = argv[5].strip().strip('"').strip("'")
        version = argv[6]
        if len(argv) >= 8:
            is_half_arg = argv[7]
    return device_arg, n_part, i_part, i_gpu, exp_dir, version, is_half_arg


def run_extraction(
    device_arg: str,
    n_part: int,
    i_part: int,
    i_gpu: Optional[str],
    exp_dir: str,
    version: str,
    is_half_arg: Optional[str] = None,
) -> None:
    if i_gpu is not None and "privateuseone" not in device_arg:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(i_gpu)

    import fairseq
    import torch

    is_dml = "privateuseone" in device_arg
    if not is_dml:
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
    else:
        try:
            import torch_directml

            if hasattr(torch_directml, "is_available") and not torch_directml.is_available():
                raise RuntimeError("DirectML device is not available")
            device = torch_directml.device(torch_directml.default_device())

            def forward_dml(ctx, x, scale):
                ctx.scale = scale
                return x.clone().detach()

            fairseq.modules.grad_multiply.GradMultiply.forward = forward_dml
        except Exception as dml_exc:
            print(
                f"⚠️ [FEATURE] DirectML unavailable ({dml_exc}); falling back to CPU FP32 safely.",
                flush=True,
            )
            device = "cpu"

    use_half = device == "cuda"
    if is_half_arg is not None and str(is_half_arg).strip().lower() == "false":
        use_half = False

    _init_log(exp_dir)
    try:
        printt(
            f"🚀 [FEATURE] เริ่มสกัดฟีเจอร์เสียง HuBERT (Part {i_part + 1}/{n_part}) | Version: {version}"
        )
        if i_part == 0:
            _ensure_mute_feature_assets(exp_dir, version)

        model_path = os.path.join("assets", "hubert", "hubert_base.pt")
        wavPath = os.path.join(exp_dir, "1_16k_wavs")
        outPath = os.path.join(
            exp_dir, "3_feature256" if version == "v1" else "3_feature768"
        )
        os.makedirs(outPath, exist_ok=True)

        if not os.path.isdir(wavPath):
            printt(f"❌ [ERR] ไม่พบโฟลเดอร์ไฟล์เสียง 16kHz: {wavPath}")
            return

        printt(f"📦 [FEATURE] กำลังโหลดโมเดล HuBERT / Loading HuBERT: {model_path}")
        if not os.path.isfile(model_path):
            printt(
                f"❌ [ERR] ไม่พบไฟล์โมเดล {model_path} กรุณาดาวน์โหลดจาก https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main"
            )
            return

        try:
            from fairseq.data.dictionary import Dictionary

            if hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals([Dictionary, argparse.Namespace])
        except Exception:
            pass

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models, saved_cfg, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task(
                [model_path],
                suffix="",
            )
        model = models[0].to(device)
        printt(f"✅ [FEATURE] โหลดโมเดล HuBERT บนอุปกรณ์ {device} สำเร็จพร้อมสกัดฟีเจอร์")
        if use_half:
            model = model.half()
        model.eval()

        all_wavs = sorted(
            fn for fn in os.listdir(wavPath) if fn.lower().endswith(".wav")
        )
        todo = all_wavs[i_part::n_part]
        n = max(1, len(todo) // 10)

        if len(todo) == 0:
            printt("⚠️ [FEATURE] ไม่พบรายการไฟล์เสียงที่ต้องสกัดฟีเจอร์ในส่วนนี้ (no-feature-todo)")
            return

        printt(f"all-feature-{len(todo)}")
        processed_count = 0
        skipped_count = 0

        for idx, file in enumerate(todo):
            try:
                wav_path = os.path.join(wavPath, file)
                stem = clean_stem(file)
                out_path = os.path.join(outPath, f"{stem}.npy")

                if (
                    os.path.exists(out_path)
                    and os.path.getsize(out_path) > 128
                    and os.path.getmtime(out_path) >= os.path.getmtime(wav_path)
                ):
                    skipped_count += 1
                    continue

                feats = readwave(wav_path, normalize=saved_cfg.task.normalize)
                padding_mask = torch.BoolTensor(feats.shape).fill_(False)
                inputs = {
                    "source": feats.half().to(device) if use_half else feats.to(device),
                    "padding_mask": padding_mask.to(device),
                    "output_layer": 9 if version == "v1" else 12,
                }
                with torch.no_grad():
                    logits = model.extract_features(**inputs)
                    feats = (
                        model.final_proj(logits[0]) if version == "v1" else logits[0]
                    )

                feats = feats.squeeze(0).float().cpu().numpy()
                if np.isnan(feats).sum() == 0 and np.isfinite(feats).all():
                    _atomic_save_npy(out_path, feats)
                    processed_count += 1
                else:
                    printt(f"⚠️ [FEATURE] ข้ามไฟล์ที่พบค่า NaN/Inf: {file}")

                if is_dml and (idx + 1) % 100 == 0:
                    gc.collect()

                if idx % n == 0:
                    pct = int(((idx + 1) / len(todo)) * 100)
                    printt(f"now-{len(todo)},all-{idx},{file},{feats.shape} ({pct}%)")
            except Exception:
                printt(
                    f"❌ [ERR] เกิดข้อผิดพลาดขณะสกัดฟีเจอร์ไฟล์ {file}:\n{traceback.format_exc()}"
                )

        printt(
            f"🎉 [FEATURE] สกัดฟีเจอร์ส่วนที่ {i_part + 1}/{n_part} เสร็จสมบูรณ์ (ใหม่: {processed_count}, ข้ามที่มีอยู่แล้ว: {skipped_count})"
        )
        printt("all-feature-done")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _close_log()


if __name__ == "__main__":
    run_extraction(*_parse_cli_args(sys.argv))
