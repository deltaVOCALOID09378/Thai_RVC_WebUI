# -*- coding: utf-8 -*-
# ==============================================================================
# File: rvc_train_utils.py
# Path: infer\modules\train\rvc_train_utils.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 2.2
# Made And Checked By DELTA SYNTH & Gemini AI
# [ Original by "RVC-Project" ]
# ==============================================================================
# Date: 22/12/2569 BE (22 December 2026 CE)
# Changes:
#   - v1.4: DeviceHelper, GpuDataCache, CheckpointHelper, and safe pretrained loader.
#   - v1.6: Add atomic checkpoint saving, VRAM auto-guard for GpuDataCache, and
#           bilingual status logging.
#   - v1.7: Add MuteDatasetHelper with independent per-file verification to auto-create
#           missing logs/mute WAV, HuBERT feature, and F0 arrays referenced in filelist.txt.
#   - v1.8: Write logs/mute reference WAV files as 16-bit PCM (np.int16) to match
#           preprocess.py v3.1 and RVC DataLoader 16-bit PCM standard.
#   - v1.9: Auto-resolve matching pretrained G/D for (version, sample_rate, if_f0)
#           and filter shape-mismatched tensors safely in load_pretrained() & load_checkpoint().
#   - v2.0: Prevent MuteDatasetHelper from silently wiping real clips down to mute-only
#           training (raises explicit error if 0 real clips exist, backs up filelist.txt).
#   - v2.1: Define explicit __all__ public API, add _clean_stem() & auto-rebuild
#           recovery in MuteDatasetHelper when filelist.txt only has mute entries
#           but valid audio/feature/f0 pairs exist on disk, plus exact folder-count
#           and v1/v2 mismatch diagnostics when genuinely missing.
#   - v2.2: Write auto-created logs/mute WAVs as float32 to match All RVC Original Code.md
#           and preprocess.py v3.5.

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from random import shuffle
from typing import Iterator, List, Tuple, Union

import numpy as np
from scipy.io import wavfile
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

__all__ = [
    "MuteDatasetHelper",
    "DeviceHelper",
    "GpuDataCache",
    "CheckpointHelper",
    "resolve_matching_pretrained",
    "load_pretrained",
]


def _clean_stem(filename: str) -> str:
    """ตัดนามสกุล .wav.npy, .npy, .wav ออกอย่างปลอดภัยโดยไม่ตัดชื่อที่มีจุดกลางไฟล์"""
    name = os.path.basename(filename)
    low = name.lower()
    for suffix in (".wav.npy", ".npy", ".wav"):
        if low.endswith(suffix):
            return name[: -len(suffix)]
    return os.path.splitext(name)[0]


def _atomic_write_lines(path: str, lines_out: List[str]) -> None:
    """เขียนไฟล์ข้อความแบบ Atomic ป้องกันไฟล์เสียหายระหว่างเขียน"""
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".filelist_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for item in lines_out:
                f.write(f"{item}\n")
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _torch_load_safe(path: Union[str, Path]):
    """Load checkpoint safely with weights_only=True first, falling back to False for legacy checkpoints."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


class MuteDatasetHelper:
    """ตรวจสอบและสร้างไฟล์ชุดข้อมูลอ้างอิง logs/mute แยกทีละไฟล์อัตโนมัติหากไฟล์ใน filelist.txt ขาดหาย"""

    @staticmethod
    def ensure_mute_assets(
        training_files_path: str,
        sampling_rate: int,
        version: str = "v2",
        use_f0: bool = True,
        log: logging.Logger = None,
    ) -> None:
        log = log or logger
        if not training_files_path or not os.path.isfile(training_files_path):
            return

        with open(training_files_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            rebuilt_count, diag_msg = MuteDatasetHelper._try_rebuild_filelist_from_disk(
                training_files_path=training_files_path,
                sampling_rate=sampling_rate,
                version=version,
                use_f0=use_f0,
                existing_lines=[],
                log=log,
            )
            if rebuilt_count > 0:
                log.info(
                    f"🛡️ [AUTO-REBUILD] สร้าง filelist.txt จากไฟล์จริงในโฟลเดอร์สำเร็จ ({rebuilt_count} คลิป)"
                )
                return
            raise RuntimeError(f"❌ [ERR] ไฟล์ filelist.txt ว่างเปล่า — {diag_msg}")

        feat_dim = 768 if str(version).lower() == "v2" else 256
        duration_sec = 3
        num_samples = int(sampling_rate) * duration_sec
        num_frames = 50 * duration_sec  # 50 Hz frame rate (hop_size=320 @ 16kHz)

        created_files = 0
        valid_lines = []
        real_valid_count = 0
        missing_counts = {"wav": 0, "feat": 0, "f0": 0, "f0nsf": 0}

        for line in lines:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                continue

            wav_path = parts[0]
            feat_path = parts[1]
            norm_wav = wav_path.replace("\\", "/")
            is_mute_entry = "/logs/mute/" in norm_wav or norm_wav.startswith("logs/mute/")

            if is_mute_entry:
                # ตรวจสอบและสร้างไฟล์ WAV เงียบแบบ float32 ตามมาตรฐาน RVC ต้นฉบับแยกอิสระ
                if not os.path.isfile(wav_path):
                    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
                    wavfile.write(
                        wav_path,
                        int(sampling_rate),
                        np.zeros(num_samples, dtype=np.float32),
                    )
                    created_files += 1

                # ตรวจสอบและสร้างไฟล์ HuBERT feature (.npy) แยกอิสระ
                if feat_path and not os.path.isfile(feat_path):
                    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
                    np.save(
                        feat_path,
                        np.zeros((num_frames, feat_dim), dtype=np.float32),
                    )
                    created_files += 1

                # ตรวจสอบและสร้างไฟล์ F0 และ F0NSF แยกอิสระ
                if use_f0 and len(parts) >= 4:
                    f0_coarse_path = parts[2]
                    f0_nsf_path = parts[3]
                    if f0_coarse_path and not os.path.isfile(f0_coarse_path):
                        os.makedirs(os.path.dirname(f0_coarse_path), exist_ok=True)
                        np.save(
                            f0_coarse_path,
                            np.ones(num_frames, dtype=np.int64),
                        )
                        created_files += 1
                    if f0_nsf_path and not os.path.isfile(f0_nsf_path):
                        os.makedirs(os.path.dirname(f0_nsf_path), exist_ok=True)
                        np.save(
                            f0_nsf_path,
                            np.zeros(num_frames, dtype=np.float32),
                        )
                        created_files += 1

            # ยืนยันว่าไฟล์ที่ต้องใช้จริงในบรรทัดนี้มีอยู่ครบก่อนคงไว้ใน filelist
            ok_wav = bool(wav_path and os.path.isfile(wav_path))
            ok_feat = bool(feat_path and os.path.isfile(feat_path))
            ok_f0 = True
            ok_f0nsf = True
            if use_f0 and len(parts) >= 4:
                ok_f0 = bool(parts[2] and os.path.isfile(parts[2]))
                ok_f0nsf = bool(parts[3] and os.path.isfile(parts[3]))

            if ok_wav and ok_feat and ok_f0 and ok_f0nsf:
                valid_lines.append(line)
                if not is_mute_entry:
                    real_valid_count += 1
            elif not is_mute_entry:
                if not ok_wav:
                    missing_counts["wav"] += 1
                if not ok_feat:
                    missing_counts["feat"] += 1
                if not ok_f0:
                    missing_counts["f0"] += 1
                if not ok_f0nsf:
                    missing_counts["f0nsf"] += 1

        if created_files > 0:
            log.info(
                f"🛡️ [MUTE GUARD] สร้างชุดข้อมูลอ้างอิง mute ({sampling_rate} Hz / {version}) เพิ่มเติมอัตโนมัติ {created_files} ไฟล์"
            )

        if real_valid_count == 0:
            rebuilt_count, diag_msg = MuteDatasetHelper._try_rebuild_filelist_from_disk(
                training_files_path=training_files_path,
                sampling_rate=sampling_rate,
                version=version,
                use_f0=use_f0,
                existing_lines=lines,
                log=log,
            )
            if rebuilt_count > 0:
                log.info(
                    f"🛡️ [AUTO-REBUILD] กู้คืน filelist.txt จากไฟล์จริงในโฟลเดอร์สำเร็จ ({rebuilt_count} คลิป)"
                )
                return
            detail = ", ".join(f"{k}={v}" for k, v in missing_counts.items() if v > 0) or "none"
            raise RuntimeError(
                f"❌ [ERR] ไม่พบไฟล์เสียงจริงที่ครบคู่ใน filelist.txt (พบทั้งหมด {len(lines)} บรรทัด, ไฟล์ขาด: {detail}) — {diag_msg}"
            )

        if len(valid_lines) != len(lines):
            dropped = len(lines) - len(valid_lines)
            bak_path = f"{training_files_path}.bak"
            if not os.path.isfile(bak_path):
                with open(bak_path, "w", encoding="utf-8") as fb:
                    for orig_line in lines:
                        fb.write(f"{orig_line}\n")
            log.warning(
                f"⚠️ [FILELIST GUARD] คัดออก {dropped} รายการที่ไม่ครบ (เหลือข้อมูลจริง {real_valid_count} คลิป)"
            )
            _atomic_write_lines(training_files_path, valid_lines)


    @staticmethod
    def _scan_dir_by_stem(dir_path: str, exts: Tuple[str, ...]) -> dict:
        mapping = {}
        if not os.path.isdir(dir_path):
            return mapping
        for entry in os.listdir(dir_path):
            full = os.path.join(dir_path, entry)
            if not os.path.isfile(full):
                continue
            low = entry.lower()
            if any(low.endswith(ext) for ext in exts):
                mapping[_clean_stem(entry)] = full.replace("\\", "/")
        return mapping

    @staticmethod
    def _try_rebuild_filelist_from_disk(
        training_files_path: str,
        sampling_rate: int,
        version: str,
        use_f0: bool,
        existing_lines: List[str],
        log: logging.Logger,
    ) -> Tuple[int, str]:
        exp_dir = os.path.dirname(os.path.abspath(training_files_path))
        ver_str = str(version).lower()
        feat_dim = 768 if ver_str == "v2" else 256
        other_dim = 256 if feat_dim == 768 else 768
        other_ver = "v1" if ver_str == "v2" else "v2"

        gt_dir = os.path.join(exp_dir, "0_gt_wavs")
        feat_dir = os.path.join(exp_dir, f"3_feature{feat_dim}")
        other_feat_dir = os.path.join(exp_dir, f"3_feature{other_dim}")
        f0_dir = os.path.join(exp_dir, "2a_f0")
        f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")

        gt_map = MuteDatasetHelper._scan_dir_by_stem(gt_dir, (".wav",))
        feat_map = MuteDatasetHelper._scan_dir_by_stem(feat_dir, (".npy",))
        other_feat_map = MuteDatasetHelper._scan_dir_by_stem(other_feat_dir, (".npy",))
        f0_map = MuteDatasetHelper._scan_dir_by_stem(f0_dir, (".npy",)) if use_f0 else {}
        f0nsf_map = MuteDatasetHelper._scan_dir_by_stem(f0nsf_dir, (".npy",)) if use_f0 else {}

        if use_f0:
            matched_stems = sorted(
                set(gt_map) & set(feat_map) & set(f0_map) & set(f0nsf_map)
            )
        else:
            matched_stems = sorted(set(gt_map) & set(feat_map))

        if not matched_stems:
            counts_info = (
                f"สถานะโฟลเดอร์ [{os.path.basename(exp_dir)}]: "
                f"0_gt_wavs={len(gt_map)}, 3_feature{feat_dim}={len(feat_map)}"
            )
            if use_f0:
                counts_info += f", 2a_f0={len(f0_map)}, 2b-f0nsf={len(f0nsf_map)}"
            if len(feat_map) == 0 and len(other_feat_map) > 0:
                return (
                    0,
                    f"{counts_info} — พบไฟล์ฟีเจอร์ {len(other_feat_map)} ไฟล์ใน 3_feature{other_dim} ({other_ver}) "
                    f"แต่กำลังเทรนด้วย {ver_str} กรุณาเปลี่ยน Version ในหน้า WebUI ให้ตรงกัน",
                )
            if len(gt_map) == 0:
                return (
                    0,
                    f"{counts_info} — กรุณารันขั้นตอน 1. Preprocess (ตัดแบ่งเสียง) ก่อนเริ่มเทรน",
                )
            if use_f0 and (len(f0_map) == 0 or len(f0nsf_map) == 0):
                return (
                    0,
                    f"{counts_info} — กรุณารันขั้นตอน 2. สกัด Pitch (F0) และ Feature Extraction ให้ครบก่อนเริ่มเทรน",
                )
            if len(feat_map) == 0:
                return (
                    0,
                    f"{counts_info} — กรุณารันขั้นตอน 2. Feature Extraction ({ver_str}) ก่อนเริ่มเทรน",
                )
            return (
                0,
                f"{counts_info} — ชื่อไฟล์ระหว่าง 0_gt_wavs / 3_feature{feat_dim} / 2a_f0 ไม่ตรงคู่กัน กรุณารัน Preprocess และ Feature Extraction ใหม่",
            )

        # Preserve existing mute lines & speaker id if present
        mute_lines = []
        spk_id = "0"
        for line in existing_lines:
            parts = [p.strip() for p in line.split("|")]
            if not parts:
                continue
            norm = parts[0].replace("\\", "/")
            if "/logs/mute/" in norm or norm.startswith("logs/mute/"):
                mute_lines.append(line)
                if parts[-1].isdigit():
                    spk_id = parts[-1]

        rebuilt_lines = []
        for stem in matched_stems:
            if use_f0:
                rebuilt_lines.append(
                    f"{gt_map[stem]}|{feat_map[stem]}|{f0_map[stem]}|{f0nsf_map[stem]}|{spk_id}"
                )
            else:
                rebuilt_lines.append(f"{gt_map[stem]}|{feat_map[stem]}|{spk_id}")

        rebuilt_lines.extend(mute_lines)
        shuffle(rebuilt_lines)

        bak_path = f"{training_files_path}.bak"
        if existing_lines and not os.path.isfile(bak_path):
            _atomic_write_lines(bak_path, existing_lines)
        _atomic_write_lines(training_files_path, rebuilt_lines)
        return len(matched_stems), "ok"


class DeviceHelper:
    """ช่วยเลือก device และ backend ที่เหมาะสมกับสภาพแวดล้อม"""

    @staticmethod
    def get_device(rank: int = 0) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", rank)
        if getattr(torch, "xpu", None) and torch.xpu.is_available():
            return torch.device("xpu", rank)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def select_ddp_backend() -> str:
        # Windows does not support NCCL; always use gloo on Windows or CPU
        if os.name == "nt" or not torch.cuda.is_available():
            return "gloo"
        return "nccl"

    @staticmethod
    def set_device(rank: int) -> None:
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)

    @staticmethod
    def setup_amp():
        """เลือก GradScaler + autocast ให้ถูก backend"""
        try:
            import intel_extension_for_pytorch as ipex  # noqa: F401

            if hasattr(torch, "xpu") and torch.xpu.is_available():
                from infer.modules.ipex import ipex_init

                ipex_init()
                from torch.xpu.amp import autocast
                from infer.modules.ipex.gradscaler import gradscaler_init

                return gradscaler_init(), autocast
        except Exception:
            pass

        from torch.cuda.amp import GradScaler, autocast

        return GradScaler, autocast


class GpuDataCache:
    """แยก logic การ cache ข้อมูลเสียงบน GPU ออกจาก training loop พร้อมป้องกัน VRAM เต็ม"""

    def __init__(
        self,
        enabled: bool,
        use_f0: bool,
        device: Union[torch.device, str],
        non_blocking: bool = True,
    ):
        self.device = torch.device(device)
        self.enabled = bool(enabled) and (self.device.type != "cpu")
        self.use_f0 = bool(use_f0)
        self.non_blocking = bool(non_blocking) and (self.device.type == "cuda")
        self._cache: List[Tuple[int, Tuple[torch.Tensor, ...]]] = []

    @property
    def is_ready(self) -> bool:
        return len(self._cache) > 0

    @property
    def size(self) -> int:
        return len(self._cache)

    def build(self, train_loader: DataLoader) -> "GpuDataCache":
        if not self.enabled:
            return self
        if self.is_ready:
            return self

        logger.info(f"⚡ [CACHE] กำลังแคชชุดข้อมูลลงบน {self.device} เพื่อเพิ่มความเร็วการฝึกสอน...")
        self._cache.clear()
        try:
            for batch_idx, batch in enumerate(train_loader):
                tensors = self._batch_to_tensors(batch)
                gpu_tensors = tuple(
                    t.to(self.device, non_blocking=self.non_blocking) for t in tensors
                )
                self._cache.append((batch_idx, gpu_tensors))
            logger.info(f"✅ [CACHE] แคชชุดข้อมูลสำเร็จทั้งหมด {self.size} batches บน {self.device}")
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                logger.warning(
                    "⚠️ [CACHE] หน่วยความจำ VRAM ไม่เพียงพอสำหรับแคชทั้งหมด ระบบจะสลับไปอ่านจาก RAM อัตโนมัติเพื่อความเสถียร"
                )
                self.clear()
                self.enabled = False
            else:
                raise
        return self

    def iter_epoch(self, train_loader: DataLoader, epoch: int) -> Iterator:
        if self.enabled:
            if not self.is_ready:
                self.build(train_loader)
            else:
                self.shuffle()
            if self.enabled and self.is_ready:
                return iter(self._cache)
        return enumerate(train_loader)

    def shuffle(self) -> "GpuDataCache":
        if self.enabled and self.is_ready:
            shuffle(self._cache)
        return self

    def clear(self) -> "GpuDataCache":
        if not self._cache:
            return self
        self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _batch_to_tensors(self, batch) -> Tuple[torch.Tensor, ...]:
        if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[0], int):
            return batch[1]
        expected = 9 if self.use_f0 else 7
        if len(batch) == expected:
            return tuple(batch)
        raise ValueError(f"Expected {expected} tensors (use_f0={self.use_f0}), got {len(batch)}")

    def __len__(self) -> int:
        return self.size

    def __bool__(self) -> bool:
        return self.enabled


class CheckpointHelper:
    """ช่วยค้นหา โหลด และบันทึก checkpoint อย่างปลอดภัยแบบ Atomic"""

    @staticmethod
    def latest_checkpoint_path(dir_path: Union[str, Path], pattern: str = "G_*.pth") -> str:
        d = Path(dir_path)
        files = list(d.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No checkpoint found at {d / pattern}")

        def _step(p: Path) -> int:
            for part in reversed(p.stem.split("_")):
                try:
                    return int(part)
                except ValueError:
                    continue
            return int(p.stat().st_mtime * 1000)

        return str(max(files, key=_step))

    @staticmethod
    def load_checkpoint(
        path: str,
        model: torch.nn.Module,
        optimizer=None,
        load_opt: bool = True,
    ) -> Tuple[torch.nn.Module, object, float, int]:
        checkpoint = _torch_load_safe(path)
        target = model.module if hasattr(model, "module") else model
        saved_state = checkpoint["model"]
        current_state = target.state_dict()
        compatible_state = {
            k: v for k, v in saved_state.items()
            if k in current_state and hasattr(v, "shape") and current_state[k].shape == v.shape
        }
        target.load_state_dict(compatible_state, strict=False)

        epoch = int(checkpoint.get("iteration", checkpoint.get("epoch", 1)))
        lr = float(checkpoint.get("learning_rate", 2e-4))

        if optimizer is not None and load_opt and checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])

        return model, optimizer, lr, epoch

    @staticmethod
    def save_checkpoint(
        model: torch.nn.Module,
        optimizer,
        learning_rate: float,
        epoch: int,
        path: Union[str, Path],
    ) -> None:
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target = model.module if hasattr(model, "module") else model
        fd, tmp_path = tempfile.mkstemp(suffix=".tmp.pth", dir=str(target_path.parent))
        os.close(fd)
        try:
            torch.save(
                {
                    "model": target.state_dict(),
                    "optimizer": optimizer.state_dict() if optimizer else None,
                    "learning_rate": learning_rate,
                    "iteration": epoch,
                },
                tmp_path,
            )
            os.replace(tmp_path, str(target_path))
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise


def resolve_matching_pretrained(
    path: str,
    version: str = "v2",
    sample_rate: str = "40k",
    if_f0: int = 1,
    is_generator: bool = True,
) -> str:
    """เลือกไฟล์ Pretrained G/D ให้ตรงกับ (version, sample_rate, if_f0) โดยอัตโนมัติ"""
    if not path:
        return ""
    ver = "v2" if str(version).strip().lower() == "v2" else "v1"
    sr_str = str(sample_rate).strip().lower()
    if sr_str in ("32000", "32k"):
        sr_label = "32k"
    elif sr_str in ("48000", "48k"):
        sr_label = "48k"
    else:
        sr_label = "40k"
    prefix = "f0" if int(if_f0) == 1 else ""
    role = "G" if is_generator else "D"
    expected_name = f"{prefix}{role}{sr_label}.pth"
    expected_dir = "pretrained_v2" if ver == "v2" else "pretrained"

    norm = path.replace("\\", "/")
    base_name = os.path.basename(norm)
    is_v2_path = "pretrained_v2" in norm.lower()
    version_ok = (ver == "v2" and is_v2_path) or (ver == "v1" and not is_v2_path)
    if os.path.isfile(path) and version_ok and base_name.lower() == expected_name.lower():
        return path

    for cand in (
        os.path.join("assets", expected_dir, expected_name),
        os.path.join(os.path.dirname(path), expected_name),
    ):
        if os.path.isfile(cand):
            return cand
    return path if os.path.isfile(path) else ""


def load_pretrained(
    model: torch.nn.Module,
    path: str,
    logger: logging.Logger = None,
) -> None:
    """โหลด pretrained weights อย่างปลอดภัย กรอง tensor ที่ขนาดไม่ตรงเพื่อไม่ให้เกิด RuntimeError"""
    if not path or not os.path.isfile(path):
        return

    logger = logger or logging.getLogger(__name__)
    ckpt = _torch_load_safe(path)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(state, dict):
        return
    target = model.module if hasattr(model, "module") else model
    current_state = target.state_dict()
    filtered_state = {}
    for k, v in state.items():
        if k not in current_state:
            continue
        if hasattr(v, "shape") and current_state[k].shape == v.shape:
            filtered_state[k] = v
        elif (
            k == "emb_g.weight"
            and hasattr(v, "dim")
            and v.dim() == current_state[k].dim()
            and v.shape[1:] == current_state[k].shape[1:]
        ):
            expanded = current_state[k].clone()
            rows = min(v.shape[0], current_state[k].shape[0])
            expanded[:rows].copy_(v[:rows])
            filtered_state[k] = expanded
    if not filtered_state:
        return
    target.load_state_dict(filtered_state, strict=False)
    logger.info(f"✅ [PRETRAIN] โหลด {os.path.basename(path)} ({len(filtered_state)}/{len(current_state)})")