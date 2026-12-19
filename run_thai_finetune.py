# -*- coding: utf-8 -*-
# ==============================================================================
# File: run_thai_finetune.py
# Path: run_thai_finetune.py
# Description: Automated 1-Click Thai DiffSinger Fine-Tuning Pipeline
#              (Binarize -> Train Acoustic & Variance for *_spk-dropped.ckpt)
# Version: 1.3 (Auto CPU/CUDA Guard & Atomic YAML Sync)
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "DELTA SYNTH" & "OpenVPI DiffSinger" ]
# ==============================================================================
# Date: 19/12/2569 BE (19 December 2026 CE)
# Changes:
#   - v1.2: Auto CPU/CUDA guard so CPU-only machines avoid 16-mixed crashes.
#   - v1.3: Consolidate duplicate header, enforce Windows UTF-8 console safety,
#           read transcriptions.csv with utf-8-sig (BOM-safe), write YAML configs
#           atomically, verify binarize.py/train.py presence, and guard PyYAML import.

import csv
import os
import random
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

if sys.platform == "win32":
    with suppress(Exception):
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        f"[ERROR] PyYAML is required for run_thai_finetune.py: {exc}"
    ) from exc

ROOT_DIR = Path(__file__).parent.resolve()
DS_DIR = (
    ROOT_DIR / "DiffSinger"
    if not (ROOT_DIR / "scripts" / "binarize.py").exists()
    and (ROOT_DIR / "DiffSinger" / "scripts" / "binarize.py").exists()
    else ROOT_DIR
)
CONFIGS_DIR = DS_DIR / "configs"
DATA_DIR = DS_DIR / "data" / "thai_singer"
PRETRAIN_DIR = DS_DIR / "checkpoints" / "pretrain"

ACO_CFG = CONFIGS_DIR / "acoustic_thai_finetune.yaml"
VAR_CFG = CONFIGS_DIR / "variance_thai_finetune.yaml"
ACO_CKPT = PRETRAIN_DIR / "acoustic_pretrain_spk-dropped.ckpt"
VAR_CKPT = PRETRAIN_DIR / "variance_pretrain_spk-dropped.ckpt"


def log_bi(th: str, en: str) -> None:
    print(f"[TH] {th}\n[EN] {en}", flush=True)


def _atomic_write_yaml(cfg_path: Path, cfg_data: dict) -> None:
    """บันทึกไฟล์ YAML แบบ Atomic ป้องกันไฟล์ Config เสียหากหยุดกลางคัน"""
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp.yaml", dir=str(cfg_path.parent))
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            yaml.dump(
                cfg_data,
                f,
                allow_unicode=True,
                default_flow_style=False,
                sort_keys=False,
            )
        os.replace(tmp_path, cfg_path)
    except Exception:
        if os.path.exists(tmp_path):
            with suppress(OSError):
                os.remove(tmp_path)
        raise


def auto_sync_test_prefixes(cfg_path: Path, dataset_root: Path) -> bool:
    if not cfg_path.exists():
        log_bi(f"ไม่พบไฟล์ Config: {cfg_path}", f"Config file not found: {cfg_path}")
        return False

    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f) or {}

    datasets = cfg.get("datasets", [])
    if not datasets:
        log_bi("ไม่พบรายการ datasets ในไฟล์ Config", "No datasets defined in config.")
        return False

    updated = False
    for ds in datasets:
        raw_dir_val = str(ds.get("raw_data_dir", "")).strip()
        raw_dir = Path(raw_dir_val) if raw_dir_val else dataset_root
        if not raw_dir.is_absolute():
            raw_dir = DS_DIR / raw_dir
        trns_path = raw_dir / "transcriptions.csv"
        if not trns_path.exists():
            log_bi(
                f"ไม่พบไฟล์ transcriptions.csv ที่: {trns_path}",
                f"transcriptions.csv not found at: {trns_path}",
            )
            return False

        prefixes = []
        with open(trns_path, "r", encoding="utf-8-sig", newline="") as cf:
            reader = csv.reader(cf)
            next(reader, None)
            for row in reader:
                if row and row[0].strip():
                    prefixes.append(row[0].strip())

        if not prefixes:
            log_bi(
                f"ไฟล์ transcriptions.csv ว่างเปล่า: {trns_path}",
                f"transcriptions.csv is empty: {trns_path}",
            )
            return False

        sample_k = min(3, len(prefixes))
        ds["test_prefixes"] = random.sample(prefixes, sample_k)
        updated = True

    if updated:
        _atomic_write_yaml(cfg_path, cfg)
        log_bi(
            f"อัปเดต test_prefixes อัตโนมัติใน {cfg_path.name} เรียบร้อย",
            f"Auto-updated test_prefixes in {cfg_path.name}.",
        )
    return True


def run_step(cmd: list, step_label: str) -> bool:
    log_bi(f"กำลังเริ่มขั้นตอน: {step_label}", f"Starting step: {step_label}")
    print(f"  CMD: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = (
        f"{DS_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(DS_DIR)
    )
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, cwd=str(DS_DIR), env=env)
    if proc.returncode != 0:
        log_bi(
            f"ขั้นตอน '{step_label}' ล้มเหลว (Exit Code: {proc.returncode})",
            f"Step '{step_label}' failed (Exit Code: {proc.returncode})",
        )
        return False
    log_bi(f"ขั้นตอน '{step_label}' เสร็จสมบูรณ์!", f"Step '{step_label}' completed!")
    return True


def main() -> int:
    os.chdir(DS_DIR)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for required_script in (DS_DIR / "scripts" / "binarize.py", DS_DIR / "scripts" / "train.py"):
        if not required_script.is_file():
            log_bi(
                f"ไม่พบสคริปต์หลักของ DiffSinger: {required_script}",
                f"Missing DiffSinger script: {required_script}",
            )
            return 1

    missing = []
    if not ACO_CKPT.exists():
        missing.append(str(ACO_CKPT))
    if not VAR_CKPT.exists():
        missing.append(str(VAR_CKPT))
    if missing:
        log_bi(
            "ไม่พบไฟล์โมเดล *_spk-dropped.ckpt กรุณานำไฟล์มาวางที่:\n  - "
            + "\n  - ".join(missing),
            "Missing *_spk-dropped.ckpt files. Please place them at:\n  - "
            + "\n  - ".join(missing),
        )
        return 1

    if not auto_sync_test_prefixes(ACO_CFG, DATA_DIR) or not auto_sync_test_prefixes(
        VAR_CFG, DATA_DIR
    ):
        log_bi(
            "กรุณานำชุดข้อมูลเสียงภาษาไทย (wavs/ และ transcriptions.csv) มาวางใน data/thai_singer/speaker_01 ก่อนเริ่มเทรน",
            "Please place your Thai dataset (wavs/ and transcriptions.csv) in data/thai_singer/speaker_01 before training.",
        )
        return 1

    bundled_py = ROOT_DIR / "runtime" / "python.exe"
    py = str(bundled_py) if bundled_py.is_file() else sys.executable

    # Auto-detect hardware so CPU-only machines never crash on 16-mixed precision
    hw_hparams = []
    try:
        import torch

        if not torch.cuda.is_available():
            hw_hparams = [
                "--hparams",
                "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true",
            ]
            log_bi(
                "ตรวจไม่พบการ์ดจอ CUDA -> สลับเป็นโหมด CPU FP32 อัตโนมัติ",
                "No CUDA GPU detected -> Auto-switching to CPU FP32 mode",
            )
    except Exception:
        hw_hparams = [
            "--hparams",
            "pl_trainer_accelerator=cpu,pl_trainer_precision=32-true",
        ]

    # 1. Binarize & Train Acoustic
    if not run_step(
        [py, "scripts/binarize.py", "--config", str(ACO_CFG), "--reset", *hw_hparams],
        "Binarize Acoustic",
    ):
        return 1
    if not run_step(
        [
            py,
            "scripts/train.py",
            "--config",
            str(ACO_CFG),
            "--exp_name",
            "thai_singer_acoustic",
            "--reset",
            *hw_hparams,
        ],
        "Fine-tune Acoustic",
    ):
        return 1

    # 2. Binarize & Train Variance
    if not run_step(
        [py, "scripts/binarize.py", "--config", str(VAR_CFG), "--reset", *hw_hparams],
        "Binarize Variance",
    ):
        return 1
    if not run_step(
        [
            py,
            "scripts/train.py",
            "--config",
            str(VAR_CFG),
            "--exp_name",
            "thai_singer_variance",
            "--reset",
            *hw_hparams,
        ],
        "Fine-tune Variance",
    ):
        return 1

    log_bi(
        "การ Fine-tune ทั้ง Acoustic และ Variance เสร็จสมบูรณ์! คุณสามารถส่งออก ONNX ได้ในขั้นตอนถัดไป",
        "Acoustic & Variance fine-tuning completed! You can now export ONNX models.",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
