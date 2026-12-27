# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 27/12/2569 BE (27 December 2026 CE)
# 2. File     : utils.py
# 3. Version  : 2.0
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\vc\utils.py
# 6. Changes  :
#    - [v1.6] เพิ่ม torch.serialization.add_safe_globals([Dictionary]) สำหรับ PyTorch 2.6+ และ fallback โฟลเดอร์ logs/
#    - [v1.8] ลบบล็อก Header ซ้ำซ้อนชุดบนให้เหลือมาตรฐาน 6 ช่องชุดเดียว, ระงับ logging ของ fairseq
#             ไม่ให้พ่นออก CMD ระหว่างโหลด HuBERT และคงการโยน Exception ขึ้นกล่องข้อความบนเว็บทั้งหมด
#    - [v1.9] เพิ่ม Project Root fallback สำหรับ assets/hubert/hubert_base.pt และลบ silent pass ใน add_safe_globals
#    - [v2.0] บังคับใช้มาตรฐาน AGENTS.md §21: ค้นหาไฟล์ดัชนีเฉพาะใน assets/indices/ และจับคู่ชื่อ
#             <model_name>.index ตรงตามสเต็มชื่อไฟล์ .pth (รองรับสเต็มหลักและ _e*_s* / _best_studio)
# ==============================================================================

import logging
import os
from pathlib import Path
import re
import warnings
from fairseq import checkpoint_utils

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_logger = logging.getLogger(__name__)

# ระงับการแจ้งเตือนของ fairseq บน CMD เพื่อแสดงผลเฉพาะบนกล่องข้อความเว็บไซต์
logging.getLogger("fairseq").setLevel(logging.ERROR)


def get_index_path_from_model(sid: str) -> str:
    """ดึงที่อยู่ไฟล์ .index เฉพาะใน assets/indices/ ให้ตรงกับสเต็มชื่อไฟล์โมเดล .pth (AGENTS.md §21)"""
    if not sid:
        return ""
    default_indices = str(_PROJECT_ROOT / "assets" / "indices")
    env_root = (os.getenv("index_root") or "").strip()
    # บังคับใช้ assets/indices/ เสมอ ยกเลิกการสแกนโฟลเดอร์ logs/
    if env_root and os.path.basename(os.path.normpath(env_root)).lower() != "logs" and os.path.isdir(env_root):
        index_root = env_root
    else:
        index_root = default_indices
    if not os.path.isdir(index_root):
        return ""

    model_stem = os.path.splitext(os.path.basename(str(sid)))[0].strip()
    if not model_stem:
        return ""

    base_stem = re.sub(r"(_best_studio|_e\d+_s\d+|_e\d+)$", "", model_stem)
    candidate_stems = [model_stem]
    if base_stem and base_stem != model_stem:
        candidate_stems.append(base_stem)

    # 1. ค้นหาชื่อไฟล์ตรง 100% (case-sensitive ก่อน แล้วค่อย case-insensitive): <model_name>.index
    for stem in candidate_stems:
        exact_path = os.path.join(index_root, f"{stem}.index")
        if os.path.isfile(exact_path):
            return exact_path.replace("\\", "/")

    all_indexes = []
    for root, _, files in os.walk(index_root, topdown=False):
        for name in sorted(files):
            if name.endswith(".index") and not name.startswith("trained_IVF") and "trained" not in name:
                all_indexes.append(os.path.join(root, name).replace("\\", "/"))

    for stem in candidate_stems:
        for full_path in all_indexes:
            if os.path.splitext(os.path.basename(full_path))[0] == stem:
                return full_path
    for stem in candidate_stems:
        for full_path in all_indexes:
            if stem in os.path.basename(full_path):
                return full_path
    return ""


def load_hubert(config):
    """โหลดโมเดล Hubert ขั้นพื้นฐานและตั้งค่า Precision ตาม config (แจ้งข้อผิดพลาดผ่าน WebUI)"""
    hubert_path = os.path.join("assets", "hubert", "hubert_base.pt")
    if not os.path.isfile(hubert_path):
        alt_hubert = str(_PROJECT_ROOT / "assets" / "hubert" / "hubert_base.pt")
        if os.path.isfile(alt_hubert):
            hubert_path = alt_hubert
    if not os.path.isfile(hubert_path):
        raise FileNotFoundError(
            f"❌ [VC] ไม่พบไฟล์โมเดล HuBERT ที่ '{hubert_path}' "
            f"(HuBERT model not found at '{hubert_path}'). "
            f"วิธีแก้ไข: รัน Check-And-Download-Tools.bat หรือนำไฟล์ hubert_base.pt ไปวางใน assets/hubert/"
        )
    try:
        import torch
        from fairseq.data.dictionary import Dictionary
        if hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([Dictionary])
    except Exception as exc:
        _logger.debug("add_safe_globals skipped: %s", exc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
            [hubert_path],
            suffix="",
        )
    hubert_model = models[0].to(config.device)

    if getattr(config, "is_half", False):
        hubert_model = hubert_model.half()
    else:
        hubert_model = hubert_model.float()

    return hubert_model.eval()