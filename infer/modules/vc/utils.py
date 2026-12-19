# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 20/12/2569 BE (20 December 2026 CE)
# 2. File     : utils.py
# 3. Version  : 1.9
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\vc\utils.py
# 6. Changes  :
#    - [v1.6] เพิ่ม torch.serialization.add_safe_globals([Dictionary]) สำหรับ PyTorch 2.6+ และ fallback โฟลเดอร์ logs/
#    - [v1.8] ลบบล็อก Header ซ้ำซ้อนชุดบนให้เหลือมาตรฐาน 6 ช่องชุดเดียว, ระงับ logging ของ fairseq
#             ไม่ให้พ่นออก CMD ระหว่างโหลด HuBERT และคงการโยน Exception ขึ้นกล่องข้อความบนเว็บทั้งหมด
#    - [v1.9] เพิ่ม Project Root fallback สำหรับ assets/hubert/hubert_base.pt และลบ silent pass ใน add_safe_globals
# ==============================================================================

import logging
import os
from pathlib import Path
import warnings
from fairseq import checkpoint_utils

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_logger = logging.getLogger(__name__)

# ระงับการแจ้งเตือนของ fairseq บน CMD เพื่อแสดงผลเฉพาะบนกล่องข้อความเว็บไซต์
logging.getLogger("fairseq").setLevel(logging.ERROR)


def get_index_path_from_model(sid: str) -> str:
    """ดึงที่อยู่ไฟล์ .index ที่สัมพันธ์กับรหัสผู้พูด (sid)"""
    if not sid:
        return ""
    index_root = (os.getenv("index_root") or "").strip()
    if not index_root:
        index_root = "logs"
    if not os.path.isdir(index_root):
        return ""

    model_prefix = os.path.basename(str(sid)).split(".")[0].strip()
    if not model_prefix:
        return ""

    for root, _, files in os.walk(index_root, topdown=False):
        for name in files:
            if name.endswith(".index") and "trained" not in name:
                full_path = os.path.join(root, name)
                if model_prefix in full_path:
                    return full_path.replace("\\", "/")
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