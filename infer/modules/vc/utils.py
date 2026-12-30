# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 30/12/2569 BE (30 December 2026 CE)
# 2. File     : utils.py
# 3. Version  : 2.1
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\vc\utils.py
# 6. Changes  :
#    - [v1.6] เพิ่ม torch.serialization.add_safe_globals([Dictionary]) สำหรับ PyTorch 2.6+ และ fallback โฟลเดอร์ logs/
#    - [v1.8] ลบบล็อก Header ซ้ำซ้อนชุดบนให้เหลือมาตรฐาน 6 ช่องชุดเดียว, ระงับ logging ของ fairseq
#             ไม่ให้พ่นออก CMD ระหว่างโหลด HuBERT และคงการโยน Exception ขึ้นกล่องข้อความบนเว็บทั้งหมด
#    - [v1.9] เพิ่ม Project Root fallback สำหรับ assets/hubert/hubert_base.pt และลบ silent pass ใน add_safe_globals
#    - [v2.1] ปรับ get_index_path_from_model() ให้สแกนเฉพาะ assets/indices/ และบล็อกโฟลเดอร์ logs/
#             ทุกกรณีตามมาตรฐาน AGENTS.md §21 พร้อมจับคู่ชื่อ <model_name>.index แบบตรงสเต็มก่อนเสมอ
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


def _is_under_logs_dir(candidate_dir: str) -> bool:
    """
    ตรวจสอบว่าโฟลเดอร์เป้าหมายอยู่ในพื้นที่ต้องห้าม logs/ หรือไม่ (AGENTS.md §21)
    Return True if candidate_dir resolves to project logs/ or any subdirectory under it.
    """
    try:
        norm_cand = os.path.normcase(os.path.abspath(candidate_dir))
    except OSError:
        return True
    for base in (Path.cwd(), _PROJECT_ROOT):
        norm_logs = os.path.normcase(os.path.abspath(str(base / "logs")))
        if norm_cand == norm_logs or norm_cand.startswith(norm_logs + os.sep):
            return True
    return False


def get_index_path_from_model(sid: str) -> str:
    """
    ดึงที่อยู่ไฟล์ .index ที่สัมพันธ์กับรหัสผู้พูด (sid) จาก assets/indices/ เท่านั้น (AGENTS.md §21)
    Resolve the matching FAISS .index path strictly under assets/indices/ (never logs/).

    Args:
        sid (str): ชื่อไฟล์หรือพาธโมเดล .pth (Model filename or path).
    Returns:
        str: พาธไฟล์ .index (forward-slash) หรือสตริงว่างหากไม่พบ (Matched .index path or "").
    """
    if not sid:
        return ""

    default_indices = str(_PROJECT_ROOT / "assets" / "indices")
    raw_root = (os.getenv("index_root") or "").strip()
    if not raw_root or _is_under_logs_dir(raw_root):
        index_root = default_indices
    else:
        index_root = raw_root

    if not os.path.isdir(index_root):
        return ""

    model_stem = os.path.splitext(os.path.basename(str(sid)))[0].strip()
    if not model_stem:
        return ""

    # 1. Exact stem match (<model_name>.index, case-sensitive per AGENTS.md §21)
    exact_path = os.path.join(index_root, f"{model_stem}.index")
    if os.path.isfile(exact_path):
        return exact_path.replace("\\", "/")

    # 2. Fallback scan strictly inside index_root (excluding trained_*.index)
    lower_stem = model_stem.lower()
    fallback_hit = ""
    for root, _, files in os.walk(index_root, topdown=False):
        for name in sorted(files):
            if not name.lower().endswith(".index") or "trained" in name.lower():
                continue
            stem_i = os.path.splitext(name)[0]
            full_path = os.path.join(root, name).replace("\\", "/")
            if stem_i.lower() == lower_stem:
                return full_path
            if not fallback_hit and lower_stem in stem_i.lower():
                fallback_hit = full_path
    return fallback_hit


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