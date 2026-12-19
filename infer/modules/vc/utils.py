# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 18/12/2569 BE (18 December 2026 CE)
# 2. File     : utils.py
# 3. Version  : 1.9
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\vc\utils.py
# 6. Changes  :
#    - [v1.6] เพิ่ม torch.serialization.add_safe_globals([Dictionary]) สำหรับ PyTorch 2.6+ และ fallback โฟลเดอร์ logs/
#    - [v1.8] ลบบล็อก Header ซ้ำซ้อนชุดบนให้เหลือมาตรฐาน 6 ช่องชุดเดียว, ระงับ logging ของ fairseq
#             ไม่ให้พ่นออก CMD ระหว่างโหลด HuBERT และคงการโยน Exception ขึ้นกล่องข้อความบนเว็บทั้งหมด
#    - [v1.9] เปลี่ยน fairseq.checkpoint_utils เป็น Lazy Import ป้องกันแครชระดับ Top-Level,
#             เพิ่ม DirectML (RX 550 4GB) FP32 Guard และระบบ CPU Fallback อัตโนมัติเมื่อ VRAM ไม่พอ
# ==============================================================================

import logging
import os
import warnings

# ระงับการแจ้งเตือนของ fairseq บน CMD เพื่อแสดงผลเฉพาะบนกล่องข้อความเว็บไซต์
logging.getLogger("fairseq").setLevel(logging.ERROR)


def _is_directml_device(device) -> bool:
    dev_str = str(device).lower()
    return "privateuseone" in dev_str or "dml" in dev_str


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
    """โหลดโมเดล HuBERT ขั้นพื้นฐานและตั้งค่า Precision ตาม config (รองรับ DirectML & CPU Fallback)"""
    hubert_path = os.path.join("assets", "hubert", "hubert_base.pt")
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
    except Exception:
        pass

    from fairseq import checkpoint_utils

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
            [hubert_path],
            suffix="",
        )

    target_device = getattr(config, "device", "cpu")
    is_dml = _is_directml_device(target_device)
    use_half = bool(getattr(config, "is_half", False)) and not is_dml and str(target_device).lower() != "cpu"

    try:
        hubert_model = models[0].to(target_device)
        hubert_model = hubert_model.half() if use_half else hubert_model.float()
    except Exception:
        # สลับไปใช้ CPU FP32 อัตโนมัติหาก DirectML/GPU เกิดข้อผิดพลาดหรือ VRAM 4GB ไม่เพียงพอ
        hubert_model = models[0].to("cpu").float()

    return hubert_model.eval()