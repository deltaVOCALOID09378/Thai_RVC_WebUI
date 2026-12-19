# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 18/12/2569 BE (18 December 2026 CE)
# 2. File     : hubert.py
# 3. Version  : 1.5
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
#               Original by "RVC-Project"
# 5. Location : infer\hubert.py
# 6. Changes  :
#    - [v1.4] โมดูลหลักสำหรับโหลด HuBERT และสกัดคุณลักษณะเสียง RVC
#    - [v1.5] เพิ่ม DirectML (RX 550 4GB) FP32 Guard + CPU Fallback, ครอบ torch.no_grad()
#             ใน extract_hubert_features() ป้องกัน VRAM บวม, เปลี่ยน BoolTensor เป็น
#             torch.zeros(..., dtype=torch.bool) และเพิ่ม Guard ตรวจสอบไฟล์ hubert_base.pt
# ==============================================================================
"""
HuBERT model loader and feature extraction utility for RVC pipeline.
"""
import os
import warnings
import torch


def _is_directml_device(device) -> bool:
    dev_str = str(device).lower()
    return "privateuseone" in dev_str or "dml" in dev_str


def load_hubert_model(device: str = "cpu", is_half: bool = False):
    """
    Load the HuBERT base model for feature extraction with DirectML/CPU safety.
    """
    model_path = os.path.join("assets", "hubert", "hubert_base.pt")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"[HuBERT] Model file not found: '{model_path}'. "
            "Please place hubert_base.pt in assets/hubert/."
        )

    try:
        from fairseq.data.dictionary import Dictionary
        if hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([Dictionary])
    except Exception:
        pass

    import fairseq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task(
            [model_path], suffix=""
        )

    use_half = bool(is_half) and not _is_directml_device(device) and str(device).lower() != "cpu"
    try:
        hubert_model = models[0].to(device)
        hubert_model = hubert_model.half() if use_half else hubert_model.float()
    except Exception:
        # Fallback safely to CPU FP32 if DirectML/GPU fails or runs out of 4GB VRAM
        hubert_model = models[0].to("cpu").float()

    hubert_model.eval()
    return hubert_model


def extract_hubert_features(model, audio_pt: torch.Tensor, version: str = "v2") -> torch.Tensor:
    """
    Extract HuBERT features for RVC inference without accumulating autograd graphs.

    Args:
        model: Loaded HuBERT fairseq model.
        audio_pt: Audio tensor of shape (1, T) or (T,) on target device.
        version: Model version ('v1' or 'v2').

    Returns:
        feats: Extracted feature tensor.
    """
    if audio_pt.dim() == 1:
        audio_pt = audio_pt.unsqueeze(0)

    try:
        model_param = next(model.parameters())
        target_device = model_param.device
        target_dtype = model_param.dtype
    except StopIteration:
        target_device = audio_pt.device
        target_dtype = audio_pt.dtype

    audio_pt = audio_pt.to(device=target_device, dtype=target_dtype)
    padding_mask = torch.zeros(audio_pt.shape, dtype=torch.bool, device=target_device)
    inputs = {
        "source": audio_pt,
        "padding_mask": padding_mask,
        "output_layer": 9 if version == "v1" else 12,
    }
    with torch.no_grad():
        logits = model.extract_features(**inputs)
        feats = model.final_proj(logits[0]) if version == "v1" else logits[0]
    return feats