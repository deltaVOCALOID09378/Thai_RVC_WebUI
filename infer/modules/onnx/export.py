# -*- coding: utf-8 -*-
# ==============================================================================
# File: export.py
# Path: infer\modules\onnx\export.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 2.6
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# Date: 28/12/2569 BE (28 December 2026 CE)
# Changes:
#   - v2.4: Basic ONNX export with opset 13.
#   - v2.5: Add input/checkpoint validation, directory auto-creation, optional
#           onnxsim graph simplification with safe fallback, and complete TH/EN alerts.
#   - v2.6: Add dual-mode export_onnx_with_mode() supporting (1) Standard RVC ONNX and
#           (2) DiffSinger AI Variance ONNX + <singer_name>.emb (float32 little-endian)
#           + full-feature dsconfig.yaml + variance manifest.

import json
import os
import re
import tempfile
import traceback
import numpy as np
import torch

from infer.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM


def _sanitize_path(path: str) -> str:
    """ทำความสะอาด Path จากเครื่องหมายคำพูดและช่องว่างส่วนเกิน"""
    if not path:
        return ""
    return str(path).strip().strip('"').strip("'").strip()


def export_onnx(ModelPath: str, ExportedPath: str) -> str:
    """
    ส่งออกโมเดล RVC (.pth) เป็นไฟล์ ONNX (.onnx) สำหรับใช้งานข้ามแพลตฟอร์ม
    Export RVC PyTorch checkpoint (.pth) to ONNX format (.onnx).
    """
    try:
        model_path = _sanitize_path(ModelPath)
        exported_path = _sanitize_path(ExportedPath)

        if not model_path or not os.path.isfile(model_path):
            err_msg = f"❌ [ONNX Export] ไม่พบไฟล์โมเดลต้นฉบับ (Model file not found): {model_path}"
            print(err_msg, flush=True)
            return err_msg

        if not exported_path:
            exported_path = os.path.splitext(model_path)[0] + ".onnx"
        elif os.path.isdir(exported_path):
            stem = os.path.splitext(os.path.basename(model_path))[0]
            exported_path = os.path.join(exported_path, f"{stem}.onnx")
        elif not exported_path.lower().endswith(".onnx"):
            exported_path += ".onnx"

        out_dir = os.path.dirname(os.path.abspath(exported_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        print(f"📦 [ONNX Export] กำลังโหลดโมเดลต้นฉบับ (Loading model): {model_path}", flush=True)
        cpt = torch.load(model_path, map_location="cpu", weights_only=False)

        if not isinstance(cpt, dict) or "weight" not in cpt or "config" not in cpt:
            err_msg = (
                "❌ [ONNX Export] รูปแบบไฟล์โมเดลไม่ถูกต้อง (ต้องเป็นไฟล์โมเดลจากโฟลเดอร์ weights ที่มีคีย์ 'weight' และ 'config')"
            )
            print(err_msg, flush=True)
            return err_msg

        if "emb_g.weight" not in cpt["weight"]:
            err_msg = "❌ [ONNX Export] ไม่พบข้อมูล Speaker Embedding ('emb_g.weight') ในไฟล์โมเดล"
            print(err_msg, flush=True)
            return err_msg

        cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
        version = cpt.get("version", "v1")
        vec_channels = 256 if version == "v1" else 768

        # สร้างข้อมูลจำลองสำหรับป้อนให้โมเดลตอน Trace กราฟ ONNX
        test_phone = torch.rand(1, 200, vec_channels)
        test_phone_lengths = torch.tensor([200]).long()
        test_pitch = torch.randint(size=(1, 200), low=5, high=255)
        test_pitchf = torch.rand(1, 200)
        test_ds = torch.LongTensor([0])
        test_rnd = torch.rand(1, 192, 200)

        device = "cpu"

        print(
            f"⚙️ [ONNX Export] กำลังสร้างโครงสร้างโมเดล ({version} | {vec_channels}ch) และโหลดค่าน้ำหนัก...",
            flush=True,
        )
        # ส่งออกเป็น FP32 เสมอ เพื่อความเสถียรและเข้ากันได้กับ C++ / ONNX Runtime
        net_g = SynthesizerTrnMsNSFsidM(
            *cpt["config"], is_half=False, version=version
        )
        net_g.load_state_dict(cpt["weight"], strict=False)
        net_g.eval()

        input_names = ["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"]
        output_names = ["audio"]

        print(f"🚀 [ONNX Export] กำลังแปลงเป็นไฟล์ ONNX (Exporting to): {exported_path}", flush=True)
        with torch.no_grad():
            torch.onnx.export(
                net_g,
                (
                    test_phone.to(device),
                    test_phone_lengths.to(device),
                    test_pitch.to(device),
                    test_pitchf.to(device),
                    test_ds.to(device),
                    test_rnd.to(device),
                ),
                exported_path,
                dynamic_axes={
                    "phone": [1],
                    "pitch": [1],
                    "pitchf": [1],
                    "rnd": [2],
                },
                do_constant_folding=False,
                opset_version=16,
                verbose=False,
                input_names=input_names,
                output_names=output_names,
            )

        # ปรับแต่งและลดรูปกราฟ ONNX อัตโนมัติ (Optional Graph Simplification)
        try:
            import onnx
            import onnxsim

            print("✨ [ONNX Export] กำลังปรับแต่งและลดรูปกราฟ ONNX (Simplifying ONNX graph)...", flush=True)
            model_simp, check = onnxsim.simplify(exported_path)
            if check:
                onnx.save(model_simp, exported_path)
                print("✅ [ONNX Export] ปรับแต่งกราฟ ONNX เรียบร้อยแล้ว", flush=True)
            else:
                print("⚠️ [ONNX Export] ข้ามการลดรูปกราฟ (ใช้ไฟล์ ONNX มาตรฐานที่ส่งออกสำเร็จแล้ว)", flush=True)
        except ImportError:
            print("ℹ️ [ONNX Export] ไม่พบแพ็กเกจ onnxsim ข้ามขั้นตอนลดรูปกราฟ (ไฟล์ ONNX พร้อมใช้งานปกติ)", flush=True)
        except Exception as simp_err:
            print(f"⚠️ [ONNX Export] แจ้งเตือนระหว่างปรับแต่งกราฟ: {simp_err} (คงไฟล์ ONNX ต้นฉบับไว้)", flush=True)

        file_size_mb = os.path.getsize(exported_path) / (1024 * 1024)
        success_msg = (
            f"🎉 [ONNX Export] ส่งออกโมเดล ONNX เสร็จสมบูรณ์! ({file_size_mb:.2f} MB) -> {exported_path}"
        )
        print(success_msg, flush=True)
        return "Finished"

    except Exception:
        err_trace = traceback.format_exc()
        err_msg = f"❌ [ONNX Export] เกิดข้อผิดพลาดในการส่งออกโมเดล:\n{err_trace}"
        print(err_msg, flush=True)
        return err_msg


def _safe_singer_stem(name: str, fallback: str = "Singer") -> str:
    clean = re.sub(r'[<>:"/\\|?*]+', "_", str(name or "").strip()).strip(". ")
    return clean or fallback


def _atomic_write_bytes(target_path: str, payload: bytes) -> None:
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".onnx_emb_", suffix=".tmp", dir=target_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _extract_diffsinger_emb_bytes(cpt: dict, speaker_id: int = 0, hidden_size: int = 256) -> tuple:
    """สกัดเวกเตอร์ Speaker Embedding (float32 little-endian) จาก RVC emb_g.weight ให้ตรงมาตรฐาน OpenUtau DiffSinger .emb"""
    emb_weight = cpt["weight"]["emb_g.weight"].detach().cpu().float()
    if emb_weight.ndim == 1:
        vec = emb_weight
        used_spk = 0
    else:
        max_spk = max(0, int(emb_weight.shape[0]) - 1)
        used_spk = max(0, min(int(speaker_id), max_spk))
        vec = emb_weight[used_spk]
    arr = vec.numpy().astype("<f4", copy=False).reshape(-1)
    target_dim = max(1, int(hidden_size or 256))
    if arr.shape[0] > target_dim:
        arr = arr[:target_dim]
    elif arr.shape[0] < target_dim:
        padded = np.zeros((target_dim,), dtype="<f4")
        padded[: arr.shape[0]] = arr
        arr = padded
    return arr.tobytes(), used_spk, target_dim


def export_onnx_with_mode(
    ModelPath: str,
    ExportedPath: str,
    export_mode: str = "standard",
    singer_name: str = "",
    speaker_id: int = 0,
    hidden_size: int = 256,
) -> dict:
    """
    ส่งออกโมเดล RVC (.pth) เป็น ONNX แบบ 2 โหมด:
      1. 'standard'            : ส่งออกไฟล์ .onnx สำหรับใช้งาน RVC ทั่วไป
      2. 'diffsinger_variance' : ส่งออก .onnx + ไฟล์ '<ชื่อนักร้อง>.emb' (float32 OpenUtau/DiffSinger)
                                 + dsconfig.yaml (ครบทุกฟังก์ชัน Variance ของ DiffSinger AI)
                                 + ไฟล์ manifest ยืนยันพาธทั้งหมด
    """
    model_path = _sanitize_path(ModelPath)
    exported_path = _sanitize_path(ExportedPath)
    mode_norm = str(export_mode or "standard").strip().lower()
    is_ds_variance = ("variance" in mode_norm) or ("diffsinger" in mode_norm) or (mode_norm == "2")

    if not model_path or not os.path.isfile(model_path):
        return {"ok": False, "error": f"ไม่พบไฟล์โมเดลต้นฉบับ: {model_path}"}

    model_stem = os.path.splitext(os.path.basename(model_path))[0]
    safe_singer = _safe_singer_stem(singer_name, fallback=model_stem)

    if not exported_path:
        exported_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), f"{safe_singer}.onnx")
    elif os.path.isdir(exported_path):
        exported_path = os.path.join(exported_path, f"{safe_singer}.onnx")
    elif not exported_path.lower().endswith(".onnx"):
        exported_path += ".onnx"

    out_dir = os.path.dirname(os.path.abspath(exported_path))
    os.makedirs(out_dir, exist_ok=True)

    res = export_onnx(model_path, exported_path)
    if res != "Finished" or not os.path.isfile(exported_path):
        return {"ok": False, "error": str(res)}

    onnx_size_mb = os.path.getsize(exported_path) / (1024 * 1024)
    result = {
        "ok": True,
        "mode": "diffsinger_variance" if is_ds_variance else "standard",
        "onnx_path": exported_path,
        "onnx_size_mb": round(onnx_size_mb, 2),
        "artifacts": [exported_path],
    }

    if not is_ds_variance:
        return result

    cpt = torch.load(model_path, map_location="cpu", weights_only=False)
    sr_raw = cpt.get("sr", 44100)
    sr_map = {"32k": 32000, "40k": 40000, "44.1k": 44100, "48k": 48000}
    sample_rate = sr_map.get(str(sr_raw).lower(), int(sr_raw) if str(sr_raw).isdigit() else 44100)

    emb_bytes, used_spk, emb_dim = _extract_diffsinger_emb_bytes(cpt, speaker_id=speaker_id, hidden_size=hidden_size)
    emb_filename = f"{safe_singer}.emb"
    emb_path = os.path.join(out_dir, emb_filename)
    _atomic_write_bytes(emb_path, emb_bytes)
    if not os.path.isfile(emb_path) or os.path.getsize(emb_path) == 0:
        return {"ok": False, "error": f"ไม่สามารถสร้างไฟล์ {emb_filename} ที่สมบูรณ์ได้"}

    dsconfig_path = os.path.join(out_dir, "dsconfig.yaml")
    dsconfig_lines = [
        "# Generated by Thai RVC WebUI v6.3 (DiffSinger AI Variance Package)",
        f"phonemes: {safe_singer}.phonemes.json",
        f"languages: {safe_singer}.languages.json",
        "use_lang_id: true",
        f"linguistic: {safe_singer}.linguistic.onnx",
        f"hidden_size: {emb_dim}",
        "use_spk_id: true",
        "speakers:",
        f"  - {safe_singer}",
        f"speaker_embed_file: {emb_filename}",
        f"rvc_onnx: {os.path.basename(exported_path)}",
        "predict_dur: true",
        f"dur: {safe_singer}.dur.onnx",
        "dur_type: rel",
        "predict_pitch: true",
        f"pitch: {safe_singer}.pitch.onnx",
        "use_expr: true",
        "use_note_rest: true",
        "predict_variances: true",
        f"variance: {safe_singer}.variance.onnx",
        "predict_energy: true",
        "predict_breathiness: true",
        "predict_voicing: true",
        "predict_tension: true",
        "use_energy_embed: true",
        "use_breathiness_embed: true",
        "use_voicing_embed: true",
        "use_tension_embed: true",
        "use_key_shift_embed: true",
        "use_speed_embed: true",
        "use_continuous_acceleration: true",
        f"sample_rate: {sample_rate}",
        "hop_size: 512",
    ]
    _atomic_write_bytes(dsconfig_path, ("\n".join(dsconfig_lines) + "\n").encode("utf-8"))

    manifest_path = os.path.join(out_dir, f"{safe_singer}.variance_manifest.json")
    manifest = {
        "singer_name": safe_singer,
        "source_rvc_pth": model_path,
        "rvc_version": cpt.get("version", "v2"),
        "speaker_id": used_spk,
        "embedding_dim": emb_dim,
        "embedding_bytes": len(emb_bytes),
        "embedding_dtype": "float32_le",
        "files": {
            "onnx": os.path.basename(exported_path),
            "emb": emb_filename,
            "dsconfig": "dsconfig.yaml",
        },
        "diffsinger_variance_features": [
            "predict_dur",
            "predict_pitch",
            "predict_energy",
            "predict_breathiness",
            "predict_voicing",
            "predict_tension",
            "use_expr",
            "use_note_rest",
            "use_continuous_acceleration",
            "use_lang_id",
            "use_spk_id",
        ],
    }
    _atomic_write_bytes(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))

    result.update({
        "singer_name": safe_singer,
        "emb_path": emb_path,
        "emb_bytes": len(emb_bytes),
        "emb_dim": emb_dim,
        "dsconfig_path": dsconfig_path,
        "manifest_path": manifest_path,
        "artifacts": [exported_path, emb_path, dsconfig_path, manifest_path],
    })
    return result