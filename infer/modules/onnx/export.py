# -*- coding: utf-8 -*-
# ==============================================================================
# File: export.py
# Path: infer\modules\onnx\export.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 2.5
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# Date: 03/12/2569 BE (03 December 2026 CE)
# Changes:
#   - v2.4: Basic ONNX export with opset 13.
#   - v2.5: Add input/checkpoint validation, directory auto-creation, optional
#           onnxsim graph simplification with safe fallback, and complete TH/EN alerts.

import os
import traceback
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