# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 20/12/2569 BE (20 December 2026 CE)
# 2. File     : export_onnx.py
# 3. Version  : 2.3
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project
# 5. Location : tools\export_onnx.py
# 6. Changes  :
#    - [v2.3] เพิ่ม argparse รองรับพาธโมเดลจริง, ตรวจจับ hidden_channels (v1=256 / v2=768) อัตโนมัติ,
#             ตรวจโครงสร้าง checkpoint config/weight และปรับปลายบรรทัดเป็น LF มาตรฐาน
# ==============================================================================

import argparse
import os
import sys

import torch

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

from infer.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM


def export_model(model_path: str, exported_path: str, opset_version: int = 16) -> str:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    cpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(cpt, dict) or "config" not in cpt or "weight" not in cpt:
        raise ValueError(
            f"Invalid inference checkpoint '{model_path}': missing 'config' or 'weight' keys."
        )

    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    version = cpt.get("version", "v1")
    hidden_channels = 768 if version == "v2" else 256
    print(*cpt["config"])

    test_phone = torch.rand(1, 200, hidden_channels)
    test_phone_lengths = torch.tensor([200]).long()
    test_pitch = torch.randint(size=(1, 200), low=5, high=255)
    test_pitchf = torch.rand(1, 200)
    test_ds = torch.LongTensor([0])
    test_rnd = torch.rand(1, 192, 200)

    device = "cpu"
    net_g = SynthesizerTrnMsNSFsidM(*cpt["config"], is_half=False)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()

    out_dir = os.path.dirname(os.path.abspath(exported_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    input_names = ["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"]
    output_names = ["audio"]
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
        opset_version=opset_version,
        verbose=False,
        input_names=input_names,
        output_names=output_names,
    )
    return exported_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export RVC .pth model to ONNX")
    parser.add_argument("--model_path", type=str, required=True, help="Path to input .pth model")
    parser.add_argument("--output_path", type=str, default="model.onnx", help="Path to output .onnx file")
    parser.add_argument("--opset", type=int, default=16, help="ONNX opset version (default: 16)")
    args = parser.parse_args()
    out = export_model(args.model_path, args.output_path, opset_version=args.opset)
    print(f"Exported ONNX model successfully: {out}")
