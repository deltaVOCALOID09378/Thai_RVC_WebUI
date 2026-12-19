# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 20/12/2569 BE (20 December 2026 CE)
# 2. File     : infer_batch_rvc.py
# 3. Version  : 1.2
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project
# 5. Location : tools\infer_batch_rvc.py
# 6. Changes  :
#    - [v1.2] ลบ import sys ซ้ำ, แก้บั๊ก --is_half (type=bool), ตรวจ wav_opt is None,
#             สร้างโฟลเดอร์ opt_path อัตโนมัติ, รองรับนามสกุลเสียงครบทุกตัวพิมพ์เล็ก/ใหญ่ และใช้ LF
# ==============================================================================

import argparse
import os
import sys

print("Command-line arguments:", sys.argv)

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

import tqdm as tq
from dotenv import load_dotenv
from scipy.io import wavfile

from configs.config import Config
from infer.modules.vc.modules import VC

VALID_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac", ".wma", ".opus"}


def _str2bool(v):
    if isinstance(v, bool):
        return v
    low = str(v).strip().lower()
    if low in ("true", "1", "yes", "y", "on"):
        return True
    if low in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v!r}")


def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f0up_key", type=int, default=0)
    parser.add_argument("--input_path", type=str, required=True, help="input folder path")
    parser.add_argument("--index_path", type=str, default="", help="index path")
    parser.add_argument("--f0method", type=str, default="rmvpe", help="rmvpe, harvest, pm, crepe, fcpe")
    parser.add_argument("--opt_path", type=str, required=True, help="output folder path")
    parser.add_argument("--model_name", type=str, required=True, help="store in assets/weights")
    parser.add_argument("--index_rate", type=float, default=0.66, help="index rate")
    parser.add_argument("--device", type=str, default=None, help="device")
    parser.add_argument("--is_half", type=_str2bool, default=None, help="use half -> True/False")
    parser.add_argument("--filter_radius", type=int, default=3, help="filter radius")
    parser.add_argument("--resample_sr", type=int, default=0, help="resample sr")
    parser.add_argument("--rms_mix_rate", type=float, default=0.25, help="rms mix rate")
    parser.add_argument("--protect", type=float, default=0.33, help="protect")

    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    return args


def main():
    load_dotenv()
    args = arg_parse()
    if not os.path.isdir(args.input_path):
        raise FileNotFoundError(f"Input directory not found: {args.input_path}")
    os.makedirs(args.opt_path, exist_ok=True)

    config = Config()
    if args.device:
        config.device = args.device
    if args.is_half is not None:
        config.is_half = args.is_half
    vc = VC(config)
    vc.get_vc(args.model_name)

    audios = [
        f for f in sorted(os.listdir(args.input_path))
        if os.path.isfile(os.path.join(args.input_path, f))
        and os.path.splitext(f)[1].lower() in VALID_EXTS
    ]
    for file in tq.tqdm(audios):
        file_path = os.path.join(args.input_path, file)
        info, wav_opt = vc.vc_single(
            0,
            file_path,
            args.f0up_key,
            None,
            args.f0method,
            args.index_path,
            None,
            args.index_rate,
            args.filter_radius,
            args.resample_sr,
            args.rms_mix_rate,
            args.protect,
        )
        if wav_opt is None:
            print(f"[SKIP/ERR] {file}: {info}")
            continue
        stem = os.path.splitext(file)[0]
        out_path = os.path.join(args.opt_path, f"{stem}.wav")
        wavfile.write(out_path, wav_opt[0], wav_opt[1])


if __name__ == "__main__":
    main()
