# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 20/12/2569 BE (20 December 2026 CE)
# 2. File     : modules.py
# 3. Version  : 1.9
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\uvr5\modules.py
# 6. Changes  :
#    - [v1.6] Zero-CMD Render Guard & WebUI Code-Context Alerts
#    - [v1.8] บังคับใช้ Header 6 ช่อง, ล้างไฟล์ชั่วคราว .reformatted.wav ใน TEMP อัตโนมัติ,
#             แก้ลำดับโฟลเดอร์ปลายทางให้ตรงกับ UI ภาษาไทย, เพิ่มรายงานความคืบหน้าและสรุปผล
#             ลงกล่องข้อความบนหน้าเว็บทั้งหมดโดยไม่ส่งออก CMD
#    - [v1.9] แก้ลำดับอาร์กิวเมนต์ onnx_dereverb_By_FoxJoy บน fast-path 44.1kHz,
#             แก้บั๊กแจ้งเตือนสำเร็จปลอมเมื่อ path_audio พังและไม่มี _path_audio_, และลบ silent pass
# ==============================================================================

import gc
import logging
import os
import subprocess
import traceback
from time import time as ttime

import ffmpeg
import torch

from configs.config import Config
from infer.modules.uvr5.mdxnet import MDXNetDereverb
from infer.modules.uvr5.preprocess import AudioPre, AudioPreDeEcho

logger = logging.getLogger(__name__)
logger.setLevel(logging.ERROR)

try:
    from utils import PoliteLogger
except ImportError:
    PoliteLogger = None

config = Config()
VALID_UVR5_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac", ".wma", ".opus"}


def _clean_path(raw: str) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    return raw.strip().strip('"').strip("'").strip("\n").strip()


def uvr(model_name, inp_root, save_root_vocal, paths, save_root_ins, agg, format0):
    infos = []
    pre_fun = None
    start_all = ttime()
    try:
        if not model_name:
            yield "❌ [ERR] กรุณาเลือกโมเดล UVR5 ก่อนเริ่มแยกเสียง (Please select a UVR5 model first.)"
            return

        inp_root = _clean_path(inp_root)
        save_root_vocal = _clean_path(save_root_vocal) or "opt"
        save_root_ins = _clean_path(save_root_ins) or "opt"

        os.makedirs(save_root_vocal, exist_ok=True)
        os.makedirs(save_root_ins, exist_ok=True)

        yield f"⏳ [UVR5] กำลังโหลดโมเดลแยกเสียง '{model_name}'..."

        if model_name == "onnx_dereverb_By_FoxJoy":
            pre_fun = MDXNetDereverb(15, config.device)
        else:
            func = AudioPre if "DeEcho" not in model_name else AudioPreDeEcho
            weight_dir = os.getenv("weight_uvr5_root") or os.path.join("assets", "uvr5_weights")
            model_file = os.path.join(weight_dir, model_name + ".pth")
            if not os.path.isfile(model_file):
                yield f"❌ [ERR] ไม่พบไฟล์โมเดล UVR5: {model_file}"
                return
            pre_fun = func(
                agg=int(agg),
                model_path=model_file,
                device=config.device,
                is_half=config.is_half,
            )

        resolved_paths = []
        if inp_root:
            if not os.path.isdir(inp_root):
                yield f"❌ [ERR] ไม่พบโฟลเดอร์เสียงต้นฉบับ: {inp_root}"
                return
            for name in sorted(os.listdir(inp_root)):
                full_p = os.path.join(inp_root, name)
                if os.path.isfile(full_p) and os.path.splitext(name)[1].lower() in VALID_UVR5_EXTS:
                    resolved_paths.append(full_p)
        elif paths:
            for item in paths:
                p_str = getattr(item, "name", item)
                if p_str and os.path.isfile(str(p_str)):
                    resolved_paths.append(str(p_str))

        if not resolved_paths:
            yield "⚠️ [WRN] ไม่พบไฟล์เสียงที่รองรับสำหรับแยกเสียง UVR5 (.wav, .flac, .mp3, .m4a, .ogg)"
            return

        temp_dir = os.environ.get("TEMP") or os.path.join(os.getcwd(), "TEMP")
        os.makedirs(temp_dir, exist_ok=True)

        total_files = len(resolved_paths)
        infos.append(f"🚀 [UVR5] เริ่มแยกเสียงทั้งหมด {total_files} ไฟล์ ด้วยโมเดล: {model_name}")
        yield "\n".join(infos)

        for idx, orig_path in enumerate(resolved_paths, start=1):
            file_start = ttime()
            orig_name = os.path.basename(orig_path)
            inp_path = orig_path
            tmp_path = None
            need_reformat = 1
            done = 0

            yield "\n".join(infos + [f"⏳ [{idx}/{total_files}] กำลังวิเคราะห์และแยกเสียง: {orig_name}..."])

            try:
                info = ffmpeg.probe(inp_path, cmd="ffprobe")
                audio_streams = [
                    s for s in info.get("streams", []) if s.get("codec_type") == "audio"
                ] or info.get("streams", [])
                if (
                    audio_streams
                    and audio_streams[0].get("channels") == 2
                    and str(audio_streams[0].get("sample_rate")) == "44100"
                    and hasattr(pre_fun, "_path_audio_")
                ):
                    need_reformat = 0
                    if model_name == "onnx_dereverb_By_FoxJoy":
                        pre_fun._path_audio_(
                            inp_path, save_root_vocal, save_root_ins, format0
                        )
                    else:
                        pre_fun._path_audio_(
                            inp_path, save_root_ins, save_root_vocal, format0
                        )
                    done = 1
            except Exception:
                need_reformat = 1

            try:
                if need_reformat == 1:
                    tmp_path = os.path.join(
                        temp_dir,
                        f"{orig_name}.reformatted.wav",
                    )
                    res_ff = subprocess.run(
                        [
                            "ffmpeg", "-nostdin", "-i", inp_path, "-vn",
                            "-acodec", "pcm_s16le", "-ac", "2", "-ar", "44100",
                            tmp_path, "-y",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                    if res_ff.returncode != 0 or not os.path.isfile(tmp_path):
                        raise RuntimeError(f"FFmpeg แปลงไฟล์ {orig_name} เป็น 44.1kHz Stereo ไม่สำเร็จ")
                    inp_path = tmp_path

                try:
                    if done == 0:
                        if model_name == "onnx_dereverb_By_FoxJoy":
                            pre_fun.path_audio(
                                inp_path, save_root_vocal, save_root_ins, format0
                            )
                        else:
                            pre_fun.path_audio(
                                inp_path, save_root_ins, save_root_vocal, format0
                            )
                    elapsed = ttime() - file_start
                    infos.append(f"✅ [{idx}/{total_files}] แยกเสียงสำเร็จ: {orig_name} ({elapsed:.2f} วินาที)")
                    yield "\n".join(infos)
                except Exception as first_exc:
                    try:
                        if done == 0 and hasattr(pre_fun, "_path_audio_"):
                            if model_name == "onnx_dereverb_By_FoxJoy":
                                pre_fun._path_audio_(
                                    inp_path, save_root_vocal, save_root_ins, format0
                                )
                            else:
                                pre_fun._path_audio_(
                                    inp_path, save_root_ins, save_root_vocal, format0
                                )
                            done = 1
                        elif done == 0:
                            raise first_exc
                        elapsed = ttime() - file_start
                        infos.append(f"✅ [{idx}/{total_files}] แยกเสียงสำเร็จ: {orig_name} ({elapsed:.2f} วินาที)")
                        yield "\n".join(infos)
                    except Exception as uvr_exc:
                        msg = (
                            PoliteLogger.render_event(
                                "ERROR",
                                f"แยกเสียง UVR5 ไม่สำเร็จ: {orig_name}",
                                exc=uvr_exc,
                                context="UVR5",
                                include_code=True,
                            )
                            if PoliteLogger
                            else f"❌ [ERR] แยกเสียง UVR5 ไม่สำเร็จ ({orig_name}): {uvr_exc}\n{traceback.format_exc()}"
                        )
                        infos.append(msg)
                        yield "\n".join(infos)
            finally:
                if tmp_path and os.path.isfile(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError as rm_exc:
                        logger.debug("Temp file cleanup skipped: %s", rm_exc)

        total_elapsed = ttime() - start_all
        infos.append(
            f"\n🎉 [UVR5] เสร็จสิ้นการแยกเสียงทั้งหมด {total_files} ไฟล์ (ใช้เวลารวม {total_elapsed:.2f} วินาที)\n"
            f"📂 โฟลเดอร์เสียงร้อง: {os.path.abspath(save_root_vocal)}\n"
            f"📂 โฟลเดอร์เสียงดนตรี: {os.path.abspath(save_root_ins)}"
        )
        yield "\n".join(infos)

    except Exception as uvr_top_exc:
        msg = (
            PoliteLogger.render_event(
                "ERROR",
                "เกิดข้อผิดพลาดในระบบแยกเสียง UVR5",
                exc=uvr_top_exc,
                context="UVR5",
                include_code=True,
            )
            if PoliteLogger
            else f"❌ [ERR] เกิดข้อผิดพลาดในระบบแยกเสียง UVR5: {uvr_top_exc}\n{traceback.format_exc()}"
        )
        infos.append(msg)
        yield "\n".join(infos)
    finally:
        if pre_fun is not None:
            try:
                if model_name == "onnx_dereverb_By_FoxJoy":
                    if hasattr(pre_fun, "pred"):
                        if hasattr(pre_fun.pred, "model"):
                            del pre_fun.pred.model
                        if hasattr(pre_fun.pred, "model_"):
                            del pre_fun.pred.model_
                else:
                    if hasattr(pre_fun, "model"):
                        del pre_fun.model
                del pre_fun
            except Exception as cleanup_exc:
                logger.debug("UVR5 model cleanup skipped: %s", cleanup_exc)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()