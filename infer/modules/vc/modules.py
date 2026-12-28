# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 28/12/2569 BE (28 December 2026 CE)
# 2. File     : modules.py
# 3. Version  : 2.3
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\vc\modules.py
# 6. Changes  :
#    - [v1.7] ตรวจสอบไฟล์เสียงต้นทางและโมเดลก่อนเรียก FFmpeg/torch.load, คืนค่า VRAM ใน finally
#    - [v1.8] บังคับใช้กฎแยกช่องทางแจ้งเตือนและกู้คืนกลไก Smart Batch Resume ใน vc_multi()
#    - [v2.0] ยกเลิกการแจ้งเตือนบน CMD ทุกกรณี (ยกเว้น get_vc ตอนเลือกโมเดล/.index),
#             เชื่อมต่อ pipeline_logs แสดงรายละเอียดทุกขั้นตอนลงกล่องข้อความบนเว็บทั้งหมด
#             และเปลี่ยน Gradio update dict เป็น gr.update() รองรับ Gradio 4/5 สมบูรณ์
#    - [v2.1] ตรวจโครงสร้างไฟล์โมเดล (.pth) ป้องกันการโหลดไฟล์เทรนดิบ G_*.pth, กำหนด self.n_spk ให้ครบ,
#             แปลงค่าพารามิเตอร์ตัวเลขแบบกัน None, ป้องกันการแทนที่ trained->added ทับพาธที่มีอยู่จริง และปรับ format1
#    - [v2.2] ติดตาม loaded_sid/loaded_model_mtime พร้อม ensure_model_loaded() สำหรับโหลด/รีโหลด
#             โมเดลอัตโนมัติ (รองรับคิวเรนเดอร์หลายโมเดลล่วงหน้า) และเพิ่ม export_oto_companions()
#             ส่งออกไฟล์ oto.ini (และเมทาดาต้า UTAU) ไปยังโฟลเดอร์ปลายทางทันทีระหว่างเรนเดอร์
#    - [v2.3] ขยาย export_oto_companions() ให้โอนไฟล์สกุล .ds และ .csv (DiffSinger/Dataset)
#             ควบคู่กับ oto.ini ไปยังโฟลเดอร์ปลายทางทันทีแบบ Atomic พร้อม alias export_render_companions
# ==============================================================================

import gc
import os
import shutil
import tempfile
import threading
import traceback
from io import BytesIO

import gradio as gr
import numpy as np
import soundfile as sf
import torch

from infer.lib.audio import load_audio, wav2
from infer.lib.infer_pack.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)
from infer.modules.vc.pipeline import Pipeline, clear_pipeline_caches
from infer.modules.vc.utils import *

try:
    from utils import PoliteLogger
except ImportError:
    class PoliteLogger:
        @staticmethod
        def cmd_model_select(msg_th, msg_en="", exc=None):
            txt = f"[MODEL] {msg_th}" + (f" ({msg_en})" if msg_en else "")
            if exc is not None:
                txt += f" | {type(exc).__name__}: {exc}"
            print(txt, flush=True)
            return txt

        @staticmethod
        def render_event(status, msg_th, msg_en="", context="Render", exc=None, include_code=False, cause="", action=""):
            txt = f"[{status}] [{context}] {msg_th}" + (f" ({msg_en})" if msg_en else "")
            if exc is not None:
                txt += f"\n{traceback.format_exc()}"
            return txt

VALID_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac", ".wma", ".opus"}
OTO_COMPANION_FILES = {"oto.ini", "character.txt", "character.yaml", "prefix.map", "readme.txt"}
COMPANION_EXTS = {".ds", ".csv"}


def export_oto_companions(source_dir_or_file: str, opt_root: str) -> list:
    """โอนไฟล์ oto.ini, .ds, .csv (และไฟล์เมทาดาต้า UTAU/OpenUtau ถ้ามี) จากโฟลเดอร์ต้นทางไปยังปลายทางทันทีแบบ Atomic"""
    if not source_dir_or_file or not opt_root:
        return []
    src_clean = str(source_dir_or_file).strip().strip('"').strip("'")
    src_dir = src_clean if os.path.isdir(src_clean) else os.path.dirname(os.path.abspath(src_clean))
    if not src_dir or not os.path.isdir(src_dir):
        return []
    dst_dir = os.path.abspath(str(opt_root).strip().strip('"').strip("'"))
    if os.path.normcase(os.path.abspath(src_dir)) == os.path.normcase(dst_dir):
        return []
    os.makedirs(dst_dir, exist_ok=True)
    exported = []
    for entry in sorted(os.listdir(src_dir)):
        lower_name = entry.lower()
        ext = os.path.splitext(lower_name)[1]
        if lower_name not in OTO_COMPANION_FILES and ext not in COMPANION_EXTS:
            continue
        src_path = os.path.join(src_dir, entry)
        if not os.path.isfile(src_path):
            continue
        dst_path = os.path.join(dst_dir, entry)
        fd, tmp_path = tempfile.mkstemp(prefix=".companion_export_", suffix=".tmp", dir=dst_dir)
        os.close(fd)
        try:
            shutil.copy2(src_path, tmp_path)
            os.replace(tmp_path, dst_path)
            exported.append(dst_path)
        except OSError:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
    return exported


export_render_companions = export_oto_companions


class VC:
    def __init__(self, config):
        self.n_spk = None
        self.tgt_sr = None
        self.net_g = None
        self.pipeline = None
        self.cpt = None
        self.version = None
        self.if_f0 = None
        self.hubert_model = None
        self.config = config
        self.cancel_flag = False
        self.loaded_sid = ""
        self.loaded_model_path = ""
        self.loaded_model_mtime = 0.0
        self._lock = threading.RLock()

    def _resolve_model_path(self, sid: str) -> str:
        weight_root = (os.getenv("weight_root") or "").strip()
        if not weight_root and os.path.isdir(os.path.join("assets", "weights")):
            weight_root = os.path.join("assets", "weights")
        person = os.path.join(weight_root, sid) if (weight_root and not os.path.isabs(str(sid))) else str(sid)
        if not os.path.isfile(person) and os.path.isfile(str(sid)):
            person = str(sid)
        return person

    def ensure_model_loaded(self, sid: str) -> bool:
        """โหลดหรือรีโหลดโมเดล .pth อัตโนมัติหากยังไม่ได้โหลด เปลี่ยนชื่อ หรือไฟล์ถูกเทรนอัปเดตใหม่บนดิสก์"""
        if not sid:
            return self.net_g is not None and self.pipeline is not None
        person = self._resolve_model_path(sid)
        disk_mtime = os.path.getmtime(person) if os.path.isfile(person) else 0.0
        need_reload = (
            self.net_g is None
            or self.pipeline is None
            or self.loaded_sid != str(sid)
            or (disk_mtime > 0.0 and disk_mtime != self.loaded_model_mtime)
        )
        if need_reload:
            self.get_vc(sid)
        return self.net_g is not None and self.pipeline is not None

    def cancel_render(self):
        """สั่งยกเลิกการเรนเดอร์แบบชุดกลางคัน (แจ้งผลลงกล่องข้อความเว็บเท่านั้น)"""
        self.cancel_flag = True
        return PoliteLogger.render_event(
            "CANCELLED",
            "ร้องขอการยกเลิกการเรนเดอร์แล้ว กำลังหยุดหลังจบไฟล์ปัจจุบัน",
            "Render cancellation requested",
            context="BatchRender",
        )

    def _release_loaded_model(self, release_hubert: bool = False):
        """คืนหน่วยความจำของโมเดลเดิมก่อนโหลดโมเดลใหม่หรือเมื่อล้างแคช"""
        if self.pipeline is not None and hasattr(self.pipeline, "clear_caches"):
            self.pipeline.clear_caches()
        self.net_g = None
        self.n_spk = None
        self.tgt_sr = None
        self.pipeline = None
        self.cpt = None
        self.loaded_sid = ""
        self.loaded_model_path = ""
        self.loaded_model_mtime = 0.0
        if release_hubert:
            self.hubert_model = None
        clear_pipeline_caches()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_vc(self, sid, *to_return_protect):
        """โหลดโมเดลเสียงและเลือกไฟล์ดัชนี (ข้อยกเว้นเดียวที่แจ้งเตือนบน CMD ตามนโยบาย DELTA SYNTH)"""
        PoliteLogger.cmd_model_select(f"เลือกโมเดลเป้าหมาย: {sid or '(ล้างแคชโมเดล)'}", f"Get sid: {sid}")

        def _build_protect_updates(if_f0_val):
            p0 = gr.update(
                visible=if_f0_val != 0,
                value=to_return_protect[0] if if_f0_val != 0 and to_return_protect else 0.40,
            )
            p1 = gr.update(
                visible=if_f0_val != 0,
                value=to_return_protect[1] if if_f0_val != 0 and len(to_return_protect) > 1 else 0.33,
            )
            return p0, p1

        with self._lock:
            if not sid:
                if self.hubert_model is not None or self.net_g is not None or self.cpt is not None:
                    PoliteLogger.cmd_model_select("ล้างแคชโมเดลเรียบร้อยแล้ว", "Clean model cache")
                    self._release_loaded_model(release_hubert=True)

                to_return_protect0, to_return_protect1 = _build_protect_updates(self.if_f0)
                return (
                    gr.update(visible=False),
                    to_return_protect0,
                    to_return_protect1,
                    gr.update(value=""),
                    gr.update(value=""),
                )

            try:
                weight_root = (os.getenv("weight_root") or "").strip()
                if not weight_root and os.path.isdir(os.path.join("assets", "weights")):
                    weight_root = os.path.join("assets", "weights")
                person = os.path.join(weight_root, sid) if (weight_root and not os.path.isabs(str(sid))) else str(sid)
                if not os.path.isfile(person) and os.path.isfile(str(sid)):
                    person = str(sid)
                if not os.path.isfile(person):
                    raise FileNotFoundError(f"Model file not found: {person}")
                PoliteLogger.cmd_model_select(f"กำลังโหลดโมเดล: {person}", f"Loading model: {os.path.basename(person)}")

                self._release_loaded_model(release_hubert=False)

                self.cpt = torch.load(person, map_location="cpu", weights_only=False)
                if not isinstance(self.cpt, dict) or "config" not in self.cpt or "weight" not in self.cpt:
                    raise ValueError(
                        f"ไฟล์ '{os.path.basename(person)}' ไม่ใช่โมเดลสำหรับเรนเดอร์ (ขาดคีย์ config/weight — อาจเป็นไฟล์ checkpoint ดิบ G_*.pth)"
                    )
                self.tgt_sr = self.cpt["config"][-1]
                self.cpt["config"][-3] = self.cpt["weight"]["emb_g.weight"].shape[0]
                self.if_f0 = self.cpt.get("f0", 1)
                self.version = self.cpt.get("version", "v1")

                synthesizer_class = {
                    ("v1", 1): SynthesizerTrnMs256NSFsid,
                    ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
                    ("v2", 1): SynthesizerTrnMs768NSFsid,
                    ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
                }

                net_cls = synthesizer_class.get((self.version, self.if_f0), SynthesizerTrnMs256NSFsid)
                if self.if_f0 == 1:
                    self.net_g = net_cls(*self.cpt["config"], is_half=self.config.is_half)
                else:
                    self.net_g = net_cls(*self.cpt["config"])

                if hasattr(self.net_g, "enc_q"):
                    del self.net_g.enc_q

                self.net_g.load_state_dict(self.cpt["weight"], strict=False)
                self.net_g.eval().to(self.config.device)
            except Exception as exc:
                PoliteLogger.cmd_model_select(f"โหลดโมเดล {sid} ล้มเหลว", "Failed to load model", exc=exc)
                to_return_protect0, to_return_protect1 = _build_protect_updates(self.if_f0)
                return (
                    gr.update(visible=False),
                    to_return_protect0,
                    to_return_protect1,
                    gr.update(value=""),
                    gr.update(value=""),
                )

            if self.config.is_half:
                self.net_g = self.net_g.half()
            else:
                self.net_g = self.net_g.float()

            self.pipeline = Pipeline(self.tgt_sr, self.config)
            self.n_spk = self.cpt["config"][-3]
            self.loaded_sid = str(sid)
            self.loaded_model_path = person
            self.loaded_model_mtime = os.path.getmtime(person) if os.path.isfile(person) else 0.0
            n_spk = self.n_spk
            idx_path = get_index_path_from_model(sid)
            index_upd = gr.update(value=idx_path)
            PoliteLogger.cmd_model_select(
                f"เลือกไฟล์ดัชนี: {idx_path if idx_path else '(ไม่พบไฟล์ .index ที่ตรงกัน)'}",
                f"Select index: {idx_path}",
            )

            to_return_protect0, to_return_protect1 = _build_protect_updates(self.if_f0)
            if to_return_protect:
                return (
                    gr.update(visible=True, maximum=n_spk),
                    to_return_protect0,
                    to_return_protect1,
                    index_upd,
                    index_upd,
                )
            return gr.update(visible=True, maximum=n_spk)

    def vc_single(
        self,
        sid,
        input_audio_path,
        f0_up_key,
        f0_file,
        f0_method,
        file_index,
        file_index2,
        index_rate,
        filter_radius,
        resample_sr,
        rms_mix_rate,
        protect,
    ):
        """แปลงเสียงเดี่ยว (แสดงทุกขั้นตอนและโค้ดวิเคราะห์ลงกล่องข้อความบนเว็บเท่านั้น — 0 CMD Output)"""
        if not input_audio_path:
            return PoliteLogger.render_event(
                "WARNING",
                "กรุณาระบุพาธหรืออัปโหลดไฟล์เสียงต้นฉบับก่อนเริ่มเรนเดอร์",
                "You need to upload or specify an audio file first",
                context="SingleRender",
            ), None

        input_audio_path = str(input_audio_path).strip().strip('"').strip("'")
        if not os.path.isfile(input_audio_path):
            return PoliteLogger.render_event(
                "ERROR",
                f"ไม่พบไฟล์เสียงต้นทาง: {input_audio_path}",
                "Source audio file not found",
                context="SingleRender",
                include_code=True,
                cause="พาธไฟล์เสียงไม่ถูกต้อง หรือไฟล์ถูกย้าย/ลบไปแล้ว",
                action="ตรวจสอบเส้นทางไฟล์เสียงอีกครั้ง หรือคลิกปุ่มเลือกไฟล์",
            ), None

        if self.pipeline is None or self.net_g is None:
            return PoliteLogger.render_event(
                "WARNING",
                "ยังไม่ได้โหลดโมเดลเสียง (.pth) กรุณาเลือกโมเดลเป้าหมายด้านบนก่อน",
                "Model not loaded",
                context="SingleRender",
                action="เลือกไฟล์โมเดล .pth ในช่อง 'เลือกเสียงเป้าหมาย' แล้วรอโหลดให้เสร็จ",
            ), None

        try:
            sid = int(sid)
        except (TypeError, ValueError):
            sid = 0

        f0_up_key = int(f0_up_key) if f0_up_key is not None else 0
        index_rate = float(index_rate) if index_rate is not None else 0.0
        filter_radius = int(filter_radius) if filter_radius is not None else 3
        resample_sr = int(resample_sr) if resample_sr is not None else 0
        rms_mix_rate = float(rms_mix_rate) if rms_mix_rate is not None else 0.25
        protect = float(protect) if protect is not None else 0.33
        pipeline_steps = []

        def _collect_web_log(msg: str):
            if msg and str(msg).strip():
                pipeline_steps.append(str(msg).strip())

        with self._lock:
            try:
                if self.pipeline is None or self.net_g is None:
                    return PoliteLogger.render_event(
                        "WARNING",
                        "ยังไม่ได้โหลดโมเดลเสียง (.pth) กรุณาเลือกโมเดลก่อน",
                        "Model not loaded",
                        context="SingleRender",
                    ), None

                audio = load_audio(input_audio_path, 16000)
                if audio.size == 0:
                    return PoliteLogger.render_event(
                        "ERROR",
                        f"ไฟล์เสียงว่างเปล่าหรือไม่มีข้อมูลเสียง: {os.path.basename(input_audio_path)}",
                        "Audio file is empty",
                        context="SingleRender",
                        include_code=True,
                    ), None

                audio_max = np.abs(audio).max() / 0.95
                if audio_max > 1:
                    audio /= audio_max
                times = [0.0, 0.0, 0.0]

                if self.hubert_model is None:
                    _collect_web_log("⏳ [HuBERT] กำลังโหลดโมเดลสกัดคุณลักษณะเสียง HuBERT...")
                    self.hubert_model = load_hubert(self.config)
                    _collect_web_log("✅ [HuBERT] โหลดโมเดล HuBERT สำเร็จ")

                raw_index = (file_index or "").strip().strip('"').strip("'").strip("\n")
                clean_index = raw_index.replace("trained", "added")
                if raw_index and not os.path.exists(clean_index) and os.path.exists(raw_index):
                    clean_index = raw_index
                fallback_index = (file_index2 or "").strip().strip('"').strip("'").strip("\n") if isinstance(file_index2, str) else ""
                selected_index = clean_index if clean_index else fallback_index

                audio_opt = self.pipeline.pipeline(
                    self.hubert_model,
                    self.net_g,
                    sid,
                    audio,
                    input_audio_path,
                    times,
                    f0_up_key,
                    f0_method,
                    selected_index,
                    index_rate,
                    self.if_f0,
                    filter_radius,
                    self.tgt_sr,
                    resample_sr,
                    rms_mix_rate,
                    self.version,
                    protect,
                    f0_file,
                    log_callback=_collect_web_log,
                )

                tgt_sr = resample_sr if (resample_sr >= 16000 and self.tgt_sr != resample_sr) else self.tgt_sr
                index_has_file = bool(selected_index) and os.path.exists(selected_index)
                index_info = f"Index: {selected_index}" if index_has_file else "Index: ไม่ได้ใช้ (.index)"

                success_msg = PoliteLogger.render_event(
                    "RENDER_DONE",
                    f"เรนเดอร์สำเร็จ: {os.path.basename(input_audio_path)} | {index_info} | "
                    f"เวลา: npy={times[0]:.2f}s, f0={times[1]:.2f}s, infer={times[2]:.2f}s",
                    "Success",
                    context="SingleRender",
                )
                if pipeline_steps:
                    detail_block = "\n".join(f"  • {step}" for step in pipeline_steps)
                    success_msg = f"{success_msg}\n📋 รายละเอียดขั้นตอนการประมวลผล:\n{detail_block}"
                return success_msg, (tgt_sr, audio_opt)

            except Exception as exc:
                err_msg = PoliteLogger.render_event(
                    "ERROR",
                    f"การเรนเดอร์ไฟล์ '{os.path.basename(input_audio_path)}' ล้มเหลว",
                    "Error in vc_single",
                    context="SingleRender",
                    exc=exc,
                    include_code=True,
                )
                if pipeline_steps:
                    detail_block = "\n".join(f"  • {step}" for step in pipeline_steps)
                    err_msg = f"{err_msg}\n📋 ขั้นตอนที่ทำสำเร็จก่อนเกิดข้อผิดพลาด:\n{detail_block}"
                return err_msg, None
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def vc_multi(
        self,
        sid,
        dir_path,
        opt_root,
        paths,
        f0_up_key,
        f0_method,
        file_index,
        file_index2,
        index_rate,
        filter_radius,
        resample_sr,
        rms_mix_rate,
        protect,
        format1,
    ):
        """แปลงเสียงแบบชุด (Batch + Smart Batch Resume) — แสดงแจ้งเตือนทั้งหมดลงกล่องข้อความเว็บเท่านั้น"""
        try:
            self.cancel_flag = False
            dir_path = (dir_path or "").strip().strip('"').strip("\n")
            opt_root = (opt_root or "").strip().strip('"').strip("\n")
            if not opt_root:
                opt_root = os.path.join(os.getcwd(), "opt_rvc")
            opt_root = os.path.abspath(opt_root)
            os.makedirs(opt_root, exist_ok=True)
            format1 = (str(format1) if format1 else "wav").strip().lower().lstrip(".") or "wav"

            resolved_paths = []
            skipped_non_audio = 0
            if dir_path:
                if os.path.isdir(dir_path):
                    for name in sorted(os.listdir(dir_path)):
                        full_p = os.path.join(dir_path, name)
                        if not os.path.isfile(full_p):
                            continue
                        if os.path.splitext(name)[1].lower() in VALID_AUDIO_EXTS:
                            resolved_paths.append(full_p)
                        else:
                            skipped_non_audio += 1
            elif paths:
                for item in paths:
                    p_str = getattr(item, "name", item)
                    if os.path.splitext(str(p_str))[1].lower() in VALID_AUDIO_EXTS:
                        resolved_paths.append(p_str)
                    else:
                        skipped_non_audio += 1

            total_files = len(resolved_paths)
            if total_files == 0:
                yield PoliteLogger.render_event(
                    "WARNING",
                    "ไม่พบไฟล์เสียงที่รองรับ (.wav, .flac, .mp3, .m4a, .ogg) ในโฟลเดอร์ที่เลือก",
                    "No supported audio files found",
                    context="BatchRender",
                )
                return

            infos = []
            # ส่งออกไฟล์ oto.ini (และเมทาดาต้า UTAU) จากโฟลเดอร์ต้นทางไปยังโฟลเดอร์ปลายทางทันที
            oto_exported = []
            if dir_path and os.path.isdir(dir_path):
                oto_exported = export_oto_companions(dir_path, opt_root)
            elif paths:
                for item in paths:
                    p_str = str(getattr(item, "name", item) or "")
                    if os.path.basename(p_str).lower() in OTO_COMPANION_FILES and os.path.isfile(p_str):
                        dst_p = os.path.join(opt_root, os.path.basename(p_str))
                        try:
                            shutil.copy2(p_str, dst_p)
                            oto_exported.append(dst_p)
                        except OSError:
                            pass
            if oto_exported:
                exported_names = ", ".join(os.path.basename(p) for p in oto_exported)
                infos.append(
                    PoliteLogger.render_event(
                        "INFO",
                        f"📄 ส่งออกไฟล์ตั้งค่าเสียง ({exported_names}) ไปยังโฟลเดอร์ปลายทางทันที ({opt_root})",
                        f"Exported companion files: {exported_names}",
                        context="BatchRender",
                    )
                )
            if skipped_non_audio > 0:
                infos.append(
                    PoliteLogger.render_event(
                        "INFO",
                        f"ข้ามไฟล์ที่ไม่ใช่เสียงจำนวน {skipped_non_audio} ไฟล์ (ระบบคัดลอก oto.ini ให้อัตโนมัติแล้ว)",
                        f"Skipped {skipped_non_audio} non-audio file(s)",
                        context="BatchRender",
                    )
                )

            resumed_skipped = 0
            for idx, path in enumerate(resolved_paths, start=1):
                if self.cancel_flag:
                    infos.append(
                        PoliteLogger.render_event(
                            "CANCELLED",
                            f"กระบวนการถูกยกเลิกกลางคันที่ไฟล์ {idx - 1}/{total_files}",
                            f"Render aborted at {idx - 1}/{total_files}",
                            context="BatchRender",
                        )
                    )
                    yield "\n".join(infos)
                    break

                base_name = os.path.splitext(os.path.basename(str(path)))[0]
                output_path = os.path.join(opt_root, f"{base_name}.{format1}")

                # Smart Batch Resume: ข้ามไฟล์ที่เรนเดอร์สมบูรณ์แล้วอัตโนมัติ
                if os.path.isfile(output_path) and os.path.getsize(output_path) > 512:
                    resumed_skipped += 1
                    infos.append(
                        PoliteLogger.render_event(
                            "RENDER_SKIP",
                            f"[{idx}/{total_files}] Smart Resume ข้ามไฟล์ที่เรนเดอร์เสร็จแล้ว: {os.path.basename(output_path)}",
                            "Smart Batch Resume skipped existing output",
                            context="BatchRender",
                        )
                    )
                    yield "\n".join(infos[-40:])
                    continue

                info, opt = self.vc_single(
                    sid,
                    path,
                    f0_up_key,
                    None,
                    f0_method,
                    file_index,
                    file_index2,
                    index_rate,
                    filter_radius,
                    resample_sr,
                    rms_mix_rate,
                    protect,
                )
                first_line_info = str(info).splitlines()[0] if info else ""
                if ("Success" in info or "สำเร็จ" in info) and opt is not None:
                    try:
                        tgt_sr, audio_opt = opt
                        if format1 in ["wav", "flac"]:
                            sf.write(output_path, audio_opt, tgt_sr)
                        else:
                            with BytesIO() as wavf:
                                sf.write(wavf, audio_opt, tgt_sr, format="wav")
                                wavf.seek(0, 0)
                                wav2(wavf, output_path, format1)
                    except Exception as write_exc:
                        first_line_info = PoliteLogger.render_event(
                            "ERROR",
                            f"บันทึกไฟล์ผลลัพธ์ไม่สำเร็จ: {os.path.basename(output_path)}",
                            "Output write failed",
                            context="BatchRender",
                            exc=write_exc,
                            include_code=True,
                        )
                else:
                    first_line_info = str(info)

                infos.append(f"[{idx}/{total_files}] {os.path.basename(str(path))} -> {first_line_info}")
                yield "\n".join(infos[-40:])

            if not self.cancel_flag:
                generated_files = len(os.listdir(opt_root)) if os.path.exists(opt_root) else 0
                infos.append(
                    PoliteLogger.render_event(
                        "RENDER_DONE",
                        f"สรุปงานแบบชุดเสร็จสมบูรณ์: ต้นฉบับ {total_files} ไฟล์ | ข้าม (Smart Resume) {resumed_skipped} ไฟล์ | "
                        f"มีไฟล์ในโฟลเดอร์ปลายทางทั้งหมด {generated_files} ไฟล์ ({opt_root})",
                        "Batch rendering completed",
                        context="BatchRender",
                    )
                )
                yield "\n".join(infos[-40:])

        except Exception as exc:
            yield PoliteLogger.render_event(
                "ERROR",
                "เกิดข้อผิดพลาดระหว่างการเรนเดอร์แบบชุด (Batch Conversion)",
                "Unhandled exception in vc_multi",
                context="BatchRender",
                exc=exc,
                include_code=True,
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()