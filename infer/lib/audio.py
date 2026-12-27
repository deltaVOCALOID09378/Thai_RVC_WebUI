# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 27/12/2569 BE (27 December 2026 CE)
# 2. File     : audio.py
# 3. Version  : 2.0
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project
# 5. Location : infer\lib\audio.py
# 6. Changes  :
#    - [v1.6] เพิ่มการตรวจไฟล์และล้าง Unicode control-char ก่อนเรียก PyAV/FFmpeg
#    - [v1.7] เพิ่ม av.AudioResampler และ encoder flush ใน audio2(), writable .copy() ใน load_audio()
#    - [v1.8] เพิ่ม av.AudioResampler + frame.pts=None + flush ใน wav2() แก้บั๊กส่งออก mp3/m4a/ogg บน PyAV 11+,
#             จำกัดช่วง [-1, 1] ใน load_audio() tuple และเปลี่ยน silent pass เป็น logger.debug
#    - [v1.9] แก้คำเตือน libav.f32le (Encoder did not produce proper pts) ด้วยการไล่ค่า PTS ตามจำนวน sample
#             ใน wav2()/audio2() และตั้ง av.logging.set_level(ERROR) พร้อมตรวจ empty audio stream และ empty tuple
#    - [v2.0] Lazy-load PyAV (_get_av()) ป้องกันการบล็อกสตาร์ทอัพ/Hot-Reload ของ Program.py & staff.py
# ==============================================================================

from io import BytesIO
import logging
import os
import re
import subprocess

import librosa
import numpy as np

_AV_MODULE = None


def _get_av():
    """โหลดโมดูล PyAV แบบ Lazy เมื่อต้องใช้ถอดรหัส/แปลงไฟล์จริง เพื่อเร่งความเร็วเปิด WebUI"""
    global _AV_MODULE
    if _AV_MODULE is None:
        import av as _av

        if hasattr(_av, "logging"):
            _av.logging.set_level(_av.logging.ERROR)
        _AV_MODULE = _av
    return _AV_MODULE

logger = logging.getLogger(__name__)
try:
    from utils import PoliteLogger
except ImportError:
    PoliteLogger = None


def wav2(i, o, format):
    """
    [EN] Convert audio stream to specified format safely.
    [TH] แปลงสตรีมเสียงให้อยู่ในรูปแบบที่กำหนดอย่างปลอดภัย
    """
    inp = None
    out = None
    try:
        av = _get_av()
        inp = av.open(i, "r")
        if format == "m4a":
            format = "mp4"
        out = av.open(o, "w", format=format)
        if format == "ogg":
            format = "libvorbis"
        if format == "mp4":
            format = "aac"

        if not inp.streams.audio:
            raise ValueError("No audio stream found in input media")
        in_stream = inp.streams.audio[0]
        ostream = out.add_stream(format, rate=in_stream.rate or 44100)
        target_fmt = getattr(getattr(ostream, "format", None), "name", None)
        target_layout = getattr(getattr(ostream, "layout", None), "name", None) or "mono"
        resampler = (
            av.AudioResampler(format=target_fmt, layout=target_layout, rate=ostream.rate)
            if target_fmt
            else None
        )

        next_pts = 0
        for frame in inp.decode(audio=0):
            if resampler is not None:
                out_frames = resampler.resample(frame)
                if not isinstance(out_frames, list):
                    out_frames = [out_frames] if out_frames is not None else []
            else:
                out_frames = [frame]
            for rframe in out_frames:
                rframe.pts = next_pts
                next_pts += getattr(rframe, "samples", 0) or 0
                for p in ostream.encode(rframe):
                    out.mux(p)

        if resampler is not None:
            flushed = resampler.resample(None)
            if flushed:
                if not isinstance(flushed, list):
                    flushed = [flushed]
                for rframe in flushed:
                    rframe.pts = next_pts
                    next_pts += getattr(rframe, "samples", 0) or 0
                    for p in ostream.encode(rframe):
                        out.mux(p)

        for p in ostream.encode(None):
            out.mux(p)

    except Exception as e:
        raise RuntimeError(f"Failed to convert audio in wav2: {e}") from e
    finally:
        # [TH] บังคับปิดสตรีมไฟล์เสมอเพื่อป้องกัน Memory Leak
        if out is not None and hasattr(out, "close"):
            try:
                out.close()
            except Exception as close_exc:
                logger.debug("Audio stream close ignored: %s", close_exc)
        if inp is not None and hasattr(inp, "close"):
            try:
                inp.close()
            except Exception as close_exc:
                logger.debug("Audio stream close ignored: %s", close_exc)


def audio2(i, o, format, sr):
    """
    [EN] Convert and resample audio stream to mono float32 with full encoder flush.
    [TH] แปลงและปรับอัตราสุ่มตัวอย่างเสียง (Resample) พร้อม Flush ท้ายสตรีมให้ครบถ้วน
    """
    inp = None
    out = None
    try:
        av = _get_av()
        inp = av.open(i, "r")
        if not inp.streams.audio:
            raise ValueError("No audio stream found in input media")
        out = av.open(o, "w", format=format)
        codec_name = format
        if codec_name == "ogg":
            codec_name = "libvorbis"
        elif codec_name == "f32le":
            codec_name = "pcm_f32le"

        ostream = out.add_stream(codec_name, rate=int(sr), layout="mono")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=int(sr))

        next_pts = 0
        for frame in inp.decode(audio=0):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames] if resampled_frames is not None else []
            for rframe in resampled_frames:
                rframe.pts = next_pts
                next_pts += getattr(rframe, "samples", 0) or 0
                for p in ostream.encode(rframe):
                    out.mux(p)

        # Flush resampler & encoder เพื่อไม่ให้ปลายเสียงถูกตัดหาย
        flushed_frames = resampler.resample(None)
        if flushed_frames:
            if not isinstance(flushed_frames, list):
                flushed_frames = [flushed_frames]
            for rframe in flushed_frames:
                rframe.pts = next_pts
                next_pts += getattr(rframe, "samples", 0) or 0
                for p in ostream.encode(rframe):
                    out.mux(p)

        for p in ostream.encode(None):
            out.mux(p)

    except Exception as e:
        raise RuntimeError(f"Failed to convert audio in audio2: {e}") from e
    finally:
        if out is not None and hasattr(out, "close"):
            try:
                out.close()
            except Exception as close_exc:
                logger.debug("Audio stream close ignored: %s", close_exc)
        if inp is not None and hasattr(inp, "close"):
            try:
                inp.close()
            except Exception as close_exc:
                logger.debug("Audio stream close ignored: %s", close_exc)


def load_audio(file, sr):
    """
    [EN] Load audio file and convert to writable mono float32 numpy array.
    [TH] โหลดไฟล์เสียงและแปลงเป็นอาร์เรย์ numpy แบบ mono float32 ที่พร้อมประมวลผล
    """
    try:
        if isinstance(file, str):
            file = re.sub(r"[\u202a-\u202e]", "", file).strip().strip('"').strip("'").strip()
            if not file or not os.path.isfile(file):
                raise FileNotFoundError(
                    f"Audio file not found / ไม่พบไฟล์เสียงในเส้นทางที่ระบุ: {file}"
                )

            try:
                with BytesIO() as out:
                    audio2(file, out, "f32le", sr)
                    return np.frombuffer(out.getvalue(), np.float32).flatten().copy()
            except Exception:
                # [TH] ระบบสำรองใช้ FFmpeg โดยตรง หาก PyAV อ่านไฟล์ไม่สำเร็จ
                cmd = [
                    "ffmpeg",
                    "-nostdin",
                    "-i",
                    str(file),
                    "-ac",
                    "1",
                    "-ar",
                    str(int(sr)),
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-",
                ]
                process = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
                )
                if process.returncode != 0:
                    raise RuntimeError(
                        f"FFmpeg fallback failed: {process.stderr.decode('utf-8', errors='ignore')}"
                    )
                return np.frombuffer(process.stdout, np.float32).flatten().copy()

        else:
            # [TH] ระบบสำรองกรณีไฟล์เสียงถูกโหลดมาเป็น tuple (เช่น รับเสียงจากไมโครโฟนของ Gradio)
            orig_sr, raw_audio = file[0], np.asarray(file[1])
            if np.issubdtype(raw_audio.dtype, np.integer):
                max_val = float(np.iinfo(raw_audio.dtype).max)
                audio = np.clip(raw_audio.astype(np.float32) / max(max_val, 1.0), -1.0, 1.0)
            else:
                audio = raw_audio.astype(np.float32)
            if audio.ndim == 2:
                audio = np.mean(audio, axis=-1)
            if audio.size > 0 and int(orig_sr) != int(sr):
                audio = librosa.resample(audio, orig_sr=int(orig_sr), target_sr=int(sr))
            return np.ascontiguousarray(audio, dtype=np.float32)

    except Exception as e:
        error_msg = f"Failed to load audio / ไม่สามารถโหลดไฟล์เสียงได้: {e}"
        if PoliteLogger is not None:
            error_msg = PoliteLogger.render_event(
                "ERROR",
                error_msg,
                "Audio decode failed",
                context="AudioIO",
                exc=e,
                include_code=True,
            )
        raise RuntimeError(error_msg) from e