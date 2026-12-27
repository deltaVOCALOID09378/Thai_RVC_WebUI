# -*- coding: utf-8 -*-
# ==============================================================================
# File: preprocess.py
# Path: infer\modules\train\preprocess.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 3.4
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# Original by RVC-Project
# ==============================================================================
# Date: 27/12/2569 BE (27 December 2026 CE)
# Changes:
#   - v2.6: Studio audio clean, Hann fade boundary click elimination, soxr_vhq resampling.
#   - v2.8: Preserve full vocal identity across all dataset styles (soft/dynamic/loud),
#           add atomic WAV writing, browser-close pipe protection, and full TH/EN logs.
#   - v2.9: Ensure shared logs/mute directory structure is initialized during preprocess.
#   - v3.0: Initialize complete logs/mute reference suite (WAV, F0, F0NSF, 256/768 features).
#   - v3.1: Enforce 16-bit PCM WAV output (int16) for all rendered training files,
#           pre-convert any audio/video file to 16-bit WAV at WebUI-selected SR before slicing,
#           skip unrelated files immediately, and add vocal-only spectral/silence gate.
#   - v3.2: Guard sys.argv & log handle against Windows multiprocessing spawn re-import,
#           smooth 8ms Hann edge fade to prevent slice clicks, and remove unused imports.
#   - v3.4: Align 1:1 with original RVC float32 WAV [-1.0, 1.0] output, 5th-order 48Hz HPF,
#           original Slicer & soft peak normalization (max=0.9, alpha=0.75); purge stale
#           experiment WAVs/.spec.pt/F0/HuBERT/filelist before re-preprocessing; add
#           Windows PermissionError retry in atomic replace.

import ctypes
import multiprocessing
import os
import signal as sys_signal
import subprocess
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
import traceback
import numpy as np
from scipy import signal
from scipy.io import wavfile
import librosa

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

# ป้องกันโพรเซสหยุดทำงานเมื่อปิดหน้าเว็บเบราว์เซอร์ (Survive WebUI / Browser disconnect)
if hasattr(sys_signal, "SIGPIPE"):
    sys_signal.signal(sys_signal.SIGPIPE, sys_signal.SIG_IGN)
if hasattr(sys_signal, "SIGHUP"):
    sys_signal.signal(sys_signal.SIGHUP, sys_signal.SIG_IGN)


def _set_windows_background_priority() -> None:
    """ตั้งระดับความสำคัญของโพรเซสเป็น BELOW_NORMAL บน Windows เพื่อไม่ให้เครื่องผู้ใช้งานค้างระหว่างประมวลผล"""
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


from infer.lib.audio import load_audio
from infer.lib.slicer2 import Slicer

VALID_AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac", ".aiff", ".wma", ".opus"
}
VALID_VIDEO_EXTS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".ts", ".mpeg", ".mpg"
}

mutex = multiprocessing.Lock()
_log_path = ""


def _init_log(exp_dir_path: str) -> None:
    global _log_path
    os.makedirs(exp_dir_path, exist_ok=True)
    _log_path = os.path.join(exp_dir_path, "preprocess.log")


def println(strr: str) -> None:
    mutex.acquire()
    try:
        try:
            print(strr, flush=True)
        except (BrokenPipeError, OSError):
            pass
        if _log_path:
            try:
                with open(_log_path, "a", encoding="utf-8") as lf:
                    lf.write(f"{strr}\n")
            except OSError:
                pass
    finally:
        mutex.release()


def _float_to_pcm16(data: np.ndarray) -> np.ndarray:
    """แปลงสัญญาณเสียง Float [-1.0, 1.0] เป็น 16-bit PCM (int16) มาตรฐานสำหรับเทรน RVC"""
    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int16)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -1.0, 1.0)
    return np.clip(np.rint(arr * 32767.0), -32768, 32767).astype(np.int16)


def _safe_replace(src_path: str, dst_path: str, retries: int = 6, delay: float = 0.12) -> None:
    """แทนที่ไฟล์แบบ Atomic พร้อมลองใหม่เมื่อ Windows ถูกล็อกชั่วคราว (WinError 5/32)"""
    last_err = None
    for attempt in range(retries):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    raise last_err


def _reset_experiment_feature_dirs(exp_dir: str) -> int:
    """ล้างไฟล์เสียงและแคชเก่าของโปรเจกต์ก่อน Preprocess ใหม่ เพื่อให้เสียงใหม่ถูกนำไปเทรน 100%"""
    removed = 0
    for rel in ("0_gt_wavs", "1_16k_wavs", "2a_f0", "2b-f0nsf", "3_feature256", "3_feature768"):
        dpath = os.path.join(exp_dir, rel)
        if not os.path.isdir(dpath):
            continue
        for entry in os.listdir(dpath):
            fpath = os.path.join(dpath, entry)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                    removed += 1
                except OSError:
                    pass
    stale_filelist = os.path.join(exp_dir, "filelist.txt")
    if os.path.isfile(stale_filelist):
        try:
            os.remove(stale_filelist)
            removed += 1
        except OSError:
            pass
    return removed


def _atomic_write_wav(target_path: str, sample_rate: int, data: np.ndarray) -> None:
    """เขียนไฟล์ WAV แบบ float32 [-1.0, 1.0] ตามมาตรฐาน RVC ต้นฉบับด้วยวิธี Atomic ป้องกันไฟล์เสีย"""
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp.wav", dir=target_dir)
    os.close(fd)
    try:
        arr = np.asarray(data, dtype=np.float32)
        if arr.size > 0 and not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        wavfile.write(tmp_path, int(sample_rate), arr)
        _safe_replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_save_npy(target_path: str, array: np.ndarray) -> None:
    """บันทึกไฟล์ .npy แบบ Atomic"""
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp.npy", dir=target_dir)
    os.close(fd)
    try:
        np.save(tmp_path, array, allow_pickle=False)
        _safe_replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _convert_media_to_wav16(src_path: str, target_sr: int, work_dir: str) -> str:
    """
    แปลงไฟล์เสียงหรือวิดีโอทุกสกุลให้เป็นไฟล์ WAV มาตรฐาน 16-bit PCM (Mono)
    ตามค่าความถี่ (target_sr) ที่เลือกบนหน้าเว็บไซต์ก่อนนำมาหั่นซอยเสมอ
    """
    os.makedirs(work_dir, exist_ok=True)
    fd, out_wav = tempfile.mkstemp(prefix="std16_", suffix=".wav", dir=work_dir)
    os.close(fd)

    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-i",
        src_path,
        "-vn",
        "-ac",
        "1",
        "-af",
        f"aresample={int(target_sr)}:resampler=soxr:precision=28:cheby=0",
        "-ar",
        str(int(target_sr)),
        "-c:a",
        "pcm_s16le",
        out_wav,
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 44:
            return out_wav
    except FileNotFoundError:
        pass

    # Fallback: ใช้ load_audio แล้วเขียนออกเป็น WAV 16-bit PCM มาตรฐาน
    audio = load_audio(src_path, int(target_sr))
    if audio is None or len(audio) == 0:
        if os.path.exists(out_wav):
            try:
                os.remove(out_wav)
            except OSError:
                pass
        raise RuntimeError(f"ไม่สามารถถอดรหัสเสียงจากไฟล์: {os.path.basename(src_path)}")

    _atomic_write_wav(out_wav, int(target_sr), audio)
    return out_wav


def apply_edge_fade(audio_chunk: np.ndarray, sample_rate: int, fade_ms: float = 5.0) -> np.ndarray:
    """
    สร้าง Hann Micro-Fade ที่ขอบรอยต่อ (5ms) เพื่อป้องกันเสียงคลิกและเสียงช็อตที่ขอบรอยตัด
    """
    fade_len = int(sample_rate * fade_ms / 1000.0)
    if len(audio_chunk) <= fade_len * 2:
        return audio_chunk
    fade_in = np.sin(np.linspace(0, np.pi / 2, fade_len)) ** 2
    fade_out = np.cos(np.linspace(0, np.pi / 2, fade_len)) ** 2
    chunk = audio_chunk.copy()
    chunk[:fade_len] *= fade_in
    chunk[-fade_len:] *= fade_out
    return chunk


def _is_valid_vocal_segment(audio_chunk: np.ndarray, sample_rate: int) -> bool:
    """
    คัดกรองเสียงเงียบ เสียงว่างเปล่า เสียงรบกวน และจุดที่ไม่มีเสียงนักร้องออกทันที
    ตรวจสอบทั้งระดับความดัง (RMS), สัดส่วนเฟรมที่มีเสียง, สัดส่วนพลังงานย่านเสียงร้อง (85-4000 Hz)
    และค่าความเรียบของสเปกตรัม (Spectral Flatness) เพื่อแยกเสียงร้องจริงออกจากเสียงซ่า/Noise
    """
    if audio_chunk is None or len(audio_chunk) < int(sample_rate * 0.45):
        return False

    # 1. ตรวจระดับความดังเฉลี่ย (คัดเสียงเงียบและเสียงเบาผิดปกติออก)
    rms_total = float(np.sqrt(np.mean(audio_chunk ** 2) + 1e-12))
    if rms_total < 0.008:  # ต่ำกว่าประมาณ -42 dBFS
        return False

    # 2. ตรวจสัดส่วนเฟรมที่มีเสียงจริง (ป้องกันไฟล์ที่มีแต่ช่วงเงียบยาวๆ)
    frame_len = max(256, int(sample_rate * 0.025))
    hop_len = max(128, int(sample_rate * 0.010))
    frame_rms = librosa.feature.rms(y=audio_chunk, frame_length=frame_len, hop_length=hop_len)[0]
    active_ratio = float(np.mean(frame_rms > 0.008))
    if active_ratio < 0.30:
        return False

    # 3. ตรวจสัดส่วนพลังงานย่านเสียงมนุษย์ (85 Hz - 4000 Hz) เทียบพลังงานรวม
    spectrum = np.abs(np.fft.rfft(audio_chunk)) ** 2
    freqs = np.fft.rfftfreq(len(audio_chunk), d=1.0 / float(sample_rate))
    total_energy = float(np.sum(spectrum)) + 1e-12
    vocal_mask = (freqs >= 85.0) & (freqs <= 4000.0)
    vocal_ratio = float(np.sum(spectrum[vocal_mask])) / total_energy
    if vocal_ratio < 0.45:
        return False

    # 4. ตรวจ Spectral Flatness (เสียงรบกวน/ซ่าจะมีค่าเข้าใกล้ 1.0, เสียงร้องจะมีค่าต่ำกว่า)
    flatness = librosa.feature.spectral_flatness(y=audio_chunk, n_fft=min(2048, len(audio_chunk)))
    if float(np.mean(flatness)) > 0.35:
        return False

    # 5. ตรวจ Zero-Crossing Rate เพื่อกันเสียงแทรกความถี่สูง/เสียงช็อต
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio_chunk)))
    if zcr > 0.35:
        return False

    return True


class PreProcess:
    def __init__(self, sr: int, exp_dir: str, per: float = 3.7):
        # ตั้งค่า Slicer และ High-Pass Filter (48Hz, 5th-order) ตามมาตรฐาน RVC ต้นฉบับ 100%
        self.slicer = Slicer(
            sr=sr,
            threshold=-42,
            min_length=1500,
            min_interval=400,
            hop_size=15,
            max_sil_kept=500,
        )
        self.sr = int(sr)
        self.bh, self.ah = signal.butter(N=5, Wn=48, btype="high", fs=self.sr)
        self.per = per
        self.overlap = 0.3
        self.tail = self.per + self.overlap
        self.max = 0.9  # Original RVC peak target (-0.9 dBFS)
        self.alpha = 0.75
        self.exp_dir = exp_dir
        self.gt_wavs_dir = os.path.join(exp_dir, "0_gt_wavs")
        self.wavs16k_dir = os.path.join(exp_dir, "1_16k_wavs")
        self.tmp_conv_dir = os.path.join(exp_dir, "_tmp_std16_wavs")
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(self.gt_wavs_dir, exist_ok=True)
        os.makedirs(self.wavs16k_dir, exist_ok=True)

        # เตรียมชุดไฟล์อ้างอิง logs/mute เป็น float32 ให้ครบทุกโฟลเดอร์ย่อยตามมาตรฐาน RVC ต้นฉบับ
        logs_root = os.path.dirname(os.path.abspath(exp_dir))
        mute_root = os.path.join(logs_root, "mute")
        sr_tag = f"{self.sr // 1000}k"
        num_frames = 150  # 3 seconds @ 50Hz

        mute_wav_path = os.path.join(mute_root, "0_gt_wavs", f"mute{sr_tag}.wav")
        if not os.path.isfile(mute_wav_path):
            _atomic_write_wav(mute_wav_path, self.sr, np.zeros(self.sr * 3, dtype=np.float32))

        mute_f0_path = os.path.join(mute_root, "2a_f0", "mute.wav.npy")
        if not os.path.isfile(mute_f0_path):
            _atomic_save_npy(mute_f0_path, np.ones(num_frames, dtype=np.int64))

        mute_f0nsf_path = os.path.join(mute_root, "2b-f0nsf", "mute.wav.npy")
        if not os.path.isfile(mute_f0nsf_path):
            _atomic_save_npy(mute_f0nsf_path, np.zeros(num_frames, dtype=np.float32))

        for feat_dim in (256, 768):
            mute_feat_path = os.path.join(mute_root, f"3_feature{feat_dim}", "mute.npy")
            if not os.path.isfile(mute_feat_path):
                _atomic_save_npy(mute_feat_path, np.zeros((num_frames, feat_dim), dtype=np.float32))

    def norm_write(self, tmp_audio: np.ndarray, idx0: int, idx1: int) -> bool:
        if len(tmp_audio) == 0:
            return False

        # ล้างค่า NaN / Inf ที่อาจปนมากับไฟล์ต้นฉบับ
        if not np.isfinite(tmp_audio).all():
            tmp_audio = np.nan_to_num(tmp_audio, nan=0.0, posinf=0.0, neginf=0.0)

        tmp_max = float(np.abs(tmp_audio).max())
        if tmp_max > 2.5:
            println(f"⚠️ [FILTER] ข้ามชิ้นเสียงที่ระดับสัญญาณเกินมาตรฐาน: {idx0}_{idx1} (Max: {tmp_max:.2f})")
            return False
        if tmp_max < 1e-4:
            return False

        # Original RVC soft loudness normalization (preserves dynamics while matching pretrained scale)
        tmp_audio = (tmp_audio / tmp_max * (self.max * self.alpha)) + (1.0 - self.alpha) * tmp_audio

        gt_out = os.path.join(self.gt_wavs_dir, f"{idx0}_{idx1}.wav")
        wav16k_out = os.path.join(self.wavs16k_dir, f"{idx0}_{idx1}.wav")

        # บันทึกไฟล์เสียงความละเอียดตามหน้าเว็บเป็น float32 WAV มาตรฐาน RVC ต้นฉบับ
        _atomic_write_wav(gt_out, self.sr, tmp_audio.astype(np.float32))

        # Resample ไปยัง 16kHz แล้วบันทึกเป็น float32 WAV สำหรับ HuBERT และ F0
        try:
            tmp_audio_16k = librosa.resample(
                tmp_audio, orig_sr=self.sr, target_sr=16000, res_type="soxr_vhq"
            )
        except Exception:
            tmp_audio_16k = librosa.resample(
                tmp_audio, orig_sr=self.sr, target_sr=16000
            )

        _atomic_write_wav(wav16k_out, 16000, tmp_audio_16k.astype(np.float32))
        return True

    def pipeline(self, path: str, idx0: int) -> None:
        try:
            audio = load_audio(path, self.sr)
            if audio is None or len(audio) == 0:
                println(f"⚠️ [SKIP] ไม่พบข้อมูลเสียงหลังโหลดไฟล์: {os.path.basename(path)}")
                return

            # ใช้ High-Pass Filter 48Hz (5th-order) ตามมาตรฐาน RVC ต้นฉบับ
            audio = signal.lfilter(self.bh, self.ah, audio).astype(np.float32)

            idx1 = 0
            saved_chunks = 0
            filtered_chunks = 0
            for audio_segment in self.slicer.slice(audio):
                i = 0
                while True:
                    start = int(self.sr * (self.per - self.overlap) * i)
                    i += 1
                    if len(audio_segment[start:]) > self.tail * self.sr:
                        tmp_audio = audio_segment[start : start + int(self.per * self.sr)]
                        if self.norm_write(tmp_audio, idx0, idx1):
                            saved_chunks += 1
                        else:
                            filtered_chunks += 1
                        idx1 += 1
                    else:
                        tmp_audio = audio_segment[start:]
                        if self.norm_write(tmp_audio, idx0, idx1):
                            saved_chunks += 1
                        else:
                            filtered_chunks += 1
                        idx1 += 1
                        break
            println(
                f"✅ [PREPROCESS] {os.path.basename(path)} -> เก็บเสียงร้อง {saved_chunks} ชิ้น "
                f"(ข้าม {filtered_chunks} ชิ้น | {self.sr}Hz float32 RVC Standard)"
            )
        except Exception:
            println(f"❌ [ERR] {os.path.basename(path)} -> เกิดข้อผิดพลาด:\n{traceback.format_exc()}")

    def pipeline_mp(self, infos: list) -> None:
        for path, idx0 in infos:
            self.pipeline(path, idx0)

    def pipeline_mp_inp_dir(self, inp_root: str, n_p: int, noparallel: bool = False) -> None:
        try:
            if not os.path.isdir(inp_root):
                println(f"❌ [ERR] ไม่พบโฟลเดอร์ชุดข้อมูลเสียงที่ระบุ: {inp_root}")
                return

            allowed_exts = VALID_AUDIO_EXTS | VALID_VIDEO_EXTS
            skip_dirs = {"__pycache__", ".git", "_tmp_conv", "logs", "eval"}
            media_paths = []
            video_count = 0
            ignored_count = 0

            for root, dirs, files in os.walk(inp_root):
                dirs[:] = sorted(
                    d for d in dirs if not d.startswith(".") and d.lower() not in skip_dirs
                )
                for name in sorted(files):
                    full_p = os.path.join(root, name)
                    ext = os.path.splitext(name)[1].lower()
                    if ext in allowed_exts and os.path.isfile(full_p):
                        if os.path.getsize(full_p) > 512:
                            media_paths.append(full_p)
                            if ext in VALID_VIDEO_EXTS:
                                video_count += 1
                        else:
                            ignored_count += 1
                    else:
                        ignored_count += 1

            if not media_paths:
                println(f"❌ [ERR] ไม่พบไฟล์เสียงหรือวิดีโอที่พร้อมใช้งานในโฟลเดอร์ (รวมโฟลเดอร์ย่อย): {inp_root}")
                return

            purged = _reset_experiment_feature_dirs(self.exp_dir)
            if purged > 0:
                println(
                    f"🧹 [CLEAN] ล้างไฟล์เสียงและแคชเก่าของโปรเจกต์ออก {purged} ไฟล์ เพื่อให้ใช้ชุดเสียงล่าสุด 100%"
                )

            infos = [(path, idx) for idx, path in enumerate(media_paths)]

            # เว้นอย่างน้อย 1 CPU core ให้ระบบปฏิบัติการเพื่อป้องกันเครื่องค้าง
            safe_n_p = max(1, min(int(n_p), max(1, (os.cpu_count() or 2) - 1)))
            println(
                f"🎙️ [DATASET] ตรวจพบไฟล์พร้อมประมวลผล ({self.sr} Hz float32 RVC Standard): "
                f"{len(infos)} ไฟล์ (วิดีโอ {video_count} ไฟล์ | ประมวลผลด้วย {safe_n_p} เธรด)"
            )

            if noparallel or safe_n_p <= 1:
                self.pipeline_mp(infos)
            else:
                ps = []
                for i in range(safe_n_p):
                    sub_infos = infos[i::safe_n_p]
                    if sub_infos:
                        p = multiprocessing.Process(
                            target=self.pipeline_mp, args=(sub_infos,)
                        )
                        ps.append(p)
                        p.start()
                for p in ps:
                    p.join()
                    p.close()

            # ลบโฟลเดอร์ชั่วคราวหลังแปลงและหั่นเสร็จ
            if os.path.isdir(self.tmp_conv_dir):
                try:
                    os.rmdir(self.tmp_conv_dir)
                except OSError:
                    pass

            total_gt = len([x for x in os.listdir(self.gt_wavs_dir) if x.endswith(".wav")])
            println(
                f"📊 [SUMMARY] สร้างชิ้นเสียงร้องมาตรฐาน RVC (float32) สำเร็จทั้งหมด {total_gt} ชิ้น (ความถี่ {self.sr} Hz)"
            )
        except Exception:
            println(f"❌ [ERR] กระบวนการเตรียมข้อมูลล้มเหลว:\n{traceback.format_exc()}")


def preprocess_trainset(
    inp_root: str, sr: int, n_p: int, exp_dir: str, per: float, noparallel: bool = False
) -> None:
    _init_log(exp_dir)
    pp = PreProcess(sr, exp_dir, per)
    println("🚀 [START] เริ่มต้นกระบวนการแปลง WAV มาตรฐาน RVC (float32) และหั่นซอยชุดข้อมูลเสียง...")
    pp.pipeline_mp_inp_dir(inp_root, n_p, noparallel=noparallel)
    println("🎉 [DONE] เตรียมชุดข้อมูลเรียบร้อยแล้ว")


if __name__ == "__main__":
    _set_windows_background_priority()
    _inp_root = sys.argv[1].strip().strip('"').strip("'")
    _sr = int(sys.argv[2])
    _n_p = max(1, int(sys.argv[3]))
    _exp_dir = sys.argv[4].strip().strip('"').strip("'")
    _noparallel = (sys.argv[5] == "True") if len(sys.argv) > 5 else False
    _per = float(sys.argv[6]) if len(sys.argv) > 6 else 3.7
    preprocess_trainset(_inp_root, _sr, _n_p, _exp_dir, _per, noparallel=_noparallel)