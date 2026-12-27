# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 20/12/2569 BE (20 December 2026 CE)
# 2. File     : pipeline.py
# 3. Version  : 2.9
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\vc\pipeline.py
# 6. Changes  :
#    - [v2.6] เพิ่ม Guard ป้องกัน np.pad ค่าติดลบในโหมด pm เมื่อ len(f0) > p_len และผสาน Studio Audio Clean
#    - [v2.8] ลบบล็อก Header ซ้ำซ้อน, ยกเลิกการพ่น Log/แจ้งเตือนลง CMD ทั้งหมดใน Pipeline
#             และส่งผ่านข้อความสถานะทุกขั้นตอนเข้า log_callback เพื่อแสดงบนกล่องข้อความเว็บไซต์แทน
#    - [v2.9] แก้ไขบั๊กวิกฤต Double-Scaling (* 32768) ใน vc() ที่ทำให้ change_rms และ studio_vocal_polish แตกพร่า,
#             รองรับพาธภาษาไทย/Unicode ของ FAISS, แก้ zero-pad slice, ใช้ filter_radius จริงใน harvest,
#             ป้องกัน Harvest cache ค้าง, ตรวจมิติ FAISS/k<=ntotal และ sanitize NaN/Inf ก่อนแปลง int16
# ==============================================================================

import os
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from time import time as ttime
from typing import Callable, Optional

import faiss
import librosa
import numpy as np
import parselmouth
import pyworld
import torch
import torch.nn.functional as F
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parents[3]
now_dir = str(PROJECT_ROOT)
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

_default_rmvpe_dir = str(PROJECT_ROOT / "assets" / "rmvpe")
if not os.environ.get("rmvpe_root") or os.environ.get("rmvpe_root") == "None":
    os.environ["rmvpe_root"] = _default_rmvpe_dir

try:
    from infer.lib.studio_audio_clean import clean_vocal_studio, studio_vocal_polish
except ImportError:
    clean_vocal_studio = None
    studio_vocal_polish = None

bh, ah = signal.butter(N=5, Wn=72, btype="high", fs=16000)
_MAX_HARVEST_CACHE = 8
input_audio_path2wav: "OrderedDict[str, np.ndarray]" = OrderedDict()


@lru_cache(maxsize=_MAX_HARVEST_CACHE)
def cache_harvest_f0(input_audio_path, fs, f0max, f0min, frame_period):
    audio = input_audio_path2wav[input_audio_path]
    f0, t = pyworld.harvest(
        audio, fs=fs, f0_ceil=f0max, f0_floor=f0min, frame_period=frame_period
    )
    f0 = pyworld.stonemask(audio, f0, t, fs)
    return f0


def clear_pipeline_caches():
    """ล้างแคชเสียง harvest และ LRU cache เพื่อป้องกันการใช้ RAM สะสม"""
    input_audio_path2wav.clear()
    cache_harvest_f0.cache_clear()


def change_rms(data1, sr1, data2, sr2, rate):
    if data1.size == 0 or data2.size == 0:
        return data2
    rms1 = librosa.feature.rms(
        y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2
    )
    rms2 = librosa.feature.rms(
        y=data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2
    )
    rms1 = torch.from_numpy(rms1)
    rms1 = F.interpolate(
        rms1.unsqueeze(0), size=data2.shape[0], mode="linear"
    ).squeeze()
    rms2 = torch.from_numpy(rms2)
    rms2 = F.interpolate(
        rms2.unsqueeze(0), size=data2.shape[0], mode="linear"
    ).squeeze()
    rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-6)
    data2 *= (
        torch.pow(rms1, torch.tensor(1 - rate))
        * torch.pow(rms2, torch.tensor(rate - 1))
    ).numpy()
    return data2


class Pipeline(object):
    def __init__(self, tgt_sr, config):
        self.x_pad, self.x_query, self.x_center, self.x_max, self.is_half = (
            config.x_pad,
            config.x_query,
            config.x_center,
            config.x_max,
            config.is_half,
        )
        self.sr = 16000
        self.window = 160
        self.t_pad = self.sr * self.x_pad
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * self.x_query
        self.t_center = self.sr * self.x_center
        self.t_max = self.sr * self.x_max
        self.device = config.device
        self._faiss_cache_key = None
        self._faiss_index = None
        self._faiss_big_npy = None

    @staticmethod
    def _emit_web_status(log_callback: Optional[Callable[[str], None]], msg_th: str, msg_en: str = ""):
        """ส่งข้อความสถานะไปยังกล่องข้อความบนเว็บไซต์เท่านั้น (ไม่พิมพ์ออก CMD)"""
        if log_callback is not None:
            formatted = f"{msg_th} ({msg_en})" if msg_en else msg_th
            log_callback(formatted)

    def clear_caches(self):
        """ล้างแคช FAISS index และโมเดล F0 ภายใน Pipeline เพื่อคืนหน่วยความจำ"""
        self._faiss_cache_key = None
        self._faiss_index = None
        self._faiss_big_npy = None
        if hasattr(self, "model_rmvpe"):
            del self.model_rmvpe
        if hasattr(self, "model_fcpe"):
            del self.model_fcpe
        clear_pipeline_caches()

    def get_f0(
        self,
        input_audio_path,
        x,
        p_len,
        f0_up_key,
        f0_method,
        filter_radius,
        inp_f0=None,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        global input_audio_path2wav
        time_step = self.window / self.sr * 1000
        f0_min = 50
        f0_max = 1100
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)

        self._emit_web_status(
            log_callback,
            f"🎶 สกัดค่าระดับเสียง (F0 Extraction) ด้วยอัลกอริทึม: {f0_method.upper()}",
            f"Extracting F0 curve via: {f0_method.upper()}",
        )

        if f0_method == "pm":
            f0 = (
                parselmouth.Sound(x, self.sr)
                .to_pitch_ac(
                    time_step=time_step / 1000,
                    voicing_threshold=0.6,
                    pitch_floor=f0_min,
                    pitch_ceiling=f0_max,
                )
                .selected_array["frequency"]
            )
            if len(f0) >= p_len:
                f0 = f0[:p_len]
            else:
                pad_size = (p_len - len(f0) + 1) // 2
                pad_right = max(0, p_len - len(f0) - pad_size)
                f0 = np.pad(f0, [[max(0, pad_size), pad_right]], mode="constant")
        elif f0_method == "harvest":
            if input_audio_path and os.path.isfile(str(input_audio_path)):
                st = os.stat(str(input_audio_path))
                cache_key = f"{os.path.abspath(str(input_audio_path))}|{st.st_mtime_ns}|{st.st_size}|{len(x)}"
            else:
                cache_key = f"__stream__|{len(x)}|{float(np.abs(x[:64]).sum()):.6f}"
            input_audio_path2wav[cache_key] = x.astype(np.double)
            input_audio_path2wav.move_to_end(cache_key)
            while len(input_audio_path2wav) > _MAX_HARVEST_CACHE:
                input_audio_path2wav.popitem(last=False)
            f0 = cache_harvest_f0(cache_key, self.sr, f0_max, f0_min, 10)
            safe_radius = int(filter_radius) if filter_radius is not None else 3
            if safe_radius > 2:
                kernel_size = safe_radius if safe_radius % 2 == 1 else safe_radius + 1
                f0 = signal.medfilt(f0, kernel_size)
        elif f0_method == "dio":
            f0, t = pyworld.dio(
                x.astype(np.double),
                fs=self.sr,
                f0_ceil=f0_max,
                f0_floor=f0_min,
                frame_period=10,
            )
            f0 = pyworld.stonemask(x.astype(np.double), f0, t, self.sr)
            f0 = signal.medfilt(f0, 3)
        elif f0_method == "crepe":
            import torchcrepe

            audio = torch.tensor(np.copy(x))[None].float()
            f0, pd = torchcrepe.predict(
                audio,
                self.sr,
                self.window,
                f0_min,
                f0_max,
                "full",
                batch_size=512,
                device=self.device,
                return_periodicity=True,
            )
            pd = torchcrepe.filter.median(pd, 3)
            f0 = torchcrepe.filter.mean(f0, 3)
            f0[pd < 0.1] = 0
            f0 = f0[0].cpu().numpy()
        elif f0_method == "rmvpe":
            if not hasattr(self, "model_rmvpe"):
                from infer.lib.rmvpe import RMVPE

                rmvpe_root = os.environ.get("rmvpe_root")
                if not rmvpe_root or rmvpe_root == "None":
                    rmvpe_root = _default_rmvpe_dir
                rmvpe_path = os.path.join(rmvpe_root, "rmvpe.pt")
                if not os.path.isfile(rmvpe_path):
                    fallback_path = os.path.join(now_dir, "assets", "rmvpe", "rmvpe.pt")
                    if os.path.isfile(fallback_path):
                        rmvpe_path = fallback_path
                    elif os.path.isfile(os.path.join(now_dir, "rmvpe.pt")):
                        rmvpe_path = os.path.join(now_dir, "rmvpe.pt")

                self._emit_web_status(
                    log_callback,
                    f"⚙️ กำลังโหลดโมเดล RMVPE จาก: {rmvpe_path}",
                    f"Loading RMVPE model from: {rmvpe_path}",
                )
                self.model_rmvpe = RMVPE(
                    rmvpe_path, is_half=self.is_half, device=self.device
                )
            f0 = self.model_rmvpe.infer_from_audio(x, thred=0.03)
        elif f0_method == "fcpe":
            if not hasattr(self, "model_fcpe"):
                from torchfcpe import spawn_bundled_infer_model

                self.model_fcpe = spawn_bundled_infer_model(device=self.device)
            f0 = (
                self.model_fcpe(
                    torch.from_numpy(x).float().to(self.device).unsqueeze(0),
                    sr=self.sr,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                )
                .squeeze()
                .cpu()
                .numpy()
            )
        else:
            raise ValueError(f"[Pipeline] Unsupported f0_method: {f0_method!r}")

        f0 *= pow(2, f0_up_key / 12)
        tf0 = self.sr // self.window
        if inp_f0 is not None:
            delta_t = np.round(
                (inp_f0[:, 0].max() - inp_f0[:, 0].min()) * tf0 + 1
            ).astype("int16")
            replace_f0 = np.interp(
                list(range(delta_t)), inp_f0[:, 0] * 100, inp_f0[:, 1]
            )
            shape = f0[self.x_pad * tf0 : self.x_pad * tf0 + len(replace_f0)].shape[0]
            f0[self.x_pad * tf0 : self.x_pad * tf0 + len(replace_f0)] = replace_f0[:shape]

        f0bak = f0.copy()
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
            f0_mel_max - f0_mel_min
        ) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = np.rint(f0_mel).astype(np.int32)
        return f0_coarse, f0bak

    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        input_audio_path,
        times,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        if_f0,
        filter_radius,
        tgt_sr,
        resample_sr,
        rms_mix_rate,
        version,
        protect,
        f0_file=None,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        start_timer = ttime()
        filename = (
            os.path.basename(input_audio_path)
            if input_audio_path
            else "Audio_Stream"
        )

        self._emit_web_status(
            log_callback,
            f"🎙️ เริ่มกระบวนการสกัดฟีเจอร์และแปลงเสียง: {filename}",
            f"Starting pipeline processing: {filename}",
        )

        if file_index and os.path.exists(file_index) and index_rate > 0:
            try:
                cache_key = (os.path.abspath(file_index), os.path.getmtime(file_index))
                if self._faiss_cache_key == cache_key and self._faiss_index is not None:
                    index = self._faiss_index
                    big_npy = self._faiss_big_npy
                else:
                    try:
                        index = faiss.read_index(file_index)
                    except Exception:
                        with open(file_index, "rb") as _f_idx:
                            _idx_bytes = np.frombuffer(_f_idx.read(), dtype=np.uint8)
                        index = faiss.deserialize_index(_idx_bytes)
                    big_npy = index.reconstruct_n(0, index.ntotal) if index.ntotal > 0 else None
                    self._faiss_cache_key = cache_key
                    self._faiss_index = index
                    self._faiss_big_npy = big_npy
                self._emit_web_status(
                    log_callback,
                    f"📊 ประยุกต์ใช้ Faiss Index (อัตราส่วน: {index_rate})",
                    f"Applying Faiss Index (Ratio: {index_rate})",
                )
            except Exception as e:
                self._emit_web_status(
                    log_callback,
                    f"⚠️ ไม่สามารถโหลดไฟล์ Index ได้: {e}",
                    f"Failed to load Faiss Index: {e}",
                )
                index = big_npy = None
        else:
            index = big_npy = None

        if audio.shape[0] > 64:
            if clean_vocal_studio is not None:
                audio = clean_vocal_studio(audio, self.sr, mode="inference")
            else:
                audio = signal.filtfilt(bh, ah, audio)
        audio_pad = np.pad(
            audio, (self.window // 2, self.window // 2), mode="reflect"
        )
        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            abs_pad = np.abs(audio_pad)
            csum = np.empty(abs_pad.shape[0] + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(abs_pad, out=csum[1:])
            audio_sum = (csum[self.window : self.window + audio.shape[0]] - csum[: audio.shape[0]]).astype(audio.dtype, copy=False)
            for t in range(self.t_center, audio.shape[0], self.t_center):
                lo = max(0, t - self.t_query)
                hi = min(audio_sum.shape[0], t + self.t_query)
                if hi > lo:
                    opt_ts.append(lo + int(np.argmin(audio_sum[lo:hi])))
        s = 0
        audio_opt = []
        t = None
        t1 = ttime()
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window
        inp_f0 = None
        if hasattr(f0_file, "name"):
            try:
                with open(f0_file.name, "r", encoding="utf-8") as f:
                    lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
                if lines:
                    inp_f0 = np.array(
                        [[float(i) for i in line.split(",")] for line in lines],
                        dtype="float32",
                    )
            except Exception as f0_exc:
                self._emit_web_status(
                    log_callback,
                    f"⚠️ ไม่สามารถอ่านไฟล์ F0 curve ได้ ({f0_exc}) — ใช้การสกัดอัตโนมัติแทน",
                    f"Failed to parse custom F0 file: {f0_exc}",
                )

        sid = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        pitch, pitchf = None, None
        if if_f0 == 1:
            pitch, pitchf = self.get_f0(
                input_audio_path,
                audio_pad,
                p_len,
                f0_up_key,
                f0_method,
                filter_radius,
                inp_f0,
                log_callback=log_callback,
            )
            pitch = pitch[:p_len]
            pitchf = pitchf[:p_len]
            if "mps" not in str(self.device) and "xpu" not in str(self.device):
                pitchf = pitchf.astype(np.float32)
            pitch = torch.tensor(pitch, device=self.device).unsqueeze(0).long()
            pitchf = torch.tensor(pitchf, device=self.device).unsqueeze(0).float()

        t2 = ttime()
        if isinstance(times, list) and len(times) >= 3:
            times[1] += t2 - t1
        elif isinstance(times, (int, float)):
            times += t2 - t1

        for t in opt_ts:
            t = t // self.window * self.window
            hasp = if_f0 == 1
            p_slice = (
                pitch[:, s // self.window : (t + self.t_pad2) // self.window]
                if hasp
                else None
            )
            pf_slice = (
                pitchf[:, s // self.window : (t + self.t_pad2) // self.window]
                if hasp
                else None
            )

            chunk_out = self.vc(
                model,
                net_g,
                sid,
                audio_pad[s : t + self.t_pad2 + self.window],
                p_slice,
                pf_slice,
                times,
                index,
                big_npy,
                index_rate,
                version,
                protect,
            )
            audio_opt.append(
                chunk_out[self.t_pad_tgt : -self.t_pad_tgt] if self.t_pad_tgt > 0 else chunk_out
            )
            s = t

        hasp = if_f0 == 1
        p_slice = (
            pitch[:, t // self.window :]
            if (hasp and t is not None)
            else pitch
        )
        pf_slice = (
            pitchf[:, t // self.window :]
            if (hasp and t is not None)
            else pitchf
        )

        tail_out = self.vc(
            model,
            net_g,
            sid,
            audio_pad[t:],
            p_slice,
            pf_slice,
            times,
            index,
            big_npy,
            index_rate,
            version,
            protect,
        )
        audio_opt.append(
            tail_out[self.t_pad_tgt : -self.t_pad_tgt] if self.t_pad_tgt > 0 else tail_out
        )

        audio_opt = np.concatenate(audio_opt) if audio_opt else np.zeros(1, dtype=np.float32)
        if rms_mix_rate != 1 and audio_opt.size > 0:
            audio_opt = change_rms(audio, 16000, audio_opt, tgt_sr, rms_mix_rate)

        if tgt_sr != resample_sr >= 16000 and audio_opt.size > 0:
            audio_opt = librosa.resample(
                audio_opt, orig_sr=tgt_sr, target_sr=resample_sr
            )

        if audio_opt.size > 0 and not np.isfinite(audio_opt).all():
            audio_opt = np.nan_to_num(audio_opt, nan=0.0, posinf=0.0, neginf=0.0)
        if studio_vocal_polish is not None and audio_opt.size > 0:
            audio_opt = studio_vocal_polish(audio_opt)
        audio_max = float(np.abs(audio_opt).max()) / 0.99 if audio_opt.size > 0 else 0.0
        max_int16 = 32767.0
        if audio_max > 1.0:
            max_int16 /= audio_max
        audio_opt = np.clip(audio_opt * max_int16, -32768, 32767).astype(np.int16)

        del pitch, pitchf, sid
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        total_time_taken = ttime() - start_timer
        self._emit_web_status(
            log_callback,
            f"✅ ประมวลผลไฟล์สำเร็จ: {filename} (เวลาสุทธิ: {total_time_taken:.2f} วินาที)",
            f"Render finished: {filename} (Total time: {total_time_taken:.2f}s)",
        )
        return audio_opt

    def vc(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        times,
        index,
        big_npy,
        index_rate,
        version,
        protect,
    ):
        feats = torch.from_numpy(audio0)
        if self.is_half:
            feats = feats.half()
        else:
            feats = feats.float()
        if feats.dim() == 2:
            feats = feats.mean(-1)
        assert feats.dim() == 1, feats.dim()
        feats = feats.view(1, -1)
        padding_mask = torch.BoolTensor(feats.shape).fill_(False)

        inputs = {
            "source": feats.to(self.device),
            "padding_mask": padding_mask.to(self.device),
            "output_layer": 9 if version == "v1" else 12,
        }
        t0 = ttime()
        with torch.no_grad():
            logits = model.extract_features(**inputs)
            feats = (
                model.final_proj(logits[0]) if version == "v1" else logits[0]
            )

        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats.clone()

        if (
            index is not None
            and big_npy is not None
            and index_rate != 0
            and getattr(index, "ntotal", 0) > 0
        ):
            npy = feats[0].cpu().numpy()
            if self.is_half:
                npy = npy.astype("float32")
            index_dim = getattr(index, "d", npy.shape[1])
            if npy.shape[1] == index_dim:
                k_search = min(8, int(index.ntotal))
                score, score_idx = index.search(npy, k=k_search)
                valid_mask = (score_idx >= 0) & (score_idx < big_npy.shape[0])
                safe_idx = np.where(valid_mask, score_idx, 0)
                safe_score = np.maximum(score, 1e-8)
                weight = np.where(valid_mask, np.square(1.0 / safe_score), 0.0)
                weight_sum = np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
                weight /= weight_sum
                npy = np.sum(big_npy[safe_idx] * np.expand_dims(weight, axis=2), axis=1)

                if self.is_half:
                    npy = npy.astype("float16")
                feats = (
                    torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
                    + (1 - index_rate) * feats
                )

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = F.interpolate(
                feats0.permute(0, 2, 1), scale_factor=2
            ).permute(0, 2, 1)

        t1 = ttime()

        p_len = audio0.shape[0] // self.window
        if feats.shape[1] < p_len:
            p_len = feats.shape[1]

        if pitch is not None and pitchf is not None:
            p_len = min(p_len, pitch.shape[1], pitchf.shape[1])
            pitch = pitch[:, :p_len]
            pitchf = pitchf[:, :p_len]

        feats = feats[:, :p_len, :]
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats0[:, :p_len, :]

            pitchff = pitchf.clone()
            pitchff[pitchff > 0] = 1
            pitchff[pitchff <= 0] = protect
            pitchff = pitchff.unsqueeze(-1)
            feats = feats * pitchff + feats0 * (1 - pitchff)
            feats = feats.to(feats0.dtype)

        p_len = torch.tensor([p_len], device=self.device).long()
        with torch.no_grad():
            if pitch is not None and pitchf is not None:
                audio1 = (
                    net_g.infer(feats, p_len, pitch, pitchf, sid)[0][0, 0]
                    .data.cpu()
                    .float()
                    .numpy()
                )
            else:
                audio1 = (
                    net_g.infer(feats, p_len, sid)[0][0, 0]
                    .data.cpu()
                    .float()
                    .numpy()
                )

        del feats, p_len, padding_mask
        if protect < 0.5 and pitch is not None and pitchf is not None:
            del feats0, pitchff
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        t2 = ttime()
        if isinstance(times, list) and len(times) >= 3:
            times[0] += t1 - t0
            times[2] += t2 - t1
        elif isinstance(times, (int, float)):
            times += t2 - t0

        return audio1