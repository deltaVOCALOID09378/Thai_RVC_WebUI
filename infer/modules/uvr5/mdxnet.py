# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 16/12/2569 BE (16 December 2026 CE)
# 2. File     : mdxnet.py
# 3. Version  : 1.7
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
#               Original by RVC-Project & DELTA SYNTH
# 5. Location : infer\modules\uvr5\mdxnet.py
# 6. Changes  :
#    - [v1.4] โมดูลแยกเสียงสะท้อนและเสียงก้อง MDXNetDereverb (ONNX Runtime)
#    - [v1.6] บังคับใช้ Header 6 ช่อง, ปิดการพิมพ์ log/tqdm ลง CMD, เพิ่มการตรวจสอบไฟล์โมเดล ONNX,
#             ใช้ os.path.join สำหรับพาธปลายทาง, ลบไฟล์ .wav ชั่วคราวหลังแปลงเป็น mp3/m4a และคืน VRAM
#    - [v1.7] เพิ่ม _guard_headroom() ป้องกันเสียงแตก (Hard Clipping) เมื่อผลลบเฟส mix - opt เกิน 0.95
# ==============================================================================

import gc
import logging
import os
import subprocess
from typing import Callable, Optional

import librosa
import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)
logger.setLevel(logging.ERROR)

cpu = torch.device("cpu")


def _guard_headroom(wave: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    arr = np.asarray(wave, dtype=np.float32)
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.abs(arr).max())
    if peak > ceiling:
        arr = arr * (ceiling / peak)
    return arr


class ConvTDFNetTrim:
    def __init__(
        self, device, model_name, target_name, L, dim_f, dim_t, n_fft, hop=1024
    ):
        super(ConvTDFNetTrim, self).__init__()

        self.dim_f = dim_f
        self.dim_t = 2**dim_t
        self.n_fft = n_fft
        self.hop = hop
        self.n_bins = self.n_fft // 2 + 1
        self.chunk_size = hop * (self.dim_t - 1)
        self.window = torch.hann_window(window_length=self.n_fft, periodic=True).to(
            device
        )
        self.target_name = target_name
        self.blender = "blender" in model_name

        self.dim_c = 4
        out_c = self.dim_c * 4 if target_name == "*" else self.dim_c
        self.freq_pad = torch.zeros(
            [1, out_c, self.n_bins - self.dim_f, self.dim_t]
        ).to(device)

        self.n = L // 2

    def stft(self, x):
        x = x.reshape([-1, self.chunk_size])
        x = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop,
            window=self.window,
            center=True,
            return_complex=True,
        )
        x = torch.view_as_real(x)
        x = x.permute([0, 3, 1, 2])
        x = x.reshape([-1, 2, 2, self.n_bins, self.dim_t]).reshape(
            [-1, self.dim_c, self.n_bins, self.dim_t]
        )
        return x[:, :, : self.dim_f]

    def istft(self, x, freq_pad=None):
        freq_pad = (
            self.freq_pad.repeat([x.shape[0], 1, 1, 1])
            if freq_pad is None
            else freq_pad
        )
        x = torch.cat([x, freq_pad], -2)
        c = 4 * 2 if self.target_name == "*" else 2
        x = x.reshape([-1, c, 2, self.n_bins, self.dim_t]).reshape(
            [-1, 2, self.n_bins, self.dim_t]
        )
        x = x.permute([0, 2, 3, 1])
        x = x.contiguous()
        x = torch.view_as_complex(x)
        x = torch.istft(
            x, n_fft=self.n_fft, hop_length=self.hop, window=self.window, center=True
        )
        return x.reshape([-1, c, self.chunk_size])


def get_models(device, dim_f, dim_t, n_fft):
    return ConvTDFNetTrim(
        device=device,
        model_name="Conv-TDF",
        target_name="vocals",
        L=11,
        dim_f=dim_f,
        dim_t=dim_t,
        n_fft=n_fft,
    )


class Predictor:
    def __init__(self, args):
        import onnxruntime as ort

        self.args = args
        self.model_ = get_models(
            device=cpu, dim_f=args.dim_f, dim_t=args.dim_t, n_fft=args.n_fft
        )
        onnx_file = os.path.join(args.onnx, self.model_.target_name + ".onnx")
        if not os.path.isfile(onnx_file):
            raise FileNotFoundError(
                f"❌ [UVR5-MDX] ไม่พบไฟล์โมเดล ONNX ที่ '{onnx_file}' "
                f"กรุณาตรวจสอบโฟลเดอร์ assets/uvr5_weights/onnx_dereverb_By_FoxJoy"
            )

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        self.model = ort.InferenceSession(
            onnx_file,
            sess_options=sess_options,
            providers=[
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ],
        )

    def demix(self, mix, status_callback: Optional[Callable[[str], None]] = None):
        samples = mix.shape[-1]
        margin = self.args.margin
        chunk_size = self.args.chunks * 44100
        if margin <= 0:
            raise ValueError("ค่า margin ต้องมากกว่า 0")
        if margin > chunk_size:
            margin = chunk_size

        segmented_mix = {}

        if self.args.chunks == 0 or samples < chunk_size:
            chunk_size = samples

        counter = -1
        for skip in range(0, samples, chunk_size):
            counter += 1

            s_margin = 0 if counter == 0 else margin
            end = min(skip + chunk_size + margin, samples)

            start = skip - s_margin

            segmented_mix[skip] = mix[:, start:end].copy()
            if end == samples:
                break

        sources = self.demix_base(
            segmented_mix, margin_size=margin, status_callback=status_callback
        )
        return sources

    def demix_base(
        self,
        mixes,
        margin_size,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        chunked_sources = []
        total_chunks = len(mixes)
        last_key = list(mixes.keys())[-1] if total_chunks > 0 else 0

        for idx, mix in enumerate(mixes, start=1):
            if status_callback is not None:
                status_callback(f"⏳ กำลังลดเสียงก้อง (De-Reverb) ช่วงที่ {idx}/{total_chunks}...")
            cmix = mixes[mix]
            sources = []
            n_sample = cmix.shape[1]
            model = self.model_
            trim = model.n_fft // 2
            gen_size = model.chunk_size - 2 * trim
            pad = gen_size - n_sample % gen_size
            mix_p = np.concatenate(
                (np.zeros((2, trim)), cmix, np.zeros((2, pad)), np.zeros((2, trim))), 1
            )
            mix_waves = []
            i = 0
            while i < n_sample + pad:
                waves = np.array(mix_p[:, i : i + model.chunk_size])
                mix_waves.append(waves)
                i += gen_size
            mix_waves = torch.tensor(np.array(mix_waves), dtype=torch.float32).to(cpu)
            with torch.no_grad():
                _ort = self.model
                spek = model.stft(mix_waves)
                spek_np = spek.cpu().numpy()
                if self.args.denoise:
                    spec_pred = (
                        -_ort.run(None, {"input": -spek_np})[0] * 0.5
                        + _ort.run(None, {"input": spek_np})[0] * 0.5
                    )
                    tar_waves = model.istft(torch.tensor(spec_pred))
                else:
                    tar_waves = model.istft(
                        torch.tensor(_ort.run(None, {"input": spek_np})[0])
                    )
                tar_signal = (
                    tar_waves[:, :, trim:-trim]
                    .transpose(0, 1)
                    .reshape(2, -1)
                    .numpy()[:, :-pad]
                )

                start = 0 if mix == 0 else margin_size
                end = None if mix == last_key else -margin_size
                if margin_size == 0:
                    end = None
                sources.append(tar_signal[:, start:end])

            chunked_sources.append(sources)
        _sources = np.concatenate(chunked_sources, axis=-1)
        return _sources

    def prediction(
        self,
        m,
        vocal_root,
        others_root,
        format,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        os.makedirs(vocal_root, exist_ok=True)
        os.makedirs(others_root, exist_ok=True)
        basename = os.path.basename(m)
        mix, rate = librosa.load(m, mono=False, sr=44100)
        if mix.ndim == 1:
            mix = np.asfortranarray([mix, mix])
        mix = mix.T
        sources = self.demix(mix.T, status_callback=status_callback)
        opt = sources[0].T

        vocal_wave = _guard_headroom(mix - opt)
        other_wave = _guard_headroom(opt)

        if format in ["wav", "flac"]:
            out_vocal = os.path.join(vocal_root, f"{basename}_main_vocal.{format}")
            out_others = os.path.join(others_root, f"{basename}_others.{format}")
            sf.write(out_vocal, vocal_wave, rate)
            sf.write(out_others, other_wave, rate)
        else:
            path_vocal = os.path.join(vocal_root, f"{basename}_main_vocal.wav")
            path_other = os.path.join(others_root, f"{basename}_others.wav")
            sf.write(path_vocal, vocal_wave, rate)
            sf.write(path_other, other_wave, rate)
            if os.path.exists(path_vocal):
                dst_vocal = os.path.splitext(path_vocal)[0] + f".{format}"
                res_v = subprocess.run(
                    ["ffmpeg", "-nostdin", "-i", path_vocal, "-vn", dst_vocal, "-q:a", "2", "-y"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if res_v.returncode == 0 and os.path.exists(dst_vocal):
                    try:
                        os.remove(path_vocal)
                    except OSError:
                        pass
            if os.path.exists(path_other):
                dst_other = os.path.splitext(path_other)[0] + f".{format}"
                res_o = subprocess.run(
                    ["ffmpeg", "-nostdin", "-i", path_other, "-vn", dst_other, "-q:a", "2", "-y"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if res_o.returncode == 0 and os.path.exists(dst_other):
                    try:
                        os.remove(path_other)
                    except OSError:
                        pass


class MDXNetDereverb:
    def __init__(self, chunks, device):
        weight_uvr5_root = os.getenv("weight_uvr5_root") or os.path.join("assets", "uvr5_weights")
        self.onnx = os.path.join(weight_uvr5_root, "onnx_dereverb_By_FoxJoy")
        self.shifts = 10
        self.mixing = "min_mag"
        self.chunks = chunks
        self.margin = 44100
        self.dim_t = 9
        self.dim_f = 3072
        self.n_fft = 6144
        self.denoise = True
        self.pred = Predictor(self)
        self.device = device

    def path_audio(
        self,
        input,
        vocal_root,
        others_root,
        format,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        try:
            self.pred.prediction(
                input,
                vocal_root,
                others_root,
                format,
                status_callback=status_callback,
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()