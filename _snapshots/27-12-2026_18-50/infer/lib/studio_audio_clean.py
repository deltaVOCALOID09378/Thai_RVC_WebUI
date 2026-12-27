# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 21/12/2569 BE (21 December 2026 CE)
# 2. File     : studio_audio_clean.py
# 3. Version  : 1.4
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by DELTA SYNTH
# 5. Location : infer\lib\studio_audio_clean.py
# 6. Changes  :
#    - [v1.0] ระบบทำความสะอาดเสียงร้องระดับสตูดิโอ (HPF, de-plosive, MAD de-click, STFT denoise, soft-knee polish)
#    - [v1.2] ยืนยันเอาต์พุต float32 ที่ไม่มี NaN/Inf หลัง ISTFT และคงค่า DSP สตูดิโอทั้งหมด
#    - [v1.3] ปรับ Header เป็นมาตรฐาน 6 ช่อง DELTA SYNTH และเพิ่มการป้องกัน peak อินพุตผิดสเกลใน studio_vocal_polish
#    - [v1.4] ตรวจช่วงความถี่ bandpass ก่อนเรียก signal.butter และป้องกันสัญญาณ int16 เกินสเกลใน studio_vocal_polish
# ==============================================================================

import numpy as np
from scipy import signal


def sanitize_audio(audio: np.ndarray) -> np.ndarray:
    """Replaces NaN/Inf values and ensures contiguous float32 1D array."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def remove_dc_and_wind_plosives(audio: np.ndarray, sr: int, cutoff_hz: float = 72.0) -> np.ndarray:
    """
    Removes DC offset, subsonic rumble, wind noise, and sudden mic-pop plosives
    while keeping phase intact and preserving vocal chest resonance.
    """
    if audio.size < 64 or sr <= 0:
        return audio

    nyq = 0.5 * sr
    norm_cutoff = min(max(cutoff_hz / nyq, 1e-4), 0.45)
    sos_hp = signal.butter(5, norm_cutoff, btype="highpass", output="sos")
    cleaned = signal.sosfiltfilt(sos_hp, audio).astype(np.float32)

    low_hi = min(140.0 / nyq, 0.48)
    mid_lo = min(250.0 / nyq, 0.45)
    mid_hi = min(3500.0 / nyq, 0.49)
    if sr >= 8000 and cleaned.size >= int(sr * 0.05) and norm_cutoff < low_hi and mid_lo < mid_hi:
        sos_low = signal.butter(3, [norm_cutoff, low_hi], btype="bandpass", output="sos")
        sos_mid = signal.butter(3, [mid_lo, mid_hi], btype="bandpass", output="sos")

        low_band = signal.sosfiltfilt(sos_low, cleaned)
        mid_band = signal.sosfiltfilt(sos_mid, cleaned)

        win = max(1, int(sr * 0.02))  # 20ms envelope
        kernel = np.ones(win, dtype=np.float32) / float(win)
        low_env = np.sqrt(np.convolve(low_band ** 2, kernel, mode="same") + 1e-10)
        mid_env = np.sqrt(np.convolve(mid_band ** 2, kernel, mode="same") + 1e-10)

        ratio = low_env / (mid_env + 1e-5)
        excess = np.maximum(ratio - 1.8, 0.0)
        attenuation = 1.0 / (1.0 + 0.85 * excess)
        cleaned = (cleaned - low_band * (1.0 - attenuation)).astype(np.float32)

    return cleaned


def surgical_declick_decrackle(audio: np.ndarray, threshold_sigma: float = 6.5) -> np.ndarray:
    """
    Surgically removes electrical static spikes, crackles, and digital clicks
    only at impulse locations, leaving 99.9%+ of the natural vocal waveform untouched.
    """
    if audio.size < 16:
        return audio

    med = signal.medfilt(audio, kernel_size=5).astype(np.float32)
    residual = np.abs(audio - med)
    mad = float(np.median(residual)) * 1.4826
    thresh = max(mad * threshold_sigma, 0.035)

    spike_mask = residual > thresh
    if not np.any(spike_mask):
        return audio

    out = audio.copy()
    idx = np.flatnonzero(spike_mask)
    valid = np.flatnonzero(~spike_mask)
    if valid.size >= 2:
        out[idx] = np.interp(idx, valid, audio[valid]).astype(np.float32)
    else:
        out[idx] = med[idx]
    return out


def smooth_spectral_denoise(
    audio: np.ndarray,
    sr: int,
    noise_reduction: float = 0.72,
    floor_gain: float = 0.12,
) -> np.ndarray:
    """
    Smooth STFT Wiener-style spectral noise gate that suppresses stationary
    background noise, fan hum, and hiss without robotic artifacts or cutting
    off soft emotional breaths.
    """
    if audio.size < 1024 or sr <= 0:
        return audio

    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    if audio.size < n_fft:
        return audio

    _, _, Zxx = signal.stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(Zxx)
    if mag.shape[1] < 8:
        return audio

    frame_energy = np.mean(mag ** 2, axis=0)
    non_zero = frame_energy[frame_energy > 1e-12]
    if non_zero.size < 4:
        return audio

    q_thresh = np.percentile(non_zero, 12)
    med_energy = float(np.median(non_zero))
    if med_energy < q_thresh * 6.0:
        return audio
    quiet_frames = mag[:, frame_energy <= max(q_thresh, 1e-12)]
    if quiet_frames.shape[1] == 0:
        return audio

    noise_profile = np.median(quiet_frames, axis=1, keepdims=True)
    snr = (mag / (noise_profile * (1.25 + noise_reduction) + 1e-8)) ** 2
    gain = np.maximum(floor_gain, snr / (snr + 1.0))

    gain = signal.convolve2d(
        gain,
        np.array([[0.15, 0.70, 0.15]], dtype=np.float32),
        mode="same",
        boundary="symm",
    )
    gain = np.clip(gain, floor_gain, 1.0)

    _, cleaned = signal.istft(Zxx * gain, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    if cleaned.size > audio.size:
        cleaned = cleaned[: audio.size]
    elif cleaned.size < audio.size:
        cleaned = np.pad(cleaned, (0, audio.size - cleaned.size))
    return sanitize_audio(cleaned)


def studio_vocal_polish(audio: np.ndarray, drive: float = 1.04) -> np.ndarray:
    """
    Applies transparent soft-knee headroom limiting above 0.90 to prevent harsh
    digital clipping on emotional high notes while keeping natural warmth.
    """
    if audio.size == 0:
        return audio
    x = sanitize_audio(audio)
    peak = float(np.abs(x).max())
    if peak > 10.0:
        x = x / 32768.0
        peak = float(np.abs(x).max())
    if peak <= 0.90:
        return x
    knee = 0.90
    excess = np.maximum(np.abs(x) - knee, 0.0)
    compressed = knee + (1.0 - knee) * np.tanh((excess * drive) / (1.0 - knee))
    return (np.sign(x) * np.where(np.abs(x) > knee, compressed, np.abs(x))).astype(np.float32)


def clean_vocal_studio(
    audio: np.ndarray,
    sr: int,
    mode: str = "inference",
) -> np.ndarray:
    """
    Unified studio vocal restoration pipeline:
    1) Sanitize NaN/Inf
    2) Remove DC offset, wind gusts, and mic-pop plosives
    3) Surgical de-click / de-crackle for electrical static
    4) Smooth spectral denoise preserving breath & vocal emotion
    """
    x = sanitize_audio(audio)
    if x.size < 64:
        return x

    x = remove_dc_and_wind_plosives(x, sr, cutoff_hz=72.0)
    x = surgical_declick_decrackle(x, threshold_sigma=6.5)
    noise_red = 0.78 if mode == "preprocess" else 0.68
    x = smooth_spectral_denoise(x, sr, noise_reduction=noise_red, floor_gain=0.14)
    return sanitize_audio(x)