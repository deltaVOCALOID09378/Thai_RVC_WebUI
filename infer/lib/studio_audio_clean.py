# -*- coding: utf-8 -*-
# ==============================================================================
# File: studio_audio_clean.py
# Path: infer\lib\studio_audio_clean.py
# Date: 16/12/2569 BE (16 December 2026 CE)
# Description: DELTA SYNTH Studio Vocal Restoration, De-Wind, De-Click & Soul Preservation
# Version: 1.3
# Changes:
#   - v1.0: Studio-grade vocal cleaning pipeline (zero-phase HPF, de-plosive, MAD de-click,
#           smooth STFT spectral denoise, soft-knee headroom polish).
#   - v1.2: Unified header, ensured finite float32 output after ISTFT, and preserved
#           all studio DSP parameters.
#   - v1.3: Added automatic PCM16/over-unity scale guard and C1-continuous soft-knee
#           headroom limiting (knee=0.85, ceiling=0.95, drive=1.0) in studio_vocal_polish()
#           so out-of-range inputs are safely scaled instead of square-wave crushed.
# Made And Checked By DELTA SYNTH & Gemini AI
# Original by DELTA SYNTH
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

    if sr >= 8000 and cleaned.size >= int(sr * 0.05):
        sos_low = signal.butter(
            3, [norm_cutoff, min(140.0 / nyq, 0.48)], btype="bandpass", output="sos"
        )
        sos_mid = signal.butter(
            3, [min(250.0 / nyq, 0.48), min(3500.0 / nyq, 0.49)], btype="bandpass", output="sos"
        )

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


def studio_vocal_polish(
    audio: np.ndarray,
    drive: float = 1.0,
    knee: float = 0.85,
    ceiling: float = 0.95,
) -> np.ndarray:
    """
    Applies transparent C1-continuous soft-knee headroom limiting between knee (0.85)
    and ceiling (0.95) to prevent harsh digital clipping while keeping natural dynamics.
    Includes an automatic scale guard if unnormalized/PCM16-range floats are passed.
    """
    if audio.size == 0:
        return audio
    x = sanitize_audio(audio)
    peak = float(np.abs(x).max())
    if peak <= 0.0:
        return x
    # Defensive scale guard: if caller accidentally passed int16-range or heavily over-unity floats,
    # rescale into normalized float headroom first instead of crushing into a square wave.
    if peak > 16.0:
        x = x / 32768.0
        peak = float(np.abs(x).max())
    if peak > 1.5:
        x = x * (ceiling / peak)
        peak = float(np.abs(x).max())

    safe_ceiling = max(ceiling, 0.5)
    safe_knee = min(max(knee, 0.1), safe_ceiling - 0.02)
    if peak <= safe_knee:
        return x
    headroom = safe_ceiling - safe_knee
    abs_x = np.abs(x)
    excess = np.maximum(abs_x - safe_knee, 0.0)
    compressed = safe_knee + headroom * np.tanh((excess * max(drive, 0.5)) / headroom)
    return (np.sign(x) * np.where(abs_x > safe_knee, compressed, abs_x)).astype(np.float32)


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