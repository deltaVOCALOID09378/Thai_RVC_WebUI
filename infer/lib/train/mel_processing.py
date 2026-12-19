# -*- coding: utf-8 -*-
# ==============================================================================
# File: mel_processing.py
# Path: infer\lib\train\mel_processing.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.4
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# Date: 18/12/2569 BE (18 December 2026 CE)
# Changes:
#   - v1.4: Switch torch.stft to return_complex=True + torch.view_as_real for
#           PyTorch 2.5+/2.6+ compatibility, fix mel_basis cache key collision
#           across sample rates (32k/40k/48k), and guard reflect-pad on very
#           short waveforms.

import logging

import torch
import torch.utils.data
from librosa.filters import mel as librosa_mel_fn

logger = logging.getLogger(__name__)

MAX_WAV_VALUE = 32768.0


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    """
    PARAMS
    ------
    C: compression factor
    """
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    """
    PARAMS
    ------
    C: compression factor used to compress
    """
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    return dynamic_range_compression_torch(magnitudes)


def spectral_de_normalize_torch(magnitudes):
    return dynamic_range_decompression_torch(magnitudes)


# Reusable banks
mel_basis = {}
hann_window = {}


def spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center=False):
    """Convert waveform into Linear-frequency Linear-amplitude spectrogram.

    Args:
        y             :: (B, T) - Audio waveforms
        n_fft
        sampling_rate
        hop_size
        win_size
        center
    Returns:
        :: (B, Freq, Frame) - Linear-frequency Linear-amplitude spectrogram
    """
    # Window - Cache if needed
    global hann_window
    dtype_device = f"{y.dtype}_{y.device}"
    wnsize_dtype_device = f"{win_size}_{dtype_device}"
    if wnsize_dtype_device not in hann_window:
        hann_window[wnsize_dtype_device] = torch.hann_window(win_size).to(
            dtype=y.dtype, device=y.device
        )

    # Padding (fall back to constant pad if clip is shorter than pad width)
    pad_amount = int((n_fft - hop_size) / 2)
    pad_mode = "reflect" if y.shape[-1] > pad_amount else "constant"
    y = torch.nn.functional.pad(
        y.unsqueeze(1),
        (pad_amount, pad_amount),
        mode=pad_mode,
    )
    y = y.squeeze(1)

    # Complex Spectrogram :: (B, T) -> (B, Freq, Frame, RealComplex=2)
    spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window[wnsize_dtype_device],
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.view_as_real(spec)

    # Linear-frequency Linear-amplitude spectrogram :: (B, Freq, Frame, 2) -> (B, Freq, Frame)
    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-6)
    return spec


def spec_to_mel_torch(spec, n_fft, num_mels, sampling_rate, fmin, fmax):
    # MelBasis - Cache keyed by full filterbank parameters to prevent cross-SR collisions
    global mel_basis
    cache_key = (
        f"{sampling_rate}_{n_fft}_{num_mels}_{fmin}_{fmax}_{spec.dtype}_{spec.device}"
    )
    if cache_key not in mel_basis:
        mel = librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax
        )
        mel_basis[cache_key] = torch.from_numpy(mel).to(
            dtype=spec.dtype, device=spec.device
        )

    # Mel-frequency Log-amplitude spectrogram :: (B, Freq=num_mels, Frame)
    melspec = torch.matmul(mel_basis[cache_key], spec)
    melspec = spectral_normalize_torch(melspec)
    return melspec


def mel_spectrogram_torch(
    y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False
):
    """Convert waveform into Mel-frequency Log-amplitude spectrogram.

    Args:
        y       :: (B, T)           - Waveforms
    Returns:
        melspec :: (B, Freq, Frame) - Mel-frequency Log-amplitude spectrogram
    """
    spec = spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center)
    melspec = spec_to_mel_torch(spec, n_fft, num_mels, sampling_rate, fmin, fmax)
    return melspec
