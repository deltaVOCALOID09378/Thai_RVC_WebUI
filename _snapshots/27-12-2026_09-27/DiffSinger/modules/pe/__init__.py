# -*- coding: utf-8 -*-
# ==============================================================================
# File: __init__.py
# Location: DiffSinger/modules/pe/__init__.py
# Version: 2.2 (Unified Pitch Extractor Factory + initialize_pe Compatibility)
# Date: 23/12/2569 BE (23 December 2026 CE)
# Credits: Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#          Original by OpenVPI / DiffSinger Project
# ==============================================================================
import os
import pathlib
from functools import lru_cache

import torch

from basics.base_pe import BasePE
from utils.hparams import hparams

from .pm import ParselmouthPE
from .pw import HarvestPE
from .rmvpe import RMVPE


@lru_cache(maxsize=2)
def _get_pitch_extractor(pe: str, pe_ckpt: str, device: torch.device) -> BasePE:
    """Build and cache the pitch extractor for the given configuration."""
    if pe == 'parselmouth':
        return ParselmouthPE()
    elif pe == 'rmvpe':
        if not pe_ckpt or not os.path.exists(pe_ckpt):
            repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
            alt_ckpt = repo_root / (pe_ckpt or 'checkpoints/rmvpe/model.pt')
            if alt_ckpt.exists():
                pe_ckpt = str(alt_ckpt)
            else:
                print(
                    f"[TH] คำเตือน: ไม่พบโมเดล RMVPE ที่ '{pe_ckpt}' ระบบสลับไปใช้ Parselmouth อัตโนมัติ\n"
                    f"[EN] Warning: RMVPE checkpoint '{pe_ckpt}' not found. Falling back to ParselmouthPE.",
                    flush=True,
                )
                return ParselmouthPE()
        return RMVPE(pe_ckpt, device=device)
    elif pe in ('harvest', 'pyworld', 'world'):
        return HarvestPE()
    else:
        print(
            f"[TH] คำเตือน: ไม่รู้จักตัวสกัดระดับเสียง '{pe}' ระบบสลับไปใช้ Parselmouth อัตโนมัติ\n"
            f"[EN] Warning: Unknown pitch extractor '{pe}'. Falling back to ParselmouthPE.",
            flush=True,
        )
        return ParselmouthPE()


def get_pitch_extractor(pe: str, pe_ckpt: str = None, device=None) -> BasePE:
    """Resolve the device before looking up the cached pitch extractor."""
    pe = (pe or 'parselmouth').lower().strip()
    if pe != 'rmvpe':
        device = 'cpu'
    elif device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return _get_pitch_extractor(pe, pe_ckpt or hparams.get('pe_ckpt', 'checkpoints/rmvpe/model.pt'), device)


def initialize_pe(pe: str = None, pe_ckpt: str = None, device=None) -> BasePE:
    """Compatibility wrapper used by AcousticBinarizer, VarianceBinarizer, and inference."""
    if pe is None:
        pe = hparams.get('pe', 'parselmouth')
    if pe_ckpt is None:
        pe_ckpt = hparams.get('pe_ckpt', 'checkpoints/rmvpe/model.pt')
    return get_pitch_extractor(pe, pe_ckpt, device=device)
