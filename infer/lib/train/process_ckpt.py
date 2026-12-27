# -*- coding: utf-8 -*-
# ==============================================================================
# File: process_ckpt.py
# Path: infer\lib\train\process_ckpt.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.6
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
# Date: 27/12/2569 BE (27 December 2026 CE)
# Changes:
#   - v1.5: Remove all bare excepts and unused i18n/sys imports, add atomic .pth
#           saving, fix merge() crash when merging G_*.pth checkpoints (extract()
#           nested weight dict & missing config), and harden path/f0 normalization.
#   - v1.6: Add get_weight_path(), Windows PermissionError retry in _atomic_torch_save,
#           and verify saved .pth exists & is non-empty.

import os
import tempfile
import time
import traceback
from collections import OrderedDict

import torch


def get_weight_path(name: str) -> str:
    """คืนเส้นทางไฟล์โมเดล .pth มาตรฐานใน assets/weights"""
    clean = str(name or "").strip()
    if not clean.lower().endswith(".pth"):
        clean = f"{clean}.pth"
    return os.path.join("assets", "weights", clean)


def _atomic_torch_save(obj, target_path: str) -> None:
    """บันทึกไฟล์โมเดล .pth แบบ Atomic ป้องกันไฟล์เสียเมื่อหยุดกลางคัน"""
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp.pth", dir=target_dir)
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        last_err = None
        for attempt in range(6):
            try:
                os.replace(tmp_path, target_path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if attempt < 5:
                    time.sleep(0.12 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _clean_path(path: str) -> str:
    return (path or "").strip().strip('"').strip("'")


def _build_default_config(sr: str, version: str):
    if sr == "40k":
        return [
            1025,
            32,
            192,
            192,
            768,
            2,
            6,
            3,
            0,
            "1",
            [3, 7, 11],
            [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 10, 2, 2],
            512,
            [16, 16, 4, 4],
            109,
            256,
            40000,
        ]
    if sr == "48k":
        if version == "v1":
            return [
                1025,
                32,
                192,
                192,
                768,
                2,
                6,
                3,
                0,
                "1",
                [3, 7, 11],
                [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                [10, 6, 2, 2, 2],
                512,
                [16, 16, 4, 4, 4],
                109,
                256,
                48000,
            ]
        return [
            1025,
            32,
            192,
            192,
            768,
            2,
            6,
            3,
            0,
            "1",
            [3, 7, 11],
            [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [12, 10, 2, 2],
            512,
            [24, 20, 4, 4],
            109,
            256,
            48000,
        ]
    if sr == "32k":
        if version == "v1":
            return [
                513,
                32,
                192,
                192,
                768,
                2,
                6,
                3,
                0,
                "1",
                [3, 7, 11],
                [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                [10, 4, 2, 2, 2],
                512,
                [16, 16, 4, 4, 4],
                109,
                256,
                32000,
            ]
        return [
            513,
            32,
            192,
            192,
            768,
            2,
            6,
            3,
            0,
            "1",
            [3, 7, 11],
            [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 8, 2, 2],
            512,
            [20, 16, 4, 4],
            109,
            256,
            32000,
        ]
    raise ValueError(f"Unsupported sample rate: {sr}")


def savee(ckpt, sr, if_f0, name, epoch, version, hps):
    try:
        opt = OrderedDict()
        opt["weight"] = {}
        for key in ckpt.keys():
            if "enc_q" in key:
                continue
            opt["weight"][key] = ckpt[key].half()
        opt["config"] = [
            hps.data.filter_length // 2 + 1,
            32,
            hps.model.inter_channels,
            hps.model.hidden_channels,
            hps.model.filter_channels,
            hps.model.n_heads,
            hps.model.n_layers,
            hps.model.kernel_size,
            hps.model.p_dropout,
            hps.model.resblock,
            hps.model.resblock_kernel_sizes,
            hps.model.resblock_dilation_sizes,
            hps.model.upsample_rates,
            hps.model.upsample_initial_channel,
            hps.model.upsample_kernel_sizes,
            hps.model.spk_embed_dim,
            hps.model.gin_channels,
            hps.data.sampling_rate,
        ]
        opt["info"] = "%sepoch" % epoch
        opt["sr"] = sr
        opt["f0"] = if_f0
        opt["version"] = version
        out_path = get_weight_path(name)
        _atomic_torch_save(opt, out_path)
        if not os.path.isfile(out_path) or os.path.getsize(out_path) <= 0:
            raise IOError(f"Saved model weight is missing or empty: {out_path}")
        return "Success."
    except Exception:
        return traceback.format_exc()


def show_info(path):
    try:
        clean_path = _clean_path(path)
        a = torch.load(clean_path, map_location="cpu", weights_only=False)
        return "Model Info: %s\nSample Rate: %s\nPitch Guidance: %s\nVersion: %s" % (
            a.get("info", "None"),
            a.get("sr", "None"),
            a.get("f0", "None"),
            a.get("version", "None"),
        )
    except Exception:
        return traceback.format_exc()


def extract_small_model(path, name, sr, if_f0, info, version):
    try:
        clean_path = _clean_path(path)
        ckpt = torch.load(clean_path, map_location="cpu", weights_only=False)
        if "model" in ckpt:
            ckpt = ckpt["model"]
        opt = OrderedDict()
        opt["weight"] = {}
        for key in ckpt.keys():
            if "enc_q" in key:
                continue
            opt["weight"][key] = ckpt[key].half()
        opt["config"] = _build_default_config(sr, version)
        if not info:
            info = "Extracted model."
        opt["info"] = info
        opt["version"] = version
        opt["sr"] = sr
        opt["f0"] = int(if_f0)
        _atomic_torch_save(opt, os.path.join("assets", "weights", f"{name}.pth"))
        return "Success."
    except Exception:
        return traceback.format_exc()


def change_info(path, info, name):
    try:
        clean_path = _clean_path(path)
        ckpt = torch.load(clean_path, map_location="cpu", weights_only=False)
        ckpt["info"] = info
        if not name:
            name = os.path.basename(clean_path)
        elif not name.lower().endswith(".pth"):
            name = f"{name}.pth"
        _atomic_torch_save(ckpt, os.path.join("assets", "weights", name))
        return "Success."
    except Exception:
        return traceback.format_exc()


def merge(path1, path2, alpha1, sr, f0, info, name, version):
    try:

        def extract_weights(ckpt):
            source = ckpt["model"] if "model" in ckpt else ckpt["weight"]
            weights = {}
            for key, value in source.items():
                if "enc_q" in key:
                    continue
                weights[key] = value
            return weights

        raw1 = torch.load(_clean_path(path1), map_location="cpu", weights_only=False)
        raw2 = torch.load(_clean_path(path2), map_location="cpu", weights_only=False)
        cfg = raw1.get("config") or raw2.get("config") or _build_default_config(sr, version)
        ckpt1 = extract_weights(raw1)
        ckpt2 = extract_weights(raw2)

        if sorted(list(ckpt1.keys())) != sorted(list(ckpt2.keys())):
            return "Fail to merge the models. The model architectures are not the same."

        opt = OrderedDict()
        opt["weight"] = {}
        for key in ckpt1.keys():
            if key == "emb_g.weight" and ckpt1[key].shape != ckpt2[key].shape:
                min_shape0 = min(ckpt1[key].shape[0], ckpt2[key].shape[0])
                opt["weight"][key] = (
                    alpha1 * (ckpt1[key][:min_shape0].float())
                    + (1 - alpha1) * (ckpt2[key][:min_shape0].float())
                ).half()
            else:
                opt["weight"][key] = (
                    alpha1 * (ckpt1[key].float()) + (1 - alpha1) * (ckpt2[key].float())
                ).half()

        opt["config"] = cfg
        opt["sr"] = sr
        opt["f0"] = (
            1
            if (
                f0 in (1, True)
                or str(f0).strip().lower() in ("yes", "true", "1", "ใช่")
            )
            else 0
        )
        opt["version"] = version
        opt["info"] = info
        _atomic_torch_save(opt, os.path.join("assets", "weights", f"{name}.pth"))
        return "Success."
    except Exception:
        return traceback.format_exc()
