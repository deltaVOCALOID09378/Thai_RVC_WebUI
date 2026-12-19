# -*- coding: utf-8 -*-
# ==============================================================================
# File: config.py
# Path: configs\config.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.6
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
#              TH: การตั้งค่าระบบหลัก ตรวจจับ GPU (CUDA / DirectML / XPU / MPS) อย่างแม่นยำ
#                  เปิดโหมด FP16 ให้การ์ดจอ RTX โดยอัตโนมัติ และสลับกลับ FP32/CPU อย่างปลอดภัยหากฮาร์ดแวร์ไม่รองรับ
#              EN: Core hardware & precision configuration with accurate CUDA/DirectML/XPU/MPS detection,
#                  preserving FP16 on modern RTX GPUs and safely falling back to FP32/CPU when needed.

import argparse
import json
import logging
import os
import shutil
import sys
from multiprocessing import cpu_count
import torch

try:
    import intel_extension_for_pytorch as ipex
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        from infer.modules.ipex import ipex_init
        ipex_init()
except Exception:
    pass

logger = logging.getLogger(__name__)

version_config_list = [
    "v1/32k.json",
    "v1/40k.json",
    "v1/48k.json",
    "v2/48k.json",
    "v2/32k.json",
    "v2/40k.json",
]

LEGACY_FP32_GPU_TOKENS = (
    "P40", "P10", "P4", "1050", "1060", "1070", "1080",
    "1630", "1650", "1660", "GTX 16", "MX",
)


def singleton_variable(func):
    def wrapper(*args, **kwargs):
        if not wrapper.instance:
            wrapper.instance = func(*args, **kwargs)
        return wrapper.instance

    wrapper.instance = None
    return wrapper


@singleton_variable
class Config:
    def __init__(self):
        # 1. การตั้งค่าเริ่มต้นอย่างปลอดภัย (Safe Mode Init)
        self.device = "cpu"
        self.is_half = False
        self.use_jit = False
        self.n_cpu = 0
        self.gpu_name = "CPU (Default Fallback Mode)"
        self.json_config = self.load_config_json()
        self.gpu_mem = None
        (
            self.python_cmd,
            self.listen_port,
            self.iscolab,
            self.noparallel,
            self.noautoopen,
            self.dml,
        ) = self.arg_parse()
        self.instead = ""
        self.preprocess_per = 3.7
        self.x_pad, self.x_query, self.x_center, self.x_max = self.device_config()

    @staticmethod
    def load_config_json() -> dict:
        d = {}
        for config_file in version_config_list:
            p = f"configs/inuse/{config_file}"
            if not os.path.exists(p):
                if os.path.exists(f"configs/{config_file}"):
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    shutil.copy(f"configs/{config_file}", p)
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        d[config_file] = json.load(f)
                except Exception as e:
                    logger.warning(f"[WRN] Failed to load config JSON '{p}': {e}")
        return d

    @staticmethod
    def arg_parse() -> tuple:
        # บังคับเส้นทางรันไทม์เป็น runtime\python.exe อย่างเด็ดขาด
        bundled_py = os.path.join(os.getcwd(), "runtime", "python.exe")
        exe = bundled_py if os.path.exists(bundled_py) else sys.executable
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--port", type=int, default=9378, help="Listen port")
        parser.add_argument("--pycmd", type=str, default=exe, help="Python command")
        parser.add_argument("--colab", action="store_true", help="Launch in colab")
        parser.add_argument("--noparallel", action="store_true", help="Disable parallel processing")
        parser.add_argument("--noautoopen", action="store_true", help="Do not open in browser automatically")
        parser.add_argument("--dml", action="store_true", help="torch_dml")
        cmd_opts, _ = parser.parse_known_args()
        # ล็อกพอร์ต 9378 ตามมาตรฐานโปรเจกต์
        cmd_opts.port = cmd_opts.port if 0 <= cmd_opts.port <= 65535 else 9378
        return (
            cmd_opts.pycmd,
            cmd_opts.port,
            cmd_opts.colab,
            cmd_opts.noparallel,
            cmd_opts.noautoopen,
            cmd_opts.dml,
        )

    @staticmethod
    def has_mps() -> bool:
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            return False
        try:
            torch.zeros(1).to(torch.device("mps"))
            return True
        except Exception:
            return False

    @staticmethod
    def has_xpu() -> bool:
        return hasattr(torch, "xpu") and torch.xpu.is_available()

    def _set_fp16_in_configs(self, enabled: bool):
        """อัปเดตเฉพาะค่า train.fp16_run ในไฟล์ JSON อย่างแม่นยำโดยไม่กระทบค่าอื่น"""
        for config_file, cfg_data in self.json_config.items():
            try:
                train_section = cfg_data.get("train")
                if isinstance(train_section, dict) and train_section.get("fp16_run") != enabled:
                    train_section["fp16_run"] = enabled
                    p = f"configs/inuse/{config_file}"
                    if os.path.exists(p):
                        with open(p, "w", encoding="utf-8") as f:
                            json.dump(cfg_data, f, ensure_ascii=False, indent=2)
                            f.write("\n")
            except Exception as e:
                logger.warning(f"[WRN] Could not update fp16_run in '{config_file}': {e}")

    def use_fp32_config(self):
        self._set_fp16_in_configs(False)
        self.preprocess_per = 3.0
        logger.info("Configured FP32 mode (preprocess_per=%.1f)", self.preprocess_per)

    def use_fp16_config(self):
        self._set_fp16_in_configs(True)
        self.preprocess_per = 3.7
        logger.info("Configured FP16 mode (preprocess_per=%.1f)", self.preprocess_per)

    def device_config(self) -> tuple:
        # 2. กระบวนการตรวจสอบฮาร์ดแวร์ (Hardware Probe: DirectML -> CUDA/XPU -> MPS -> CPU)
        fallback_device = "cpu"
        self.device = fallback_device
        self.is_half = False
        self.gpu_name = "CPU Core (Default)"

        try:
            # ค้นหาการ์ดจอผ่านช่องทาง DirectML (AMD / Intel / External USB GPU)
            if self.dml:
                logger.info("DirectML requested: Hooking DirectML GPU...")
                import torch_directml
                if hasattr(torch_directml, "is_available") and not torch_directml.is_available():
                    raise RuntimeError("DirectML device is not available on this hardware")
                if hasattr(torch_directml, "device_count") and torch_directml.device_count() <= 0:
                    raise RuntimeError("No DirectML-capable GPU detected")
                self.device = torch_directml.device(torch_directml.default_device())
                self.gpu_name = "DirectML GPU (External/USB)"
                self.is_half = False
            # ค้นหาการ์ดจอภายในระบบ (Intel XPU / NVIDIA CUDA)
            elif self.has_xpu():
                self.device = self.instead = "xpu:0"
                self.gpu_name = "Intel XPU"
                self.is_half = True
            elif torch.cuda.is_available():
                self.device = "cuda:0"
                self.is_half = True
                i_device = int(self.device.split(":")[-1]) if ":" in self.device else 0
                self.gpu_name = torch.cuda.get_device_name(i_device)
                self.gpu_mem = int(
                    torch.cuda.get_device_properties(i_device).total_memory / 1024 / 1024 / 1024 + 0.4
                )

                gpu_upper = self.gpu_name.upper()
                if any(tok in gpu_upper for tok in LEGACY_FP32_GPU_TOKENS) and "V100" not in gpu_upper:
                    logger.info(f"Found Legacy GPU {self.gpu_name}, forcing FP32.")
                    self.is_half = False
            # ค้นหาชิป Apple Silicon
            elif self.has_mps():
                logger.info("Apple MPS detected.")
                self.device = self.instead = "mps"
                self.gpu_name = "Apple MPS"
                self.is_half = False
        except Exception as e:
            # 3. หากเกิดข้อผิดพลาดในการเรียกใช้ GPU ระบบจะสลับกลับมาใช้ CPU แทนอัตโนมัติ
            logger.error(f"External GPU / Processing Unit Error. Falling back to CPU safely: {e}")
            self.device = fallback_device
            self.gpu_name = "CPU Core (Fallback)"
            self.is_half = False
            self.dml = False

        # ตั้งค่าความแม่นยำ FP16 / FP32 หลังจากตรวจจับฮาร์ดแวร์เสร็จสิ้นแล้วเท่านั้น
        if self.is_half:
            self.use_fp16_config()
        else:
            self.use_fp32_config()

        if self.gpu_mem is not None and self.gpu_mem <= 4:
            self.preprocess_per = 3.0

        if self.n_cpu == 0:
            self.n_cpu = cpu_count() or 4

        # VRAM Config thresholds
        if self.is_half:
            x_pad, x_query, x_center, x_max = 3, 10, 60, 65
        else:
            x_pad, x_query, x_center, x_max = 1, 6, 38, 41

        if self.gpu_mem is not None and self.gpu_mem <= 4:
            x_pad, x_query, x_center, x_max = 1, 5, 30, 32

        logger.info(
            f"Hardware Initialized: {self.device} ({self.gpu_name}) | Half-Precision: {self.is_half}"
        )
        return x_pad, x_query, x_center, x_max