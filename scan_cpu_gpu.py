# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 30/12/2569 BE (30 December 2026 CE)
# 2. File     : scan_cpu_gpu.py
# 3. Version  : 1.4 (Standalone Hardware Scanner: CPU, GPU, PCIe Riser & USB 3.0)
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by DELTA SYNTH
# 5. Location : scan_cpu_gpu.py (Project Root Directory)
# 6. Purpose  : สแกน CPU, GPU ทั้งหมด (รวม AMD/NVIDIA/Intel), อุปกรณ์ PCIe Riser
#               และ USB 3.0 ผ่าน PowerShell CIM บน Windows พร้อมตรวจ ONNX Runtime
#               แบบ Standalone 100% (ไม่ import Program.py เพื่อป้องกันการเปิด WebUI ซ้อน)
# ==============================================================================

from __future__ import annotations

import io
import json
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional


DEFAULT_PS_TIMEOUT = 20


def _ensure_utf8_console() -> None:
    """
    ปรับการเข้ารหัส stdout/stderr เป็น UTF-8 อย่างปลอดภัยสำหรับหน้าต่างคอนโซล Windows
    Safely reconfigure stdout/stderr encoding to UTF-8 on Windows consoles.

    Returns:
        None
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _safe_str(value: Any, default: str = "") -> str:
    """
    แปลงค่าใดๆ เป็นข้อความอย่างปลอดภัย ป้องกัน NoneType AttributeError
    Safely convert any value to string, preventing NoneType AttributeError.

    Args:
        value: ค่าที่ต้องการแปลง (Input value, possibly None).
        default: ค่าเริ่มต้นหากข้อมูลว่างหรือเป็น None (Fallback string).

    Returns:
        ข้อความที่ปลอดภัยและตัดช่องว่างหัวท้ายแล้ว (Trimmed safe string).
    """
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _parse_error_code(value: Any) -> Optional[int]:
    """
    แปลงรหัส ConfigManagerErrorCode เป็นจำนวนเต็มอย่างปลอดภัย
    Safely parse ConfigManagerErrorCode into an integer or None.

    Args:
        value: ค่ารหัสข้อผิดพลาดจาก CIM (Raw CIM error code value).

    Returns:
        จำนวนเต็มรหัสข้อผิดพลาด หรือ None หากไม่สามารถระบุได้ (Parsed int or None).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _detect_vendor(device_id: str) -> str:
    """
    ระบุยี่ห้อชิปกราฟิกจากรหัส PCI Vendor ID
    Identify GPU/PCI vendor name from PNP Device ID.

    Args:
        device_id: รหัสอุปกรณ์ PNP/PCI (PNP/PCI Device ID string).

    Returns:
        ชื่อผู้ผลิต (AMD / NVIDIA / Intel) หรือสตริงว่าง (Vendor label or empty string).
    """
    upper_id = device_id.upper()
    if "VEN_1002" in upper_id:
        return "AMD"
    if "VEN_10DE" in upper_id:
        return "NVIDIA"
    if "VEN_8086" in upper_id:
        return "Intel"
    return ""


def _as_dict_list(value: Any) -> List[Dict[str, Any]]:
    """
    จัดรูปแบบผลลัพธ์ JSON จาก PowerShell ให้เป็น list ของ dict เสมอ
    Normalize parsed PowerShell JSON output into a list of dictionaries.

    Args:
        value: ข้อมูล JSON ที่แปลงแล้ว (Decoded JSON value).

    Returns:
        รายการ dict (List of dict records).
    """
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def run_ps_json(command: str, timeout: int = DEFAULT_PS_TIMEOUT) -> List[Dict[str, Any]]:
    """
    รันคำสั่ง PowerShell และคืนค่าผลลัพธ์เป็น list ของ dict จาก JSON พร้อมตัวจับเวลา
    Run a PowerShell command and return a parsed JSON list of dicts with timeout safety.

    Args:
        command: คำสั่ง PowerShell ที่ต้องการรัน (PowerShell command string).
        timeout: ระยะเวลาสูงสุดเป็นวินาทีก่อนยกเลิก (Max execution seconds).

    Returns:
        รายการ dict จากผลลัพธ์ JSON หรือ list ว่างเมื่อเกิดข้อผิดพลาด (Parsed list or []).
    """
    full_cmd = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        f"$ProgressPreference='SilentlyContinue'; {command} | ConvertTo-Json -Depth 3 -Compress",
    ]
    run_kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
    }
    if platform.system() == "Windows":
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if no_window:
            run_kwargs["creationflags"] = no_window

    try:
        res = subprocess.run(full_cmd, **run_kwargs)
    except subprocess.TimeoutExpired:
        print(f"  - [WRN] PowerShell CIM query timed out after {timeout}s.", flush=True)
        return []
    except (FileNotFoundError, OSError) as exc:
        print(f"  - [WRN] Unable to launch PowerShell: {exc}", flush=True)
        return []

    if res.returncode != 0:
        err_msg = _safe_str(res.stderr)
        if err_msg:
            print(f"  - [WRN] PowerShell exited with code {res.returncode}: {err_msg}", flush=True)
        return []

    raw_out = res.stdout.strip()
    if not raw_out:
        return []

    try:
        data = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        print(f"  - [WRN] Failed to parse PowerShell JSON output: {exc}", flush=True)
        return []

    return _as_dict_list(data)


def scan_windows_hardware(timeout: int = DEFAULT_PS_TIMEOUT) -> Dict[str, Any]:
    """
    ดึงข้อมูล CPU, GPU และอุปกรณ์ PCIe/USB Display ที่มีปัญหาในการเรียก PowerShell เพียงครั้งเดียว
    Query CPU, GPU, and Display/error PCIe/USB devices in a single PowerShell CIM call.

    Args:
        timeout: ระยะเวลาสูงสุดเป็นวินาที (Max execution seconds).

    Returns:
        dict ที่มีคีย์ 'cpus', 'gpus', 'devices' และ 'error' (Dict with hardware lists and optional error).
    """
    ps_script = (
        "$out = $null; "
        "try { "
        "$cpus = @(Get-CimInstance Win32_Processor -ErrorAction Stop "
        "| Select-Object Name, NumberOfCores, NumberOfLogicalProcessors); "
        "$gpus = @(Get-CimInstance Win32_VideoController -ErrorAction Stop "
        "| Select-Object Name, Status, PNPDeviceID, DriverVersion); "
        "$devs = @(Get-CimInstance Win32_PnPEntity -ErrorAction Stop "
        "| Where-Object { "
        "($_.PNPClass -eq 'Display') "
        "-or (($_.ConfigManagerErrorCode -ne $null) -and ($_.ConfigManagerErrorCode -ne 0)) "
        "-or ($_.DeviceID -like 'PCI\\VEN_1002*') "
        "-or ($_.DeviceID -like 'PCI\\VEN_10DE*') "
        "} | Select-Object Name, PNPClass, Status, ConfigManagerErrorCode, DeviceID); "
        "$out = [PSCustomObject]@{ cpus = $cpus; gpus = $gpus; devices = $devs; error = $null } "
        "} catch { "
        "$out = [PSCustomObject]@{ cpus = @(); gpus = @(); devices = @(); error = $_.Exception.Message } "
        "}; $out"
    )
    rows = run_ps_json(ps_script, timeout=timeout)
    if not rows:
        return {"cpus": [], "gpus": [], "devices": [], "error": None}
    bundle = rows[0]
    return {
        "cpus": _as_dict_list(bundle.get("cpus")),
        "gpus": _as_dict_list(bundle.get("gpus")),
        "devices": _as_dict_list(bundle.get("devices")),
        "error": _safe_str(bundle.get("error")) or None,
    }


def main() -> None:
    """
    จุดเริ่มต้นของโปรแกรมสแกนฮาร์ดแวร์ CPU, GPU, PCIe Riser, USB 3.0 และ ONNX Runtime
    Entry point for scanning CPU, GPU, PCIe Riser, USB 3.0 devices, and ONNX Runtime.

    Returns:
        None
    """
    _ensure_utf8_console()

    print("=" * 72, flush=True)
    print("  DELTA SYNTH - CPU, GPU, PCIe Riser & USB 3.0 Quick Scanner (v1.4)", flush=True)
    print("=" * 72, flush=True)

    is_windows = platform.system() == "Windows"
    hw_data: Dict[str, Any] = {"cpus": [], "gpus": [], "devices": [], "error": None}
    if is_windows:
        hw_data = scan_windows_hardware()
        if hw_data.get("error"):
            print(f"\n  - [WRN] CIM query unavailable: {hw_data['error']}", flush=True)

    # 1. CPU
    print(f"\n[CPU] System: {platform.system()} {platform.release()} ({platform.machine()})", flush=True)
    if is_windows:
        cpus = hw_data["cpus"]
        if not cpus:
            print(f"  - Processor (fallback): {platform.processor() or 'Unknown'}", flush=True)
        for c in cpus:
            name = _safe_str(c.get("Name"), "Unknown CPU")
            print(
                f"  - {name} | Cores: {c.get('NumberOfCores')} | Threads: {c.get('NumberOfLogicalProcessors')}",
                flush=True,
            )
    else:
        print(f"  - Processor: {platform.processor() or 'Unknown'}", flush=True)

    # 2. GPUs / Display Adapters (Direct PCIe, PCIe Riser, USB eGPU)
    print("\n[GPU / Display Adapters]", flush=True)
    if is_windows:
        gpus = hw_data["gpus"]
        if not gpus:
            print("  - None detected.", flush=True)
        for g in gpus:
            pnp = _safe_str(g.get("PNPDeviceID"))
            conn = "USB/eGPU" if "USB" in pnp.upper() else "PCIe"
            vendor = _detect_vendor(pnp)
            vendor_tag = f" / {vendor}" if vendor else ""
            name = _safe_str(g.get("Name"), "Unknown GPU")
            status = _safe_str(g.get("Status"), "Unknown")
            driver = _safe_str(g.get("DriverVersion"), "Unknown")
            print(f"  - {name} [{conn}{vendor_tag}] | Status: {status} | Driver: {driver}", flush=True)
            print(f"    ID: {pnp or 'N/A'}", flush=True)

        # 3. Any PCI/USB Display or Problematic Devices (e.g., undetected Riser card)
        print("\n[PCIe / USB Display or Error Devices]", flush=True)
        devs = hw_data["devices"]
        matched: List[Dict[str, Any]] = []
        for d in devs:
            dev_id = _safe_str(d.get("DeviceID"))
            pnp_class = _safe_str(d.get("PNPClass"))
            err_code = _parse_error_code(d.get("ConfigManagerErrorCode"))
            vendor = _detect_vendor(dev_id)
            if (
                pnp_class == "Display"
                or (err_code is not None and err_code != 0)
                or vendor in ("AMD", "NVIDIA")
            ):
                matched.append(d)

        if not matched:
            print("  - No extra Display or error devices found.", flush=True)
        for d in matched:
            dev_id = _safe_str(d.get("DeviceID"), "N/A")
            vendor = _detect_vendor(dev_id)
            vendor_tag = f" [{vendor}]" if vendor else ""
            name = _safe_str(d.get("Name"), "Unknown Device")
            pnp_class = _safe_str(d.get("PNPClass"), "Unknown")
            err_code = _parse_error_code(d.get("ConfigManagerErrorCode"))
            status = _safe_str(d.get("Status"), "Unknown")
            print(f"  - {name}{vendor_tag} | Class: {pnp_class} | Err: {err_code} | Status: {status}", flush=True)
            print(f"    ID: {dev_id}", flush=True)
    else:
        print("  - Detailed PCIe/USB CIM scan is Windows-only.", flush=True)

    # 4. ONNX Runtime Backends
    print("\n[ONNX Runtime Backends]", flush=True)
    try:
        import onnxruntime as ort

        print(f"  - onnxruntime {ort.__version__} | Providers: {ort.get_available_providers()}", flush=True)
    except ImportError:
        print("  - onnxruntime: NOT INSTALLED", flush=True)
    except (OSError, RuntimeError) as exc:
        print(f"  - onnxruntime: LOAD ERROR ({exc})", flush=True)

    print("\n" + "=" * 72, flush=True)


def run_hardware_scan_report() -> str:
    """
    รันการสแกนฮาร์ดแวร์และคืนรายงานเป็นข้อความ (รองรับผู้เรียกแบบ API)
    Run hardware scan and return the formatted report text.

    Returns:
        str: รายงานผลการสแกน CPU/GPU/ONNX (Formatted hardware report).
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    return buf.getvalue()


__all__ = [
    "DEFAULT_PS_TIMEOUT",
    "main",
    "run_hardware_scan_report",
    "run_ps_json",
    "scan_windows_hardware",
]

if __name__ == "__main__":
    main()
