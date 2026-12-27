# ==============================================================================
# 1. Date     : 27/12/2569 BE (27 December 2026 CE)
# 2. File     : scan_cpu_gpu.py
# 3. Version  : 1.0 (Quick Hardware Scanner: CPU, GPU, PCIe Riser & USB 3.0)
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# 5. Location : scan_cpu_gpu.py (Project Root Directory)
# 6. Purpose  : Scan CPU, all GPUs (incl. AMD/NVIDIA/Intel), PCIe & USB 3.0
#               devices via PowerShell CIM on Windows and check ONNX Runtime.
# ==============================================================================

import json
import platform
import subprocess


def run_ps_json(command: str):
    """Run a PowerShell command and return parsed JSON list."""
    full_cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        f"{command} | ConvertTo-Json -Depth 2 -Compress",
    ]
    res = subprocess.run(full_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not res.stdout.strip():
        return []
    data = json.loads(res.stdout)
    return data if isinstance(data, list) else [data]


def main():
    print("=" * 72)
    print("  DELTA SYNTH - CPU, GPU, PCIe Riser & USB 3.0 Quick Scanner")
    print("=" * 72)

    # 1. CPU
    print(f"\n[CPU] System: {platform.system()} {platform.release()} ({platform.machine()})")
    if platform.system() == "Windows":
        cpus = run_ps_json("Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors")
        for c in cpus:
            print(f"  - {c.get('Name', '').strip()} | Cores: {c.get('NumberOfCores')} | Threads: {c.get('NumberOfLogicalProcessors')}")
    else:
        print(f"  - Processor: {platform.processor()}")

    # 2. GPUs / Display Adapters (Direct PCIe, PCIe Riser, USB eGPU)
    print("\n[GPU / Display Adapters]")
    if platform.system() == "Windows":
        gpus = run_ps_json("Get-CimInstance Win32_VideoController | Select-Object Name, Status, PNPDeviceID, DriverVersion")
        if not gpus:
            print("  - None detected.")
        for g in gpus:
            pnp = g.get("PNPDeviceID", "")
            conn = "USB/eGPU" if "USB" in pnp.upper() else "PCIe"
            print(f"  - {g.get('Name')} [{conn}] | Status: {g.get('Status')} | Driver: {g.get('DriverVersion')}")
            print(f"    ID: {pnp}")

        # 3. Any PCI/USB Display or Problematic Devices (e.g., undetected Riser card)
        print("\n[PCIe / USB Display or Error Devices]")
        devs = run_ps_json(
            "Get-CimInstance Win32_PnPEntity | Where-Object { "
            "($_.PNPClass -eq 'Display') -or ($_.ConfigManagerErrorCode -ne 0) -or "
            "($_.DeviceID -like 'PCI\\VEN_1002*' -or $_.DeviceID -like 'PCI\\VEN_10DE*' -or $_.DeviceID -like 'USB\\*') "
            "} | Select-Object Name, PNPClass, Status, ConfigManagerErrorCode, DeviceID"
        )
        matched = [
            d for d in devs
            if (d.get("PNPClass") == "Display")
            or (d.get("ConfigManagerErrorCode", 0) != 0)
            or ("VEN_1002" in str(d.get("DeviceID", "")))
            or ("VEN_10DE" in str(d.get("DeviceID", "")))
        ]
        if not matched:
            print("  - No extra Display or error devices found.")
        for d in matched:
            print(f"  - {d.get('Name')} | Class: {d.get('PNPClass')} | Err: {d.get('ConfigManagerErrorCode')} | Status: {d.get('Status')}")
            print(f"    ID: {d.get('DeviceID')}")
    else:
        print("  - Detailed PCIe/USB CIM scan is Windows-only.")

    # 4. ONNX Runtime Backends
    print("\n[ONNX Runtime Backends]")
    try:
        import onnxruntime as ort
        print(f"  - onnxruntime {ort.__version__} | Providers: {ort.get_available_providers()}")
    except ImportError:
        print("  - onnxruntime: NOT INSTALLED")

    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()