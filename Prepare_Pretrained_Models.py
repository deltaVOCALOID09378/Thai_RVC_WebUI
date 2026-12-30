# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 30/12/2569 BE (30 December 2026 CE)
# 2. File     : Prepare_Pretrained_Models.py
# 3. Version  : 1.2 (Standalone Pretrained Model Manager — RVC + DiffSinger)
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by DELTA SYNTH
# 5. Location : Prepare_Pretrained_Models.py (Project Root Directory)
# 6. Purpose  : จัดเตรียม ตรวจสอบ ดาวน์โหลด และแพ็กไฟล์โมเดลกลุ่ม Pretrain ครบทุกจุด
#               ทั้ง RVC (v1/v2, HuBERT, RMVPE, UVR5) และ DiffSinger AI แบบ Standalone
#               100% (ไม่ import Program.py เพื่อป้องกันการเปิด WebUI ซ้อน)
# ==============================================================================

from __future__ import annotations

import io
import sys
import urllib.error
import urllib.request
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "Export The Project"
OUT_ZIP = OUT_DIR / "Thai_RVC_DiffSinger_Pretrained_All.zip"
LINE_SEP = "-" * 84

HF_RVC_BASE = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main"
GH_OPENVPI_VOCODERS = (
    "https://github.com/openvpi/vocoders/releases/download/"
    "pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/"
    "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip"
)
GH_OPENVPI_SOME = (
    "https://github.com/openvpi/SOME/releases/download/v1.0.0-baseline/"
    "0119_continuous128_5spk.zip"
)

# รายการไฟล์ Pretrain หลักสำหรับ RVC v1/v2, HuBERT, RMVPE และ UVR5
RVC_PRETRAIN_FILES = [
    # --- Core Feature & Pitch Extractors ---
    ("assets/hubert/hubert_base.pt", f"{HF_RVC_BASE}/hubert_base.pt"),
    ("assets/rmvpe/rmvpe.pt", f"{HF_RVC_BASE}/rmvpe.pt"),
    ("assets/rmvpe/rmvpe.onnx", f"{HF_RVC_BASE}/rmvpe.onnx"),
    # --- RVC Pretrained v2 (12 files: 32k / 40k / 48k, f0 & non-f0) ---
    ("assets/pretrained_v2/D32k.pth", f"{HF_RVC_BASE}/pretrained_v2/D32k.pth"),
    ("assets/pretrained_v2/D40k.pth", f"{HF_RVC_BASE}/pretrained_v2/D40k.pth"),
    ("assets/pretrained_v2/D48k.pth", f"{HF_RVC_BASE}/pretrained_v2/D48k.pth"),
    ("assets/pretrained_v2/G32k.pth", f"{HF_RVC_BASE}/pretrained_v2/G32k.pth"),
    ("assets/pretrained_v2/G40k.pth", f"{HF_RVC_BASE}/pretrained_v2/G40k.pth"),
    ("assets/pretrained_v2/G48k.pth", f"{HF_RVC_BASE}/pretrained_v2/G48k.pth"),
    ("assets/pretrained_v2/f0D32k.pth", f"{HF_RVC_BASE}/pretrained_v2/f0D32k.pth"),
    ("assets/pretrained_v2/f0D40k.pth", f"{HF_RVC_BASE}/pretrained_v2/f0D40k.pth"),
    ("assets/pretrained_v2/f0D48k.pth", f"{HF_RVC_BASE}/pretrained_v2/f0D48k.pth"),
    ("assets/pretrained_v2/f0G32k.pth", f"{HF_RVC_BASE}/pretrained_v2/f0G32k.pth"),
    ("assets/pretrained_v2/f0G40k.pth", f"{HF_RVC_BASE}/pretrained_v2/f0G40k.pth"),
    ("assets/pretrained_v2/f0G48k.pth", f"{HF_RVC_BASE}/pretrained_v2/f0G48k.pth"),
    # --- RVC Pretrained v1 (12 files: 32k / 40k / 48k, f0 & non-f0) ---
    ("assets/pretrained/D32k.pth", f"{HF_RVC_BASE}/pretrained/D32k.pth"),
    ("assets/pretrained/D40k.pth", f"{HF_RVC_BASE}/pretrained/D40k.pth"),
    ("assets/pretrained/D48k.pth", f"{HF_RVC_BASE}/pretrained/D48k.pth"),
    ("assets/pretrained/G32k.pth", f"{HF_RVC_BASE}/pretrained/G32k.pth"),
    ("assets/pretrained/G40k.pth", f"{HF_RVC_BASE}/pretrained/G40k.pth"),
    ("assets/pretrained/G48k.pth", f"{HF_RVC_BASE}/pretrained/G48k.pth"),
    ("assets/pretrained/f0D32k.pth", f"{HF_RVC_BASE}/pretrained/f0D32k.pth"),
    ("assets/pretrained/f0D40k.pth", f"{HF_RVC_BASE}/pretrained/f0D40k.pth"),
    ("assets/pretrained/f0D48k.pth", f"{HF_RVC_BASE}/pretrained/f0D48k.pth"),
    ("assets/pretrained/f0G32k.pth", f"{HF_RVC_BASE}/pretrained/f0G32k.pth"),
    ("assets/pretrained/f0G40k.pth", f"{HF_RVC_BASE}/pretrained/f0G40k.pth"),
    ("assets/pretrained/f0G48k.pth", f"{HF_RVC_BASE}/pretrained/f0G48k.pth"),
    # --- UVR5 Separation Weights ---
    ("assets/uvr5_weights/HP2_all_vocals.pth", f"{HF_RVC_BASE}/uvr5_weights/HP2_all_vocals.pth"),
    ("assets/uvr5_weights/HP3_all_vocals.pth", f"{HF_RVC_BASE}/uvr5_weights/HP3_all_vocals.pth"),
    ("assets/uvr5_weights/HP5_only_main_vocal.pth", f"{HF_RVC_BASE}/uvr5_weights/HP5_only_main_vocal.pth"),
    ("assets/uvr5_weights/VR-DeEchoNormal.pth", f"{HF_RVC_BASE}/uvr5_weights/VR-DeEchoNormal.pth"),
    ("assets/uvr5_weights/VR-DeEchoAggressive.pth", f"{HF_RVC_BASE}/uvr5_weights/VR-DeEchoAggressive.pth"),
    ("assets/uvr5_weights/VR-DeEchoDeReverb.pth", f"{HF_RVC_BASE}/uvr5_weights/VR-DeEchoDeReverb.pth"),
    (
        "assets/uvr5_weights/onnx_dereverb_By_FoxJoy/vocals.onnx",
        f"{HF_RVC_BASE}/uvr5_weights/onnx_dereverb_By_FoxJoy/vocals.onnx",
    ),
]

# โฟลเดอร์กลุ่ม Pretrain ทั้งหมด (สำหรับสร้างโครงสร้างและโหมดแพ็ก .zip)
PRETRAIN_DIRS = [
    "assets/pretrained",
    "assets/pretrained_v2",
    "assets/hubert",
    "assets/rmvpe",
    "assets/uvr5_weights",
    "DiffSinger/checkpoints/rmvpe",
    "DiffSinger/checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02",
    "DiffSinger/checkpoints/nsf_hifigan",
    "DiffSinger/checkpoints/SOME",
    "DiffSinger/checkpoints/pretrain",
    "DiffSinger/checkpoints/acoustic_pretrained",
    "DiffSinger/checkpoints/variance_pretrained",
]


def ensure_directories() -> None:
    """สร้างโฟลเดอร์ปลายทางสำหรับโมเดล Pretrain ทั้งหมด (Create required pretrained folders)."""
    for rel in PRETRAIN_DIRS:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)
    (ROOT / "assets/uvr5_weights/onnx_dereverb_By_FoxJoy").mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path) -> bool:
    """ดาวน์โหลดไฟล์แบบ Atomic Write (.tmp -> replace) พร้อมรายงานความคืบหน้า."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (DELTA-SYNTH-Pretrain-Setup)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            with open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = (downloaded / total) * 100.0
                        mb_now = downloaded / (1024 * 1024)
                        mb_all = total / (1024 * 1024)
                        sys.stdout.write(f"\r    ⬇️ {dest.name}: {mb_now:.1f}/{mb_all:.1f} MB ({pct:.1f}%)")
                    else:
                        mb_now = downloaded / (1024 * 1024)
                        sys.stdout.write(f"\r    ⬇️ {dest.name}: {mb_now:.1f} MB")
                    sys.stdout.flush()
        sys.stdout.write("\n")
        if dest.exists():
            dest.unlink()
        tmp_path.replace(dest)
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        sys.stdout.write("\n")
        print(f"    ❌ ดาวน์โหลดไม่สำเร็จ ({dest.name}): {exc}")
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False


def download_and_extract_zip(url: str, extract_root: Path, label: str) -> bool:
    """ดาวน์โหลดและแตกไฟล์ .zip ลงโฟลเดอร์ปลายทางอย่างปลอดภัย."""
    extract_root.mkdir(parents=True, exist_ok=True)
    tmp_zip = extract_root / f"_{label}.zip.tmp"
    if not download_file(url, tmp_zip):
        return False
    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(extract_root)
        print(f"    ✅ แตกไฟล์ {label} ลงใน {extract_root.relative_to(ROOT)} เรียบร้อย")
        return True
    except (zipfile.BadZipFile, OSError) as exc:
        print(f"    ❌ แตกไฟล์ {label} ล้มเหลว: {exc}")
        return False
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass


def sync_diffsinger_rmvpe() -> None:
    """Verify unified RMVPE hub at assets/rmvpe/ (zero duplicate copy in DiffSinger)."""
    pt_file = ROOT / "assets/rmvpe/rmvpe.pt"
    onnx_file = ROOT / "assets/rmvpe/rmvpe.onnx"
    if pt_file.is_file() and onnx_file.is_file():
        print("    ✅ ตรวจสอบศูนย์กลาง RMVPE รวมระบบ (assets/rmvpe/rmvpe.pt & rmvpe.onnx) พร้อมใช้งาน")


def run_check() -> int:
    """ตรวจสอบสถานะไฟล์โมเดล Pretrain ทั้งหมด (RVC + DiffSinger)."""
    ensure_directories()
    print(LINE_SEP)
    print("🔍 ตรวจสอบความพร้อมไฟล์โมเดลกลุ่ม Pretrain ทุกจุด")
    print(LINE_SEP)
    ok_count = 0
    miss_count = 0
    for rel, _ in RVC_PRETRAIN_FILES:
        fp = ROOT / rel
        if fp.is_file() and fp.stat().st_size > 1024:
            mb = fp.stat().st_size / (1024 * 1024)
            print(f"  ✅ {rel:<58} ({mb:6.1f} MB)")
            ok_count += 1
        else:
            print(f"  ❌ {rel:<58} [ไม่พบไฟล์]")
            miss_count += 1

    print("\n--- DiffSinger Checkpoints / Pretrained ---")
    ds_checks = [
        ("assets/rmvpe/rmvpe.pt", "RMVPE PyTorch กลางทั้งระบบ (RVC + DiffSinger)"),
        ("assets/rmvpe/rmvpe.onnx", "RMVPE ONNX กลางทั้งระบบ (RVC + DiffSinger)"),
        ("DiffSinger/checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02", "NSF-HiFiGAN 44.1k Vocoder"),
        ("DiffSinger/checkpoints/SOME", "SOME MIDI Extractor"),
        ("DiffSinger/checkpoints/pretrain", "DiffSinger Pretrain (Custom/Thai)"),
        ("DiffSinger/checkpoints/acoustic_pretrained", "Acoustic Pretrained"),
        ("DiffSinger/checkpoints/variance_pretrained", "Variance Pretrained"),
    ]
    for rel, desc in ds_checks:
        p = ROOT / rel
        if p.is_file() and p.stat().st_size > 1024:
            print(f"  ✅ {rel:<62} ({desc})")
        elif p.is_dir() and any(f.is_file() and f.suffix.lower() in {".ckpt", ".pt", ".pth", ".onnx"} for f in p.rglob("*")):
            print(f"  ✅ {rel:<62} ({desc})")
        else:
            print(f"  ⚠️ {rel:<62} [ยังไม่มีโมเดล - {desc}]")

    print(LINE_SEP)
    print(f"📊 สรุปกลุ่ม RVC Core/Pretrained/UVR5: พร้อมใช้งาน {ok_count}/{len(RVC_PRETRAIN_FILES)} ไฟล์ (ขาด {miss_count} ไฟล์)")
    print(LINE_SEP)
    return 0


def check_pretrained_models_report() -> str:
    """
    ตรวจสอบความพร้อมของไฟล์ Pretrain ทั้งหมดและคืนผลลัพธ์เป็นข้อความ
    Check pretrained model availability and return the formatted report string.

    Returns:
        str: รายงานสรุปไฟล์ Pretrain (Formatted check report).
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_check()
    return buf.getvalue()


def run_download() -> int:
    """ดาวน์โหลดและจัดเตรียมไฟล์ Pretrain ที่ขาดทั้งหมด."""
    ensure_directories()
    print(LINE_SEP)
    print("🚀 เริ่มจัดเตรียมและดาวน์โหลดไฟล์โมเดลกลุ่ม Pretrain ครบทุกจุด")
    print(LINE_SEP)

    downloaded = 0
    skipped = 0
    failed = 0

    for rel, url in RVC_PRETRAIN_FILES:
        dest = ROOT / rel
        if dest.is_file() and dest.stat().st_size > 1024:
            skipped += 1
            continue
        print(f"📦 กำลังดาวน์โหลด: {rel}")
        if download_file(url, dest):
            downloaded += 1
        else:
            failed += 1

    sync_diffsinger_rmvpe()

    vocoder_dir = ROOT / "DiffSinger/checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
    if not any(f.is_file() and f.suffix.lower() in {".ckpt", ".pt", ".pth"} for f in vocoder_dir.rglob("*")):
        print("📦 กำลังดาวน์โหลด DiffSinger Vocoder (pc_nsf_hifigan_44.1k_hop512_128bin_2025.02)...")
        if download_and_extract_zip(GH_OPENVPI_VOCODERS, ROOT / "DiffSinger/checkpoints", "nsf_hifigan"):
            downloaded += 1
        else:
            failed += 1

    some_dir = ROOT / "DiffSinger/checkpoints/SOME"
    if not any(f.is_file() and f.suffix.lower() in {".ckpt", ".pt", ".pth"} for f in some_dir.rglob("*")):
        print("📦 กำลังดาวน์โหลด DiffSinger SOME Extractor...")
        if download_and_extract_zip(GH_OPENVPI_SOME, some_dir, "SOME"):
            downloaded += 1
        else:
            failed += 1

    print(LINE_SEP)
    print(f"✅ เสร็จสิ้น: ดาวน์โหลดเพิ่ม {downloaded} รายการ | มีอยู่แล้ว {skipped} ไฟล์ | ล้มเหลว {failed} รายการ")
    print("ℹ️ โฟลเดอร์ DiffSinger/checkpoints/{pretrain, acoustic_pretrained, variance_pretrained} ถูกสร้างเตรียมไว้พร้อมใช้งานแล้ว")
    print(LINE_SEP)
    return 0 if failed == 0 else 1


def run_pack() -> int:
    """แพ็กไฟล์โมเดลกลุ่ม Pretrain เป็น .zip พร้อมวางแทนที่."""
    ensure_directories()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(LINE_SEP)
    print("🗜️ แพ็กไฟล์โมเดลกลุ่ม Pretrain ทุกจุดที่มีบนเครื่องเป็นไฟล์ .zip พร้อมวางแทนที่")
    print(LINE_SEP)

    collected = []
    for rel in PRETRAIN_DIRS:
        base = ROOT / rel
        if not base.exists():
            continue
        for fp in base.rglob("*"):
            if fp.is_file() and not fp.name.endswith(".tmp"):
                collected.append(fp)

    collected = sorted(set(collected))
    if not collected:
        print("⚠️ ไม่พบไฟล์โมเดลกลุ่ม Pretrain ในโฟลเดอร์ปลายทาง กรุณารันโหมด 1 (ดาวน์โหลด) ก่อน")
        return 1

    tmp_zip = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, fp in enumerate(collected, 1):
            arcname = fp.relative_to(ROOT).as_posix()
            sys.stdout.write(f"\r    📦 [{idx}/{len(collected)}] {arcname[:64]:<64}")
            sys.stdout.flush()
            zf.write(fp, arcname)
    sys.stdout.write("\n")

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    tmp_zip.replace(OUT_ZIP)

    size_gb = OUT_ZIP.stat().st_size / (1024 * 1024 * 1024)
    print(LINE_SEP)
    print(f"✅ แพ็กกลุ่ม Pretrain สำเร็จ {len(collected)} ไฟล์ ({size_gb:.2f} GB)")
    print(f"📌 ไฟล์ปลายทาง: {OUT_ZIP}")
    print("📌 โครงสร้างภายในพร้อมแตกไฟล์วางแทนที่ (Replace All) ลงในรากโปรเจกต์ได้ทันที")
    print(LINE_SEP)
    return 0


def pack_pretrained_models_zip() -> int:
    """Alias สำหรับ run_pack() เพื่อความเข้ากันได้กับโค้ดภายนอก."""
    return run_pack()


def main() -> int:
    """จุดเริ่มต้นหลักแบบ CLI สำหรับ Prepare_Pretrained_Models.py."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

    args = set(sys.argv[1:])
    if "--check" in args:
        return run_check()
    if "--download" in args:
        return run_download()
    if "--pack" in args:
        return run_pack()

    print(LINE_SEP)
    print("🎙️ DELTA SYNTH - ศูนย์จัดเตรียมไฟล์โมเดลกลุ่ม Pretrain ครบทุกจุด (RVC + DiffSinger)")
    print(LINE_SEP)
    print("  [1] ดาวน์โหลดและจัดเตรียมไฟล์ Pretrain ที่ขาดทั้งหมดอัตโนมัติ (แนะนำ)")
    print("  [2] แพ็กไฟล์กลุ่ม Pretrain ที่มีอยู่บนเครื่องเป็น .zip พร้อมวางแทนที่")
    print("  [3] ตรวจสอบสถานะความพร้อมของไฟล์ Pretrain ทุกจุด")
    print(LINE_SEP)
    try:
        choice = input("เลือกการทำงาน (1 / 2 / 3) [ค่าเริ่มต้น 1]: ").strip() or "1"
    except EOFError:
        choice = "1"

    if choice == "2":
        return run_pack()
    if choice == "3":
        return run_check()
    return run_download()


__all__ = [
    "GH_OPENVPI_SOME",
    "GH_OPENVPI_VOCODERS",
    "HF_RVC_BASE",
    "PRETRAIN_DIRS",
    "RVC_PRETRAIN_FILES",
    "check_pretrained_models_report",
    "download_and_extract_zip",
    "download_file",
    "ensure_directories",
    "main",
    "pack_pretrained_models_zip",
    "run_check",
    "run_download",
    "run_pack",
    "sync_diffsinger_rmvpe",
]

if __name__ == "__main__":
    code = main()
    if "--no-pause" not in sys.argv:
        try:
            input("\nกด Enter เพื่อปิดหน้าต่าง...")
        except EOFError:
            pass
    raise SystemExit(code)
