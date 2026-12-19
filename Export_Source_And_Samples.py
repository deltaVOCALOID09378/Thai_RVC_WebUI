# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 06/12/2569 BE (06 December 2026 CE)
# 2. File     : Export_Source_And_Samples.py
# 3. Version  : 1.0
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
# 5. Location : E:\Thai_RVC_WebUI_v.1.1\Export_Source_And_Samples.py
# 6. Changes  :
#    - v1.0: แพ็กเฉพาะซอร์สโค้ดล้วนๆ (ไม่รวม assets/weights, TEMP, logs)
#            พร้อมไฟล์ตัวอย่างเสียง OpenUtau และซอร์สโค้ด DiffSinger (ไม่รวม data/checkpoints)
#            เป็นไฟล์ .zip แบบพร้อมแตกวางแทนที่ของเก่าได้ทันที (In-Place Overwrite)
# ==============================================================================

import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "Export The Project"
OUT_ZIP = OUT_DIR / "Thai_RVC_DiffSinger_Source_And_Samples.zip"

# โฟลเดอร์ระดับรากที่ไม่จัดเก็บ (โมเดล weight, ชั่วคราว, log, runtime, archive)
EXCLUDE_ROOT_DIRS = {
    "assets",
    "temp",
    "logs",
    "runtime",
    ".venv",
    ".git",
    ".vscode",
    "__pycache__",
    "ai_agent_commands_and_archive",
    "opt_rvc",
    "packed_voicebanks",
    "editing",
    "history",
    "history editing",
    "export the project",
}

# โฟลเดอร์ภายใน DiffSinger ที่ไม่จัดเก็บ (ไม่รวม data, checkpoint, logs, output)
EXCLUDE_DIFFSINGER_DIRS = {
    "data",
    "checkpoint",
    "checkpoints",
    "logs",
    "infer_out",
    "__pycache__",
    ".git",
}

# โฟลเดอร์แคชในทุกระดับ
EXCLUDE_ANY_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

# ไฟล์ไบนารีใหญ่ระดับรากและนามสกุลน้ำหนักโมเดล/แคชที่ตัดออกนอกโฟลเดอร์ตัวอย่างเสียง
EXCLUDE_ROOT_FILES = {
    "ffmpeg.exe",
    "ffprobe.exe",
}
EXCLUDE_EXTS_OUTSIDE_SAMPLES = {
    ".pyc", ".pyo", ".pyd", ".pth", ".pt", ".ckpt", ".onnx", ".bin",
    ".safetensors", ".index", ".npy", ".npz", ".log", ".tmp", ".bak",
    ".zip", ".7z", ".rar",
}

# โฟลเดอร์ตัวอย่างเสียงสำหรับใช้เรนเดอร์จาก OpenUtau (เก็บครบทุกไฟล์รวม .wav / oto.ini)
SAMPLE_ROOT_DIRS = {
    "for openutau vb making",
}


def should_include(file_path: Path) -> bool:
    rel = file_path.relative_to(ROOT)
    parts_lower = [p.lower() for p in rel.parts]
    if not parts_lower:
        return False

    top = parts_lower[0]

    # 1. โฟลเดอร์ตัวอย่างเสียง OpenUtau -> เก็บครบ (ยกเว้น __pycache__ / .tmp / .bak)
    if top in SAMPLE_ROOT_DIRS:
        if any(p in EXCLUDE_ANY_DIRS for p in parts_lower[:-1]):
            return False
        if file_path.suffix.lower() in {".tmp", ".bak"}:
            return False
        return True

    # 2. โฟลเดอร์ระดับรากที่ยกเว้น (assets/weights, TEMP, logs, runtime ฯลฯ)
    if len(parts_lower) > 1 and top in EXCLUDE_ROOT_DIRS:
        return False

    # 3. โฟลเดอร์ภายใน DiffSinger ที่ยกเว้น (data, checkpoints, Logs ฯลฯ)
    if top == "diffsinger" and len(parts_lower) > 2:
        if parts_lower[1] in EXCLUDE_DIFFSINGER_DIRS:
            return False

    # 4. โฟลเดอร์แคชในทุกระดับ
    if any(p in EXCLUDE_ANY_DIRS for p in parts_lower[:-1]):
        return False

    # 5. ไฟล์ระดับรากที่ยกเว้น และนามสกุลไฟล์น้ำหนักโมเดล/แคช
    fname_lower = parts_lower[-1]
    if len(parts_lower) == 1 and fname_lower in EXCLUDE_ROOT_FILES:
        return False
    if file_path.suffix.lower() in EXCLUDE_EXTS_OUTSIDE_SAMPLES:
        return False

    return True


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line_sep = "-" * 84
    print(line_sep)
    print("📦 DELTA SYNTH - แพ็กซอร์สโค้ดล้วน + ตัวอย่างเสียง OpenUtau & DiffSinger AI")
    print(line_sep)
    print(f"📂 โฟลเดอร์ต้นทาง : {ROOT}")
    print(f"🗜️ ไฟล์ปลายทาง   : {OUT_ZIP}")
    print("⏳ กำลังสแกนและบีบอัดไฟล์ (ข้าม assets/weights, TEMP, logs, DiffSinger/data, checkpoints)...")

    collected = []
    skipped = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(ROOT)
        parts_lower = [p.lower() for p in rel_dir.parts]

        if not parts_lower:
            dirnames[:] = [d for d in dirnames if d.lower() not in EXCLUDE_ROOT_DIRS]
        elif parts_lower[0] == "diffsinger" and len(parts_lower) == 1:
            dirnames[:] = [d for d in dirnames if d.lower() not in EXCLUDE_DIFFSINGER_DIRS]
        else:
            dirnames[:] = [d for d in dirnames if d.lower() not in EXCLUDE_ANY_DIRS]

        for fn in filenames:
            fp = cur / fn
            if should_include(fp):
                collected.append(fp)
            else:
                skipped += 1

    collected.sort()
    tmp_zip = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for fp in collected:
            arcname = fp.relative_to(ROOT).as_posix()
            zf.write(fp, arcname)

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    tmp_zip.replace(OUT_ZIP)

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(line_sep)
    print(f"✅ แพ็กสำเร็จ {len(collected)} ไฟล์ (ข้ามไฟล์ที่ไม่เกี่ยวข้อง {skipped} ไฟล์)")
    print(f"📊 ขนาดไฟล์ ZIP : {size_mb:.2f} MB")
    print(f"📌 พร้อมแตกไฟล์วางแทนที่ (Replace All) ลงใน {ROOT} ได้ทันที")
    print(line_sep)
    return 0


if __name__ == "__main__":
    code = main()
    if "--no-pause" not in sys.argv:
        try:
            input("\nกด Enter เพื่อปิดหน้าต่าง...")
        except EOFError:
            pass
    raise SystemExit(code)
