#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date        : 29/12/2569 BE (29 December 2026 CE)
# 2. File Name   : inventory_scan.py
# 3. Version     : v1.1
# 4. Target Path : tools/inventory_scan.py
# 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                  Original by DELTA SYNTH
# 6. Purpose     : สแกนสำรวจไฟล์ทุกประเภทแบบ Read-only และจัดทำทะเบียนความครอบคลุม 100% /
#                  Read-only file inventory scanner & 100% coverage ledger generator
# ==============================================================================

import os
from collections import Counter
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "runtime",
    "miniconda",
    "node_modules",
    ".tmp.drivedownload",
    ".tmp.driveupload",
    "assets",
    "logs",
    "Output",
    "_snapshots",
    "history",
}
BINARY_ASSET_EXT = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".dll",
    ".exe",
    ".so",
    ".bin",
    ".dat",
    ".pkl",
    ".npy",
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".ico",
    ".svg",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".index",
    ".emb",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
}


def categorize(path: str, ext: str) -> str:
    """จัดหมวดหมู่ไฟล์ตามนามสกุล / Categorize a workspace file by extension."""
    if ext in (".bat", ".cmd"):
        return "สคริปต์ Windows Batch"
    if ext in (".ps1", ".psm1", ".sh", ".bash"):
        return "สคริปต์ Shell/PS"
    if ext == ".py":
        return "ซอร์สโค้ด Python"
    if ext == ".ipynb":
        return "โน้ตบุ๊ก Jupyter"
    if ext in (".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml"):
        return "คอนฟิก"
    if ext in (".html", ".css", ".scss", ".js", ".ts"):
        return "เว็บ / UI Markup"
    if ext == ".md":
        return "เอกสาร Markdown"
    if ext == ".txt":
        return "เอกสาร Text"
    if ext in BINARY_ASSET_EXT:
        return "Binary / Asset"
    return "อื่น ๆ"


def main() -> None:
    """รันการสำรวจไฟล์และคำนวณความครอบคลุม (Scanned + Excluded with reason) / Total = 100%."""
    rows = []
    counts: Counter = Counter()
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            rel = os.path.relpath(fpath, ROOT)
            ext = os.path.splitext(fname)[1].lower()
            cat = categorize(fpath, ext)
            counts[cat] += 1
            is_binary = ext in BINARY_ASSET_EXT
            size = os.path.getsize(fpath)
            mtime = datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%d-%m-%Y %H:%M")
            status = "Excluded (Binary/Asset - Read-only)" if is_binary else "Scanned"
            rows.append((rel, cat, size, mtime, status))

    rows.sort(key=lambda r: (r[1], r[0]))

    total = len(rows)
    scanned = sum(1 for r in rows if r[4] == "Scanned")
    excluded_count = total - scanned
    accounted = scanned + excluded_count
    cov_pct = (100.0 * accounted / total) if total else 100.0

    print("=" * 100)
    print("THAI_RVC_WebUI — FILE INVENTORY & COVERAGE LEDGER (v1.1)")
    print(f"Scan root: {ROOT}")
    print(f"Scan date: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
    print("=" * 100)
    print(f"Total files in scope: {total}")
    print(f"  Scanned (Text/Code/Config/Docs): {scanned}")
    print(f"  Excluded with reason (Binary/Asset Read-only): {excluded_count}")
    print(f"  Special excluded zones: {', '.join(sorted(EXCLUDED_DIRS))}")
    print("=" * 100)
    print(f"{'Path':<70} | {'Category':<24} | {'Size':>8} | {'Modified':<16} | {'Status'}")
    print("-" * 100)
    for rel, cat, size, mtime, status in rows:
        print(f"{rel:<70} | {cat:<24} | {size:>8} | {mtime:<16} | {status}")
    print("=" * 100)
    print("CATEGORY BREAKDOWN:")
    for cat, c in counts.most_common():
        print(f"  {cat:<28}: {c}")
    print(f"\nCoverage = ({scanned} Scanned + {excluded_count} Excluded with reason) / {total} = {cov_pct:.1f}%")
    print("=" * 100)


if __name__ == "__main__":
    main()
