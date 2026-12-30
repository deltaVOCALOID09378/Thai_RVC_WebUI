# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date        : 29/12/2569 BE (29 December 2026 CE)
# 2. File Name   : verify_project_health.py
# 3. Version     : v1.3
# 4. Target Path : tools/verify_project_health.py
# 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                  Original by DELTA SYNTH
# 6. Purpose     : ตรวจสอบสุขภาพโค้ดเบสทั้งโปรเจกต์แบบ Read-only (Python AST/Compile,
#                  Batch ASCII/CRLF/BOM, YAML/JSON/Notebook Parse, Merge Markers & Runtime) /
#                  Read-only whole-project health, syntax, config, and runtime verifier.
# ==============================================================================

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import pathlib
import py_compile
import re
import sys
import tempfile
import warnings
from typing import List, Tuple

warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

import yaml

SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "_snapshots",
    "runtime",
    "miniconda",
    "node_modules",
    ".tmp.drivedownload",
    ".tmp.driveupload",
    "assets",
    "logs",
    "Logs",
    "TEMP",
    "tmp_pip",
    "For OpenUtau VB Making",
    "All Documents",
    "Microsoft",
    "checkpoints",
    "pretrain",
    "raw_data",
    "Voicebanks_Ready",
    "OpenUtau_Export",
    "artifacts",
    "infer_out",
    "exported_singers",
    "data",
    "opt",
    "opt_rvc",
    "UTAU_Export",
    "Output",
    "Published",
    "Backup",
    "Backup File",
    "history",
}
ARCHIVE_SUBSTR = "AI_Agent_Commands_And_Archive"
CONFLICT_RE = re.compile(rb"^(<{7}\s|={7}\r?$|>{7}\s)", re.M)


def strip_jsonc_comments(text: str) -> str:
    """
    ลบคอมเมนต์ // และ /* */ ออกจากไฟล์ JSONC (เช่น .vscode/*.json) อย่างปลอดภัย
    Strip // and /* */ comments outside JSON string literals for JSONC validation.

    Args:
        text (str): Raw JSONC text content.
    Returns:
        str: Clean JSON string parseable by json.loads().
    Notes:
        Preserves "//" inside double-quoted strings (e.g., URLs).
    """
    pattern = re.compile(r'("(?:\\.|[^"\\])*")|//[^\r\n]*|/\*[\s\S]*?\*/')
    return pattern.sub(lambda m: m.group(1) or "", text)


def scan_workspace(root: pathlib.Path) -> Tuple[int, List[str]]:
    """
    สแกนไฟล์โค้ด สคริปต์ และคอนฟิกทั้งหมดในขอบเขตโปรเจกต์แบบ Read-only
    Perform a read-only static verification pass over Python, Batch, YAML, JSON, and Notebook files.

    Args:
        root (pathlib.Path): Project root directory.
    Returns:
        Tuple[int, List[str]]: Total scanned file count and list of detected error strings.
    Notes:
        Skips protected `runtime/` and archive backup folders from active failure gates.
    """
    errors: List[str] = []
    scanned = 0

    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in sorted(fns):
            p = pathlib.Path(dp) / fn
            rel = p.relative_to(root).as_posix()
            if rel.startswith("tools/reports/") or ARCHIVE_SUBSTR in rel:
                continue
            scanned += 1
            ext = p.suffix.lower()
            fsize = p.stat().st_size
            if fsize > 15_000_000 and ext not in {".py", ".bat", ".cmd", ".yaml", ".yml", ".json", ".ipynb"}:
                continue
            raw = p.read_bytes()

            if b"\x00" not in raw[:4096] and fsize <= 15_000_000:
                if CONFLICT_RE.search(raw):
                    errors.append(f"[MERGE-CONFLICT] {rel}")
            if ext == ".py":
                if raw.startswith(b"\xef\xbb\xbf"):
                    errors.append(f"[PY-BOM] {rel}")
                try:
                    src = raw.decode("utf-8")
                    ast.parse(src, filename=rel)
                except Exception as exc:
                    errors.append(f"[PY-SYNTAX] {rel}: {exc}")
                    continue
                fd, tmp_py = tempfile.mkstemp(suffix=".py")
                os.close(fd)
                try:
                    pathlib.Path(tmp_py).write_bytes(raw)
                    py_compile.compile(tmp_py, doraise=True)
                except Exception as exc:
                    errors.append(f"[PY-COMPILE] {rel}: {exc}")
                finally:
                    if os.path.exists(tmp_py):
                        os.remove(tmp_py)

            elif ext in {".bat", ".cmd"}:
                if ext == ".cmd":
                    errors.append(f"[BAT-EXT] {rel}: use .bat instead of .cmd")
                if raw.startswith(b"\xef\xbb\xbf"):
                    errors.append(f"[BAT-BOM] {rel}")
                if any(b > 127 for b in raw):
                    errors.append(f"[BAT-NON-ASCII] {rel}")
                for idx_b, b_val in enumerate(raw):
                    if b_val == 10 and (idx_b == 0 or raw[idx_b - 1] != 13):
                        errors.append(f"[BAT-LF-ONLY] {rel}: must use Windows CRLF line endings")
                        break

            elif ext in {".yaml", ".yml"}:
                try:
                    list(yaml.safe_load_all(raw.decode("utf-8-sig")))
                except Exception as exc:
                    errors.append(f"[YAML-ERR] {rel}: {exc}")

            elif ext in {".json", ".ipynb"}:
                try:
                    txt = raw.decode("utf-8-sig")
                    if rel.startswith(".vscode/"):
                        txt = strip_jsonc_comments(txt)
                    json.loads(txt)
                except Exception as exc:
                    errors.append(f"[JSON-ERR] {rel}: {exc}")

    return scanned, errors


def check_runtime_imports() -> List[str]:
    """
    ตรวจสอบการนำเข้าไลบรารีหลักใน runtime\\python.exe แบบ Read-only
    Verify core RVC & DiffSinger Python library imports without mutating runtime/.

    Returns:
        List[str]: List of missing or broken core modules.
    """
    core_mods = [
        "pkg_resources",
        "yaml",
        "omegaconf",
        "numpy",
        "numba",
        "librosa",
        "gradio",
        "av",
        "torch",
        "faiss",
        "fairseq",
        "soundfile",
        "httpx",
    ]
    missing: List[str] = []
    for mod_name in core_mods:
        try:
            if importlib.util.find_spec(mod_name) is None:
                missing.append(f"{mod_name}: MISSING")
            else:
                importlib.import_module(mod_name)
        except Exception as exc:
            missing.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    return missing


def main() -> int:
    """
    จุดเริ่มต้นหลักสำหรับรันการตรวจสอบความสมบูรณ์ของโปรเจกต์
    CLI entry point for whole-project health verification.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = pathlib.Path(__file__).resolve().parent.parent
    print(f"[INFO] Scanning project root: {root}")
    scanned, errors = scan_workspace(root)
    print(f"[INFO] Active files verified: {scanned} | Static errors: {len(errors)}")
    for err in errors:
        print(f"  ❌ {err}")

    missing = check_runtime_imports()
    print(f"[INFO] Core runtime imports checked | Import errors: {len(missing)}")
    for m in missing:
        print(f"  ⚠️ {m}")

    if not errors and not missing:
        print("[PASS] Zero syntax, batch, YAML/JSON, merge-conflict, or core import errors detected.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
