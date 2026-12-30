# -*- coding: utf-8 -*-
# ==============================================================================
# File: openutau_vb_maker.py
# Path: infer\modules\openutau_vb_maker.py
# Description: OpenUtau Voicebank Preparation & Separated Render/VB Packager
# Version: 1.2
# Made And Checked By DELTA SYNTH & Gemini AI
# Original by Patiphat Wongyai (Delta) & RVC Project
# ==============================================================================
# Date: 29/12/2569 BE (29 December 2026 CE)
# Changes:
#   - v1.0: Initial release supporting \For OpenUtau VB Making\A Voicebank File,
#           strict separation of Rendered Audio vs Voicebank Package, and
#           mandatory oto.ini carry-over on job start.
#   - v1.1: Resolve stale relocated project-root source paths in resolve_vb_source_dir()
#           via utils.resolve_relocated_path() when custom_path no longer exists on disk.
#   - v1.2: Properly handle Windows drive-relative paths (\For OpenUtau VB Making\...)
#           and preserve UNC network share paths without blocking or local hijacking.

from __future__ import annotations

import os
import shutil
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_VB_SOURCE_REL = os.path.join("For OpenUtau VB Making", "A Voicebank File")
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}
META_FILES = {"character.txt", "character.yaml", "prefix.map", "readme.txt", "icon.bmp", "icon.png"}


def resolve_vb_source_dir(project_root: str, custom_path: str = "") -> str:
    """คืนค่าพาธโฟลเดอร์ต้นทางของ OpenUtau VB (ค่าเริ่มต้น: <root>\\For OpenUtau VB Making\\A Voicebank File)"""
    cleaned = (custom_path or "").strip().strip('"').strip("'")
    if cleaned:
        if cleaned.startswith(("\\\\", "//")):
            return cleaned.rstrip("\\/") if len(cleaned) > 2 else cleaned
        drive, _ = os.path.splitdrive(cleaned)
        is_true_abs = (bool(drive) and os.path.isabs(cleaned)) if os.name == "nt" else os.path.isabs(cleaned)
        if is_true_abs:
            if not os.path.exists(cleaned):
                try:
                    from utils import resolve_relocated_path

                    healed = resolve_relocated_path(cleaned, project_root)
                    if healed:
                        return healed
                except Exception:
                    pass
            return cleaned
        return os.path.abspath(os.path.join(project_root, cleaned.lstrip("\\/")))
    return os.path.abspath(os.path.join(project_root, DEFAULT_VB_SOURCE_REL))


def scan_voicebank_source(source_dir: str) -> Dict[str, object]:
    """สแกนไฟล์เสียง, oto.ini และไฟล์เมทาดาต้าในโฟลเดอร์ต้นทาง"""
    if not source_dir or not os.path.isdir(source_dir):
        return {
            "exists": False,
            "wav_count": 0,
            "oto_files": [],
            "meta_files": [],
            "summary": f"❌ ไม่พบโฟลเดอร์ต้นทาง: {source_dir}",
        }

    wav_files: List[str] = []
    oto_files: List[str] = []
    meta_files: List[str] = []

    for root, _, files in os.walk(source_dir):
        for fname in sorted(files):
            full_path = os.path.join(root, fname)
            lower = fname.lower()
            ext = os.path.splitext(lower)[1]
            if ext in AUDIO_EXTS:
                wav_files.append(full_path)
            elif lower == "oto.ini":
                oto_files.append(full_path)
            elif lower in META_FILES:
                meta_files.append(full_path)

    summary = (
        f"📂 โฟลเดอร์ต้นทาง: {source_dir}\n"
        f"🎵 ไฟล์เสียงที่พบ: {len(wav_files)} ไฟล์\n"
        f"📄 ไฟล์ oto.ini ที่พบ: {len(oto_files)} ไฟล์\n"
        f"🧩 ไฟล์เมทาดาต้า (character/prefix/icon): {len(meta_files)} ไฟล์"
    )
    return {
        "exists": True,
        "wav_count": len(wav_files),
        "wav_files": wav_files,
        "oto_files": oto_files,
        "meta_files": meta_files,
        "summary": summary,
    }


def _copy_oto_files(
    source_roots: List[str],
    dest_dirs: List[str],
    log_cb: Callable[[str], None],
) -> int:
    """คัดลอก oto.ini จากจุดที่เรนเดอร์/ต้นทางไปยังปลายทางเสมอ"""
    copied = 0
    seen_targets = set()
    for src_root in source_roots:
        if not src_root or not os.path.isdir(src_root):
            continue
        for root, _, files in os.walk(src_root):
            for fname in files:
                if fname.lower() != "oto.ini":
                    continue
                src_oto = os.path.join(root, fname)
                rel_dir = os.path.relpath(root, src_root)
                for dest_base in dest_dirs:
                    target_dir = dest_base if rel_dir == "." else os.path.join(dest_base, rel_dir)
                    target_oto = os.path.join(target_dir, fname)
                    if target_oto in seen_targets:
                        continue
                    os.makedirs(target_dir, exist_ok=True)
                    shutil.copy2(src_oto, target_oto)
                    seen_targets.add(target_oto)
                    copied += 1
                    log_cb(f"📄 [OTO] คัดลอก oto.ini -> {target_oto}")
    return copied


def run_openutau_vb_pipeline(
    project_root: str,
    vb_name: str,
    source_dir: str,
    render_output_dir: str,
    vb_package_dir: str,
    render_callback: Optional[Callable[[str, str], Tuple[bool, str]]] = None,
    log_cb: Callable[[str], None] = print,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    เตรียมและสร้างคลังเสียง OpenUtau โดยแยก:
      1) render_output_dir : โฟลเดอร์เก็บไฟล์เสียงที่เรนเดอร์แยกต่างหาก
      2) vb_package_dir    : โฟลเดอร์ชุดคลังเสียง OpenUtau พร้อมใช้งาน (มี wav + oto.ini + metadata)
    """
    clean_name = (vb_name or "DELTA_OpenUtau_VB").strip()
    src_dir = resolve_vb_source_dir(project_root, source_dir)

    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ต้นทาง OpenUtau VB: {src_dir}")

    # แยกโฟลเดอร์เรนเดอร์และโฟลเดอร์ชุดคลังเสียงออกจากกันอย่างชัดเจน
    render_dir = os.path.abspath(
        render_output_dir.strip().strip('"')
        if render_output_dir and render_output_dir.strip()
        else os.path.join(project_root, "opt", "OpenUtau_Rendered_Audio", clean_name)
    )
    vb_dir = os.path.abspath(
        vb_package_dir.strip().strip('"')
        if vb_package_dir and vb_package_dir.strip()
        else os.path.join(project_root, "UTAU_Export", clean_name)
    )

    if os.path.normcase(render_dir) == os.path.normcase(vb_dir):
        vb_dir = os.path.join(vb_dir, f"{clean_name}_Voicebank")

    os.makedirs(render_dir, exist_ok=True)
    os.makedirs(vb_dir, exist_ok=True)

    log_cb(f"📂 [SOURCE] ต้นทาง: {src_dir}")
    log_cb(f"🎧 [RENDER DIR] โฟลเดอร์ไฟล์เสียงเรนเดอร์ (แยกเฉพาะเสียง): {render_dir}")
    log_cb(f"🎙️ [VB DIR] โฟลเดอร์ชุดคลังเสียง OpenUtau: {vb_dir}")

    # 1. นำไฟล์ oto.ini มาด้วยเสมอทันทีที่เริ่มงาน
    oto_copied = _copy_oto_files([src_dir, render_dir], [render_dir, vb_dir], log_cb)
    if oto_copied == 0:
        log_cb("⚠️ [OTO] ไม่พบไฟล์ oto.ini ในโฟลเดอร์ต้นทาง/เรนเดอร์ (ระบบยังดำเนินการต่อ)")

    # 2. ประมวลผล/เรนเดอร์ไฟล์เสียงทีละไฟล์ (รองรับ Smart Resume และ Cancel)
    scan_info = scan_voicebank_source(src_dir)
    wav_files: List[str] = scan_info.get("wav_files", [])
    total = len(wav_files)
    processed = 0

    for idx, wav_src in enumerate(wav_files, start=1):
        if cancel_event is not None and cancel_event.is_set():
            log_cb(f"🛑 [CANCELLED] หยุดการทำงานที่ไฟล์ {idx}/{total}")
            break

        rel_path = os.path.relpath(wav_src, src_dir)
        render_target = os.path.join(render_dir, rel_path)
        vb_target = os.path.join(vb_dir, rel_path)
        os.makedirs(os.path.dirname(render_target), exist_ok=True)
        os.makedirs(os.path.dirname(vb_target), exist_ok=True)

        if render_callback is not None:
            ok, msg = render_callback(wav_src, render_target)
            if not ok:
                log_cb(f"⚠️ [SKIP] เรนเดอร์ไม่สำเร็จ ({rel_path}): {msg}")
                continue
        else:
            if not os.path.isfile(render_target):
                shutil.copy2(wav_src, render_target)

        # คัดลอกไฟล์เสียงที่เรนเดอร์แล้วเข้าสู่ชุดคลังเสียง OpenUtau
        shutil.copy2(render_target, vb_target)
        processed += 1
        if idx % 10 == 0 or idx == total:
            log_cb(f"⏳ [PROGRESS] ดำเนินการแล้ว {idx}/{total} ไฟล์ ({int(idx * 100 / max(1, total))}%)")

    # 3. คัดลอกไฟล์เมทาดาต้า (character.txt, character.yaml, prefix.map, icon) เข้าสู่ชุดคลังเสียง
    for meta_src in scan_info.get("meta_files", []):
        rel_meta = os.path.relpath(meta_src, src_dir)
        meta_dst = os.path.join(vb_dir, rel_meta)
        os.makedirs(os.path.dirname(meta_dst), exist_ok=True)
        shutil.copy2(meta_src, meta_dst)

    # สร้าง character.txt พื้นฐานหากยังไม่มี เพื่อให้ OpenUtau เปิดคลังเสียงได้ทันที
    char_txt = os.path.join(vb_dir, "character.txt")
    if not os.path.isfile(char_txt):
        with open(char_txt, "w", encoding="utf-8") as f:
            f.write(f"name={clean_name}\nauthor=DELTA SYNTH\n")
        log_cb(f"📝 [META] สร้างไฟล์ character.txt อัตโนมัติที่ {char_txt}")

    # ตรวจสอบซ้ำว่า oto.ini ถูกนำมาจากจุดที่เรนเดอร์เข้าสู่ชุดคลังเสียงครบถ้วนแล้ว
    _copy_oto_files([render_dir, src_dir], [vb_dir], log_cb)

    log_cb(f"🎉 [COMPLETE] สร้างชุดคลังเสียง '{clean_name}' สำเร็จ ({processed}/{total} ไฟล์)")
    return {
        "vb_name": clean_name,
        "render_dir": render_dir,
        "vb_dir": vb_dir,
        "processed": processed,
        "total": total,
        "oto_copied": oto_copied,
    }