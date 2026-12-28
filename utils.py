# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 28/12/2569 BE (28 December 2026 CE)
# 2. File     : utils.py
# 3. Version  : 3.6 (Unified WebUI Console Notification Hub, Strict CMD Isolation & Thai RVC Core Helpers)
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by Patiphat Wongyai (Delta) & RVC-Project
# 5. Location : utils.py (Project Root Directory)
# 6. Changes  :
#    - [v2.6] PoliteLogger, Native Browse Dialogs, Auto-Index, Safe HuBERT Loader
#    - [v3.0] อัปเกรดระบบแจ้งเตือนกลางเต็มรูปแบบพร้อม Offending Code Snippet และแยกช่องทาง Render/Train
#    - [v3.1] แก้บั๊ก match_common_diagnostic() จับคู่คำว่า "inf" ในพาธ "infer/" จนพ่นข้อความ NaN/Inf หลอก
#             โดยใช้ Word-Boundary Regex และวิเคราะห์สาเหตุเฉพาะสถานะ WARNING/ERROR/FATAL หรือมี Exception
#    - [v3.3] เพิ่ม PoliteLogger.render_start(), input_error(), queue_status(), และ model_status_banner()
#             พร้อมแถบแบ่งเส้น 84 ขีด อิโมจิตามหน้าที่ และข้อความสุภาพตามแบบ DELTA SYNTH
#    - [v3.4] ปิด Tkinter root ใน finally เพื่อกันหน้าต่างค้างใน browse_file/browse_folder,
#             เปลี่ยน find_available_port() มาใช้ socket.bind() แทน connect_ex() ที่ช้า/คลาดเคลื่อนบน Windows,
#             และปรับ stack_skip=1 ใน extract_offending_code_context() ให้จับบรรทัดผู้เรียกแม่นยำทุกช่องทาง
#    - [v3.5] ปรับ get_index_path_from_model() ให้สแกนเฉพาะ assets/indices/ ตามมาตรฐาน AGENTS.md §21
#             (ยกเลิกการสแกนโฟลเดอร์ logs/)
#    - [v3.6] เพิ่มสถานะ STEP ([STP]) และ PoliteLogger.web_event() สำหรับกล่องดำหน้าเว็บครบทุกขั้นตอน,
#             จำกัดการแสดงผล CMD ให้เน้นเฉพาะผลการเทรนโมเดลทุกขั้นตอนและสถานะภาพรวมระบบหน้าเว็บเท่านั้น
# ==============================================================================

from __future__ import annotations

import gc
import inspect
import linecache
import logging
import os
import re
import socket
import sys
import threading
import traceback
from collections import deque
from contextlib import suppress
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:
    torch = None

# บังคับใช้ UTF-8 Without BOM บน Windows Console
if sys.platform == "win32":
    with suppress(Exception):
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SKIP_INDEX_SCAN_DIRS = {
    "0_gt_wavs",
    "1_16k_wavs",
    "2a_f0",
    "2b-f0nsf",
    "3_feature256",
    "3_feature768",
    "mute",
    "__pycache__",
    ".git",
    "eval",
}

logger = logging.getLogger("DELTA_SYNTH")
logger.propagate = False
if not logger.handlers:
    logger.addHandler(logging.NullHandler())

# ==============================================================================
# 1. แคตตาล็อกสถานะและข้อผิดพลาดที่พบบ่อย (Comprehensive Status & Diagnostic Catalog)
# ==============================================================================
STATUS_BADGES: Dict[str, Tuple[str, str]] = {
    "STEP": ("[STP]", "🔄"),
    "SUCCESS": ("[OK ]", "✅"),
    "INFO": ("[INF]", "ℹ️"),
    "PROGRESS": ("[PRG]", "⏳"),
    "WARNING": ("[WRN]", "⚠️"),
    "ERROR": ("[ERR]", "❌"),
    "FATAL": ("[FTL]", "🛑"),
    "MODEL_SELECT": ("[MODEL]", "🎙️"),
    "RENDER_START": ("[RND]", "🎵"),
    "RENDER_DONE": ("[RND-OK]", "✅"),
    "RENDER_SKIP": ("[SKIP]", "⏭️"),
    "TRAIN_START": ("[TRN]", "🚀"),
    "TRAIN_STAGE": ("[TRN-STG]", "⚙️"),
    "TRAIN_DONE": ("[TRN-OK]", "🏆"),
    "CANCELLED": ("[STOP]", "⏹️"),
}

COMMON_ERROR_SIGNATURES: List[Tuple[Tuple[str, ...], str, str]] = [
    (
        (r"out of memory", r"cuda out of memory", r"cublas_status_alloc_failed"),
        "หน่วยความจำการ์ดจอ (VRAM) ไม่เพียงพอ",
        "ลด Batch Size ลง (เช่น เหลือ 2-4), ปิดแคชข้อมูลลง VRAM หรือกดปุ่มคืนค่า VRAM แล้วลองใหม่",
    ),
    (
        (r"no such file or directory", r"filenotfounderror", r"cannot find the path", r"not found"),
        "ไม่พบไฟล์หรือโฟลเดอร์ปลายทางที่ระบุ",
        "ตรวจสอบพาธไฟล์เสียง (.wav), โมเดล (.pth/.index), hubert_base.pt หรือ rmvpe.pt และลบเครื่องหมายคำพูดเกินออก",
    ),
    (
        (r"\bpyav\b", r"\bffmpeg\b", r"averror", r"invalid data found when processing input"),
        "ไม่สามารถถอดรหัสไฟล์เสียงด้วย PyAV/FFmpeg ได้",
        "ตรวจสอบว่าไฟล์เสียงไม่เสียหาย ไม่ใช่ไฟล์ว่าง และมี ffmpeg.exe อยู่ในโฟลเดอร์หลักของโปรเจกต์",
    ),
    (
        (r"\bdirectml\b", r"privateuseone"),
        "อุปกรณ์ DirectML / การ์ดจอเสริมไม่พร้อมใช้งาน",
        "ระบบจะสลับไปใช้ CPU FP32 อัตโนมัติ หรือตรวจสอบไดรเวอร์การ์ดจอ AMD/Intel ให้เป็นรุ่นล่าสุด",
    ),
    (
        (r"weights_only", r"unsupported global", r"fairseq\.data\.dictionary\.dictionary"),
        "ข้อจำกัดความปลอดภัย PyTorch 2.6+ ขณะโหลดโมเดล Fairseq/RVC",
        "ระบบต้องเรียก torch.serialization.add_safe_globals([Dictionary]) หรือใช้ weights_only=False",
    ),
    (
        (r"modulenotfounderror", r"importerror", r"no module named", r"pkg_resources"),
        "ขาดไลบรารีหรือเรียกผิด Python Runtime",
        "รันผ่าน runtime\\python.exe เสมอ หรือเปิด Install-File.bat เพื่อซ่อมแซมแพ็กเกจ (setuptools==69.5.1, numpy<2)",
    ),
    (
        (r"permissionerror", r"errno 13", r"access is denied"),
        "ไม่มีสิทธิ์เข้าถึงไฟล์ หรือส่งพาธโฟลเดอร์แทนพาธไฟล์",
        "ตรวจสอบว่าไม่ได้เปิดไฟล์ค้างไว้ในโปรแกรมอื่น และตรวจสอบว่าไม่ได้ใส่พาธโฟลเดอร์ในช่องที่ต้องการไฟล์",
    ),
    (
        (r"address already in use", r"winerror 10048"),
        "พอร์ตเครือข่าย (9378 / 20320 / 9379) ถูกใช้งานอยู่แล้ว",
        "ปิดหน้าต่างเซิร์ฟเวอร์เดิมที่ค้างอยู่ หรือปล่อยให้ระบบ Auto-Port เลือกพอร์ตว่างให้อัตโนมัติ",
    ),
    (
        (r"\bfaiss\b", r"reconstruct_n"),
        "ไฟล์ดัชนี (.index) ไม่ตรงกับเวอร์ชันโมเดล (v1/v2) หรือไฟล์เสียหาย",
        "เลือกไฟล์ .index ที่สร้างจากโมเดลเดียวกัน หรือตั้ง Index Rate เป็น 0 ชั่วคราวเพื่อทดสอบ",
    ),
    (
        (r"\bnan\b", r"\binf\b", r"zero division", r"zerodivisionerror"),
        "พบค่าตัวเลขผิดปกติ (NaN/Inf หรือหารด้วยศูนย์) ระหว่างประมวลผลเสียง",
        "ตรวจสอบว่าไฟล์เสียงต้นฉบับไม่เงียบสนิททั้งไฟล์ และลองปรับลดระดับเสียงหรือเปิด Studio Vocal Clean",
    ),
]


def match_common_diagnostic(error_text: str) -> Tuple[str, str]:
    """จับคู่อาการผิดพลาดที่พบบ่อยด้วย Word-Boundary Regex เพื่อป้องกันการจับคู่ผิดพลาด"""
    low = (error_text or "").lower()
    if not low:
        return "", ""
    for patterns, cause_th, action_th in COMMON_ERROR_SIGNATURES:
        if any(re.search(pat, low) for pat in patterns):
            return cause_th, action_th
    return "", ""


def extract_offending_code_context(
    exc: Optional[BaseException] = None,
    tb: Any = None,
    stack_skip: int = 1,
    radius: int = 1,
) -> Dict[str, Any]:
    """
    ดึงข้อมูลตำแหน่งไฟล์, ชื่อฟังก์ชัน, เลขบรรทัด และ 'โค้ดเจ้าปัญหา' (Offending Code Snippet)
    รองรับทั้งกรณีเกิด Exception จริง และกรณีแจ้งเตือนสถานะจากบรรทัดโค้ดปัจจุบัน
    """
    filename = ""
    lineno = 0
    func_name = ""

    target_tb = tb or (exc.__traceback__ if exc is not None else None)
    if target_tb is not None:
        frames = traceback.extract_tb(target_tb)
        if frames:
            chosen = frames[-1]
            for fr in reversed(frames):
                f_low = (fr.filename or "").lower()
                if "site-packages" not in f_low and "lib\\runpy" not in f_low:
                    chosen = fr
                    break
            filename = chosen.filename
            lineno = chosen.lineno or 0
            func_name = chosen.name or ""
    else:
        try:
            stack = inspect.stack()
            idx = min(stack_skip, len(stack) - 1)
            this_file = os.path.abspath(__file__)
            for fr in stack[idx:]:
                if os.path.abspath(fr.filename) != this_file:
                    filename = fr.filename
                    lineno = fr.lineno
                    func_name = fr.function
                    break
        except Exception:
            pass

    snippet_lines: List[str] = []
    if filename and lineno > 0:
        linecache.checkcache(filename)
        start_ln = max(1, lineno - radius)
        end_ln = lineno + radius
        for ln in range(start_ln, end_ln + 1):
            raw = linecache.getline(filename, ln)
            if raw:
                marker = ">>>" if ln == lineno else "   "
                snippet_lines.append(f"{marker} {ln:4d} | {raw.rstrip()}")

    rel_file = filename
    with suppress(Exception):
        if filename:
            rel_file = os.path.relpath(filename, os.getcwd())

    return {
        "file": rel_file or "<unknown>",
        "line": lineno,
        "func": func_name or "<module>",
        "snippet": "\n".join(snippet_lines),
    }


def format_error_diagnostic(
    msg: str = "",
    exc: Optional[BaseException] = None,
    context: str = "Execution",
    tb: Any = None,
    include_code: bool = True,
) -> str:
    """สร้างข้อความแจ้งเตือนข้อผิดพลาดแบบครบถ้วน พร้อมโค้ดเจ้าปัญหา สาเหตุ และแนวทางแก้ไข"""
    ts = datetime.now().strftime("%H:%M:%S")
    exc_type = type(exc).__name__ if exc is not None else "Notice"
    exc_detail = str(exc).strip() if exc is not None else ""
    combined_err = f"{msg} {exc_type}: {exc_detail}".strip()
    cause_th, action_th = match_common_diagnostic(combined_err)

    lines = [f"[{ts}] [ERR] ❌ [{context}] {msg or exc_type}"]
    if exc is not None:
        lines.append(f"• รายละเอียด (Exception): {exc_type}: {exc_detail}")
    if include_code:
        code_ctx = extract_offending_code_context(exc=exc, tb=tb, stack_skip=1)
        if code_ctx["line"] > 0:
            lines.append(
                f"• ตำแหน่งโค้ด (Location): {code_ctx['file']}:{code_ctx['line']} in {code_ctx['func']}()"
            )
            if code_ctx["snippet"]:
                lines.append("• โค้ดเจ้าปัญหา (Offending Code):")
                lines.append(code_ctx["snippet"])
    if cause_th:
        lines.append(f"• สาเหตุที่วิเคราะห์ได้ (Cause): {cause_th}")
    if action_th:
        lines.append(f"• แนวทางแก้ไข (Suggested Fix): {action_th}")
    return "\n".join(lines)


class PoliteLogger:
    """
    ศูนย์กลางการแจ้งเตือน DELTA SYNTH (v3.4):
    - ช่องทาง Render (render_event): คืนข้อความสำหรับกล่องข้อความบนเว็บเท่านั้น (ไม่สแปม CMD)
    - ช่องทางเลือกโมเดล/ดัชนี (cmd_model_select): พิมพ์แจ้งเตือนบน CMD ตามกฎเหล็ก
    - ช่องทาง Training (train_event): แสดงผลเต็มระบบทั้งบน CMD และกล่องข้อความบนเว็บพร้อมกัน
    """

    _history: deque = deque(maxlen=300)
    _lock = threading.Lock()

    @classmethod
    def _emit_cmd(cls, text: str) -> None:
        try:
            print(text, flush=True)
        except Exception:
            with suppress(Exception):
                sys.stdout.write(text + "\n")
                sys.stdout.flush()

    @classmethod
    def _record(cls, text: str) -> None:
        with cls._lock:
            cls._history.appendleft(text)

    @classmethod
    def format_event(
        cls,
        status: str,
        msg_th: str,
        msg_en: str = "",
        context: str = "System",
        exc: Optional[BaseException] = None,
        include_code: bool = False,
        cause: str = "",
        action: str = "",
    ) -> str:
        key = (status or "INFO").upper().strip()
        tag, icon = STATUS_BADGES.get(key, ("[INF]", "🔔"))
        ts = datetime.now().strftime("%H:%M:%S")
        header = f"[{ts}] {tag} {icon} [{context}] {msg_th}"
        if msg_en:
            header += f" ({msg_en})"

        parts = [header]
        if exc is not None:
            parts.append(f"• ข้อผิดพลาด (Exception): {type(exc).__name__}: {exc}")

        is_problem = exc is not None or key in ("WARNING", "ERROR", "FATAL")
        if include_code or exc is not None or key in ("ERROR", "FATAL"):
            code_ctx = extract_offending_code_context(exc=exc, stack_skip=1)
            if code_ctx["line"] > 0:
                parts.append(
                    f"• ตำแหน่งไฟล์ (Source): {code_ctx['file']}:{code_ctx['line']} -> {code_ctx['func']}()"
                )
                if code_ctx["snippet"]:
                    parts.append("• โค้ดเจ้าปัญหา (Offending Code):")
                    parts.append(code_ctx["snippet"])

        auto_cause, auto_action = ("", "")
        if is_problem:
            auto_cause, auto_action = match_common_diagnostic(f"{msg_th} {msg_en} {exc or ''}")
        final_cause = cause or auto_cause
        final_action = action or auto_action
        if final_cause:
            parts.append(f"• สาเหตุ (Cause): {final_cause}")
        if final_action:
            parts.append(f"• วิธีแก้ไข (Action): {final_action}")

        full_text = "\n".join(parts)
        cls._record(full_text)
        return full_text

    # --- ช่องทางเฉพาะ: Render (WebUI Textbox ONLY — ห้ามสแปม CMD) ---
    @classmethod
    def render_event(
        cls,
        status: str,
        msg_th: str,
        msg_en: str = "",
        context: str = "Render",
        exc: Optional[BaseException] = None,
        include_code: bool = False,
        cause: str = "",
        action: str = "",
    ) -> str:
        """จัดรูปแบบการแจ้งเตือนการเรนเดอร์เพื่อแสดงผลลงบนกล่องข้อความบนเว็บเท่านั้น"""
        return cls.format_event(
            status=status,
            msg_th=msg_th,
            msg_en=msg_en,
            context=context,
            exc=exc,
            include_code=include_code or (exc is not None),
            cause=cause,
            action=action,
        )

    # --- ช่องทางเฉพาะ: WebUI Black Console (ทุกแท็บ/ทุกขั้นตอน — ห้ามสแปม CMD) ---
    @classmethod
    def web_event(
        cls,
        status: str,
        msg_th: str,
        msg_en: str = "",
        context: str = "WebUI",
        exc: Optional[BaseException] = None,
        include_code: bool = False,
        cause: str = "",
        action: str = "",
        step: str = "",
    ) -> str:
        """จัดรูปแบบสถานะและปัญหาครบทุกขั้นตอนสำหรับกล่องดำแจ้งเตือนบนหน้าเว็บเท่านั้น (ไม่พิมพ์ออก CMD)"""
        full_ctx = f"{context} | {step}" if step else context
        return cls.format_event(
            status=status,
            msg_th=msg_th,
            msg_en=msg_en,
            context=full_ctx,
            exc=exc,
            include_code=include_code or (exc is not None),
            cause=cause,
            action=action,
        )

    # --- ช่องทางเฉพาะ: Model & Index Selection (แสดงบนกล่องดำหน้าเว็บ ไม่สแปม CMD) ---
    @classmethod
    def cmd_model_select(
        cls,
        msg_th: str,
        msg_en: str = "",
        exc: Optional[BaseException] = None,
        to_cmd: bool = False,
    ) -> str:
        """แจ้งเตือนการเลือกโมเดล (.pth) และไฟล์ดัชนี (.index) ลงกล่องดำหน้าเว็บ (CMD สงวนเฉพาะเทรน+ระบบหลัก)"""
        status = "ERROR" if exc is not None else "MODEL_SELECT"
        text = cls.format_event(
            status=status,
            msg_th=msg_th,
            msg_en=msg_en,
            context="ModelSelect",
            exc=exc,
            include_code=exc is not None,
        )
        if to_cmd:
            cls._emit_cmd(text)
        return text

    # --- ช่องทางเฉพาะ: Training (แสดงผลเต็มระบบทั้งบน CMD และกล่องข้อความบนเว็บพร้อมกัน) ---
    @classmethod
    def train_event(
        cls,
        status: str,
        msg_th: str,
        msg_en: str = "",
        context: str = "Training",
        exc: Optional[BaseException] = None,
        include_code: bool = False,
        cause: str = "",
        action: str = "",
    ) -> str:
        """แจ้งเตือนการเทรนโมเดลแบบเต็มระบบ ออกทั้งหน้าต่าง CMD และกล่องข้อความบนเว็บพร้อมกัน"""
        text = cls.format_event(
            status=status,
            msg_th=msg_th,
            msg_en=msg_en,
            context=context,
            exc=exc,
            include_code=include_code or (exc is not None),
            cause=cause,
            action=action,
        )
        cls._emit_cmd(text)
        return text

    # --- Backward-Compatible Methods (ใช้โดย pipeline.py และโมดูลเดิม) ---
    @classmethod
    def info(cls, th: str, en: str = "", to_cmd: bool = False) -> str:
        text = cls.format_event("INFO", th, en, context="System")
        if to_cmd:
            cls._emit_cmd(text)
        return text

    @classmethod
    def success(cls, th: str, en: str = "", to_cmd: bool = False) -> str:
        text = cls.format_event("SUCCESS", th, en, context="System")
        if to_cmd:
            cls._emit_cmd(text)
        return text

    @classmethod
    def warning(cls, th: str, en: str = "", exc: Optional[BaseException] = None, to_cmd: bool = False) -> str:
        text = cls.format_event("WARNING", th, en, context="System", exc=exc, include_code=exc is not None)
        if to_cmd:
            cls._emit_cmd(text)
        return text

    @classmethod
    def error(cls, th: str, en: str = "", exc: Optional[BaseException] = None, to_cmd: bool = False) -> str:
        text = cls.format_event("ERROR", th, en, context="System", exc=exc, include_code=True)
        if to_cmd:
            cls._emit_cmd(text)
        return text

    @classmethod
    def system(cls, th: str, en: str = "", to_cmd: bool = True) -> str:
        text = cls.format_event("INFO", th, en, context="System")
        if to_cmd:
            cls._emit_cmd(text)
        return text

    @classmethod
    def get_recent_history(cls, limit: int = 30) -> str:
        with cls._lock:
            items = list(cls._history)[:limit]
        return "\n".join(items) if items else "[INF] ยังไม่มีประวัติการแจ้งเตือนในเซสชันนี้"

    LINE_SEP = "-" * 84

    @classmethod
    def render_start(cls) -> str:
        """แจ้งเตือนเริ่มต้นการเรนเดอร์"""
        return f"{cls.LINE_SEP}\n🎵 ระบบ กำลังทำรายการสักครู่...ค่ะ\n{cls.LINE_SEP}"

    @classmethod
    def input_error(cls, kind: str, target: str = "", reason: str = "") -> str:
        """แจ้งเตือนข้อผิดพลาดการกรอกข้อมูลที่พบบ่อยด้วยรูปแบบสุภาพและแถบแบ่งเส้น"""
        templates = {
            "invalid_file": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ระบุที่อยู่ไฟล์ของ {target} ไม่ถูกต้องนะคะ กรุณาระบุใหม่อีกครั้งค่ะ!!!",
            "invalid_index": "⚠️ ขอโทษค่ะ...ผู้ใช้งาน ระบุที่อยู่ไฟล์ดัชนี ไม่ถูกต้องนะคะ กรุณาระบุใหม่อีกครั้งค่ะ!!!",
            "invalid_value": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ระบุค่า {target} ไม่ถูกต้องนะคะ กรุณาระบุใหม่ อีกครั้งค่ะ!!!",
            "missing_value": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ไม่ได้ระบุค่า {target} นะคะ กรุณาระบุใหม่ อีกครั้งค่ะ!!!",
            "missing_file": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ไม่ได้ระบุที่อยู่ไฟล์ของ {target} นะคะ กรุณาระบุใหม่ อีกครั้งค่ะ!!!",
            "missing_input": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ไม่ได้ระบุที่อยู่ไฟล์นำเข้า {target} นะคะ กรุณาระบุใหม่ อีกครั้งค่ะ!!!",
            "invalid_input_reason": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ระบุที่อยู่ไฟล์นำเข้า ไม่ถูกต้อง เนื่องจาก {reason} นะคะ กรุณาระบุใหม่ อีกครั้งค่ะ!!!",
            "missing_output": f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ไม่ได้ระบุที่อยู่ไฟล์ส่งออก {target} นะคะ กรุณาระบุใหม่ อีกครั้งค่ะ!!!",
        }
        msg = templates.get(
            kind,
            f"⚠️ ขอโทษค่ะ...ผู้ใช้งาน ระบุข้อมูล {target} ไม่ถูกต้องนะคะ กรุณาระบุใหม่อีกครั้งค่ะ!!!",
        )
        return f"{cls.LINE_SEP}\n{msg}\n{cls.LINE_SEP}"

    @classmethod
    def queue_status(cls, state: str) -> str:
        """แจ้งเตือนสถานะคิวและการยกเลิกคิว"""
        mapping = {
            "working": "⏳ ระบบ!!!...กำลังทำงานอยู่...",
            "cancelling": "🛑 ระบบ!!!...กำลังยกเลิกรายการในตอนนี้",
            "cancelled": "✅ ระบบ!!!...ได้ยกเลิกคิว ดังกล่าว ให้เรียบร้อยแล้ว ค่ะ!!",
        }
        msg = mapping.get(state, "⏳ ระบบ!!!...กำลังทำงานอยู่...")
        return f"{cls.LINE_SEP}\n{msg}\n{cls.LINE_SEP}"

    @classmethod
    def model_status_banner(
        cls,
        model_name: str,
        version: str = "v2",
        index_path: str = "",
        status: str = "พร้อมใช้งาน",
        to_cmd: bool = False,
    ) -> str:
        """แสดงแถบสถานะการใช้งานโมเดลในขณะนั้น พร้อมชื่อไฟล์ Index (หากไม่มีแสดง 'ไม่มีไฟล์')"""
        idx_display = (
            os.path.basename(index_path)
            if index_path and str(index_path).strip()
            else "ไม่มีไฟล์"
        )
        banner = (
            f"{cls.LINE_SEP}\n"
            f'🎙️ ขณะนี้ระบบ... กำลังเลือกใช้ "โมเดลชื่อ {model_name}" , เวอร์ชั่น: {version} , '
            f"ไฟล์ Index: {idx_display} | สถานะการใช้งาน: {status}\n"
            f"{cls.LINE_SEP}"
        )
        if to_cmd:
            cls._emit_cmd(banner)
        return banner


# ==============================================================================
# 2. Helper Utilities สำหรับ Thai RVC (กู้คืนครบทุกฟังก์ชันหลัก)
# ==============================================================================
def clear_vram_safe() -> None:
    gc.collect()
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
        with suppress(Exception):
            torch.cuda.empty_cache()


def format_time_delta(seconds: float) -> str:
    mins, secs = divmod(int(max(0.0, float(seconds or 0.0))), 60)
    return f"{mins:02d}:{secs:02d}"


def clean_stem(filepath: str) -> str:
    name = os.path.basename(str(filepath or ""))
    compound_exts = [
        ".wav.npy", ".flac.npy", ".mp3.npy", ".ogg.npy", ".m4a.npy",
        ".npy", ".wav", ".flac", ".mp3", ".ogg", ".m4a",
    ]
    for ext in compound_exts:
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
            break
    while name.lower().endswith((".wav", ".flac", ".mp3", ".ogg", ".m4a")):
        name = os.path.splitext(name)[0]
    return name


def sanitize_output_stem(filename: str, target_format: str = "wav") -> str:
    return clean_stem(filename)


def browse_file(
    current_path: str = "",
    file_types: Optional[List[Tuple[str, str]]] = None,
    initial_root: str = "",
) -> str:
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        types = file_types or [
            ("Audio / All Files", "*.wav *.flac *.mp3 *.m4a *.ogg"),
            ("All Files", "*.*"),
        ]
        clean_p = str(current_path or "").strip().strip('"')
        fallback_dir = initial_root or os.getcwd()
        if clean_p and os.path.isfile(clean_p):
            init_dir = os.path.dirname(clean_p)
        elif clean_p and os.path.isdir(clean_p):
            init_dir = clean_p
        else:
            init_dir = fallback_dir
        selected = filedialog.askopenfilename(
            parent=root,
            title="เลือกไฟล์ (Select File)",
            initialdir=init_dir,
            filetypes=types,
        )
        if selected:
            return os.path.normpath(selected).replace("\\", "/")
    except Exception:
        pass
    finally:
        if root is not None:
            with suppress(Exception):
                root.destroy()
    return current_path


def browse_folder(current_path: str = "", initial_root: str = "") -> str:
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        clean_p = str(current_path or "").strip().strip('"')
        fallback_dir = initial_root or os.getcwd()
        init_dir = clean_p if (clean_p and os.path.isdir(clean_p)) else fallback_dir
        selected = filedialog.askdirectory(
            parent=root,
            title="เลือกโฟลเดอร์ (Select Folder)",
            initialdir=init_dir,
        )
        if selected:
            return os.path.normpath(selected).replace("\\", "/")
    except Exception:
        pass
    finally:
        if root is not None:
            with suppress(Exception):
                root.destroy()
    return current_path


def get_index_path_from_model(sid: str) -> str:
    model_stem = os.path.splitext(os.path.basename(str(sid or "")))[0]
    experiment_name = re.sub(r"_e\d+_s\d+$", "", model_stem, flags=re.IGNORECASE)
    if not experiment_name:
        return ""

    candidates = []
    cwd = os.getcwd()
    default_indices = os.path.join(cwd, "assets", "indices")
    logs_root_norm = os.path.normcase(os.path.abspath(os.path.join(cwd, "logs")))
    outside_root = (os.getenv("outside_index_root") or "").strip()
    env_index_root = (os.getenv("index_root") or "").strip()
    # AGENTS.md §21: สแกนไฟล์ดัชนี .index เฉพาะใน assets/indices/ เท่านั้น (ยกเลิกการสแกน logs/ และโฟลเดอร์ย่อย)
    roots: List[str] = []
    for r in (outside_root, env_index_root, default_indices):
        if not r or not os.path.isdir(r):
            continue
        abs_r = os.path.abspath(r)
        abs_r_norm = os.path.normcase(abs_r)
        if abs_r_norm == logs_root_norm or abs_r_norm.startswith(logs_root_norm + os.sep):
            continue
        if abs_r not in roots:
            roots.append(abs_r)

    if not roots:
        return ""

    primary_root = roots[0]
    lower_experiment = experiment_name.lower()
    lower_model_stem = model_stem.lower()

    for index_root in roots:
        for root, dirs, files in os.walk(index_root, topdown=True):
            dirs[:] = [d for d in dirs if d not in SKIP_INDEX_SCAN_DIRS]
            for name in files:
                if not name.lower().endswith(".index") or "trained" in name.lower():
                    continue
                index_stem = os.path.splitext(name)[0]
                lower_index = index_stem.lower()
                standard_match = (
                    lower_index.startswith(lower_experiment + "_added_")
                    or ("_" + lower_experiment + "_v1") in lower_index
                    or ("_" + lower_experiment + "_v2") in lower_index
                    or lower_index.endswith("_" + lower_experiment)
                    or (lower_experiment in lower_index)
                )
                exact_model_match = lower_model_stem in lower_index
                if standard_match or exact_model_match:
                    path = os.path.normpath(os.path.abspath(os.path.join(root, name))).replace("\\", "/")
                    try:
                        mtime = os.path.getmtime(path)
                    except OSError:
                        mtime = 0.0
                    score = (
                        0 if exact_model_match else (1 if standard_match else 2),
                        0 if os.path.abspath(index_root) == primary_root else 1,
                        -mtime,
                        path.lower(),
                    )
                    candidates.append((score, path))

    return min(candidates, default=(None, ""), key=lambda item: item[0])[1]


def find_available_port(preferred_port: int = 9378, max_tries: int = 20) -> int:
    for offset in range(max_tries):
        port = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred_port
