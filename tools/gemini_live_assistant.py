# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date        : 28/12/2569 BE (28 December 2026 CE)
# 2. File Name   : gemini_live_assistant.py
# 3. Version     : 1.2.0 (DELTA SYNTH Conversational AI + Studio Action Dispatcher)
# 4. Target Path : tools/gemini_live_assistant.py
# 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                  Original by Patiphat Wongyai (Delta)
# 6. Purpose     : ศูนย์กลางผู้ช่วย AI ประจำสตูดิโอ DELTA SYNTH (Gemini Live/Text + OpenRouter
#                  + Offline Thai Action Router) รองรับบทสนทนาต่อเนื่อง (Multi-turn Memory)
#                  และสั่งงานระบบจริงผ่าน StaffHub อย่างปลอดภัย
# ==============================================================================
# Changes:
#   - [v1.0.0] สร้างโมดูลเชื่อมต่อ Gemini Live API รุ่นล่าสุดผ่าน google-genai >= 2.3.0
#              รองรับ gemini-3.8-live, gemini-3.8-live-extended-thinking,
#              gemini-3.5-transcribe-live และ gemini-3.5-live-translate-preview
#   - [v1.1.0] เพิ่ม OpenRouterStudioHelper และ UnifiedStudioAIHub สลับสำรองอัตโนมัติ
#   - [v1.2.0] จูนระบบให้คุยได้รู้เรื่องและตอบสนองการทำงานได้จริง:
#              1) เพิ่ม Multi-turn Conversation Memory (Sliding Window 20 รอบ / 40 ข้อความ)
#              2) เพิ่ม StudioActionDispatcher สั่งงานสตูดิโอจริงอย่างปลอดภัย (สถานะระบบ,
#                 รายชื่อโมเดล/ดัชนี §21, ตรวจ Error/วินิจฉัย, คืน VRAM, ล้างงานที่จบแล้ว,
#                 ล้างแจ้งเตือน, เปิด/ปิด DiffSinger :20320, Hot-Reload UI, แนะนำพรีเซ็ต)
#              3) เพิ่ม Offline Thai Smart Fallback ทำงานได้ทันทีแม้ยังไม่ได้ตั้ง API Key
#              4) Inject บริบทสถานะสตูดิโอล่าสุดเข้า System Prompt ทุกเทิร์น
#              5) รองรับ retry 1 ครั้งสำหรับ HTTP 429/5xx, multi-block content ใน OpenRouter,
#                 และ non_blocking_tools + on_tool_call ใน GeminiLiveStudioBridge

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple
import wave

__all__ = [
    "INPUT_SAMPLE_RATE",
    "OUTPUT_SAMPLE_RATE",
    "INPUT_AUDIO_MIME",
    "MODEL_LIVE_VOICE",
    "MODEL_LIVE_THINKING",
    "MODEL_LIVE_TRANSCRIBE",
    "MODEL_LIVE_TRANSLATE",
    "MODEL_GEMINI_TEXT_DEFAULT",
    "OPENROUTER_API_BASE",
    "OPENROUTER_MODEL_DEFAULT",
    "DEFAULT_STUDIO_INSTRUCTION",
    "resolve_api_key",
    "resolve_openrouter_api_key",
    "read_wav_pcm16_chunks",
    "save_pcm24k_wav",
    "GeminiLiveStudioBridge",
    "OpenRouterStudioHelper",
    "StudioActionDispatcher",
    "UnifiedStudioAIHub",
]

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
INPUT_AUDIO_MIME = "audio/pcm;rate=16000"

MODEL_LIVE_VOICE = "gemini-3.8-live"
MODEL_LIVE_THINKING = "gemini-3.8-live-extended-thinking"
MODEL_LIVE_TRANSCRIBE = "gemini-3.5-transcribe-live"
MODEL_LIVE_TRANSLATE = "gemini-3.5-live-translate-preview"
MODEL_GEMINI_TEXT_DEFAULT = "gemini-flash-latest"

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL_DEFAULT = os.environ.get("OPENROUTER_MODEL", "openrouter/auto").strip() or "openrouter/auto"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_STUDIO_INSTRUCTION = (
    "คุณคือผู้ช่วยวิศวกรเสียง AI ประจำสตูดิโอ DELTA SYNTH (Thai RVC & DiffSinger AI WebUI v6.8)\n"
    "แนวทางการสื่อสาร:\n"
    "- เรียกผู้ใช้อย่างสุภาพว่า 'ท่านเดลต้า' ตอบเป็นภาษาไทยที่ชัดเจน กระชับ ตรงประเด็น และเป็นธรรมชาติ\n"
    "- ยึดข้อมูลสถานะจริงและผลลัพธ์จากการทำงานของระบบที่แนบมาเท่านั้น ห้ามเดาหรือแต่งข้อมูลเท็จ\n"
    "- หากผู้ใช้สั่งงานที่ระบบทำไปแล้วใน [STUDIO ACTION RESULT] ให้สรุปผลที่เกิดขึ้นจริงอย่างสุภาพและแนะนำขั้นตอนถัดไป\n"
    "ความรู้ประจำสตูดิโอที่ต้องจำเสมอ:\n"
    "- Thai RVC WebUI (Program.py + staff.py): พอร์ต 9378 | แดชบอร์ด /staff | DiffSinger AI: พอร์ต 20320 (DDP 9379)\n"
    "- มาตรฐาน FAISS (AGENTS.md §21): ไฟล์ดัชนีต้องชื่อ <model_name>.index และเก็บเฉพาะใน assets/indices/ เท่านั้น (ห้ามวางใน logs/)\n"
    "- โฟลเดอร์ runtime/ (Embedded Python 3.10.11) เป็นพื้นที่ห้ามแก้ไขโดยเด็ดขาด\n"
    "- ฟีเจอร์สำคัญ: 3-Queue Batch (#1 -> #2 -> #3), โอนไฟล์ oto.ini/.ds/.csv อัตโนมัติ, ส่งออก ONNX 2 โหมด "
    "(Standard / DiffSinger AI Variance + <singer>.emb + dsconfig.yaml), แปลง Acoustic Model .ckpt -> .pth, "
    "Graceful Save-and-Stop (.stop_training), และ Live Hot-Reload UI\n"
    "- ค่าเริ่มต้นแนะนำ: เสียงร้องเพศเดียวกัน Pitch=0, rmvpe, Index=0.75, Protect=0.40, Filter=3, RMS=0.25 | "
    "ชาย->หญิง Pitch=+12 | หญิง->ชาย Pitch=-12 | เสียงมีลม/นอยส์ Filter=5, Index=0.60, Protect=0.33"
)

STUDIO_PRESETS: Dict[str, Dict[str, str]] = {
    "same_gender": {
        "title": "เคส 1: เสียงร้องอารมณ์เต็ม (เพศเดียวกัน)",
        "detail": "Pitch: `0` | F0: `rmvpe` | Index Rate: `0.75` | Protect: `0.40` | Filter Radius: `3` | RMS Mix: `0.25`",
        "why": "รักษาเนื้อเสียง อารมณ์ร้อง ลูกคอ และลมหายใจได้สมจริงที่สุด",
    },
    "male_to_female": {
        "title": "เคส 2: นักร้องชาย -> โมเดลหญิง",
        "detail": "Pitch: `+12` | F0: `rmvpe` | Index Rate: `0.72` | Protect: `0.38` | Filter Radius: `3` | RMS Mix: `0.25`",
        "why": "ขยับขึ้น 1 อ็อกเทฟให้เสียงหญิงใสเป็นธรรมชาติ ไม่แหลมแตก",
    },
    "female_to_male": {
        "title": "เคส 3: นักร้องหญิง -> โมเดลชาย",
        "detail": "Pitch: `-12` | F0: `rmvpe` | Index Rate: `0.70` | Protect: `0.42` | Filter Radius: `3` | RMS Mix: `0.30`",
        "why": "ขยับลง 1 อ็อกเทฟให้เสียงชายทุ้มนุ่ม ไม่บวมไม่พร่า",
    },
    "noisy": {
        "title": "เคส 4: เสียงต้นฉบับมีลม/เสียงซ่า",
        "detail": "Pitch: `0` | F0: `rmvpe` | Index Rate: `0.60` | Protect: `0.33` | Filter Radius: `5` | RMS Mix: `0.20`",
        "why": "เพิ่มรัศมีกรองเสียงรบกวนและลดอิทธิพลดัชนีเพื่อป้องกันเสียงแตก/ซ่า",
    },
    "train_standard": {
        "title": "เคส A: เทรนมาตรฐาน (GPU 6-8 GB)",
        "detail": "SR: `40k` | Version: `v2` | Batch Size: `6` | Save Freq: `40` | Total Epochs: `200` | F0: `rmvpe`",
        "why": "สมดุลระหว่างความเร็ว คุณภาพเสียง และการใช้ VRAM",
    },
    "train_cpu": {
        "title": "เคส B: เทรนประหยัดแรม (CPU / DirectML / VRAM 4 GB)",
        "detail": "SR: `40k` | Version: `v2` | Batch Size: `2` | Save Freq: `25` | Total Epochs: `150` | F0: `rmvpe`",
        "why": "ลดโอกาสเกิด Out-Of-Memory บนเครื่อง CPU หรือการ์ดจอ VRAM น้อย",
    },
    "train_hq": {
        "title": "เคส C: เทรนคุณภาพสตูดิโอสูงสุด (GPU 12 GB+)",
        "detail": "SR: `48k` | Version: `v2` | Batch Size: `8` | Save Freq: `50` | Total Epochs: `300` | F0: `rmvpe`",
        "why": "เก็บรายละเอียดเสียงแหลมและมิติเสียงได้คมชัดสูงสุด",
    },
}

_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def _load_genai():
    try:
        from google import genai
        from google.genai import types
        return genai, types
    except ImportError as exc:
        raise RuntimeError(
            "ไม่พบไลบรารี 'google-genai' (>=2.3.0) กรุณาติดตั้งด้วยคำสั่ง: "
            "runtime\\python.exe -m pip install -U google-genai"
        ) from exc


def resolve_api_key(explicit_key: Optional[str] = None) -> str:
    """
    อ่าน Gemini API Key อย่างปลอดภัยจาก Environment Variable (ไม่ฮาร์ดโค้ดในซอร์สโค้ด)
    Resolve GEMINI_API_KEY/GOOGLE_API_KEY securely from environment variables.
    """
    key = (explicit_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "ไม่พบ GEMINI_API_KEY ในตัวแปรสภาพแวดล้อม กรุณาตั้งค่าเช่น setx GEMINI_API_KEY \"<KEY>\" ก่อนเชื่อมต่อ"
        )
    return key


def read_wav_pcm16_chunks(wav_path: str, chunk_bytes: int = 6400) -> List[bytes]:
    """อ่านไฟล์ WAV (16-bit mono 16kHz) เป็นก้อน Raw PCM สำหรับส่งเข้า send_realtime_input"""
    p = Path(wav_path)
    if not p.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์เสียง: {wav_path}")
    chunks: List[bytes] = []
    with wave.open(str(p), "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
            raise ValueError("ไฟล์อินพุตต้องเป็น WAV 16-bit Mono (แนะนำ 16kHz)")
        while True:
            data = wf.readframes(chunk_bytes // 2)
            if not data:
                break
            chunks.append(data)
    return chunks


def save_pcm24k_wav(pcm_chunks: List[bytes], output_wav: str) -> Path:
    """บันทึก Raw PCM 24kHz 16-bit Mono ที่ได้รับจาก Gemini Live API เป็นไฟล์ WAV"""
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(OUTPUT_SAMPLE_RATE)
        for chunk in pcm_chunks:
            if chunk:
                wf.writeframes(chunk)
    return out_path


def _extract_openrouter_content(data: Dict[str, Any]) -> str:
    """ดึงข้อความคำตอบจาก OpenRouter/OpenAI response รองรับทั้ง string และ list content blocks"""
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


class StudioActionDispatcher:
    """
    ตัวประสานงานคำสั่งสตูดิโอ (Thai/English Intent Router & Safe Action Executor)
    เชื่อมโยงคำสั่งภาษาธรรมชาติของผู้ใช้เข้ากับ StaffHub, PoliteLogger และไฟล์โมเดลจริง
    Map natural Thai/English studio requests to verified local backend actions.
    """

    def __init__(self, hub: Any = None, root_dir: Optional[Path] = None) -> None:
        self._hub = hub
        self._root_dir = Path(root_dir).resolve() if root_dir else PROJECT_ROOT

    def attach_hub(self, hub: Any) -> None:
        """ผูก StaffHub ภายหลังกรณีสร้าง Instance ก่อนเซิร์ฟเวอร์เริ่มทำงาน"""
        self._hub = hub
        if hub is not None and getattr(hub, "root_dir", None):
            self._root_dir = Path(hub.root_dir).resolve()

    def _get_polite_logger(self):
        try:
            import sys
            mod = sys.modules.get("utils")
            if mod is not None and hasattr(mod, "PoliteLogger"):
                return mod.PoliteLogger
            import utils as _utils
            return getattr(_utils, "PoliteLogger", None)
        except Exception:
            return None

    def _scan_assets_summary(self) -> Dict[str, List[str]]:
        weights_dir = self._root_dir / "assets" / "weights"
        indices_dir = self._root_dir / "assets" / "indices"
        models: List[str] = []
        indices: List[str] = []
        if weights_dir.is_dir():
            for entry in sorted(weights_dir.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_file() and entry.suffix.lower() == ".pth":
                    models.append(entry.name)
        if indices_dir.is_dir():
            for entry in sorted(indices_dir.rglob("*.index"), key=lambda p: p.name.lower()):
                if entry.is_file() and "trained" not in entry.name.lower():
                    indices.append(entry.relative_to(indices_dir).as_posix())
        return {"models": models, "indices": indices}

    def build_live_context(self) -> str:
        """สร้างสรุปบริบทสถานะสตูดิโอล่าสุดแบบกระชับสำหรับแนบเข้า System Prompt ของ LLM"""
        parts: List[str] = []
        if self._hub is not None and hasattr(self._hub, "get_status_snapshot"):
            snap = self._hub.get_status_snapshot()
            stats = snap.get("notification_stats", {})
            parts.append(
                f"Backend={snap.get('backend')} v{snap.get('version', '?')} "
                f"Uptime={snap.get('uptime_human', '-')} | "
                f"UI={snap.get('ui_status')} (Reload #{snap.get('ui_reload_count', 0)}) | "
                f"DiffSinger={'ONLINE' if snap.get('diffsinger_online') else 'STANDBY'} (:{snap.get('diffsinger_port', 20320)}) | "
                f"PIDs={len(snap.get('active_pids', []))} | "
                f"Alerts(OK={stats.get('ok', 0)}, WRN={stats.get('warn', 0)}, ERR={stats.get('error', 0)})"
            )
            if snap.get("ui_last_error"):
                parts.append(f"UI_Last_Error={snap['ui_last_error']}")
        else:
            parts.append("Backend=STANDALONE (ยังไม่เชื่อมต่อ StaffHub)")

        assets = self._scan_assets_summary()
        parts.append(f"Assets: {len(assets['models'])} models (.pth), {len(assets['indices'])} indices (.index in assets/indices/)")
        return "\n".join(parts)

    def detect_intent(self, text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """วิเคราะห์เจตนาจากข้อความภาษาไทย/อังกฤษแบบระมัดระวัง (เลี่ยง false-positive กับคำถามเชิงอธิบาย)"""
        raw = (text or "").strip()
        low = raw.lower()
        if not low:
            return None

        is_question_only = any(
            q in low for q in ("คืออะไร", "หมายถึงอะไร", "ทำงานยังไง", "ต่างกันยังไง", "what is", "how does")
        )

        # 1. Explicit action commands (only trigger state changes when NOT just asking a definition)
        if not is_question_only:
            if re.search(r"(คืนค่า|ล้าง|เคลียร์|clear|free|release)\s*(หน่วยความจำ|แคช)?\s*vram", low):
                return ("clear_vram", {})
            if re.search(r"(ล้าง|เคลียร์|clear)\s*(ประวัติ)?\s*(งานที่จบ|finished\s*job|งานเก่า)", low):
                return ("clear_finished_jobs", {})
            if re.search(r"(ล้าง|เคลียร์|clear)\s*(ประวัติ)?\s*(แจ้งเตือน|notification|การแจ้งเตือน)", low):
                return ("clear_notifications", {})
            if re.search(r"(เปิด|เริ่ม|start|launch)\s*(เว็บ|เซิร์ฟเวอร์)?\s*diffsinger", low):
                return ("start_diffsinger", {})
            if re.search(r"(ปิด|หยุด|stop|kill)\s*(เว็บ|เซิร์ฟเวอร์)?\s*diffsinger", low):
                return ("stop_diffsinger", {})
            if re.search(r"(รีโหลด|hot[\s-]?reload|reload)\s*(หน้า\s*)?(ui|เว็บ|program)", low):
                return ("reload_ui", {})

        # 2. Read-only queries & diagnostics
        if re.search(r"(สถานะ|status|สุขภาพ|health|ภาพรวม|เช็คระบบ|เช็กระบบ|ทำงานอยู่ไหม|ออนไลน์)", low):
            return ("get_system_status", {})
        if re.search(r"(รายชื่อ|มีกี่|ดู|สแกน|list|show).*(โมเดล|model|\.pth|ดัชนี|index)", low):
            return ("list_models", {})
        if re.search(r"(error|err|fatal|บั๊ก|ข้อผิดพลาด|ปัญหา|พัง|ล้มเหลว|เตือน|warning|wrn|log)", low):
            if any(k in low for k in ("ล่าสุด", "มีไหม", "ตรวจ", "เช็ค", "เช็ก", "ดู", "check", "recent", "show", "history")):
                return ("check_notifications", {})
            if len(raw) > 25 or any(k in low for k in ("traceback", "exception", "modulenotfound", "winerror", "cuda")):
                return ("diagnose_errors", {"error_text": raw})
        if re.search(r"(แนะนำ|ตั้งค่า|ปรับค่า|พรีเซ็ต|preset|เคส|กรณีศึกษา|ควรใช้ค่า|pitch)", low):
            return ("recommend_preset", {"query": low})
        if re.search(r"(ทำอะไรได้|ช่วยอะไรได้|คำสั่ง|วิธีใช้|help|commands|เมนู)", low):
            return ("help_guide", {})
        return None

    def execute(self, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """รันคำสั่งสตูดิโอที่ได้รับอนุญาตอย่างปลอดภัยและคืนผลลัพธ์ภาษาไทยที่ชัดเจน"""
        params = params or {}

        if action == "get_system_status":
            if self._hub is not None and hasattr(self._hub, "get_status_snapshot"):
                snap = self._hub.get_status_snapshot()
                stats = snap.get("notification_stats", {})
                ai = snap.get("ai_providers", {})
                ds_txt = f"🟢 ออนไลน์ ({snap['diffsinger_url']})" if snap.get("diffsinger_online") else f"⚪ สแตนด์บาย (:{snap.get('diffsinger_port', 20320)})"
                lines = [
                    "📊 **สถานะสตูดิโอ DELTA SYNTH ล่าสุด**",
                    f"- **Backend:** `{snap.get('backend')}` (v{snap.get('version', '?')}) | เปิดมาแล้ว `{snap.get('uptime_human', '-')}`",
                    f"- **UI (Program.py):** `{snap.get('ui_status')}` (Reload `#{snap.get('ui_reload_count', 0)}`)",
                    f"- **DiffSinger AI:** {ds_txt}",
                    f"- **โปรเซสที่ทำงานอยู่:** `{len(snap.get('active_pids', []))}` PIDs",
                    f"- **การแจ้งเตือน:** OK `{stats.get('ok', 0)}` | WRN `{stats.get('warn', 0)}` | ERR `{stats.get('error', 0)}`",
                    f"- **ผู้ช่วย AI:** Gemini `{'READY' if ai.get('gemini_configured') else 'NOT SET'}` | OpenRouter `{'READY' if ai.get('openrouter_configured') else 'NOT SET'}`",
                    f"- **งานพื้นหลัง:** {snap.get('jobs_summary', 'พร้อมทำงาน')}",
                ]
                if snap.get("ui_last_error"):
                    lines.append(f"- ⚠️ **UI Error ล่าสุด:** `{snap['ui_last_error']}`")
                return {"ok": True, "action": action, "message": "\n".join(lines), "data": snap}
            assets = self._scan_assets_summary()
            return {
                "ok": True,
                "action": action,
                "message": (
                    "ℹ️ ขณะนี้ทำงานในโหมด Standalone (ยังไม่ผูก `StaffHub`)\n"
                    f"- พบโมเดล `.pth`: `{len(assets['models'])}` ไฟล์ | ดัชนี `.index`: `{len(assets['indices'])}` ไฟล์ (ใน `assets/indices/`)\n"
                    "- แนะนำเปิดผ่าน `Start-The-Program.bat` หรือ `staff.py` เพื่อใช้การควบคุมเซิร์ฟเวอร์เต็มรูปแบบครับ"
                ),
            }

        if action == "list_models":
            assets = self._scan_assets_summary()
            models = assets["models"]
            indices = assets["indices"]
            m_preview = ", ".join(models[:15]) + (f" ... (+อีก {len(models) - 15} ไฟล์)" if len(models) > 15 else "")
            i_preview = ", ".join(indices[:15]) + (f" ... (+อีก {len(indices) - 15} ไฟล์)" if len(indices) > 15 else "")
            return {
                "ok": True,
                "action": action,
                "message": (
                    f"🎙️ **คลังโมเดลและดัชนี (ตามมาตรฐาน AGENTS.md §21)**\n"
                    f"- **โมเดล (`.pth` ใน `assets/weights/`):** {len(models)} ไฟล์\n  {m_preview or '(ยังไม่มีไฟล์)'}\n"
                    f"- **ดัชนี (`.index` ใน `assets/indices/`):** {len(indices)} ไฟล์\n  {i_preview or '(ยังไม่มีไฟล์)'}"
                ),
                "data": {"model_count": len(models), "index_count": len(indices)},
            }

        if action == "check_notifications":
            pl = self._get_polite_logger()
            if pl is None:
                return {"ok": False, "action": action, "message": "⚠️ ไม่สามารถเชื่อมต่อ `PoliteLogger` ได้ในขณะนี้ครับ"}
            stats = pl.get_status_summary() if hasattr(pl, "get_status_summary") else {}
            recent_err = pl.get_recent_history(limit=8, status_filter="ERROR/FATAL") if hasattr(pl, "get_recent_history") else ""
            recent_all = pl.get_recent_history(limit=6, status_filter="ALL") if hasattr(pl, "get_recent_history") else ""
            msg_lines = [
                f"🔔 **สรุปการแจ้งเตือนเซสชันนี้:** ทั้งหมด `{stats.get('total', 0)}` | OK `{stats.get('ok', 0)}` | WRN `{stats.get('warn', 0)}` | ERR `{stats.get('error', 0)}`",
            ]
            if stats.get("error", 0) > 0:
                msg_lines.append("**รายการ Error ล่าสุด:**\n```text\n" + recent_err + "\n```")
            else:
                msg_lines.append("✅ ไม่พบ Error ในเซสชันปัจจุบันครับ\n**ความเคลื่อนไหวล่าสุด:**\n```text\n" + recent_all + "\n```")
            return {"ok": True, "action": action, "message": "\n".join(msg_lines), "data": stats}

        if action == "diagnose_errors":
            err_text = str(params.get("error_text") or "").strip()
            try:
                import utils as _utils
                cause, fix = _utils.match_common_diagnostic(err_text)
            except Exception:
                cause, fix = "", ""
            if cause:
                return {
                    "ok": True,
                    "action": action,
                    "message": f"🩺 **ผลการวินิจฉัยเบื้องต้น**\n- **สาเหตุที่พบ:** {cause}\n- **แนวทางแก้ไขแนะนำ:** {fix}",
                }
            return {
                "ok": True,
                "action": action,
                "message": (
                    "ℹ️ ยังไม่พบรูปแบบ Error ที่ตรงกับลายเซ็นอัตโนมัติครับ "
                    "ท่านเดลต้าสามารถคัดลอกข้อความ Error ฉบับเต็มจากกล่องดำหรือไฟล์ใน `logs/` มาวางให้ช่วยวิเคราะห์ต่อได้เลย"
                ),
            }

        if action == "clear_vram":
            if self._hub is not None and hasattr(self._hub, "clear_vram"):
                res_msg = self._hub.clear_vram()
                return {"ok": True, "action": action, "message": res_msg}
            try:
                import utils as _utils
                _utils.clear_vram_safe()
                return {"ok": True, "action": action, "message": "✅ คืนหน่วยความจำ VRAM และ RAM เรียบร้อยแล้วครับ"}
            except Exception as exc:
                return {"ok": False, "action": action, "message": f"❌ คืนหน่วยความจำ VRAM ไม่สำเร็จ: {exc}"}

        if action == "clear_finished_jobs":
            if self._hub is not None and hasattr(self._hub, "clear_finished_jobs"):
                res = self._hub.clear_finished_jobs()
                return {"ok": bool(res.get("ok")), "action": action, "message": res.get("message", "ล้างงานที่จบแล้วเรียบร้อย")}
            return {"ok": False, "action": action, "message": "⚠️ ฟีเจอร์ล้างงานพื้นหลังต้องใช้งานผ่าน `staff.py` ครับ"}

        if action == "clear_notifications":
            if self._hub is not None and hasattr(self._hub, "clear_notifications"):
                res = self._hub.clear_notifications()
                return {
                    "ok": bool(res.get("ok")),
                    "action": action,
                    "message": f"🗑️ ล้างประวัติแจ้งเตือนแล้ว (Backend: {res.get('backend_cleared', 0)}, WebUI: {res.get('webui_cleared', 0)})",
                }
            pl = self._get_polite_logger()
            if pl is not None and hasattr(pl, "clear_history"):
                cnt = pl.clear_history()
                return {"ok": True, "action": action, "message": f"🗑️ ล้างประวัติแจ้งเตือนหน้าเว็บแล้ว {cnt} รายการ"}
            return {"ok": False, "action": action, "message": "⚠️ ไม่พบตัวจัดการประวัติแจ้งเตือนครับ"}

        if action == "start_diffsinger":
            if self._hub is not None and hasattr(self._hub, "start_diffsinger"):
                res = self._hub.start_diffsinger()
                return {"ok": bool(res.get("ok")), "action": action, "message": res.get("message", "")}
            return {"ok": False, "action": action, "message": "⚠️ กรุณาเปิดโปรแกรมผ่าน `staff.py` เพื่อสั่งเปิด DiffSinger AI (:20320) ครับ"}

        if action == "stop_diffsinger":
            if self._hub is not None and hasattr(self._hub, "stop_diffsinger"):
                res = self._hub.stop_diffsinger()
                return {"ok": bool(res.get("ok")), "action": action, "message": res.get("message", "")}
            return {"ok": False, "action": action, "message": "⚠️ กรุณาเปิดโปรแกรมผ่าน `staff.py` เพื่อสั่งปิด DiffSinger AI ครับ"}

        if action == "reload_ui":
            if self._hub is not None and hasattr(self._hub, "request_ui_reload"):
                res = self._hub.request_ui_reload()
                if res.get("ok"):
                    return {"ok": True, "action": action, "message": res.get("message", "รีโหลด UI สำเร็จแล้ว")}
                return {"ok": False, "action": action, "message": f"❌ รีโหลด UI ไม่สำเร็จ: {res.get('error', 'unknown')}"}
            return {"ok": False, "action": action, "message": "⚠️ โหมด Standalone ไม่รองรับ Hot-Reload กรุณาเปิดผ่าน `staff.py` ครับ"}

        if action == "recommend_preset":
            q = str(params.get("query") or "").lower()
            if any(k in q for k in ("ชาย", "male")) and any(k in q for k in ("หญิง", "female")):
                idx_male = q.find("ชาย") if "ชาย" in q else q.find("male")
                idx_fem = q.find("หญิง") if "หญิง" in q else q.find("female")
                key = "male_to_female" if idx_male < idx_fem else "female_to_male"
                p = STUDIO_PRESETS[key]
                return {"ok": True, "action": action, "message": f"💡 **{p['title']}**\n- {p['detail']}\n- เหตุผล: {p['why']}"}
            if any(k in q for k in ("ลม", "นอยส์", "noise", "ซ่า", "หอบ")):
                p = STUDIO_PRESETS["noisy"]
                return {"ok": True, "action": action, "message": f"💡 **{p['title']}**\n- {p['detail']}\n- เหตุผล: {p['why']}"}
            if any(k in q for k in ("เทรน", "train", "epoch", "batch")):
                if any(k in q for k in ("cpu", "4gb", "4 gb", "น้อย", "dml", "directml")):
                    key = "train_cpu"
                elif any(k in q for k in ("12gb", "12 gb", "48k", "สูงสุด", "studio")):
                    key = "train_hq"
                else:
                    key = "train_standard"
                p = STUDIO_PRESETS[key]
                return {"ok": True, "action": action, "message": f"💡 **{p['title']}**\n- {p['detail']}\n- เหตุผล: {p['why']}"}
            lines = ["💡 **สรุปพรีเซ็ตแนะนำของสตูดิโอ DELTA SYNTH:**"]
            for p in STUDIO_PRESETS.values():
                lines.append(f"- **{p['title']}:** {p['detail']}")
            return {"ok": True, "action": action, "message": "\n".join(lines)}

        if action == "help_guide":
            return {
                "ok": True,
                "action": action,
                "message": (
                    "🤖 **คำสั่งที่ผู้ช่วย AI สตูดิโอรองรับได้ทันที (ใช้ได้ทั้งโหมด Online และ Offline):**\n"
                    "- `เช็คสถานะระบบ` — ดู Backend, UI Reload, DiffSinger, PIDs และยอดแจ้งเตือน\n"
                    "- `ดูรายชื่อโมเดล` — สแกน `.pth` ใน `assets/weights/` และ `.index` ใน `assets/indices/` (§21)\n"
                    "- `ตรวจ Error ล่าสุด` — สรุปข้อผิดพลาดจาก `PoliteLogger` พร้อมวิเคราะห์สาเหตุ\n"
                    "- `คืนค่า VRAM` / `ล้างงานที่จบแล้ว` / `ล้างประวัติแจ้งเตือน`\n"
                    "- `เปิด DiffSinger` / `ปิด DiffSinger` / `รีโหลดหน้า UI`\n"
                    "- `แนะนำตั้งค่า ชายไปหญิง` / `หญิงไปชาย` / `เสียงมีลม` / `เทรนบน CPU`\n"
                    "- หรือวางข้อความ Error ฉบับเต็มเพื่อให้ช่วยวินิจฉัยได้เลยครับ"
                ),
            }

        return {"ok": False, "action": action, "message": f"⚠️ ไม่รู้จักคำสั่งสตูดิโอ: `{action}`"}


class GeminiLiveStudioBridge:
    """
    ตัวเชื่อมต่อ Gemini Live API (WebSocket) สำหรับ DELTA SYNTH RVC & DiffSinger Studio
    - ใช้ `send_realtime_input` สำหรับสตรีมเสียง/ข้อความ/วิดีโอแบบเรียลไทม์
    - ประมวลผลทุก `part` ใน `server_content.model_turn.parts`
    - เคลียร์คิวเสียงทันทีเมื่อได้รับสัญญาณ `interrupted=True`
    - ติดตาม `interaction_status` (`IN_PROGRESS` / `IDLE`) เมื่อใช้โหมด Extended Thinking
    - รองรับ NON_BLOCKING Tool Calls ผ่าน `on_tool_call`
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        system_instruction: str = DEFAULT_STUDIO_INSTRUCTION,
    ) -> None:
        self._api_key = resolve_api_key(api_key)
        self.system_instruction = system_instruction

    def _create_client(self):
        genai, types = _load_genai()
        return genai.Client(api_key=self._api_key), types

    def build_voice_config(
        self,
        extended_thinking: bool = False,
        thinking_level: str = "low",
        non_blocking_tools: Optional[List[dict]] = None,
    ):
        _, types = _load_genai()
        kwargs: Dict[str, object] = {
            "response_modalities": [types.Modality.AUDIO],
            "system_instruction": types.Content(
                parts=[types.Part(text=self.system_instruction)]
            ),
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
        }
        if extended_thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        if non_blocking_tools:
            decls = []
            for tool in non_blocking_tools:
                t_copy = dict(tool)
                t_copy["behavior"] = "NON_BLOCKING"
                decls.append(t_copy)
            kwargs["tools"] = [{"function_declarations": decls}]
        return types.LiveConnectConfig(**kwargs)

    async def run_voice_turn(
        self,
        text_prompt: Optional[str] = None,
        pcm16k_chunks: Optional[List[bytes]] = None,
        extended_thinking: bool = False,
        thinking_level: str = "low",
        on_audio_chunk: Optional[Callable[[bytes], Awaitable[None]]] = None,
        on_interrupted: Optional[Callable[[], Awaitable[None]]] = None,
        non_blocking_tools: Optional[List[dict]] = None,
        on_tool_call: Optional[Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]]] = None,
    ) -> Dict[str, object]:
        """ส่งข้อความหรือสตรีมเสียง PCM 16kHz เข้า Gemini 3.8 Live และรับเสียง PCM 24kHz + คำถอดเสียง + ผล Tool Call"""
        client, types = self._create_client()
        model = MODEL_LIVE_THINKING if extended_thinking else MODEL_LIVE_VOICE
        config = self.build_voice_config(
            extended_thinking=extended_thinking,
            thinking_level=thinking_level,
            non_blocking_tools=non_blocking_tools,
        )

        audio_queue: List[bytes] = []
        input_transcripts: List[str] = []
        output_transcripts: List[str] = []
        tool_results: List[Dict[str, Any]] = []

        async with client.aio.live.connect(model=model, config=config) as session:
            if text_prompt:
                await session.send_realtime_input(text=text_prompt)
            if pcm16k_chunks:
                for chunk in pcm16k_chunks:
                    await session.send_realtime_input(
                        audio=types.Blob(data=chunk, mime_type=INPUT_AUDIO_MIME)
                    )
                await session.send_realtime_input(audio_stream_end=True)

            async for response in session.receive():
                tool_call = getattr(response, "tool_call", None)
                if tool_call and on_tool_call is not None:
                    fn_calls = getattr(tool_call, "function_calls", None) or []
                    fn_responses = []
                    for fc in fn_calls:
                        fn_name = getattr(fc, "name", "")
                        fn_args = dict(getattr(fc, "args", None) or {})
                        fn_id = getattr(fc, "id", None)
                        try:
                            res_payload = await on_tool_call(fn_name, fn_args)
                        except Exception as exc:
                            res_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                        tool_results.append({"name": fn_name, "result": res_payload})
                        fn_responses.append(
                            types.FunctionResponse(id=fn_id, name=fn_name, response=res_payload)
                        )
                    if fn_responses and hasattr(session, "send_tool_response"):
                        await session.send_tool_response(function_responses=fn_responses)

                content = getattr(response, "server_content", None)
                if content:
                    if getattr(content, "interrupted", False) is True:
                        audio_queue.clear()
                        if on_interrupted is not None:
                            await on_interrupted()

                    model_turn = getattr(content, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                audio_queue.append(inline.data)
                                if on_audio_chunk is not None:
                                    await on_audio_chunk(inline.data)

                    in_tr = getattr(content, "input_transcription", None)
                    if in_tr and getattr(in_tr, "text", None):
                        input_transcripts.append(in_tr.text)

                    out_tr = getattr(content, "output_transcription", None)
                    if out_tr and getattr(out_tr, "text", None):
                        output_transcripts.append(out_tr.text)

                if extended_thinking:
                    if getattr(response, "interaction_status", None) == "IDLE":
                        break
                elif content and getattr(content, "turn_complete", False):
                    break

        return {
            "model": model,
            "audio_chunks": audio_queue,
            "input_transcript": "".join(input_transcripts).strip(),
            "output_transcript": "".join(output_transcripts).strip(),
            "tool_results": tool_results,
        }

    async def transcribe_audio_stream(
        self,
        pcm16k_chunks: List[bytes],
    ) -> Dict[str, object]:
        """ถอดเสียงพูด/คำร้องแบบเรียลไทม์ด้วย gemini-3.5-transcribe-live พร้อม Hybrid VAD"""
        client, types = self._create_client()
        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
        )
        interim_list: List[str] = []
        final_list: List[str] = []

        async with client.aio.live.connect(model=MODEL_LIVE_TRANSCRIBE, config=config) as session:
            for chunk in pcm16k_chunks:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=INPUT_AUDIO_MIME)
                )
            await session.send_realtime_input(audio_stream_end=True)

            async for response in session.receive():
                content = getattr(response, "server_content", None)
                if not content:
                    continue
                interim = getattr(content, "interim_input_transcription", None)
                if interim and getattr(interim, "text", None):
                    interim_list.append(interim.text)
                final_tr = getattr(content, "input_transcription", None)
                if final_tr and getattr(final_tr, "text", None):
                    final_list.append(final_tr.text)
                if getattr(content, "turn_complete", False):
                    break

        return {
            "model": MODEL_LIVE_TRANSCRIBE,
            "interim": interim_list,
            "transcript": "".join(final_list).strip(),
        }

    async def translate_audio_stream(
        self,
        pcm16k_chunks: List[bytes],
        target_language_code: str = "th",
        echo_target_language: bool = True,
    ) -> Dict[str, object]:
        """แปลเสียงพูด/ร้องแบบเรียลไทม์ด้วย gemini-3.5-live-translate-preview"""
        client, types = self._create_client()
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            translation_config=types.TranslationConfig(
                target_language_code=target_language_code,
                echo_target_language=echo_target_language,
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        audio_chunks: List[bytes] = []
        out_texts: List[str] = []

        async with client.aio.live.connect(model=MODEL_LIVE_TRANSLATE, config=config) as session:
            for chunk in pcm16k_chunks:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=INPUT_AUDIO_MIME)
                )
            await session.send_realtime_input(audio_stream_end=True)

            async for response in session.receive():
                content = getattr(response, "server_content", None)
                if not content:
                    continue
                if getattr(content, "interrupted", False) is True:
                    audio_chunks.clear()
                model_turn = getattr(content, "model_turn", None)
                if model_turn and getattr(model_turn, "parts", None):
                    for part in model_turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            audio_chunks.append(inline.data)
                out_tr = getattr(content, "output_transcription", None)
                if out_tr and getattr(out_tr, "text", None):
                    out_texts.append(out_tr.text)
                if getattr(content, "turn_complete", False):
                    break

        return {
            "model": MODEL_LIVE_TRANSLATE,
            "target_language": target_language_code,
            "audio_chunks": audio_chunks,
            "translated_text": "".join(out_texts).strip(),
        }


def resolve_openrouter_api_key(explicit_key: Optional[str] = None) -> str:
    """
    อ่าน OpenRouter API Key อย่างปลอดภัยจาก Environment Variable (ไม่ฮาร์ดโค้ดในซอร์สโค้ด)
    Resolve OPENROUTER_API_KEY securely from explicit argument or environment variables.
    """
    key = (explicit_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "ไม่พบ OPENROUTER_API_KEY ในตัวแปรสภาพแวดล้อม กรุณาตั้งค่าด้วยคำสั่ง "
            'setx OPENROUTER_API_KEY "<YOUR_OPENROUTER_KEY>" แล้วเปิดหน้าต่างใหม่'
        )
    return key


class OpenRouterStudioHelper:
    """
    ผู้ช่วยเชื่อมต่อ OpenRouter API (OpenAI-Compatible Chat Completions) สำหรับ DELTA SYNTH
    OpenRouter helper using already-installed httpx with multi-turn memory and transient retry.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        system_instruction: str = DEFAULT_STUDIO_INSTRUCTION,
        timeout_sec: float = 45.0,
    ) -> None:
        self._api_key = resolve_openrouter_api_key(api_key)
        self.model = (model or os.environ.get("OPENROUTER_MODEL") or OPENROUTER_MODEL_DEFAULT).strip()
        self.system_instruction = system_instruction
        self.timeout_sec = max(5.0, float(timeout_sec))

    @staticmethod
    def is_configured(explicit_key: Optional[str] = None) -> bool:
        """ตรวจว่าตั้งค่า OPENROUTER_API_KEY ไว้แล้วหรือไม่"""
        return bool((explicit_key or os.environ.get("OPENROUTER_API_KEY") or "").strip())

    def chat(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        history: Optional[List[Dict[str, str]]] = None,
        system_instruction: Optional[str] = None,
    ) -> Dict[str, object]:
        """ส่งคำถามและประวัติบทสนทนาไปยัง OpenRouter API พร้อม retry ชั่วคราว 1 ครั้งเมื่อเจอ 429/5xx"""
        text = (prompt or "").strip()
        if not text:
            raise ValueError("Prompt ต้องไม่เป็นค่าว่าง")

        import httpx

        target_model = (model or self.model).strip() or OPENROUTER_MODEL_DEFAULT
        sys_msg = (system_instruction or self.system_instruction).strip()
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
        if history:
            for item in history:
                role = str(item.get("role") or "").strip().lower()
                content = str(item.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": text})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/deltaVOCALOID09378/Thai_RVC_WebUI",
            "X-Title": "DELTA SYNTH Thai_RVC_WebUI",
        }
        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }

        last_err: Optional[Exception] = None
        with httpx.Client(timeout=self.timeout_sec) as client:
            for attempt in range(2):
                resp = client.post(OPENROUTER_API_BASE, headers=headers, json=payload)
                if resp.status_code in _TRANSIENT_HTTP_CODES and attempt == 0:
                    time.sleep(0.8)
                    continue
                if resp.status_code >= 400:
                    err_detail = resp.text[:300]
                    try:
                        err_json = resp.json()
                        if isinstance(err_json, dict) and isinstance(err_json.get("error"), dict):
                            err_detail = str(err_json["error"].get("message") or err_detail)
                    except (ValueError, json.JSONDecodeError):
                        pass
                    last_err = RuntimeError(f"OpenRouter HTTP {resp.status_code}: {err_detail}")
                    raise last_err
                data = resp.json()
                reply = _extract_openrouter_content(data)
                if not reply:
                    raise RuntimeError("OpenRouter ส่งคำตอบว่างเปล่ากลับมา")
                return {
                    "provider": "openrouter",
                    "model": str(data.get("model") or target_model),
                    "reply": reply,
                }
        raise RuntimeError(f"OpenRouter request failed: {last_err}")


class UnifiedStudioAIHub:
    """
    ศูนย์กลางประสานงานผู้ช่วย AI (Gemini + OpenRouter + Offline Thai Studio Action Router)
    พร้อม Multi-turn Memory และเชื่อมต่อคำสั่งสตูดิโอจริงผ่าน StaffHub
    """

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        system_instruction: str = DEFAULT_STUDIO_INSTRUCTION,
        hub: Any = None,
        max_history_turns: int = 20,
    ) -> None:
        self._gemini_key = (
            gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        ).strip()
        self._openrouter_key = (openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
        self.system_instruction = system_instruction
        self._lock = threading.RLock()
        self._max_history_messages = max(2, int(max_history_turns) * 2)
        self._history: Deque[Dict[str, str]] = deque(maxlen=self._max_history_messages)
        self.dispatcher = StudioActionDispatcher(hub=hub)

    def attach_hub(self, hub: Any) -> None:
        """ผูก StaffHub เพื่อให้ผู้ช่วย AI เข้าถึงสถานะและสั่งงานระบบจริงได้"""
        with self._lock:
            self.dispatcher.attach_hub(hub)

    def status(self) -> Dict[str, object]:
        """คืนสถานะความพร้อมของ Gemini, OpenRouter และ Offline Action Router (ไม่เปิดเผยค่า API Key)"""
        with self._lock:
            hist_len = len(self._history)
        return {
            "gemini_configured": bool(self._gemini_key),
            "openrouter_configured": bool(self._openrouter_key),
            "offline_router_ready": True,
            "gemini_text_model": MODEL_GEMINI_TEXT_DEFAULT,
            "openrouter_model": os.environ.get("OPENROUTER_MODEL", OPENROUTER_MODEL_DEFAULT),
            "history_turns": hist_len // 2,
            "hub_attached": self.dispatcher._hub is not None,
        }

    def get_history(self) -> List[Dict[str, str]]:
        """คืนสำเนาประวัติบทสนทนาปัจจุบัน"""
        with self._lock:
            return list(self._history)

    def clear_history(self) -> int:
        """ล้างประวัติบทสนทนาและคืนจำนวนข้อความที่ถูกลบ"""
        with self._lock:
            removed = len(self._history)
            self._history.clear()
            return removed

    def reset(self) -> Dict[str, object]:
        """รีเซ็ตบทสนทนาและคืนสถานะพร้อมข้อความยืนยัน"""
        removed = self.clear_history()
        return {
            "ok": True,
            "cleared_messages": removed,
            "message": "🔄 ล้างประวัติบทสนทนาเรียบร้อยแล้ว พร้อมเริ่มคุยใหม่ครับท่านเดลต้า",
        }

    def _compose_system_instruction(self, action_result: Optional[Dict[str, Any]] = None) -> str:
        live_ctx = self.dispatcher.build_live_context()
        blocks = [
            self.system_instruction,
            f"\n[LIVE STUDIO CONTEXT]\n{live_ctx}",
        ]
        if action_result is not None:
            blocks.append(
                "\n[STUDIO ACTION RESULT — ระบบรันคำสั่งนี้ให้ผู้ใช้แล้วจริง]\n"
                + str(action_result.get("message") or "")
            )
        return "\n".join(blocks)

    def _ask_gemini_text(
        self,
        prompt: str,
        model: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        system_instruction: Optional[str] = None,
    ) -> Dict[str, object]:
        genai, types = _load_genai()
        client = genai.Client(api_key=resolve_api_key(self._gemini_key))
        target_model = (model or MODEL_GEMINI_TEXT_DEFAULT).strip()
        contents: List[Any] = []
        if history:
            for item in history:
                role = "model" if str(item.get("role", "")).lower() == "assistant" else "user"
                text = str(item.get("content") or "").strip()
                if text:
                    contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
        contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
        resp = client.models.generate_content(
            model=target_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction or self.system_instruction
            ),
        )
        reply = str(getattr(resp, "text", "") or "").strip()
        if not reply:
            raise RuntimeError("Gemini ส่งคำตอบว่างเปล่ากลับมา")
        return {
            "provider": "gemini",
            "model": target_model,
            "reply": reply,
        }

    def _offline_reply(
        self,
        text: str,
        action_result: Optional[Dict[str, Any]],
        online_errors: Optional[List[str]] = None,
    ) -> str:
        low = text.lower().strip()
        if action_result is not None:
            base = str(action_result.get("message") or "")
            if online_errors:
                base += "\n\n_(หมายเหตุ: ใช้โหมดผู้ช่วยในเครื่องอัตโนมัติ เนื่องจากโหมดออนไลน์ขัดข้องชั่วคราว)_"
            return base
        if re.search(r"(สวัสดี|หวัดดี|ดีครับ|ดีค่ะ|hello|hi\b|hey\b|พร้อมไหม)", low):
            ctx = self.dispatcher.build_live_context()
            return (
                "สวัสดีครับท่านเดลต้า! ผู้ช่วย AI สตูดิโอ DELTA SYNTH พร้อมรับคำสั่งแล้วครับ\n"
                f"สถานะตอนนี้:\n```text\n{ctx}\n```\n"
                "พิมพ์ `ช่วยอะไรได้บ้าง` เพื่อดูคำสั่งด่วน หรือสั่งงานเช่น `เช็คสถานะระบบ`, `ดูรายชื่อโมเดล`, `คืนค่า VRAM` ได้เลยครับ"
            )
        if re.search(r"(ขอบคุณ|thank)", low):
            return "ยินดีครับท่านเดลต้า! หากต้องการตรวจสอบหรือปรับแต่งส่วนไหนต่อ แจ้งได้ทันทีเลยครับ"
        msg = (
            "รับทราบครับท่านเดลต้า ขณะนี้ทำงานใน **โหมดผู้ช่วยในเครื่อง (Offline Action Router)** "
            "จึงสั่งงานสตูดิโอจริงได้ทันที แต่การสนทนาอิสระต้องเชื่อมต่อ `GEMINI_API_KEY` หรือ `OPENROUTER_API_KEY` ครับ\n\n"
            + self.dispatcher.execute("help_guide")["message"]
        )
        if online_errors:
            msg += "\n\n⚠️ **สาเหตุที่โหมดออนไลน์ไม่ตอบ:** " + " | ".join(online_errors)
        return msg

    def chat_turn(
        self,
        prompt: str,
        prefer: str = "auto",
        model: Optional[str] = None,
        execute_actions: bool = True,
    ) -> Dict[str, object]:
        """
        ส่งข้อความสนทนาแบบจำบริบทต่อเนื่อง พร้อมรันคำสั่งสตูดิโอจริงเมื่อตรงเจตนา
        และสลับโหมดอัตโนมัติ: OpenRouter <-> Gemini <-> Offline Thai Action Router
        """
        text = (prompt or "").strip()
        if not text:
            raise ValueError("กรุณาพิมพ์ข้อความหรือคำสั่งก่อนส่งครับ")

        action_name: Optional[str] = None
        action_result: Optional[Dict[str, Any]] = None
        if execute_actions:
            intent = self.dispatcher.detect_intent(text)
            if intent is not None:
                action_name, action_params = intent
                action_result = self.dispatcher.execute(action_name, action_params)

        pref = (prefer or "auto").strip().lower()
        with self._lock:
            history_snapshot = list(self._history)

        result: Optional[Dict[str, object]] = None
        errors: List[str] = []

        # If caller explicitly requests offline OR a deterministic read/write action already completed without online keys
        if pref == "offline":
            result = {
                "provider": "offline_router",
                "model": "delta-local-router-v1.2",
                "reply": self._offline_reply(text, action_result),
            }
        else:
            sys_prompt = self._compose_system_instruction(action_result=action_result)
            if pref == "openrouter":
                order = ["openrouter", "gemini"]
            elif pref == "gemini":
                order = ["gemini", "openrouter"]
            else:
                order = ["openrouter", "gemini"] if self._openrouter_key else ["gemini", "openrouter"]

            for provider in order:
                if provider == "openrouter" and self._openrouter_key:
                    try:
                        helper = OpenRouterStudioHelper(
                            api_key=self._openrouter_key,
                            model=model,
                            system_instruction=sys_prompt,
                        )
                        result = helper.chat(
                            text,
                            model=model,
                            history=history_snapshot,
                            system_instruction=sys_prompt,
                        )
                        break
                    except Exception as exc:
                        errors.append(f"OpenRouter: {type(exc).__name__}: {exc}")
                elif provider == "gemini" and self._gemini_key:
                    try:
                        result = self._ask_gemini_text(
                            text,
                            model=model if pref == "gemini" else None,
                            history=history_snapshot,
                            system_instruction=sys_prompt,
                        )
                        break
                    except Exception as exc:
                        errors.append(f"Gemini: {type(exc).__name__}: {exc}")

            if result is None:
                result = {
                    "provider": "offline_router",
                    "model": "delta-local-router-v1.2",
                    "reply": self._offline_reply(text, action_result, online_errors=errors or None),
                }

        reply_text = str(result.get("reply") or "").strip()
        with self._lock:
            self._history.append({"role": "user", "content": text})
            self._history.append({"role": "assistant", "content": reply_text})
            turns = len(self._history) // 2

        return {
            "provider": result.get("provider"),
            "model": result.get("model"),
            "reply": reply_text,
            "action_executed": action_name,
            "action_result": action_result,
            "history_turns": turns,
            "errors": errors,
        }

    def ask(
        self,
        prompt: str,
        prefer: str = "auto",
        model: Optional[str] = None,
    ) -> Dict[str, object]:
        """Backward-compatible wrapper ของ chat_turn()"""
        return self.chat_turn(prompt=prompt, prefer=prefer, model=model, execute_actions=True)


if __name__ == "__main__":
    print(
        f"[DELTA SYNTH] Unified Gemini + OpenRouter + Offline Studio Assistant v1.2.0 ready.\n"
        f"  Voice Model        : {MODEL_LIVE_VOICE}\n"
        f"  Thinking Model     : {MODEL_LIVE_THINKING}\n"
        f"  Transcribe Model   : {MODEL_LIVE_TRANSCRIBE}\n"
        f"  Translate Model    : {MODEL_LIVE_TRANSLATE}\n"
        f"  Gemini Text Model  : {MODEL_GEMINI_TEXT_DEFAULT}\n"
        f"  OpenRouter Model   : {os.environ.get('OPENROUTER_MODEL', OPENROUTER_MODEL_DEFAULT)}\n"
        f"  Offline Router     : READY (Multi-turn Memory + Studio Action Dispatcher)\n"
        f"  Gemini Key Status  : {'CONFIGURED' if (os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')) else 'NOT SET (setx GEMINI_API_KEY ...)'}\n"
        f"  OpenRouter Status  : {'CONFIGURED' if os.environ.get('OPENROUTER_API_KEY') else 'NOT SET (setx OPENROUTER_API_KEY ...)'}"
    )
