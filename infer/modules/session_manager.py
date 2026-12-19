# -*- coding: utf-8 -*-
# ==============================================================================
# File: session_manager.py
# Path: infer\modules\session_manager.py
# Description: Persistent Session Auto-Save/Restore & Background Job Manager
# Version: 1.1
# Made And Checked By DELTA SYNTH & Gemini AI
# Original by Patiphat Wongyai (Delta) & RVC Project
# ==============================================================================
# Date: 16/12/2569 BE (16 December 2026 CE)
# Changes:
#   - v1.0: Initial release with atomic JSON session backup in logs/session_backups,
#           instant previous-session restore, and browser-disconnect resilient job runner.
#   - v1.1: Added live_output snapshot support, get_job(), and cancel_all() so all
#           long-running WebUI tasks survive browser disconnect and restore cleanly.

from __future__ import annotations

import datetime
import json
import os
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional


class SessionBackupManager:
    """บันทึกข้อมูลทุกค่าที่กรอกบนหน้าเว็บลง logs/session_backups อัตโนมัติ และกู้คืนได้ทันที"""

    def __init__(self, project_root: str) -> None:
        self.project_root = os.path.abspath(project_root)
        self.backup_dir = os.path.join(self.project_root, "logs", "session_backups")
        os.makedirs(self.backup_dir, exist_ok=True)
        self.latest_path = os.path.join(self.backup_dir, "latest_session.json")
        self.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_file = os.path.join(self.backup_dir, f"session_{self.session_id}.json")
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = self.load_latest()

    def _atomic_write_json(self, target_path: str, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(suffix=".tmp.json", dir=os.path.dirname(target_path))
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def load_latest(self) -> Dict[str, Any]:
        """โหลดข้อมูลที่กรอกชุดล่าสุดจาก logs/session_backups/latest_session.json"""
        if not os.path.isfile(self.latest_path):
            return {}
        try:
            with open(self.latest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save_fields(self, fields: Dict[str, Any]) -> str:
        """อัปเดตและบันทึกค่าฟอร์มทั้งหมดลงทั้งไฟล์เซสชันปัจจุบันและ latest_session.json"""
        with self._lock:
            self._state.update(fields)
            self._state["_meta"] = {
                "session_id": self.session_id,
                "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            self._atomic_write_json(self.session_file, self._state)
            self._atomic_write_json(self.latest_path, self._state)
        return self.session_file

    def get_value(self, key: str, default: Any = "") -> Any:
        with self._lock:
            return self._state.get(key, default)


class BackgroundJobManager:
    """
    จัดการงานพื้นหลัง (เรนเดอร์ / เทรน / สร้างคลังเสียง) ให้ทำงานต่อจนเสร็จ
    แม้ผู้ใช้ปิดหน้าเว็บหรือเปลี่ยนแท็บ และสามารถกลับมาเชื่อมต่อเพื่อดูสถานะเดิมได้ทันที
    """

    def __init__(self, project_root: str) -> None:
        self.project_root = os.path.abspath(project_root)
        self.jobs_dir = os.path.join(self.project_root, "logs", "background_jobs")
        os.makedirs(self.jobs_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}

    def start_job(
        self,
        job_key: str,
        title: str,
        target_fn: Callable[..., Any],
        args: tuple = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        kwargs = kwargs or {}
        with self._lock:
            existing = self._jobs.get(job_key)
            if existing and existing.get("status") == "running":
                return f"⏳ งาน '{title}' กำลังทำงานอยู่ในระบบแล้ว สามารถติดตามสถานะต่อได้ทันที"

            cancel_event = threading.Event()
            self._cancel_flags[job_key] = cancel_event
            log_file = os.path.join(self.jobs_dir, f"{job_key}.log")
            self._jobs[job_key] = {
                "job_key": job_key,
                "title": title,
                "status": "running",
                "started_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "finished_at": "",
                "logs": [f"🚀 [JOB START] เริ่มงาน '{title}' (ทำงานต่อเนื่องแม้ปิดหน้าเว็บ)"],
                "live_output": "",
                "log_file": log_file,
                "result": None,
            }

        def _append_log(msg: str) -> None:
            stamp = datetime.datetime.now().strftime("%H:%M:%S")
            line = f"[{stamp}] {msg}"
            with self._lock:
                job = self._jobs.get(job_key)
                if job is not None:
                    job["logs"].append(line)
                    if len(job["logs"]) > 300:
                        job["logs"] = job["logs"][-300:]
            try:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass

        def _runner() -> None:
            try:
                res = target_fn(*args, log_cb=_append_log, cancel_event=cancel_event, **kwargs)
                with self._lock:
                    job = self._jobs[job_key]
                    job["status"] = "cancelled" if cancel_event.is_set() else "completed"
                    job["finished_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    job["result"] = res
                _append_log("✅ [JOB DONE] ดำเนินงานเสร็จสมบูรณ์แล้ว")
            except Exception as exc:
                err_trace = traceback.format_exc()
                _append_log(f"❌ [JOB ERROR] เกิดข้อผิดพลาด: {exc}\n{err_trace}")
                with self._lock:
                    job = self._jobs[job_key]
                    job["status"] = "failed"
                    job["finished_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        thread = threading.Thread(target=_runner, name=f"RVCJob-{job_key}", daemon=False)
        thread.start()
        return f"🚀 เริ่มงาน '{title}' ในโหมดพื้นหลังเรียบร้อยแล้ว (ปิดหน้าเว็บได้ งานยังเดินต่อจนจบ)"

    def set_live_output(self, job_key: str, text: str) -> None:
        with self._lock:
            job = self._jobs.get(job_key)
            if job is not None:
                job["live_output"] = text

    def get_job(self, job_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_key)
            return dict(job) if job is not None else None

    def cancel_job(self, job_key: str) -> str:
        with self._lock:
            ev = self._cancel_flags.get(job_key)
            if ev is not None:
                ev.set()
                return f"🛑 ส่งคำสั่งยกเลิกงาน '{job_key}' แล้ว"
        return f"ℹ️ ไม่พบงาน '{job_key}' ที่กำลังทำงานอยู่"

    def cancel_all(self) -> List[str]:
        with self._lock:
            keys = list(self._cancel_flags.keys())
            for ev in self._cancel_flags.values():
                ev.set()
            return keys

    def get_status_text(self, job_key: str) -> str:
        """ดึงสถานะและ Log ล่าสุดของงาน (ใช้ได้ทั้งตอนเปิดค้างไว้และตอนเปิดเว็บกลับมาใหม่)"""
        with self._lock:
            job = self._jobs.get(job_key)
            if not job:
                return "ℹ️ ยังไม่มีงานพื้นหลังที่กำลังทำงานในหมวดนี้"
            header = (
                f"📌 งาน: {job['title']} | สถานะ: {job['status'].upper()} | "
                f"เริ่มเมื่อ: {job['started_at']}"
            )
            if job["finished_at"]:
                header += f" | เสร็จเมื่อ: {job['finished_at']}"
            body = job["live_output"] if job.get("live_output") else "\n".join(job["logs"][-40:])
            return header + "\n" + "-" * 60 + "\n" + body

    def list_active_jobs_summary(self) -> str:
        with self._lock:
            if not self._jobs:
                return "🟢 ระบบพร้อมทำงาน (ไม่มีงานค้างในพื้นหลัง)"
            lines: List[str] = []
            for key, job in self._jobs.items():
                icon = "🔄" if job["status"] == "running" else ("✅" if job["status"] == "completed" else "⚠️")
                lines.append(f"{icon} [{key}] {job['title']} — {job['status'].upper()} (เริ่ม {job['started_at']})")
            return "\n".join(lines)