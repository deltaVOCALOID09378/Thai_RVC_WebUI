# -*- coding: utf-8 -*-
# ==============================================================================
# File: session_manager.py
# Path: infer\modules\session_manager.py
# Description: Persistent Session Auto-Save/Restore & Background Job Manager
# Version: 1.5
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# Original by Patiphat Wongyai (Delta) & RVC Project
# ==============================================================================
# Date: 30/12/2569 BE (30 December 2026 CE)
# Changes:
#   - v1.0: Initial release with atomic JSON session backup in logs/session_backups,
#           instant previous-session restore, and browser-disconnect resilient job runner.
#   - v1.1: Added live_output snapshot support, get_job(), and cancel_all() so all
#           long-running WebUI tasks survive browser disconnect and restore cleanly.
#   - v1.2: Added elapsed duration tracking, distinct status icons (running/completed/
#           cancelled/failed), log_file path in get_status_text(), and clear_finished_jobs().
#   - v1.3: Auto-heal stale relocated/duplicated project-root input paths on load_latest()
#           via utils.resolve_relocated_path() and atomic JSON persistence.
#   - v1.5: Added instant real-time CMD stdout echo with flush in BackgroundJobManager
#           (start_job, _append_log, cancel_job) so background jobs never run silently.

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

    _HEALABLE_INPUT_PATH_KEYS = (
        "input_audio0",
        "dir_input",
        "q2_dir_input",
        "q3_dir_input",
        "ou_source_dir",
        "dir_wav_input",
        "trainset_dir4",
        "file_index1",
        "file_index3",
    )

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

    def _heal_stale_paths(self, data: Dict[str, Any]) -> bool:
        """ซ่อมพาธอินพุตเก่าที่ย้ายโฟลเดอร์โปรเจกต์หรือซ้ำชื่อโฟลเดอร์หลักเมื่อไฟล์จริงอยู่ใน project_root"""
        try:
            from utils import resolve_relocated_path
        except Exception:
            return False
        changed = False
        for key in self._HEALABLE_INPUT_PATH_KEYS:
            raw_val = data.get(key)
            if not isinstance(raw_val, str) or not raw_val.strip():
                continue
            healed = resolve_relocated_path(raw_val, self.project_root)
            if healed and healed != raw_val:
                data[key] = healed
                changed = True
        return changed

    def load_latest(self) -> Dict[str, Any]:
        """โหลดข้อมูลที่กรอกชุดล่าสุดจาก logs/session_backups/latest_session.json พร้อมซ่อมพาธเก่าอัตโนมัติ"""
        if not os.path.isfile(self.latest_path):
            return {}
        try:
            with open(self.latest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {}
            if self._heal_stale_paths(data):
                try:
                    self._atomic_write_json(self.latest_path, data)
                except OSError:
                    pass
            return data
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
                print(f"[CMD-JOB:{job_key}] {line}", flush=True)
            except Exception:
                pass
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

        try:
            print(f"[CMD-JOB:{job_key}] 🚀 [JOB START] เริ่มงาน '{title}' ในโหมดพื้นหลังแล้ว", flush=True)
        except Exception:
            pass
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
                try:
                    print(f"[CMD-JOB:{job_key}] 🛑 ส่งคำสั่งยกเลิกงาน '{job_key}' แล้ว", flush=True)
                except Exception:
                    pass
                return f"🛑 ส่งคำสั่งยกเลิกงาน '{job_key}' แล้ว"
        return f"ℹ️ ไม่พบงาน '{job_key}' ที่กำลังทำงานอยู่"

    def cancel_all(self) -> List[str]:
        with self._lock:
            keys = list(self._cancel_flags.keys())
            for ev in self._cancel_flags.values():
                ev.set()
            return keys

    @staticmethod
    def _format_elapsed(started_at: str, finished_at: str = "") -> str:
        try:
            fmt = "%Y-%m-%d %H:%M:%S"
            t_start = datetime.datetime.strptime(started_at, fmt)
            t_end = datetime.datetime.strptime(finished_at, fmt) if finished_at else datetime.datetime.now()
            secs = max(0, int((t_end - t_start).total_seconds()))
            h, rem = divmod(secs, 3600)
            m, s = divmod(rem, 60)
            if h:
                return f"{h}h {m:02d}m {s:02d}s"
            if m:
                return f"{m}m {s:02d}s"
            return f"{s}s"
        except (ValueError, TypeError):
            return "-"

    @staticmethod
    def _status_icon(status: str) -> str:
        st = (status or "").lower()
        if st == "running":
            return "🔄"
        if st == "completed":
            return "✅"
        if st == "cancelled":
            return "🛑"
        if st == "failed":
            return "❌"
        return "⚠️"

    def clear_finished_jobs(self) -> int:
        """ล้างรายการงานที่จบแล้ว (completed/cancelled/failed) โดยไม่แตะงานที่กำลัง running"""
        with self._lock:
            done_keys = [k for k, j in self._jobs.items() if j.get("status") != "running"]
            for k in done_keys:
                self._jobs.pop(k, None)
                self._cancel_flags.pop(k, None)
            return len(done_keys)

    def get_status_text(self, job_key: str) -> str:
        """ดึงสถานะ ระยะเวลา และ Log ล่าสุดของงาน (ใช้ได้ทั้งตอนเปิดค้างไว้และตอนเปิดเว็บกลับมาใหม่)"""
        with self._lock:
            job = self._jobs.get(job_key)
            if not job:
                return "ℹ️ ยังไม่มีงานพื้นหลังที่กำลังทำงานในหมวดนี้"
            icon = self._status_icon(job["status"])
            elapsed = self._format_elapsed(job["started_at"], job.get("finished_at", ""))
            header = (
                f"{icon} งาน: {job['title']} | สถานะ: {job['status'].upper()} | "
                f"ใช้เวลา: {elapsed} | เริ่ม: {job['started_at']}"
            )
            if job["finished_at"]:
                header += f" | เสร็จ: {job['finished_at']}"
            if job.get("log_file"):
                header += f"\n📄 ไฟล์ Log: {job['log_file']}"
            body = job["live_output"] if job.get("live_output") else "\n".join(job["logs"][-40:])
            return header + "\n" + "-" * 60 + "\n" + body

    def list_active_jobs_summary(self) -> str:
        with self._lock:
            if not self._jobs:
                return "🟢 ระบบพร้อมทำงาน (ไม่มีงานค้างในพื้นหลัง)"
            lines: List[str] = []
            running_cnt = 0
            for key, job in self._jobs.items():
                st = job["status"]
                if st == "running":
                    running_cnt += 1
                icon = self._status_icon(st)
                elapsed = self._format_elapsed(job["started_at"], job.get("finished_at", ""))
                lines.append(f"{icon} [{key}] {job['title']} — {st.upper()} ({elapsed} | เริ่ม {job['started_at']})")
            if running_cnt:
                lines.insert(0, f"⏳ กำลังทำงานอยู่ {running_cnt}/{len(self._jobs)} งาน:")
            else:
                lines.insert(0, f"🟢 ไม่มีงานค้าง (ประวัติงานที่จบแล้ว {len(self._jobs)} รายการ)")
            return "\n".join(lines)