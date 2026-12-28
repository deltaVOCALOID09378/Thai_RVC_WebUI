# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 28/12/2569 BE (28 December 2026 CE)
# 2. File     : staff.py
# 3. Version  : 1.4
# 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
#               Original by DELTA SYNTH Architecture
# 5. Location : staff.py (Project Root Directory)
# 6. Changes  :
#    - [v1.0] Initial Backend Server, Live Status Hub, Central Tool Coordinator,
#             DiffSinger AI Parallel Companion Controller (Port 20320), and
#             Zero-Downtime Hot-Reload ASGI Host for Program.py (Port 9378).
#    - [v1.1] Set StaffHub.initialized flag so Program.py attaches without duplicating VC/VRAM,
#             add SubprocessCoordinator.terminate_all alias to prevent cancel AttributeError,
#             and align default index_root to assets/indices per AGENTS.md §21.
#    - [v1.2] Fix unresponsive Gradio notifications/queued events in DynamicGradioASGIHost:
#             properly handle ASGI lifespan.startup/shutdown, start Gradio blocks.startup_events()
#             on the running uvicorn loop both at boot and after every Hot-Reload, close old
#             queue tasks on reload to prevent leaks, and debounce file watcher reloads.
#    - [v1.3] Tune Gradio queue status_update_rate=0.1 and concurrency_count=12 for
#             sub-second (<1s) UI status streaming across all tabs.
#    - [v1.4] Reserve DDP port 9379 in _find_available_port() to prevent DiffSinger DDP
#             collisions, expose read-only Gemini/OpenRouter readiness in /api/staff/status
#             and /staff dashboard, and escape ui_status HTML output.
# ==============================================================================

import argparse
import ast
import asyncio
import atexit
from collections import deque
from datetime import datetime
import gc
import html
import importlib
import logging
import os
import shutil
import socket
import subprocess
from subprocess import Popen
import sys
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

# Windows console UTF-8 guard
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _install_windows_asyncio_guard() -> None:
    """ป้องกัน ConnectionResetError [WinError 10054] จาก _ProactorBasePipeTransport บน Windows"""
    if sys.platform != "win32":
        return
    try:
        if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass
    try:
        from asyncio import proactor_events

        _transport_cls = getattr(proactor_events, "_ProactorBasePipeTransport", None)
        if _transport_cls is not None and not getattr(_transport_cls, "_delta_10054_guarded", False):
            _orig_call_lost = _transport_cls._call_connection_lost

            def _safe_call_connection_lost(self, exc):
                try:
                    return _orig_call_lost(self, exc)
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                    return None
                except OSError as os_err:
                    if getattr(os_err, "winerror", None) in (10053, 10054, 10038):
                        return None
                    raise

            _transport_cls._call_connection_lost = _safe_call_connection_lost
            _transport_cls._delta_10054_guarded = True
    except Exception:
        pass


_install_windows_asyncio_guard()

NOW_DIR = os.path.dirname(os.path.abspath(__file__))
if NOW_DIR not in sys.path:
    sys.path.insert(0, NOW_DIR)
if NOW_DIR not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = NOW_DIR + os.pathsep + os.environ.get("PATH", "")

if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for _dll_rel in ("", "runtime", os.path.join("runtime", "Library", "bin")):
        _dll_dir = os.path.join(NOW_DIR, _dll_rel) if _dll_rel else NOW_DIR
        if os.path.isdir(_dll_dir):
            try:
                os.add_dll_directory(_dll_dir)
            except Exception:
                pass

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,0.0.0.0,::1"

LOGS_DIR = os.path.join(NOW_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)
STAFF_LOG_PATH = os.path.join(LOGS_DIR, "staff_backend.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)
logger = logging.getLogger("DELTA_STAFF_HUB")
if not any(
    isinstance(h, logging.FileHandler)
    and os.path.abspath(getattr(h, "baseFilename", "")) == os.path.abspath(STAFF_LOG_PATH)
    for h in logger.handlers
):
    _fh = logging.FileHandler(STAFF_LOG_PATH, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logger.addHandler(_fh)


def _sanitize_path(raw_path: str) -> str:
    if not raw_path or not isinstance(raw_path, str):
        return ""
    cleaned = raw_path.strip().strip('"').strip("'").strip()
    if len(cleaned) > 3 and cleaned.endswith(("\\", "/")):
        cleaned = cleaned.rstrip("\\/")
    return cleaned


def _is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, int(port))) == 0
    except OSError:
        return False


def _is_port_free(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", int(port)))
            return True
    except OSError:
        return False


def _find_available_port(preferred_port: int, reserved: Optional[set] = None) -> int:
    reserved = reserved or set()
    if preferred_port not in reserved and _is_port_free(preferred_port):
        return preferred_port
    for candidate in range(preferred_port + 1, preferred_port + 50):
        if candidate not in reserved and _is_port_free(candidate):
            logger.warning("[WRN] Port %s is in use, switching to %s", preferred_port, candidate)
            return candidate
    return preferred_port


class SubprocessCoordinator:
    """จัดการและติดตามโปรเซสย่อยทั้งหมดของระบบหลังบ้าน (ไม่หายเมื่อ Hot-Reload UI)"""

    def __init__(self):
        self._procs: List[Popen] = []
        self._lock = threading.Lock()

    def register(self, p: Popen) -> Popen:
        with self._lock:
            self._procs.append(p)
        return p

    def unregister(self, p: Popen) -> None:
        with self._lock:
            if p in self._procs:
                self._procs.remove(p)

    def active_pids(self) -> List[int]:
        with self._lock:
            alive = [p for p in self._procs if p.poll() is None]
            self._procs = alive
            return [p.pid for p in alive if p.pid is not None]

    def cleanup_all(self) -> None:
        with self._lock:
            procs = list(self._procs)
            self._procs.clear()
        for p in procs:
            try:
                if p.poll() is None:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                    else:
                        p.terminate()
            except OSError:
                pass

    def terminate_all(self) -> None:
        """Alias ของ cleanup_all() เพื่อความเข้ากันได้กับ Program.py"""
        self.cleanup_all()


class StaffHub:
    """
    ศูนย์กลางระบบหลังบ้าน (Backend Coordinator & Live Status Hub):
    - ถือครอง State หลักของเครื่องมือทั้งหมด (VC, Session, Background Jobs, Subprocesses, DiffSinger)
    - ทำหน้าที่เป็นตัวกลางสื่อสารให้ Program.py และเครื่องมือทั้งหมด
    - คงสถานะและงานเบื้องหลังไว้ครบ 100% แม้จะ Hot-Reload ไฟล์ Program.py กลางคัน
    """

    def __init__(
        self,
        root_dir: str = NOW_DIR,
        rvc_port: int = 9378,
        diffsinger_port: int = 20320,
        python_exe: Optional[str] = None,
    ):
        self.root_dir = os.path.abspath(root_dir)
        self.rvc_port = int(rvc_port)
        self.diffsinger_port = int(diffsinger_port)
        bundled_py = os.path.join(self.root_dir, "runtime", "python.exe")
        self.python_exe = (
            _sanitize_path(python_exe)
            if python_exe
            else (bundled_py if os.path.exists(bundled_py) else sys.executable)
        )
        self.started_at = time.time()
        self._lock = threading.RLock()
        self._events: deque = deque(maxlen=120)

        # Core persistent managers & services (populated on init_services)
        self.initialized: bool = False
        self.subproc_mgr = SubprocessCoordinator()
        self.config: Any = None
        self.vc: Any = None
        self.session_mgr: Any = None
        self.job_mgr: Any = None
        self.i18n: Any = None
        self.tools: Dict[str, Any] = {}

        # Hot-Reload & Companion state
        self.ui_reload_count: int = 0
        self.ui_last_reload: str = "Not loaded yet"
        self.ui_last_error: str = ""
        self.ui_status: str = "INITIALIZING"
        self._reload_callback: Optional[Callable[[], Dict[str, Any]]] = None
        self._diffsinger_proc: Optional[Popen] = None

        atexit.register(self.shutdown)
        self.emit_status("INFO", "StaffHub initialized (Backend Server & Tool Coordinator ready)")

    def emit_status(self, level: str, message: str, source: str = "StaffHub") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        entry = f"[{ts}] [{level}] [{source}] {message}"
        with self._lock:
            self._events.append(entry)
        if level == "ERROR":
            logger.error("%s", entry)
        elif level == "WARN":
            logger.warning("%s", entry)
        else:
            logger.info("%s", entry)

    def get_recent_events(self, limit: int = 25) -> List[str]:
        with self._lock:
            return list(self._events)[-max(1, int(limit)) :]

    def init_core_services(self, cli_args: Optional[argparse.Namespace] = None) -> None:
        """โหลดเครื่องมือและเซอร์วิสหลักครั้งเดียวในระบบหลังบ้าน (ไม่ต้องโหลดใหม่ตอน Hot-Reload UI)"""
        with self._lock:
            if self.config is not None and self.vc is not None:
                return

        default_weight_root = os.path.join(self.root_dir, "assets", "weights")
        default_index_root = os.path.join(self.root_dir, "assets", "indices")
        default_uvr5_root = os.path.join(self.root_dir, "assets", "uvr5_weights")
        default_rmvpe_root = os.path.join(self.root_dir, "assets", "rmvpe")
        os.environ.setdefault("weight_root", default_weight_root)
        os.environ["index_root"] = default_index_root
        os.environ.setdefault("weight_uvr5_root", default_uvr5_root)
        os.environ.setdefault("rmvpe_root", default_rmvpe_root)

        tmp_dir = os.path.join(self.root_dir, "TEMP")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        for d in (tmp_dir, default_index_root, default_weight_root, default_uvr5_root, default_rmvpe_root):
            os.makedirs(d, exist_ok=True)
        os.environ["TEMP"] = tmp_dir

        from configs.config import Config
        from i18n.i18n import I18nAuto
        from infer.modules.session_manager import BackgroundJobManager, SessionBackupManager
        from infer.modules.vc.modules import VC

        cfg = Config()
        if cli_args is not None:
            if getattr(cli_args, "port", None) is not None:
                cfg.listen_port = cli_args.port
            if getattr(cli_args, "colab", False):
                cfg.iscolab = True
            if getattr(cli_args, "noparallel", False):
                cfg.noparallel = True

        with self._lock:
            self.config = cfg
            self.vc = VC(cfg)
            self.session_mgr = SessionBackupManager(self.root_dir)
            self.job_mgr = BackgroundJobManager(self.root_dir)
            self.i18n = I18nAuto()
            self.tools["vc"] = self.vc
            self.tools["session_mgr"] = self.session_mgr
            self.tools["job_mgr"] = self.job_mgr
            self.tools["subproc_mgr"] = self.subproc_mgr
            self.initialized = True

        # Register optional tool modules lazily
        self._register_tool_module("uvr5", "infer.modules.uvr5.modules")
        self._register_tool_module("process_ckpt", "infer.lib.train.process_ckpt")
        self._register_tool_module("openutau_vb_maker", "infer.modules.openutau_vb_maker")
        self._register_tool_module("onnx_export", "infer.modules.onnx.export")
        self.emit_status(
            "OK",
            f"Core services online | Device={getattr(cfg, 'device', 'unknown')} | Tools={sorted(self.tools.keys())}",
        )

    def _register_tool_module(self, name: str, module_path: str) -> None:
        try:
            self.tools[name] = importlib.import_module(module_path)
        except Exception as exc:
            self.emit_status("WARN", f"Optional tool '{name}' deferred: {exc}")

    def run_logged_subprocess(self, cmd: List[str], log_path: str, cwd: Optional[str] = None) -> Popen:
        """เปิดโปรเซสเครื่องมือย่อยแบบ unbuffered และส่งต่อ stdout/stderr ลงไฟล์ Log แบบเรียลไทม์"""
        run_cmd = list(cmd)
        if run_cmd and run_cmd[0] == self.python_exe and "-u" not in run_cmd[1:3]:
            run_cmd.insert(1, "-u")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        proc = self.subproc_mgr.register(
            Popen(
                run_cmd,
                cwd=cwd or self.root_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        )
        self.emit_status("INFO", f"Spawned tool process PID={proc.pid}: {os.path.basename(run_cmd[-1])}")

        def _pump():
            try:
                if proc.stdout is None:
                    return
                with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                    for line in proc.stdout:
                        lf.write(line)
                        lf.flush()
            except OSError:
                pass
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass

        threading.Thread(target=_pump, daemon=True).start()
        return proc

    def clear_vram(self) -> str:
        """คืนหน่วยความจำ VRAM ผ่านศูนย์กลาง StaffHub"""
        try:
            if self.vc is not None and hasattr(self.vc, "_release_loaded_model"):
                self.vc._release_loaded_model(release_hubert=True)
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            self.emit_status("OK", "VRAM and cached models cleared cleanly")
            return "✅ [OK] คืนหน่วยความจำ VRAM เรียบร้อยแล้ว"
        except Exception as exc:
            self.emit_status("ERROR", f"Clear VRAM failed: {exc}")
            return f"❌ [ERR] คืนค่า VRAM ไม่สำเร็จ: {exc}"

    def is_diffsinger_running(self) -> bool:
        if self._diffsinger_proc is not None and self._diffsinger_proc.poll() is None:
            return True
        return _is_port_open(self.diffsinger_port)

    def start_diffsinger(self) -> Dict[str, Any]:
        """เปิด DiffSinger AI WebUI ควบคู่กับ RVC (พอร์ต 20320 ไม่ชนพอร์ต 9378)"""
        if self.is_diffsinger_running():
            return {
                "ok": True,
                "running": True,
                "url": f"http://127.0.0.1:{self.diffsinger_port}",
                "message": f"DiffSinger AI กำลังทำงานอยู่แล้วที่ http://127.0.0.1:{self.diffsinger_port}",
            }

        ds_dir = os.path.join(self.root_dir, "DiffSinger")
        ds_app = os.path.join(ds_dir, "app.py")
        ds_bat = os.path.join(ds_dir, "Start_DiffSinger.bat")
        ds_log = os.path.join(LOGS_DIR, "diffsinger_companion.log")

        if os.path.isfile(ds_app):
            cmd = [self.python_exe, "-u", ds_app, "--port", str(self.diffsinger_port)]
            self._diffsinger_proc = self.run_logged_subprocess(cmd, ds_log, cwd=ds_dir)
            self.emit_status("OK", f"Started DiffSinger AI WebUI in parallel on port {self.diffsinger_port}")
            return {
                "ok": True,
                "running": True,
                "pid": self._diffsinger_proc.pid,
                "url": f"http://127.0.0.1:{self.diffsinger_port}",
                "message": f"🚀 เริ่มเปิด DiffSinger AI WebUI คู่ขนานแล้วที่ http://127.0.0.1:{self.diffsinger_port}",
            }
        if os.path.isfile(ds_bat) and os.name == "nt":
            self._diffsinger_proc = self.subproc_mgr.register(Popen(["cmd", "/c", ds_bat], cwd=ds_dir))
            self.emit_status("OK", f"Launched DiffSinger via Start_DiffSinger.bat (PID={self._diffsinger_proc.pid})")
            return {
                "ok": True,
                "running": True,
                "pid": self._diffsinger_proc.pid,
                "url": f"http://127.0.0.1:{self.diffsinger_port}",
                "message": f"🚀 เริ่มเปิด DiffSinger AI ผ่าน Start_DiffSinger.bat (http://127.0.0.1:{self.diffsinger_port})",
            }
        self.emit_status("WARN", "DiffSinger/app.py not found in workspace")
        return {
            "ok": False,
            "running": False,
            "url": f"http://127.0.0.1:{self.diffsinger_port}",
            "message": "⚠️ ไม่พบไฟล์ DiffSinger\\app.py หรือ Start_DiffSinger.bat ในโฟลเดอร์โปรเจกต์",
        }

    def stop_diffsinger(self) -> Dict[str, Any]:
        if self._diffsinger_proc is None or self._diffsinger_proc.poll() is not None:
            return {"ok": True, "running": self.is_diffsinger_running(), "message": "ไม่มีโปรเซส DiffSinger ที่เปิดจาก StaffHub"}
        try:
            pid = self._diffsinger_proc.pid
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            else:
                self._diffsinger_proc.terminate()
            self.subproc_mgr.unregister(self._diffsinger_proc)
            self._diffsinger_proc = None
            self.emit_status("INFO", f"Stopped DiffSinger companion process (PID={pid})")
            return {"ok": True, "running": False, "message": "🛑 ปิดโปรเซส DiffSinger AI เรียบร้อยแล้ว"}
        except OSError as exc:
            return {"ok": False, "running": self.is_diffsinger_running(), "message": f"❌ ปิด DiffSinger ไม่สำเร็จ: {exc}"}

    def request_ui_reload(self) -> Dict[str, Any]:
        if self._reload_callback is None:
            return {
                "ok": False,
                "message": "⚠️ โหมด Standalone ไม่รองรับ Hot-Reload (กรุณาเปิดโปรแกรมผ่าน staff.py)",
            }
        return self._reload_callback()

    def get_status_snapshot(self) -> Dict[str, Any]:
        uptime_sec = int(time.time() - self.started_at)
        ds_online = self.is_diffsinger_running()
        job_summary = (
            self.job_mgr.list_active_jobs_summary()
            if self.job_mgr is not None and hasattr(self.job_mgr, "list_active_jobs_summary")
            else "พร้อมทำงาน"
        )
        return {
            "backend": "ONLINE",
            "uptime_sec": uptime_sec,
            "rvc_url": f"http://127.0.0.1:{self.rvc_port}",
            "staff_dashboard_url": f"http://127.0.0.1:{self.rvc_port}/staff",
            "diffsinger_port": self.diffsinger_port,
            "diffsinger_online": ds_online,
            "diffsinger_url": f"http://127.0.0.1:{self.diffsinger_port}",
            "ui_status": self.ui_status,
            "ui_reload_count": self.ui_reload_count,
            "ui_last_reload": self.ui_last_reload,
            "ui_last_error": self.ui_last_error,
            "active_pids": self.subproc_mgr.active_pids(),
            "jobs_summary": job_summary,
            "tools_registered": sorted(self.tools.keys()),
            "ai_providers": {
                "gemini_configured": bool(
                    (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
                ),
                "openrouter_configured": bool((os.environ.get("OPENROUTER_API_KEY") or "").strip()),
            },
            "recent_events": self.get_recent_events(15),
        }

    def format_status_banner(self) -> str:
        snap = self.get_status_snapshot()
        ds_tag = f"🟢 Online ({snap['diffsinger_url']})" if snap["diffsinger_online"] else f"⚪ Standby (Port {snap['diffsinger_port']})"
        err_part = f" | ⚠️ UI Error: {snap['ui_last_error']}" if snap["ui_last_error"] else ""
        return (
            f"🛡️ Staff Backend: ONLINE (Uptime {snap['uptime_sec']}s | UI Reloads: #{snap['ui_reload_count']} | "
            f"Active PIDs: {len(snap['active_pids'])}) | 🎵 DiffSinger AI: {ds_tag} | "
            f"📊 Dashboard: {snap['staff_dashboard_url']}{err_part}"
        )

    def shutdown(self) -> None:
        self.subproc_mgr.cleanup_all()


_GLOBAL_HUB: Optional[StaffHub] = None


def get_hub() -> Optional[StaffHub]:
    """คืนค่า StaffHub ปัจจุบันให้ Program.py และเครื่องมือต่างๆ ใช้งานร่วมกัน"""
    return _GLOBAL_HUB


class DynamicGradioASGIHost:
    """
    ASGI Dispatcher แบบ Hot-Swappable:
    - เส้นทาง /staff และ /api/staff/* ทำงานบน Staff Backend ตลอดเวลาไม่มีวันล่มตาม UI
    - เส้นทางอื่นทั้งหมด (/) ส่งต่อไปยัง Gradio UI app ล่าสุดที่โหลดจาก Program.py
    - เมื่อแก้ไข Program.py แล้ว Reload จะสลับ pointer แบบ Atomic โดยไม่รีสตาร์ท Uvicorn
    """

    def __init__(self, hub: StaffHub, staff_api_app: Any, ui_module_name: str = "Program"):
        self.hub = hub
        self.staff_api_app = staff_api_app
        self.ui_module_name = ui_module_name
        self.ui_file_path = os.path.join(hub.root_dir, f"{ui_module_name}.py")
        self._lock = threading.RLock()
        self._current_ui_asgi: Any = None
        self._current_blocks: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._last_mtime: float = self._read_mtime()
        self._watcher_stop = threading.Event()
        self.hub._reload_callback = self.reload_ui

    def _close_blocks_queue(self, blocks: Any) -> None:
        if blocks is None:
            return
        try:
            if getattr(blocks, "enable_queue", False) and getattr(blocks, "_queue", None) is not None:
                blocks._queue.close()
        except Exception as exc:
            self.hub.emit_status("WARN", f"Failed to close previous Gradio queue: {exc}", source="HotReload")

    def _start_blocks_events(self, blocks: Any, mounted_app: Any = None) -> None:
        if blocks is None or getattr(blocks, "_delta_startup_triggered", False):
            return
        try:
            blocks.startup_events()
            blocks._delta_startup_triggered = True
            target_app = mounted_app if mounted_app is not None else self._current_ui_asgi
            if target_app is not None:
                for route in getattr(target_app, "routes", ()):
                    inner_app = getattr(route, "app", None)
                    if inner_app is not None and hasattr(inner_app, "startup_events_triggered"):
                        inner_app.startup_events_triggered = True
            self.hub.emit_status("OK", "Gradio queue and startup events active", source="HotReload")
        except Exception as exc:
            self.hub.emit_status("ERROR", f"Gradio startup_events() failed: {exc}", source="HotReload")

    def _ensure_blocks_started_on_loop(self, blocks: Any, mounted_app: Any = None) -> None:
        if blocks is None or getattr(blocks, "_delta_startup_triggered", False):
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            self._start_blocks_events(blocks, mounted_app)
        else:
            loop.call_soon_threadsafe(self._start_blocks_events, blocks, mounted_app)

    def _read_mtime(self) -> float:
        try:
            return os.path.getmtime(self.ui_file_path)
        except OSError:
            return 0.0

    def validate_ui_syntax(self) -> Optional[str]:
        """ตรวจไวยากรณ์ Program.py ด้วย ast.parse ก่อนโหลด เพื่อไม่ให้โค้ดที่แก้ค้างทำ UI พัง"""
        if not os.path.isfile(self.ui_file_path):
            return f"UI file not found: {self.ui_file_path}"
        try:
            with open(self.ui_file_path, "r", encoding="utf-8") as f:
                ast.parse(f.read(), filename=self.ui_file_path)
            return None
        except SyntaxError as exc:
            return f"SyntaxError at line {exc.lineno}: {exc.msg}"
        except OSError as exc:
            return f"IOError reading UI file: {exc}"

    def reload_ui(self) -> Dict[str, Any]:
        """Hot-Reload ไฟล์ Program.py โดยไม่ต้องรีสตาร์ทเซิร์ฟเวอร์"""
        with self._lock:
            syntax_err = self.validate_ui_syntax()
            if syntax_err:
                self.hub.ui_last_error = syntax_err
                self.hub.ui_status = "DEGRADED (KEEPING PREVIOUS UI)"
                self.hub.emit_status("ERROR", f"UI Hot-Reload aborted: {syntax_err}", source="HotReload")
                return {"ok": False, "error": syntax_err, "reload_count": self.hub.ui_reload_count}

            try:
                import gradio as gr
                from fastapi import FastAPI

                if self.ui_module_name in sys.modules:
                    ui_mod = importlib.reload(sys.modules[self.ui_module_name])
                else:
                    ui_mod = importlib.import_module(self.ui_module_name)

                if not hasattr(ui_mod, "build_ui"):
                    raise AttributeError(f"{self.ui_module_name}.py must define build_ui(hub=None)")

                blocks = ui_mod.build_ui(self.hub)
                try:
                    blocks = blocks.queue(default_concurrency_limit=12, max_size=64, status_update_rate=0.1)
                except TypeError:
                    try:
                        blocks = blocks.queue(concurrency_count=12, max_size=64, status_update_rate=0.1)
                    except TypeError:
                        try:
                            blocks = blocks.queue(concurrency_count=12, max_size=64)
                        except TypeError:
                            try:
                                blocks = blocks.queue(max_size=64)
                            except TypeError:
                                blocks = blocks.queue()

                sub_app = FastAPI(title="DELTA RVC WebUI")
                mounted = gr.mount_gradio_app(sub_app, blocks, path="/")

                old_blocks = self._current_blocks
                self._current_blocks = blocks
                self._current_ui_asgi = mounted
                if old_blocks is not None and old_blocks is not blocks:
                    self._close_blocks_queue(old_blocks)
                self._ensure_blocks_started_on_loop(blocks, mounted)
                self._last_mtime = self._read_mtime()
                self.hub.ui_reload_count += 1
                self.hub.ui_last_reload = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.hub.ui_last_error = ""
                self.hub.ui_status = "ACTIVE"
                self.hub.emit_status(
                    "OK",
                    f"Hot-Reloaded {self.ui_module_name}.py cleanly (Reload #{self.hub.ui_reload_count}) — Server stayed ONLINE!",
                    source="HotReload",
                )
                return {
                    "ok": True,
                    "reload_count": self.hub.ui_reload_count,
                    "reloaded_at": self.hub.ui_last_reload,
                    "message": f"✅ รีโหลดหน้า UI ({self.ui_module_name}.py) สำเร็จครั้งที่ #{self.hub.ui_reload_count} โดยไม่ต้องรีสตาร์ทเซิร์ฟเวอร์",
                }
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                self.hub.ui_last_error = err_msg
                self.hub.ui_status = "ERROR (KEEPING PREVIOUS UI)"
                self.hub.emit_status("ERROR", f"UI Hot-Reload failed: {err_msg}\n{traceback.format_exc()}", source="HotReload")
                return {"ok": False, "error": err_msg, "reload_count": self.hub.ui_reload_count}

    def start_watcher(self, interval_sec: float = 1.5) -> None:
        """เฝ้าดูการบันทึกไฟล์ Program.py อัตโนมัติพร้อม debounce เพื่อ Hot-Reload UI ทันที"""

        def _watch():
            while not self._watcher_stop.wait(interval_sec):
                cur_mtime = self._read_mtime()
                if cur_mtime > 0 and cur_mtime != self._last_mtime:
                    # รอให้ไฟล์หยุดเปลี่ยนแปลง (debounce) กันการ reload ซ้ำซ้อนระหว่างบันทึกไฟล์
                    time.sleep(0.45)
                    stable_mtime = self._read_mtime()
                    if stable_mtime != cur_mtime:
                        continue
                    self._last_mtime = stable_mtime
                    self.hub.emit_status("INFO", f"Detected update in {self.ui_module_name}.py -> auto Hot-Reloading UI...", source="Watcher")
                    self.reload_ui()

        threading.Thread(target=_watch, daemon=True).start()

    def stop_watcher(self) -> None:
        self._watcher_stop.set()

    async def __call__(self, scope, receive, send):
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            self._loop = asyncio.get_running_loop()
            while True:
                message = await receive()
                msg_type = message.get("type")
                if msg_type == "lifespan.startup":
                    with self._lock:
                        cur_blocks = self._current_blocks
                        cur_ui_app = self._current_ui_asgi
                    if cur_blocks is not None:
                        self._start_blocks_events(cur_blocks, cur_ui_app)
                    await send({"type": "lifespan.startup.complete"})
                elif msg_type == "lifespan.shutdown":
                    with self._lock:
                        cur_blocks = self._current_blocks
                    self._close_blocks_queue(cur_blocks)
                    await send({"type": "lifespan.shutdown.complete"})
                    return

        if scope_type in ("http", "websocket"):
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.get_running_loop()
        path = scope.get("path", "") if scope_type in ("http", "websocket") else ""
        if path == "/staff" or path.startswith("/staff/") or path.startswith("/api/staff/"):
            await self.staff_api_app(scope, receive, send)
            return

        with self._lock:
            ui_app = self._current_ui_asgi
            cur_blocks = self._current_blocks
        if ui_app is None:
            if scope_type == "http":
                safe_err = html.escape(str(self.hub.ui_last_error or ""))
                body = (
                    f"<html><body style='background:#141418;color:#f0f0f0;font-family:sans-serif;padding:24px'>"
                    f"<h2>DELTA Staff Backend is ONLINE (UI Standby)</h2>"
                    f"<p>Program.py could not be loaded: <code>{safe_err}</code></p>"
                    f"<p><a style='color:#ff6644' href='/staff'>Open Staff Backend Control Dashboard</a></p>"
                    f"</body></html>"
                ).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [(b"content-type", b"text/html; charset=utf-8")],
                    }
                )
                await send({"type": "http.response.body", "body": body})
            return

        if cur_blocks is not None and not getattr(cur_blocks, "_delta_startup_triggered", False):
            self._start_blocks_events(cur_blocks, ui_app)

        await ui_app(scope, receive, send)


def create_staff_api_app(hub: StaffHub):
    """สร้าง FastAPI Control & Status Dashboard ของ Staff Backend"""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    api = FastAPI(title="DELTA SYNTH Staff Backend & Status Hub")

    @api.get("/api/staff/status")
    def api_status():
        return JSONResponse(hub.get_status_snapshot())

    @api.post("/api/staff/reload-ui")
    def api_reload_ui():
        return JSONResponse(hub.request_ui_reload())

    @api.get("/api/staff/diffsinger/status")
    def api_ds_status():
        return JSONResponse(
            {
                "running": hub.is_diffsinger_running(),
                "port": hub.diffsinger_port,
                "url": f"http://127.0.0.1:{hub.diffsinger_port}",
            }
        )

    @api.post("/api/staff/diffsinger/start")
    def api_ds_start():
        return JSONResponse(hub.start_diffsinger())

    @api.post("/api/staff/diffsinger/stop")
    def api_ds_stop():
        return JSONResponse(hub.stop_diffsinger())

    @api.post("/api/staff/clear-vram")
    def api_clear_vram():
        return JSONResponse({"ok": True, "message": hub.clear_vram()})

    @api.get("/staff", response_class=HTMLResponse)
    def staff_dashboard():
        snap = hub.get_status_snapshot()
        events_html = html.escape("\n".join(snap["recent_events"]))
        err_html = html.escape(str(snap["ui_last_error"] or "None"))
        ui_status_html = html.escape(str(snap["ui_status"] or "UNKNOWN"))
        ds_badge = "ONLINE" if snap["diffsinger_online"] else "STANDBY"
        ai_info = snap.get("ai_providers", {})
        gemini_badge = "READY" if ai_info.get("gemini_configured") else "NOT SET"
        openrouter_badge = "READY" if ai_info.get("openrouter_configured") else "NOT SET"
        return HTMLResponse(
            f"""<!DOCTYPE html>
<html lang="th"><head><meta charset="utf-8"><title>DELTA Staff Backend Hub</title>
<style>
body{{background:#111116;color:#f0f0f5;font-family:'Leelawadee UI',sans-serif;margin:0;padding:24px}}
.card{{background:#1b1b22;border:1px solid #333;border-radius:10px;padding:18px;margin-bottom:16px}}
.btn{{background:#cc2200;color:#fff;border:none;padding:10px 16px;border-radius:6px;cursor:pointer;margin-right:8px;font-weight:bold}}
.btn2{{background:#2b3a4a;color:#fff;border:none;padding:10px 16px;border-radius:6px;cursor:pointer;margin-right:8px}}
pre{{background:#0b0b0e;color:#9ef5a8;padding:12px;border-radius:6px;overflow-x:auto;font-family:Consolas,monospace;font-size:13px}}
a{{color:#ff7755}}
</style></head><body>
<h1>🛡️ DELTA SYNTH — Staff Backend & Status Hub (v1.4)</h1>
<div class="card">
  <p><b>RVC WebUI:</b> <a href="/" target="_blank">{snap['rvc_url']}</a> | <b>UI Status:</b> {ui_status_html} (Reloads: #{snap['ui_reload_count']})</p>
  <p><b>DiffSinger AI Companion:</b> <a href="{snap['diffsinger_url']}" target="_blank">{snap['diffsinger_url']}</a> [{ds_badge}]</p>
  <p><b>AI Assistants:</b> Gemini [{gemini_badge}] | OpenRouter [{openrouter_badge}]</p>
  <p><b>Uptime:</b> {snap['uptime_sec']}s | <b>Active Tool PIDs:</b> {snap['active_pids']}</p>
  <p><b>UI Last Error:</b> <code>{err_html}</code></p>
  <button class="btn" onclick="callApi('/api/staff/reload-ui')">🔄 Hot-Reload Program.py UI</button>
  <button class="btn2" onclick="callApi('/api/staff/diffsinger/start')">🎵 Start DiffSinger AI (:20320)</button>
  <button class="btn2" onclick="callApi('/api/staff/diffsinger/stop')">🛑 Stop DiffSinger AI</button>
  <button class="btn2" onclick="callApi('/api/staff/clear-vram')">🧹 Clear VRAM</button>
  <p id="msg" style="margin-top:10px;color:#ffd166"></p>
</div>
<div class="card">
  <h3>📜 Recent Backend Status Events</h3>
  <pre>{events_html}</pre>
</div>
<script>
async function callApi(url){{
  document.getElementById('msg').textContent = 'Processing...';
  const r = await fetch(url, {{method:'POST'}});
  const d = await r.json();
  document.getElementById('msg').textContent = d.message || d.error || JSON.stringify(d);
  setTimeout(()=>location.reload(), 900);
}}
</script></body></html>"""
        )

    return api


def _parse_args():
    parser = argparse.ArgumentParser(description="DELTA SYNTH Staff Backend Server & Hot-Reload Host")
    parser.add_argument("--port", type=int, default=9378)
    parser.add_argument("--diffsinger-port", type=int, default=20320)
    parser.add_argument("--host", type=str, default=os.getenv("RVC_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--pycmd", type=str, default=None)
    parser.add_argument("--colab", action="store_true", default=False)
    parser.add_argument("--noparallel", action="store_true", default=False)
    parser.add_argument("--no-watch", action="store_true", default=False)
    parser.add_argument("--noautoopen", action="store_true", default=False)
    args, _ = parser.parse_known_args()
    return args


def main():
    global _GLOBAL_HUB
    args = _parse_args()
    target_port = _find_available_port(args.port, reserved={args.diffsinger_port, 9379})
    hub = StaffHub(
        root_dir=NOW_DIR,
        rvc_port=target_port,
        diffsinger_port=args.diffsinger_port,
        python_exe=args.pycmd,
    )
    _GLOBAL_HUB = hub
    hub.init_core_services(args)

    staff_api = create_staff_api_app(hub)
    asgi_host = DynamicGradioASGIHost(hub, staff_api, ui_module_name="Program")
    reload_res = asgi_host.reload_ui()
    if not reload_res.get("ok"):
        hub.emit_status("WARN", f"Initial UI load had an error; /staff dashboard remains online: {reload_res.get('error')}")

    if not args.no_watch:
        asgi_host.start_watcher(interval_sec=1.5)

    import uvicorn
    import webbrowser

    url = f"http://{args.host}:{target_port}"
    hub.emit_status("OK", f"Staff Backend Server listening on {url} (Dashboard: {url}/staff | DiffSinger: :{args.diffsinger_port})")
    if not args.noautoopen and not getattr(hub.config, "noautoopen", False) and not args.colab:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    try:
        uvicorn.run(asgi_host, host=args.host, port=target_port, log_level="warning")
    finally:
        asgi_host.stop_watcher()
        hub.shutdown()


if __name__ == "__main__":
    main()
