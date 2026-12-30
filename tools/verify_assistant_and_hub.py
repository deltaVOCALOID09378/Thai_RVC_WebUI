# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date        : 30/12/2569 BE (30 December 2026 CE)
# 2. File Name   : verify_assistant_and_hub.py
# 3. Version     : v1.9
# 4. Target Path : tools/verify_assistant_and_hub.py
# 5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#                  Original by Patiphat Wongyai (Delta)
# 6. Purpose     : สคริปต์ตรวจสอบความสมบูรณ์ของระบบทั้งโหมด Standalone (Program.py v5.4
#                  ไม่มี staff.py) และโหมด Unified StaffHub (เมื่อมี staff.py),
#                  AST/py_compile, configs/config.json (§21), AI Assistant v1.2.0,
#                  Standalone Tools (scan_cpu_gpu.py & Prepare_Pretrained_Models.py)
#                  และโมดูลหลัก RVC/Session/OpenUtau โดยไม่บังคับเปิด Gradio ซ้อน
# ==============================================================================

from __future__ import annotations

import ast
import json
import os
import pathlib
import py_compile
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGETS = [
    "tools/gemini_live_assistant.py",
    "staff.py",
    "Program.py",
    "scan_cpu_gpu.py",
    "Prepare_Pretrained_Models.py",
    "infer/modules/vc/utils.py",
    "infer/modules/vc/modules.py",
    "infer/modules/session_manager.py",
    "infer/modules/openutau_vb_maker.py",
    "tools/app.py",
    "utils.py",
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    has_staff = (ROOT / "staff.py").is_file()
    program_src = (ROOT / "Program.py").read_text(encoding="utf-8")
    has_unified_hub = has_staff and ("class StaffHub" in program_src)

    print("=== [1] AST & py_compile Check ===")
    active_targets = [rel for rel in TARGETS if rel != "staff.py" or has_staff]
    for rel in active_targets:
        p = ROOT / rel
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=rel)
        py_compile.compile(str(p), doraise=True)
        print(f"  PASS  {rel}")
    if not has_staff:
        print("  SKIP  staff.py (Standalone Program.py mode — no staff.py present)")

    print("\n=== [2] AGENTS.md §21 Config Check ===")
    cfg = json.loads((ROOT / "configs" / "config.json").read_text(encoding="utf-8"))
    idx_path = str(cfg.get("index_path", ""))
    assert "logs/" not in idx_path.lower().replace("\\", "/"), f"Forbidden logs/ in config.json: {idx_path}"
    print(f"  PASS  configs/config.json index_path={idx_path}")

    print("\n=== [3] StudioActionDispatcher & UnifiedStudioAIHub v1.2.0 ===")
    from tools.gemini_live_assistant import StudioActionDispatcher, UnifiedStudioAIHub

    disp = StudioActionDispatcher(root_dir=ROOT)
    assert disp.detect_intent("เช็คสถานะระบบ") == ("get_system_status", {})
    assert disp.detect_intent("ดูรายชื่อโมเดลและดัชนี") == ("list_models", {})
    assert disp.detect_intent("คืนค่า VRAM") == ("clear_vram", {})
    assert disp.detect_intent("VRAM คืออะไร") is None, "Definition question must NOT trigger clear_vram!"
    assert disp.detect_intent("เปิด DiffSinger") == ("start_diffsinger", {})
    assert disp.detect_intent("รีโหลดหน้า UI") == ("reload_ui", {})
    assert disp.detect_intent("ตรวจ Error ล่าสุด") == ("check_notifications", {})
    assert disp.detect_intent("แนะนำการตั้งค่า ชายไปหญิง")[0] == "recommend_preset"

    ai = UnifiedStudioAIHub()
    r1 = ai.chat_turn("สวัสดีครับ", prefer="offline")
    assert r1["history_turns"] == 1 and "ท่านเดลต้า" in r1["reply"]
    r2 = ai.chat_turn("ดูรายชื่อโมเดลและดัชนี", prefer="offline")
    assert r2["action_executed"] == "list_models" and r2["history_turns"] == 2
    r3 = ai.chat_turn("แนะนำการตั้งค่า ชายไปหญิง", prefer="offline")
    assert r3["action_executed"] == "recommend_preset" and "+12" in r3["reply"]
    ai.reset()
    assert ai.status()["history_turns"] == 0
    print("  PASS  Multi-turn memory, intent routing, safety guards, and reset verified")

    if not has_unified_hub:
        print("\n=== [4] Standalone Tools & Core Modules Check (No staff.py Mode) ===")
        import scan_cpu_gpu
        import Prepare_Pretrained_Models
        import utils as _utils_mod
        from infer.modules.vc import utils as _vc_utils
        from infer.modules.session_manager import SessionBackupManager
        from infer.modules.openutau_vb_maker import resolve_vb_source_dir

        assert callable(scan_cpu_gpu.main) and callable(scan_cpu_gpu.run_hardware_scan_report)
        pt_rep = Prepare_Pretrained_Models.check_pretrained_models_report()
        assert "RVC Core/Pretrained/UVR5" in pt_rep, "Prepare_Pretrained_Models report check failed"
        assert hasattr(_utils_mod, "PoliteLogger")
        assert callable(_vc_utils.get_index_path_from_model)
        assert callable(resolve_vb_source_dir)
        assert SessionBackupManager is not None

        # Verify AGENTS.md §21 guard in both infer/modules/vc/utils.py & utils.py and Program.py source
        old_idx_env = os.environ.get("index_root")
        try:
            os.environ["index_root"] = str(ROOT / "logs" / "AndromedaAI_v3_Clean")
            got_vc = _vc_utils.get_index_path_from_model("AndromedaAI_v3_Clean.pth")
            got_u = _utils_mod.get_index_path_from_model("AndromedaAI_v3_Clean.pth")
            assert "logs" not in got_vc.lower().replace("\\", "/"), f"vc.utils leaked logs/: {got_vc}"
            assert "logs" not in got_u.lower().replace("\\", "/"), f"utils.py leaked logs/: {got_u}"
        finally:
            if old_idx_env is None:
                os.environ.pop("index_root", None)
            else:
                os.environ["index_root"] = old_idx_env

        assert 'DEFAULT_INDEX_ROOT = os.path.join(now_dir, "assets", "indices")' in program_src, (
            "Program.py must use assets/indices as DEFAULT_INDEX_ROOT per AGENTS.md §21"
        )
        assert 'f"trained_IVF' not in program_src and 'f"added_IVF' not in program_src, (
            "Program.py must not write trained_IVF*/added_IVF* under logs/ per AGENTS.md §21"
        )
        assert "os.replace(tmp_index_path, final_index_path)" in program_src, (
            "Program.py train_index must use atomic write (.tmp -> os.replace) per AGENTS.md §21"
        )

        print("  PASS  Standalone tools, core modules & AGENTS.md §21 (assets/indices + atomic write + logs/ block) verified")
        print("  SKIP  [4-9] Unified StaffHub / Program.py v9.x checks skipped cleanly in Standalone mode")
        print("\n[ALL CHECKS PASSED]")
        return 0

    print("\n=== [4] StaffHub v1.8 Routes & Tuple Typing ===")
    import staff

    hub = staff.StaffHub(root_dir=str(ROOT))
    api = staff.create_staff_api_app(hub)
    paths = {getattr(r, "path", "") for r in api.routes}
    for req_path in (
        "/api/staff/status",
        "/api/staff/assistant/status",
        "/api/staff/assistant/chat",
        "/api/staff/assistant/reset",
    ):
        assert req_path in paths, f"Missing route: {req_path}"
    chat_res = hub.ask_assistant("เช็คสถานะระบบ", prefer="offline")
    assert chat_res.get("ok") is True and chat_res.get("action_executed") == "get_system_status"
    print("  PASS  StaffHub v1.8 assistant integration & FastAPI routes verified")

    print("\n=== [5] infer/modules/vc/utils.py Prefix Guard ===")
    from infer.modules.vc import utils as vc_utils

    old_env = os.environ.get("index_root")
    try:
        os.environ["index_root"] = str(ROOT / "logs" / "AndromedaAI_v3_Clean")
        got = vc_utils.get_index_path_from_model("AndromedaAI_v3_Clean.pth")
        assert "logs" not in got.lower().replace("\\", "/"), f"Returned logs path: {got}"
    finally:
        if old_env is None:
            os.environ.pop("index_root", None)
        else:
            os.environ["index_root"] = old_env
    print("  PASS  Subfolder under logs/ blocked cleanly per AGENTS.md §21")

    print("\n=== [6] Program.py v9.3 build_ui() & Gradio 3.34 Relative-URL Guard ===")
    import re
    import tempfile
    import Program
    from utils import PoliteLogger, resolve_relocated_path, _is_within_root
    from infer.modules.session_manager import SessionBackupManager
    from infer.modules.openutau_vb_maker import resolve_vb_source_dir

    _orig_build_save = Program.session_mgr.save_fields
    try:
        Program.session_mgr.save_fields = lambda _fields: ""
        blocks = Program.build_ui(hub)
    finally:
        Program.session_mgr.save_fields = _orig_build_save
    assert blocks is not None
    cfg_ui = blocks.get_config_file()
    rel_link_re = re.compile(r'\[[^\]]+\]\((/(?!/)[^)\s]*)\)|href\s*=\s*["\'](/(?!/)[^"\']*)["\']', re.I)
    sid0_val = None
    idx2_val = None
    q_models = {}
    q_indices = {}
    for comp in cfg_ui.get("components", []):
        props = comp.get("props", {})
        val = str(props.get("value") or "")
        bad_m = rel_link_re.search(val)
        assert bad_m is None, (
            f"Gradio 3.34 fatal relative URL found in component {comp.get('id')}: {bad_m.group(0)}"
        )
        lbl = str(props.get("label") or "")
        if "Select Target Voice" in lbl:
            sid0_val = props.get("value")
        elif "Auto-Select Index Path" in lbl:
            idx2_val = props.get("value")
        elif "Queue #1 Model" in lbl:
            q_models[1] = props.get("value")
        elif "Queue #1 Index" in lbl:
            q_indices[1] = props.get("value")
        elif "Queue #2 Model" in lbl:
            q_models[2] = props.get("value")
        elif "Queue #2 Index" in lbl:
            q_indices[2] = props.get("value")
        elif "Queue #3 Model" in lbl:
            q_models[3] = props.get("value")
        elif "Queue #3 Index" in lbl:
            q_indices[3] = props.get("value")
    if sid0_val:
        expected_idx2 = Program.get_index_path_from_model(sid0_val)
        if expected_idx2 and expected_idx2 in Program.index_paths:
            assert idx2_val == expected_idx2, (
                f"Restored sid0='{sid0_val}' must pair file_index2='{expected_idx2}', got {idx2_val!r}"
            )
    for slot_i in (1, 2, 3):
        qm = q_models.get(slot_i)
        if qm:
            assert qm in Program.names, f"Queue #{slot_i} model {qm!r} must be normalized against available weights"
            exp_qi = Program.get_index_path_from_model(qm)
            if exp_qi and exp_qi in Program.index_paths:
                assert q_indices.get(slot_i) == exp_qi, (
                    f"Queue #{slot_i} model '{qm}' must pair index '{exp_qi}', got {q_indices.get(slot_i)!r}"
                )
    print("  PASS  Program.build_ui() succeeded with 0 fatal relative anchor links & paired sid0/q1-q3 auto-indices")

    print("\n=== [7] Relocated Path Auto-Heal & Clean Validation Diagnostics ===")
    real_test_wav = ROOT / "For OpenUtau VB Making" / "Test6.wav"
    real_en_dir = ROOT / "For OpenUtau VB Making" / "A Voicebank File" / "EN"
    if real_test_wav.is_file():
        dup_path = str(ROOT / ROOT.name / "For OpenUtau VB Making" / "Test6.wav")
        healed_dup = resolve_relocated_path(dup_path, str(ROOT))
        assert os.path.normcase(healed_dup) == os.path.normcase(str(real_test_wav)), f"Dup heal failed: {healed_dup}"

        quoted_dup = f'  "{dup_path}"  '
        healed_quoted = resolve_relocated_path(quoted_dup, str(ROOT))
        assert os.path.normcase(healed_quoted) == os.path.normcase(str(real_test_wav)), f"Quoted heal failed: {healed_quoted}"

        cross_drive = rf"D:\OldBackup\{ROOT.name}\For OpenUtau VB Making\Test6.wav"
        healed_cross = resolve_relocated_path(cross_drive, str(ROOT))
        assert os.path.normcase(healed_cross) == os.path.normcase(str(real_test_wav)), f"Cross-drive heal failed: {healed_cross}"

        rel_wav = r"For OpenUtau VB Making\Test6.wav"
        healed_rel = resolve_relocated_path(rel_wav, str(ROOT))
        assert os.path.normcase(healed_rel) == os.path.normcase(str(real_test_wav)), f"Relative heal failed: {healed_rel}"

        drive_rel_wav = r"\For OpenUtau VB Making\Test6.wav"
        healed_drive_rel = resolve_relocated_path(drive_rel_wav, str(ROOT))
        assert os.path.normcase(healed_drive_rel) == os.path.normcase(str(real_test_wav)), f"Drive-relative heal failed: {healed_drive_rel}"

        slash_rel_wav = "/For OpenUtau VB Making/Test6.wav"
        healed_slash_rel = resolve_relocated_path(slash_rel_wav, str(ROOT))
        assert os.path.normcase(healed_slash_rel) == os.path.normcase(str(real_test_wav)), f"Slash-relative heal failed: {healed_slash_rel}"

    if real_en_dir.is_dir():
        old_ver_en = rf"E:\{ROOT.name}_v.1.1\For OpenUtau VB Making\A Voicebank File\EN"
        healed_en = resolve_vb_source_dir(str(ROOT), old_ver_en)
        assert os.path.normcase(healed_en) == os.path.normcase(str(real_en_dir)), f"VB source heal failed: {healed_en}"

    real_vb_dir = ROOT / "For OpenUtau VB Making" / "A Voicebank File"
    if real_vb_dir.is_dir():
        drive_rel_vb = r"\For OpenUtau VB Making\A Voicebank File"
        healed_vb_rel = resolve_vb_source_dir(str(ROOT), drive_rel_vb)
        assert os.path.normcase(healed_vb_rel) == os.path.normcase(str(real_vb_dir)), f"VB drive-relative heal failed: {healed_vb_rel}"

    # Boundary & security edge cases (empty, missing, traversal, UNC non-hijack, drive-root containment)
    assert resolve_relocated_path("", str(ROOT)) == ""
    assert resolve_relocated_path(None, str(ROOT)) == ""
    missing_path = str(ROOT / "definitely_missing_xyz_999.wav")
    assert resolve_relocated_path(missing_path, str(ROOT)) == missing_path
    traversal_path = str(ROOT / ROOT.name / ".." / "Windows" / "System32" / "cmd.exe")
    assert os.path.normcase(resolve_relocated_path(traversal_path, str(ROOT))) == os.path.normcase(traversal_path)
    unc_path = rf"\\nonexistent-unc-host\share\{ROOT.name}\For OpenUtau VB Making\Test6.wav"
    assert resolve_relocated_path(unc_path, str(ROOT)) == unc_path, "UNC path must never be hijacked to local root"
    assert resolve_vb_source_dir(str(ROOT), unc_path) == unc_path, "VB resolver must preserve UNC path"
    if os.name == "nt":
        assert _is_within_root(r"E:\Thai_RVC_WebUI\utils.py", os.path.normcase("E:\\")), "Drive-root containment failed"
        assert not _is_within_root(r"C:\Windows\System32\cmd.exe", os.path.normcase(os.path.realpath(str(ROOT)))), "Cross-drive escape not blocked"

    # PoliteLogger: clean validation error (no fake offending code) vs real exception (keeps offending code)
    val_msg = PoliteLogger.web_event("ERROR", "ไม่พบไฟล์ทดสอบ", context="TestValidation", cause="test", action="test")
    assert "โค้ดเจ้าปัญหา" not in val_msg and "Offending Code" not in val_msg, f"Unexpected offending code in validation msg:\n{val_msg}"
    try:
        raise RuntimeError("synthetic boom")
    except RuntimeError as _syn_exc:
        exc_msg = PoliteLogger.web_event("ERROR", "เกิดข้อผิดพลาดจริง", context="TestException", exc=_syn_exc, include_code=True)
    assert "โค้ดเจ้าปัญหา" in exc_msg and "synthetic boom" in exc_msg, f"Missing offending code in exception msg:\n{exc_msg}"
    err_helper_msg = PoliteLogger.error("ทดสอบ error helper")
    assert "โค้ดเจ้าปัญหา" in err_helper_msg, "PoliteLogger.error() must retain offending code snippet"

    # SessionBackupManager isolated auto-heal test
    with tempfile.TemporaryDirectory() as tmp_root:
        proj = pathlib.Path(tmp_root) / "Thai_RVC_WebUI"
        wav_dir = proj / "For OpenUtau VB Making"
        wav_dir.mkdir(parents=True)
        wav_file = wav_dir / "Test6.wav"
        wav_file.write_bytes(b"RIFF")
        sess_dir = proj / "logs" / "session_backups"
        sess_dir.mkdir(parents=True)
        stale_json = {
            "input_audio0": str(proj / "Thai_RVC_WebUI" / "For OpenUtau VB Making" / "Test6.wav"),
            "ou_source_dir": str(pathlib.Path(tmp_root) / "Thai_RVC_WebUI_v.1.1" / "For OpenUtau VB Making"),
            "opt_input": r"D:\NonExistentOutput\ShouldStayUntouched",
        }
        (sess_dir / "latest_session.json").write_text(json.dumps(stale_json), encoding="utf-8")
        mgr = SessionBackupManager(str(proj))
        assert os.path.normcase(mgr.get_value("input_audio0")) == os.path.normcase(str(wav_file))
        assert os.path.normcase(mgr.get_value("ou_source_dir")) == os.path.normcase(str(wav_dir))
        assert mgr.get_value("opt_input") == r"D:\NonExistentOutput\ShouldStayUntouched"
        reloaded_disk = json.loads((sess_dir / "latest_session.json").read_text(encoding="utf-8"))
        assert os.path.normcase(reloaded_disk["input_audio0"]) == os.path.normcase(str(wav_file))

    # Program.vc_single_safe() end-to-end validation checks (without mutating real latest_session.json)
    orig_save_fields = Program.session_mgr.save_fields
    try:
        Program.session_mgr.save_fields = lambda _fields: ""
        # Case A: relocated path heals past file-not-found check cleanly (reaches model check, no fake offending code)
        if real_test_wav.is_file():
            dup_path = str(ROOT / ROOT.name / "For OpenUtau VB Making" / "Test6.wav")
            out_a = list(Program.vc_single_safe("", 0, dup_path, "", 0, None, "rmvpe", "", "", 0.75, 3, 0, 0.25, 0.40))
            last_log_a = out_a[-1][0]
            assert "ไม่พบไฟล์เสียงต้นฉบับที่ระบุ" not in last_log_a, f"Relocated path should have healed:\n{last_log_a}"
            assert "ซ่อมพาธไฟล์เสียง" in last_log_a, f"Expected auto-heal notice:\n{last_log_a}"
            assert "โค้ดเจ้าปัญหา" not in last_log_a, f"Validation error must not print fake offending code:\n{last_log_a}"
        # Case B: genuinely missing file reports clean error with NO fake offending code
        out_b = list(Program.vc_single_safe("", 0, missing_path, "", 0, None, "rmvpe", "", "", 0.75, 3, 0, 0.25, 0.40))
        last_log_b = out_b[-1][0]
        assert "ไม่พบไฟล์เสียงต้นฉบับที่ระบุ" in last_log_b, f"Expected missing-file error:\n{last_log_b}"
        assert "โค้ดเจ้าปัญหา" not in last_log_b, f"Missing-file error must not print fake offending code:\n{last_log_b}"
        # Case C: empty input path reports clean error with NO fake offending code
        out_c = list(Program.vc_single_safe("", 0, "", "", 0, None, "rmvpe", "", "", 0.75, 3, 0, 0.25, 0.40))
        last_log_c = out_c[-1][0]
        assert "ยังไม่ได้ระบุเส้นทางไฟล์เสียงต้นฉบับ" in last_log_c
        assert "โค้ดเจ้าปัญหา" not in last_log_c

        # Case D: vc_single_safe() CMD-MODEL telemetry reports real vc.version, auto-index, and status="error" on None audio
        if real_test_wav.is_file():
            captured_status = []
            orig_cmd_status = Program.cmd_model_status
            orig_ensure = Program.vc.ensure_model_loaded
            orig_vc_single = Program.vc.vc_single
            orig_vc_ver = getattr(Program.vc, "version", None)
            try:
                Program.cmd_model_status = lambda **kw: captured_status.append(kw) or ""
                Program.vc.ensure_model_loaded = lambda _sid: True
                Program.vc.version = "v1"
                fake_idx2 = "E:/Thai_RVC_WebUI/assets/indices/AndromedaAI_v3_Clean.index"

                # Subcase D1: internal failure returning (err_msg, None) must report status="error"
                Program.vc.vc_single = lambda *a, **kw: ("synthetic render error", None)
                list(Program.vc_single_safe("FakeModel.pth", 0, str(real_test_wav), "", 0, None, "rmvpe", "", fake_idx2, 0.75, 3, 0, 0.25, 0.40))
                assert len(captured_status) == 2, f"Expected 2 cmd_model_status calls, got {len(captured_status)}"
                assert captured_status[0]["version"] == "v1" and captured_status[0]["index_path"] == fake_idx2
                assert captured_status[0]["status"] == "processing"
                assert captured_status[1]["status"] == "error", f"Failed render must not report completed: {captured_status[1]}"

                # Subcase D2: success returning (info, (sr, wav)) must report status="completed" with version & auto-index
                captured_status.clear()
                Program.vc.vc_single = lambda *a, **kw: ("ok", (40000, [0.0]))
                list(Program.vc_single_safe("FakeModel.pth", 0, str(real_test_wav), "", 0, None, "rmvpe", "", fake_idx2, 0.75, 3, 0, 0.25, 0.40))
                assert captured_status[-1]["status"] == "completed"
                assert captured_status[-1]["version"] == "v1"
                assert captured_status[-1]["index_path"] == fake_idx2
            finally:
                Program.cmd_model_status = orig_cmd_status
                Program.vc.ensure_model_loaded = orig_ensure
                Program.vc.vc_single = orig_vc_single
                Program.vc.version = orig_vc_ver
    finally:
        Program.session_mgr.save_fields = orig_save_fields
    print("  PASS  Relocated/drive-relative/UNC path safety, telemetry, clean validation logs & vc_single_safe verified")

    print("\n=== [8] Unified Program.py v9.2 Fusion, Shims, Adaptive FAISS Guard & 19/19 Consoles ===")
    import shutil
    import scan_cpu_gpu
    import Prepare_Pretrained_Models
    import utils as _utils_shim

    assert _utils_shim.PoliteLogger is Program.PoliteLogger, "utils.py shim must point directly to Program.PoliteLogger"
    assert staff.StaffHub is Program.StaffHub, "staff.py shim must point directly to Program.StaffHub"
    assert scan_cpu_gpu.run_hardware_scan_report is Program.run_hardware_scan_report
    assert Prepare_Pretrained_Models.check_pretrained_models_report is Program.check_pretrained_models_report

    dep_rep = Program.check_embedded_dependencies()
    assert "PyTorch" in dep_rep and "Gradio" in dep_rep
    pt_rep = Program.check_pretrained_models_report()
    assert "RVC Core/Pretrained/UVR5" in pt_rep

    # Verify all delta-console-box textboxes are read-only (interactive=False) and >= 19 consoles exist
    console_comps = [
        c for c in cfg_ui.get("components", [])
        if "delta-console-box" in (c.get("props", {}).get("elem_classes") or [])
    ]
    assert len(console_comps) >= 19, f"Expected >= 19 read-only delta-console-box components, got {len(console_comps)}"
    for cc in console_comps:
        assert cc.get("props", {}).get("interactive") is False, f"Console {cc.get('id')} is not read-only!"

    # Verify Adaptive FAISS Guard (<256 vectors -> IndexFlatL2) + AGENTS.md §21 atomic write to assets/indices/
    # AND verify KMeans failure passes real exc=kmeans_exc + get_pretrained_models uses include_code=False
    _orig_train_event = Program.PoliteLogger.train_event
    _captured_train_events = []
    try:
        def _capture_te(status, msg_th, msg_en="", context="Training", exc=None, include_code=False, cause="", action=""):
            _captured_train_events.append((status, context, exc, include_code, msg_th))
            return ""
        Program.PoliteLogger.train_event = classmethod(lambda cls, *a, **kw: _capture_te(*a, **kw))
        g_miss, d_miss = Program.get_pretrained_models("_v2", "f0", "999k_missing")
        assert g_miss == "" and d_miss == ""
        assert len(_captured_train_events) == 2
        assert all(ev[3] is False for ev in _captured_train_events), (
            f"get_pretrained_models warnings must use include_code=False: {_captured_train_events}"
        )
    finally:
        Program.PoliteLogger.train_event = _orig_train_event

    # Verify start_batch_queue_background() saves auto-healed relocated paths cleanly without spawning threads
    if real_test_wav.is_file():
        _bg_saved = {}
        _orig_bg_save = Program.session_mgr.save_fields
        try:
            Program.session_mgr.save_fields = lambda fields: _bg_saved.update(fields) or ""
            _dup_dir = str(ROOT / ROOT.name / "For OpenUtau VB Making")
            _dup_idx = str(ROOT / ROOT.name / "For OpenUtau VB Making" / "Test6.wav")
            bg_res = Program.start_batch_queue_background(
                "", 0,
                False, "", _dup_dir, "", 0, "", "wav",
                False, "", "", "", 0, "", "wav",
                False, "", "", "", 0, "", "wav",
                "rmvpe", _dup_idx, 0.75, 3, 0, 0.25, 0.40,
            )
            assert "เปิดใช้งานอย่างน้อย 1 คิว" in bg_res
            assert os.path.normcase(_bg_saved.get("dir_input", "")) == os.path.normcase(str(ROOT / "For OpenUtau VB Making")), (
                f"start_batch_queue_background did not heal dir_input: {_bg_saved.get('dir_input')!r}"
            )
            assert os.path.normcase(_bg_saved.get("file_index3", "")) == os.path.normcase(str(real_test_wav)), (
                f"start_batch_queue_background did not heal file_index3: {_bg_saved.get('file_index3')!r}"
            )
        finally:
            Program.session_mgr.save_fields = _orig_bg_save

    _tmp_exp = "_delta_verify_faiss_guard_tmp"
    _tmp_exp_dir = ROOT / "logs" / _tmp_exp
    _tmp_fea_dir = _tmp_exp_dir / "3_feature768"
    _tmp_idx_file = ROOT / "assets" / "indices" / f"{_tmp_exp}.index"
    try:
        _tmp_fea_dir.mkdir(parents=True, exist_ok=True)
        Program._ensure_rvc_core()
        tiny_vecs = Program.np.random.rand(32, 768).astype(Program.np.float32)
        Program.np.save(_tmp_fea_dir / "sample0.npy", tiny_vecs)
        ti_logs = list(Program.train_index(_tmp_exp, "v2"))
        assert any("IndexFlatL2" in lg for lg in ti_logs), f"Adaptive FAISS Guard did not trigger:\n{ti_logs}"
        assert _tmp_idx_file.is_file() and _tmp_idx_file.stat().st_size > 0, f"Atomic .index missing: {_tmp_idx_file}"

        # Verify KMeans exception path forwards exc=kmeans_exc to PoliteLogger.train_event
        _kmeans_captured = []
        _orig_mbk = Program.MiniBatchKMeans
        _orig_te2 = Program.PoliteLogger.train_event
        try:
            class _FailingMBK:
                def __init__(self, *a, **kw):
                    pass
                def fit(self, _arr):
                    raise RuntimeError("synthetic kmeans failure")

            Program.MiniBatchKMeans = _FailingMBK
            Program.PoliteLogger.train_event = classmethod(
                lambda cls, status, msg_th, msg_en="", context="Training", exc=None, include_code=False, **kw:
                _kmeans_captured.append((status, context, exc, include_code)) or ""
            )
            big_dummy = Program.np.zeros((200001, 2), dtype=Program.np.float32)
            Program.np.save(_tmp_fea_dir / "sample0.npy", big_dummy)
            _ = list(Program.train_index(_tmp_exp, "v2"))
            _kmeans_err_events = [ev for ev in _kmeans_captured if ev[0] == "ERROR"]
            assert len(_kmeans_err_events) == 1, f"Expected 1 KMeans ERROR train_event, got {_kmeans_captured}"
            assert any(ev[0] == "TRAIN_START" for ev in _kmeans_captured), f"Expected TRAIN_START CMD event, got {_kmeans_captured}"
            assert isinstance(_kmeans_err_events[0][2], RuntimeError) and "synthetic kmeans failure" in str(_kmeans_err_events[0][2]), (
                f"train_index must pass exc=kmeans_exc, got {_kmeans_err_events[0]}"
            )
        finally:
            Program.MiniBatchKMeans = _orig_mbk
            Program.PoliteLogger.train_event = _orig_te2
    finally:
        if _tmp_idx_file.exists():
            _tmp_idx_file.unlink()
        if _tmp_exp_dir.exists():
            shutil.rmtree(_tmp_exp_dir, ignore_errors=True)

    # Verify Self-Hosted Hot-Reload (2 cycles: initial + live hot-reload sharing PoliteLogger._history)
    _sentinel_msg = "sentinel_hot_reload_v92"
    Program.PoliteLogger.info(_sentinel_msg)
    host_test = Program.DynamicGradioASGIHost(hub, api, ui_module_name="Program")
    r_init = host_test.reload_ui()
    assert r_init.get("ok") is True and r_init.get("reload_count") == 1, f"Initial reload failed: {r_init}"
    r_hot = host_test.reload_ui()
    assert r_hot.get("ok") is True and r_hot.get("reload_count") == 2, f"Hot reload failed: {r_hot}"
    assert sys.modules["_delta_program_ui_hot"].PoliteLogger._history is Program.PoliteLogger._history, "PoliteLogger._history must be shared across hot-reload!"
    assert _sentinel_msg in Program.PoliteLogger.get_recent_history(100), "PoliteLogger history lost across hot-reload!"
    host_test._close_blocks_queue(host_test._current_blocks)
    print(f"  PASS  Unified v9.7 shims, {len(console_comps)} read-only consoles, Adaptive FAISS Guard & Self-Hosted Hot-Reload verified")

    print("\n=== [9] Program.py v9.7 Live Logs Box, Unlimited Train Timeout & DiffSinger Acoustic Fusion ===")
    import inspect as _inspect
    import torch as _torch
    from fastapi.testclient import TestClient as _TestClient
    import infer.modules.train.train as _train_mod

    # 9.1 Verify /api/staff/notifications/feed live endpoint
    _tc = _TestClient(api)
    _r_feed = _tc.get("/api/staff/notifications/feed?status_filter=ALL")
    assert _r_feed.status_code == 200, f"/api/staff/notifications/feed failed: {_r_feed.status_code}"
    _feed_json = _r_feed.json()
    assert _feed_json.get("ok") is True and isinstance(_feed_json.get("feed"), str) and isinstance(_feed_json.get("banner"), str)
    assert _sentinel_msg in _feed_json["feed"], "Live feed must immediately contain latest PoliteLogger events"

    # 9.2 Verify Live Unified Logs Box is open by default & has elem_id
    _notif_comp = [c for c in cfg_ui.get("components", []) if c.get("props", {}).get("elem_id") == "delta_unified_notif_box"]
    assert len(_notif_comp) == 1, f"Expected delta_unified_notif_box component, got {len(_notif_comp)}"
    _acc_live = [c for c in cfg_ui.get("components", []) if c.get("type") == "accordion" and "Live Unified Logs" in str(c.get("props", {}).get("label", ""))]
    assert len(_acc_live) == 1 and _acc_live[0].get("props", {}).get("open") is True, "Live Unified Logs accordion must be open=True"

    # 9.3 Verify CRT-001 & BUG-001 fixes in click_train() and _yield_with_timeout()
    _ct_src = _inspect.getsource(Program.click_train)
    assert "timeout_sec=None" in _ct_src, "click_train must use timeout_sec=None (no 1-hour kill timeout)"
    assert "capture_stdout_to_log=False" in _ct_src, "click_train must use capture_stdout_to_log=False to prevent duplicate train.log writes"

    # 9.4 Verify train.py v3.8 unified DiffSinger Acoustic Quality Fusion loss & full telemetry
    assert _train_mod.ACOUSTIC_DIFFSINGER_PROFILE["lambda_aux_mel_loss"] == 0.20
    _y_mel = _torch.randn(2, 80, 32, dtype=_torch.float32)
    _y_hat = _torch.randn(2, 80, 32, dtype=_torch.float32, requires_grad=True)
    _loss_ac = _train_mod._compute_acoustic_diffsinger_loss(_y_mel, _y_hat, c_mel=45.0)
    assert _torch.isfinite(_loss_ac).all() and float(_loss_ac.item()) > 0.0
    _loss_ac.backward()
    assert _y_hat.grad is not None and _torch.isfinite(_y_hat.grad).all()
    _tr_src = (ROOT / "infer" / "modules" / "train" / "train.py").read_text(encoding="utf-8")
    for _tok in ("[INIT-ACOUSTIC]", "smooth=", "gen=", "disc=", "kl=", "lr=", "ema="):
        assert _tok in _tr_src, f"train.py missing required telemetry token: {_tok}"
    print("  PASS  Live WebUI Logs Feed API, Unlimited Train Timeout, No-Duplicate train.log & DiffSinger Acoustic Fusion verified")

    print("\n[ALL CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
