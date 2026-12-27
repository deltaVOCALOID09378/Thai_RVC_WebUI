@echo off
REM ==============================================================================
REM 1. Date     : 20/12/2569 BE (20 December 2026 CE)
REM 2. File     : Update_From_Drive.bat
REM 3. Version  : 1.8.0 (DELTA SYNTH Drive-to-Local In-Place Code Updater)
REM 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Agentic AI
REM 5. Location : Update_From_Drive.bat (Project Root Directory)
REM 6. Changes  :
REM    - v1.0.0: Initial Google Drive in-place updater with AST/py_compile check.
REM    - v1.1.0: Move chcp 65001 before logging, disable DelayedExpansion while
REM              generating temp Python script (prevents ! corruption), use unique
REM              temp script filename, clean up .tmp_sync on failure, remove unused
REM              shutil/self_name, add latest verified infer/lib/train & feature
REM              extraction files to MANIFEST, and log final exit status.
REM    - v1.2.0: Migrate MANIFEST IDs to active Google Drive 'My Computer (2)\Thai_RVC_WebUI'
REM              sync folder (1c3StSmfY_fbU221t3DlgvVAbfDiaCDIg) for all 17 synced modules.
REM    - v1.6.0: Add About-Project.md (v6.9), SPARK_THAI_RVC_BLUEPRINT.md (v3.4.0),
REM              and .gitignore (v2.7.0) to MANIFEST and update tools/ IDs to My Computer (2).
REM    - v1.8.0: Update Start-The-Program.bat (v3.1) and Install-File.bat (v2.5) IDs,
REM              and add requirements.txt (v2.5), DiffSinger/requirements.txt (v2.1),
REM              requirements_core.txt (v1.2), and requirements-amd.txt (v1.9) to MANIFEST.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

title DELTA SYNTH - Google Drive In-Place Updater v1.8.0

if not exist "%PROJECT_ROOT%\logs" mkdir "%PROJECT_ROOT%\logs" >nul 2>&1
set "LOG_FILE=%PROJECT_ROOT%\logs\Update_From_Drive.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Update_From_Drive.bat (v1.8.0)

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PYTHON_EXE=%PROJECT_ROOT%\runtime\python.exe"
if not exist "%PYTHON_EXE%" (
    where python >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_EXE=python"
    ) else (
        color 0C
        echo [FATAL] Python runtime not found at "%PROJECT_ROOT%\runtime\python.exe"
        >>"%LOG_FILE%" echo [FATAL] %date% %time% - Python runtime not found.
        pause
        endlocal
        exit /b 1
    )
)

echo ==============================================================================
echo   DELTA SYNTH - Google Drive In-Place Code Updater [v1.8.0]
echo   Target Root  : "%PROJECT_ROOT%"
echo   Runtime      : "%PYTHON_EXE%"
echo ==============================================================================
echo.

set "TMP_PY=%TEMP%\delta_drive_updater_%RANDOM%.py"
> "%TMP_PY%" (
    echo # -*- coding: utf-8 -*-
    echo import ast, hashlib, os, py_compile, re, sys, tempfile, urllib.request
    echo.
    echo ROOT = sys.argv[1]
    echo MANIFEST = [
    echo     ^("staff.py", "1lLs36JFLa56jS4HUJu8b5lkOKnKwRatu", "py"^),
    echo     ^("Program.py", "1NFVdDC8q3enOBPTZeSF2QmhQLwYdVbo_", "py"^),
    echo     ^("utils.py", "1ak7AvTcozkKhgx664zOc5CkZPWfyYqoc", "py"^),
    echo     ^("Start-The-Program.bat", "1ceu4cnk5KFx48jM1et7Sn2fX4S7LhLHv", "bat"^),
    echo     ^("go-web-dml.bat", "1Ar5LkaYo2VlN2-w_m9Dwmf_5_WxLd8ur", "bat"^),
    echo     ^("Install-File.bat", "1XJPFWIteFzAdIGPBjEWGYzzcjPXwnBsY", "bat"^),
    echo     ^("requirements.txt", "1SsvfCVYBgQEgKDxqzRpEvM0WJOcLhGW-", "txt"^),
    echo     ^("DiffSinger/requirements.txt", "1I7bg5X41CCpOYgjlojn62rc8nAPPUOgx", "txt"^),
    echo     ^("requirements_core.txt", "1jpL4CUGdph45VPH8pXw202xLTsHBd6Ci", "txt"^),
    echo     ^("requirements-amd.txt", "1FcI9yHDqeXt8bHQvOhyWB-VRjo8vgNup", "txt"^),
    echo     ^("run_thai_finetune.py", "1P5CEokhgG99x08mpykQnbMRXTYYmH9TB", "py"^),
    echo     ^("run_thai_finetune.bat", "1MiTHgbGeMPiE9j9yhwge3gA8Zncio3m5", "bat"^),
    echo     ^("infer/modules/vc/modules.py", "1d3-JQqOsNabXGdExTYh6-Y6V8LiF9eZC", "py"^),
    echo     ^("infer/modules/vc/pipeline.py", "1mpspgNDQiw7bWwmp4n44hGLIZiyffQMr", "py"^),
    echo     ^("infer/modules/vc/utils.py", "1XUdQ1hiZTEgqPpSHfJGpwiSE-TahUfJc", "py"^),
    echo     ^("infer/lib/studio_audio_clean.py", "1ysu79is7tSth7d4bbnV2erlNLuGHFKaz", "py"^),
    echo     ^("infer/lib/rmvpe.py", "1GK2GS6gwYBn2AlE19vllMo3HGx7BeRDp", "py"^),
    echo     ^("infer/lib/slicer2.py", "1rR1pSo7To813wgfGfgJEFFQ-uNfqEq-b", "py"^),
    echo     ^("infer/lib/audio.py", "14VabsXF8e0zz0rc_FufLwNIpma_dbsQq", "py"^),
    echo     ^("infer/modules/uvr5/modules.py", "16qTL1C0u607ZDdeBuA6sgEQcuq-u61eD", "py"^),
    echo     ^("Sync_Project_From_Drive.bat", "1koVYp4r-ycHojTKTtWxq7GiLA_J8VXxS", "bat"^),
    echo     ^("About-Project.md", "1Ftrwruw_lHthrRIw1H1fWR0bBNpvvBjC", "md"^),
    echo     ^("SPARK_THAI_RVC_BLUEPRINT.md", "1h1ZYhPJNu3H6QF1EcbBZoTZ1YAkwnhMp", "md"^),
    echo     ^(".gitignore", "1WextK4LI1LHdV-rBzkx6FLTp_THnjL7q", "txt"^),
    echo     ^("infer/modules/train/preprocess.py", "1bAMpEGmgwuhj4xy8zaBp7P--jGKDVZ5H", "py"^),
    echo     ^("infer/modules/train/train.py", "1XqS95VCxwVfZw_MEfOR0fP0vYVh9StcL", "py"^),
    echo     ^("infer/modules/train/rvc_train_utils.py", "1eeHFwRhQ-GXXkZd7qqSQprR4eoUAggEK", "py"^),
    echo     ^("infer/modules/train/extract/extract_f0_print.py", "1knX9W03FoMavrpmkX8hR2ZZss_JjHSlT", "py"^),
    echo     ^("infer/modules/train/extract/extract_f0_rmvpe.py", "1mQqFCTr6ZmGmK6wblxn8cJXCApl0Tks3", "py"^),
    echo     ^("infer/modules/train/extract/extract_f0_rmvpe_dml.py", "1RXqFn_we-IRsqrJudU2CgiP2R8Obh_T2", "py"^),
    echo     ^("infer/modules/train/extract_feature_print.py", "1bvStNi1j9cB0AJmdQkV8YEwJGiNpQ1UJ", "py"^),
    echo     ^("infer/lib/train/data_utils.py", "1FSWTPXztLduRWMy-u90RACDX9CejkOBA", "py"^),
    echo     ^("infer/lib/train/utils.py", "1470ySgIqjVst0IZi8IktxFsvZhibTjFO", "py"^),
    echo     ^("infer/lib/train/losses.py", "1B8xx9y1qGzZAfhd-eWzWGbZt_QyFdGky", "py"^),
    echo     ^("infer/lib/train/mel_processing.py", "1jLOVzqJV6Z4jyuv9OrWkHwfESLBI3raB", "py"^),
    echo     ^("infer/lib/train/process_ckpt.py", "12YQ8HuZw6oMjqZOLqFEkhw5CYntjFTja", "py"^),
    echo     ^("tools/rvc_for_realtime.py", "1ag2tEfyMb19YisAePWwenZVHpcFLartG", "py"^),
    echo     ^("tools/export_onnx.py", "12cAVe1XFFbpM7aGcA5N6BfsoS8Qsq50d", "py"^),
    echo     ^("tools/infer_cli.py", "19uuQ8N37KA9jKVqlMotYoo9ocLgHk-3I", "py"^),
    echo     ^("tools/infer_batch_rvc.py", "1PPWJb1MbLJkmbzYWu8HQKme5fTwHnRzj", "py"^),
    echo     ^("tools/gemini_live_assistant.py", "1-GQAx-r1XVYRA9R6OrVZWLYzpoPZWidR", "py"^),
    echo     ^("i18n/i18n.py", "1Z4CsqIMLTpexqL36TIy7MDZdmJHAWgM3", "py"^),
    echo     ^("i18n/scan_i18n.py", "1SxcWXnzKBQCvZsQUxewROP4LvEhcqTNR", "py"^),
    echo     ^("DiffSinger/ds_notifier.py", "1MKTR8e6xPVXgC_JeSaeNl_PEJLiIMX_s", "py"^),
    echo     ^("DiffSinger/autoclean.py", "1RqOa-HyOp5HaAH3SC8Lr5qdQJy8FDoSa", "py"^),
    echo     ^("DiffSinger/Start_DiffSinger.bat", "1oUaK6VE9ny-yQH_C79FJbHsc-2XqCnsV", "bat"^),
    echo     ^("DiffSinger/Run_DiffSinger_Train_DragDrop.bat", "1DYIeRh0sr4OPLtRW50sRjXG9OREBwEng", "bat"^),
    echo ]
    echo.
    echo DUPLICATES = [
    echo     "infer/modules/vc/pipeline ^(2^).py",
    echo     "infer/modules/vc/utils ^(1^).py",
    echo     "infer/modules/train/preprocess ^(1^).py",
    echo     "infer/lib/rmvpe ^(1^).py",
    echo ]
    echo.
    echo def sha256_bytes^(data: bytes^) -^> str:
    echo     return hashlib.sha256^(data^).hexdigest^(^)
    echo.
    echo def download_drive_file^(file_id: str^) -^> bytes:
    echo     urls = [
    echo         f"https://drive.usercontent.google.com/download?id={file_id}^&export=download^&confirm=t",
    echo         f"https://drive.google.com/uc?export=download^&id={file_id}",
    echo     ]
    echo     headers = {"User-Agent": "Mozilla/5.0 ^(Windows NT 10.0; Win64; x64^)"}
    echo     last_err = None
    echo     for url in urls:
    echo         try:
    echo             req = urllib.request.Request^(url, headers=headers^)
    echo             with urllib.request.urlopen^(req, timeout=30^) as resp:
    echo                 data = resp.read^(^)
    echo             head = data[:512].decode^("utf-8", errors="ignore"^).lower^(^)
    echo             if "^<!doctype html" in head or "^<html" in head or "accounts.google.com" in head:
    echo                 last_err = RuntimeError^("Drive returned HTML/Sign-in page ^(check public link permission^)"^)
    echo                 continue
    echo             if len^(data^) ^< 32:
    echo                 last_err = RuntimeError^("Downloaded payload too small"^)
    echo                 continue
    echo             return data
    echo         except Exception as exc:
    echo             last_err = exc
    echo     raise RuntimeError^(str^(last_err or "Download failed"^)^)
    echo.
    echo def validate_payload^(data: bytes, kind: str, rel_path: str^) -^> None:
    echo     text = data.decode^("utf-8-sig"^)
    echo     if kind == "py":
    echo         ast.parse^(text, filename=rel_path^)
    echo         fd, tmp_p = tempfile.mkstemp^(suffix=".py"^)
    echo         os.close^(fd^)
    echo         try:
    echo             with open^(tmp_p, "wb"^) as tf:
    echo                 tf.write^(data^)
    echo             py_compile.compile^(tmp_p, doraise=True^)
    echo         finally:
    echo             if os.path.exists^(tmp_p^):
    echo                 os.remove^(tmp_p^)
    echo     elif kind == "bat":
    echo         low = text.lstrip^(^).lower^(^)
    echo         if not ^(low.startswith^("@echo"^) or low.startswith^("chcp"^) or low.startswith^("rem"^)^):
    echo             raise ValueError^("Invalid batch file header"^)
    echo.
    echo total = len^(MANIFEST^)
    echo updated, unchanged, failed = 0, 0, 0
    echo.
    echo for idx, ^(rel_path, fid, kind^) in enumerate^(MANIFEST, 1^):
    echo     pct = int^(round^(idx * 100.0 / total^)^)
    echo     target = os.path.join^(ROOT, *rel_path.split^("/"^)^)
    echo     os.makedirs^(os.path.dirname^(target^), exist_ok=True^)
    echo     tmp_out = target + ".tmp_sync"
    echo     try:
    echo         data = download_drive_file^(fid^)
    echo         validate_payload^(data, kind, rel_path^)
    echo         if os.path.isfile^(target^):
    echo             with open^(target, "rb"^) as f:
    echo                 if sha256_bytes^(f.read^(^)^) == sha256_bytes^(data^):
    echo                     print^(f"[{idx:02d}/{total} ^| {pct:3d}%%] [UP-TO-DATE] {rel_path}"^)
    echo                     unchanged += 1
    echo                     continue
    echo         with open^(tmp_out, "wb"^) as f:
    echo             f.write^(data^)
    echo         os.replace^(tmp_out, target^)
    echo         print^(f"[{idx:02d}/{total} ^| {pct:3d}%%] [UPDATED]    {rel_path}"^)
    echo         updated += 1
    echo     except Exception as exc:
    echo         if os.path.exists^(tmp_out^):
    echo             try:
    echo                 os.remove^(tmp_out^)
    echo             except OSError:
    echo                 pass
    echo         print^(f"[{idx:02d}/{total} ^| {pct:3d}%%] [FAILED]     {rel_path} -- {exc}"^)
    echo         failed += 1
    echo.
    echo for dup in DUPLICATES:
    echo     dup_p = os.path.join^(ROOT, *dup.split^("/"^)^)
    echo     if os.path.isfile^(dup_p^):
    echo         canon = re.sub^(r" \^(\d+\^)", "", dup_p^)
    echo         if os.path.isfile^(canon^):
    echo             os.remove^(dup_p^)
    echo             print^(f"[CLEANUP] Removed duplicate: {dup}"^)
    echo.
    echo print^(f"\n=== SUMMARY: Updated={updated} ^| Up-to-date={unchanged} ^| Failed={failed} ==="^)
    echo sys.exit^(0 if failed == 0 else 2^)
)

"%PYTHON_EXE%" "%TMP_PY%" "%PROJECT_ROOT%"
set "SYNC_RC=%ERRORLEVEL%"
if exist "%TMP_PY%" del /q "%TMP_PY%" >nul 2>&1

echo.
if "%SYNC_RC%"=="0" (
    echo [DONE] All files verified and updated in-place cleanly.
    >>"%LOG_FILE%" echo [DONE] %date% %time% - Completed cleanly (code 0)
) else (
    echo [WARN] Some files could not be downloaded. Ensure Google Drive folder sharing
    echo        is set to "Anyone with the link ^(Viewer^)" and retry.
    >>"%LOG_FILE%" echo [WARN] %date% %time% - Exited with code %SYNC_RC%
)
echo.
pause
endlocal & exit /b %SYNC_RC%
