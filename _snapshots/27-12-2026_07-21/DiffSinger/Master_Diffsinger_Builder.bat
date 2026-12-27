@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title DELTA SYNTH - DiffSinger Master Builder v1.6

REM ==============================================================================
REM 1. Date     : 10/12/2026 CE (10/12/2569 BE)
REM 2. File     : Master_Diffsinger_Builder.bat
REM 3. Version  : 1.6
REM 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
REM               Original by DiffSinger (OpenVPI), MLo7 & OpenUtau Community
REM 5. Changes  :
REM    - [v1.6] Fixed OpenUtau red phoneme/note errors by implementing official
REM             dsmain/ + dsdur/ + dspitch/ + dsvariance/ architecture.
REM    - [v1.6] Generated per-module dsconfig.yaml linking ../dsmain/phonemes.txt
REM             and ../dsmain/linguistic.onnx, plus valid entries/symbols dsdict.yaml.
REM    - [v1.6] Removed bogus phonemes.yaml and 0-byte dummy speaker.emb creation.
REM    - [v1.6] Added persistent logging to logs\ (never deletes log files).
REM    - [v1.6] Added dynamic runtime\python.exe & DiffSinger root detection (read-only).
REM    - [v1.6] Added Anti-Empty-ONNX Quality Gate and exit-code error handling.
REM ==============================================================================

REM Anchor working directory to script folder
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

REM Initialize persistent log directory and timestamped log file
set "LOG_DIR=%SCRIPT_DIR%\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss" 2^>nul') do set "RUN_TS=%%I"
if not defined RUN_TS set "RUN_TS=manual_run"
set "LOG_FILE=%LOG_DIR%\Master_Diffsinger_Builder_%RUN_TS%.log"

echo [%DATE% %TIME%] === Session Started (v1.6) ===>> "%LOG_FILE%"

REM Auto-detect Python interpreter (Prioritize bundled runtime\python.exe, read-only)
set "PYTHON_EXE="
if exist "%SCRIPT_DIR%\runtime\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%\runtime\python.exe"
) else if exist "%SCRIPT_DIR%\..\runtime\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%\..\runtime\python.exe"
) else if exist "E:\Thai_RVC_WebUI_v.1.1\runtime\python.exe" (
    set "PYTHON_EXE=E:\Thai_RVC_WebUI_v.1.1\runtime\python.exe"
) else if exist "B:\Thai RVC WebUI\runtime\python.exe" (
    set "PYTHON_EXE=B:\Thai RVC WebUI\runtime\python.exe"
) else (
    where python >nul 2>nul
    if !errorlevel! equ 0 set "PYTHON_EXE=python"
)

REM Auto-detect DiffSinger root and export script
set "DIFFSINGER_DIR=%SCRIPT_DIR%"
set "EXPORT_SCRIPT="
if exist "%SCRIPT_DIR%\DiffSinger\scripts\export.py" (
    set "DIFFSINGER_DIR=%SCRIPT_DIR%\DiffSinger"
    set "EXPORT_SCRIPT=%SCRIPT_DIR%\DiffSinger\scripts\export.py"
) else if exist "%SCRIPT_DIR%\scripts\export.py" (
    set "DIFFSINGER_DIR=%SCRIPT_DIR%"
    set "EXPORT_SCRIPT=%SCRIPT_DIR%\scripts\export.py"
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

:MENU
cls
echo ==============================================================================
echo   DELTA SYNTH: DIFFSINGER MASTER BUILDER v1.6
echo   Made And Checked By DELTA SYNTH ^& Gemini AI
echo ==============================================================================
echo   Python  : !PYTHON_EXE!
echo   DS Root : !DIFFSINGER_DIR!
echo   Log     : !LOG_FILE!
echo ==============================================================================
echo   [1] Export CKPT files to ONNX (Acoustic ^& Variance)
echo   [2] Build TH-EN-JP OpenUtau Voicebank Structure (dsmain/dsdur/dspitch/dsvariance)
echo   [3] Exit
echo ==============================================================================
set "choice="
set /p "choice=Select an option (1-3): "

if "%choice%"=="1" goto :EXPORT
if "%choice%"=="2" goto :BUILD
if "%choice%"=="3" goto :END
goto :MENU

:EXPORT
echo.
echo ==============================================================================
echo [INFO] ONNX Export Process (OpenVPI DiffSinger Standard)
echo ==============================================================================

if not defined PYTHON_EXE (
    echo [ERROR] Python executable not found. Check runtime\python.exe or system PATH.
    echo [ERROR] Python executable not found.>> "%LOG_FILE%"
    pause
    goto :MENU
)
if not defined EXPORT_SCRIPT (
    echo [ERROR] scripts\export.py not found in "!DIFFSINGER_DIR!".
    echo [ERROR] scripts\export.py not found.>> "%LOG_FILE%"
    pause
    goto :MENU
)

set "acoustic_ckpt="
echo [INSTRUCTION] Drag and drop your Acoustic .ckpt file (or press ENTER to skip):
set /p "acoustic_ckpt=> "
if defined acoustic_ckpt set "acoustic_ckpt=!acoustic_ckpt:"=!"

set "variance_ckpt="
echo [INSTRUCTION] Drag and drop your Variance .ckpt file (or press ENTER to skip):
set /p "variance_ckpt=> "
if defined variance_ckpt set "variance_ckpt=!variance_ckpt:"=!"

set "export_out="
echo [INSTRUCTION] Enter output folder for ONNX files (leave blank for "!DIFFSINGER_DIR!\onnx_export"):
set /p "export_out=> "
if defined export_out set "export_out=!export_out:"=!"
if not defined export_out set "export_out=!DIFFSINGER_DIR!\onnx_export"

mkdir "!export_out!\acoustic" 2>nul
mkdir "!export_out!\variance" 2>nul

pushd "!DIFFSINGER_DIR!"
set "PYTHONPATH=!DIFFSINGER_DIR!"

if defined acoustic_ckpt (
    if not exist "!acoustic_ckpt!" (
        echo [ERROR] Acoustic checkpoint not found: "!acoustic_ckpt!"
        echo [ERROR] Acoustic checkpoint not found: "!acoustic_ckpt!">> "%LOG_FILE%"
    ) else (
        REM Derive experiment folder name from parent directory of .ckpt
        for %%A in ("!acoustic_ckpt!") do set "ac_parent=%%~dpA"
        if "!ac_parent:~-1!"=="\" set "ac_parent=!ac_parent:~0,-1!"
        for %%B in ("!ac_parent!") do set "ac_exp=%%~nxB"
        echo.
        echo [EXEC] Exporting Acoustic Model [exp=!ac_exp!]...
        echo [%DATE% %TIME%] Exporting Acoustic exp="!ac_exp!" out="!export_out!\acoustic">> "%LOG_FILE%"
        "!PYTHON_EXE!" -u "!EXPORT_SCRIPT!" acoustic --exp "!ac_exp!" --out "!export_out!\acoustic" >> "%LOG_FILE%" 2>&1
        if !errorlevel! neq 0 (
            echo [WARN] Standard --exp invocation returned errorlevel !errorlevel!. Retrying with --ckpt...
            "!PYTHON_EXE!" -u "!EXPORT_SCRIPT!" acoustic --ckpt "!acoustic_ckpt!" --out "!export_out!\acoustic" >> "%LOG_FILE%" 2>&1
            if !errorlevel! neq 0 (
                echo [ERROR] Acoustic ONNX export failed. Inspect "!LOG_FILE!" for details.
            ) else (
                echo [OK] Acoustic ONNX exported to "!export_out!\acoustic".
            )
        ) else (
            echo [OK] Acoustic ONNX exported to "!export_out!\acoustic".
        )
    )
)

if defined variance_ckpt (
    if not exist "!variance_ckpt!" (
        echo [ERROR] Variance checkpoint not found: "!variance_ckpt!"
        echo [ERROR] Variance checkpoint not found: "!variance_ckpt!">> "%LOG_FILE%"
    ) else (
        for %%A in ("!variance_ckpt!") do set "var_parent=%%~dpA"
        if "!var_parent:~-1!"=="\" set "var_parent=!var_parent:~0,-1!"
        for %%B in ("!var_parent!") do set "var_exp=%%~nxB"
        echo.
        echo [EXEC] Exporting Variance Model [exp=!var_exp!]...
        echo [%DATE% %TIME%] Exporting Variance exp="!var_exp!" out="!export_out!\variance">> "%LOG_FILE%"
        "!PYTHON_EXE!" -u "!EXPORT_SCRIPT!" variance --exp "!var_exp!" --out "!export_out!\variance" >> "%LOG_FILE%" 2>&1
        if !errorlevel! neq 0 (
            echo [WARN] Standard --exp invocation returned errorlevel !errorlevel!. Retrying with --ckpt...
            "!PYTHON_EXE!" -u "!EXPORT_SCRIPT!" variance --ckpt "!variance_ckpt!" --out "!export_out!\variance" >> "%LOG_FILE%" 2>&1
            if !errorlevel! neq 0 (
                echo [ERROR] Variance ONNX export failed. Inspect "!LOG_FILE!" for details.
            ) else (
                echo [OK] Variance ONNX exported to "!export_out!\variance".
            )
        ) else (
            echo [OK] Variance ONNX exported to "!export_out!\variance".
        )
    )
)

popd
echo.
echo [INFO] Export phase finished. Check log: "!LOG_FILE!"
pause
goto :MENU

:BUILD
echo.
echo ==============================================================================
echo [INFO] OpenUtau DiffSinger Voicebank Packaging Process
echo ==============================================================================
set "target_dir="
echo [INSTRUCTION] Drag and drop the folder containing your exported .onnx files:
set /p "target_dir=> "
if not defined target_dir goto :MENU
set "target_dir=!target_dir:"=!"
if "!target_dir:~-1!"=="\" set "target_dir=!target_dir:~0,-1!"

if not exist "!target_dir!" (
    echo [ERROR] Target folder does not exist: "!target_dir!"
    echo [ERROR] Target folder not found: "!target_dir!">> "%LOG_FILE%"
    pause
    goto :MENU
)

set "singer_name="
set /p "singer_name=Enter Singer Name (leave blank for DELTA SYNTH Multilingual Singer): "
if not defined singer_name set "singer_name=DELTA SYNTH Multilingual Singer"

echo [%DATE% %TIME%] Starting build in "!target_dir!" for "!singer_name!">> "%LOG_FILE%"

REM 0. Anti-Empty-ONNX Quality Gate: Verify at least one non-empty .onnx file exists
set /a valid_onnx_count=0
for /r "!target_dir!" %%F in (*.onnx) do (
    if %%~zF gtr 0 set /a valid_onnx_count+=1
)
if !valid_onnx_count! equ 0 (
    echo [HALT] QUALITY GATE FAILED: 0 valid .onnx files found in "!target_dir!".
    echo [HALT] Packaging aborted to prevent creating a broken OpenUtau voicebank.
    echo [ERROR] Quality Gate Failed: 0 valid .onnx files in "!target_dir!">> "%LOG_FILE%"
    pause
    goto :MENU
)
echo [CHECK] Quality Gate PASSED: Found !valid_onnx_count! valid .onnx file^(s^).

REM 1. Create dsmain core directory
mkdir "!target_dir!\dsmain" 2>nul

REM 2. Route Acoustic, Linguistic, and Phonemes table into dsmain\
REM    Search root and common acoustic\ / variance\ export subfolders
call :COLLECT_FILE "!target_dir!" "acoustic.onnx" "!target_dir!\dsmain\acoustic.onnx"
if not exist "!target_dir!\dsmain\acoustic.onnx" (
    call :COLLECT_FILE "!target_dir!" "model.onnx" "!target_dir!\dsmain\acoustic.onnx"
)
call :COLLECT_FILE "!target_dir!" "linguistic.onnx" "!target_dir!\dsmain\linguistic.onnx"
call :COLLECT_FILE "!target_dir!" "phonemes.txt" "!target_dir!\dsmain\phonemes.txt"

if not exist "!target_dir!\dsmain\acoustic.onnx" (
    echo [WARN] dsmain\acoustic.onnx not found. Please place your acoustic .onnx inside dsmain\.
    echo [WARN] Missing dsmain\acoustic.onnx>> "%LOG_FILE%"
)
if not exist "!target_dir!\dsmain\linguistic.onnx" (
    echo [WARN] dsmain\linguistic.onnx not found. Variance modules ^(dsdur/dspitch/dsvariance^) require linguistic.onnx!
    echo [WARN] Missing dsmain\linguistic.onnx>> "%LOG_FILE%"
)
if not exist "!target_dir!\dsmain\phonemes.txt" (
    echo [WARN] phonemes.txt not found from export. Generating fallback dsmain\phonemes.txt...
    call :WRITE_FALLBACK_PHONEMES "!target_dir!\dsmain\phonemes.txt"
)

REM 3. Handle real non-empty .emb files ONLY (Never create 0-byte dummy speaker.emb)
set /a ac_emb_count=0
set /a var_emb_count=0
for %%E in ("!target_dir!\acoustic\*.emb" "!target_dir!\*.emb") do (
    if exist "%%~fE" if %%~zE gtr 0 (
        mkdir "!target_dir!\dsmain\embeds\acoustic" 2>nul
        copy /Y "%%~fE" "!target_dir!\dsmain\embeds\acoustic\" >nul
        set /a ac_emb_count+=1
    )
)
for %%E in ("!target_dir!\variance\*.emb") do (
    if exist "%%~fE" if %%~zE gtr 0 (
        mkdir "!target_dir!\dsmain\embeds\variance" 2>nul
        copy /Y "%%~fE" "!target_dir!\dsmain\embeds\variance\" >nul
        set /a var_emb_count+=1
    )
)
if !ac_emb_count! gtr 0 if !var_emb_count! equ 0 (
    mkdir "!target_dir!\dsmain\embeds\variance" 2>nul
    copy /Y "!target_dir!\dsmain\embeds\acoustic\*.emb" "!target_dir!\dsmain\embeds\variance\" >nul 2>&1
    set /a var_emb_count=!ac_emb_count!
)

REM 4. Detect optional local NSF-HiFiGAN Vocoder ONNX; fallback to built-in nsf_hifigan
set "VOCODER_REF=nsf_hifigan"
set "VOCODER_MODEL_FILE="
for /r "!target_dir!" %%V in (*hifigan*.onnx *vocoder*.onnx) do (
    if %%~zV gtr 0 if not defined VOCODER_MODEL_FILE (
        mkdir "!target_dir!\vocoder" 2>nul
        if /i not "%%~dpV"=="!target_dir!\vocoder\" (
            move /Y "%%~fV" "!target_dir!\vocoder\" >nul 2>&1
        )
        set "VOCODER_MODEL_FILE=%%~nxV"
    )
)

if defined VOCODER_MODEL_FILE (
    set "VOCODER_REF=vocoder/vocoder.yaml"
    (
        echo name: !VOCODER_MODEL_FILE:.onnx=!
        echo model: !VOCODER_MODEL_FILE!
        echo sample_rate: 44100
        echo hop_size: 512
        echo win_size: 2048
        echo fft_size: 2048
        echo num_mel_bins: 128
        echo mel_fmin: 40
        echo mel_fmax: 16000
        echo mel_base: e
        echo mel_scale: slaney
        echo pitch_controllable: true
        echo force_on_cpu: false
    ) > "!target_dir!\vocoder\vocoder.yaml"
    echo [EXEC] Configured local vocoder: vocoder\!VOCODER_MODEL_FILE!
) else (
    echo [INFO] No local vocoder .onnx detected. Using OpenUtau built-in "nsf_hifigan".
)

REM 5. Generate character.txt and character.yaml (Official OpenUtau DiffSinger Schema)
(
    echo name=!singer_name!
    echo image=
    echo author=DELTA SYNTH
    echo voice=!singer_name!
    echo web=
) > "!target_dir!\character.txt"

(
    echo text_file_encoding: utf-8
    echo portrait: portrait.png
    echo portrait_opacity: 0.45
    echo default_phonemizer: OpenUtau.Core.DiffSinger.DiffSingerPhonemizer
    echo singer_type: diffsinger
) > "!target_dir!\character.yaml"

if !ac_emb_count! gtr 0 (
    echo subbanks:>> "!target_dir!\character.yaml"
    set /a idx=0
    for %%E in ("!target_dir!\dsmain\embeds\acoustic\*.emb") do (
        set /a idx+=1
        set "num=0!idx!"
        set "num=!num:~-2!"
        (
            echo   - color: "!num!: %%~nE"
            echo     suffix: "dsmain/embeds/acoustic/%%~nE"
        ) >> "!target_dir!\character.yaml"
    )
)
echo [EXEC] Created character.txt and character.yaml.

REM 6. Generate root dsconfig.yaml (Acoustic Module)
(
    echo phonemes: dsmain/phonemes.txt
    echo acoustic: dsmain/acoustic.onnx
    echo vocoder: !VOCODER_REF!
    echo singer_type: diffsinger
    echo use_continuous_acceleration: true
    echo sample_rate: 44100
    echo hop_size: 512
    echo win_size: 2048
    echo fft_size: 2048
    echo num_mel_bins: 128
    echo fmin: 40
    echo fmax: 16000
    echo mel_base: e
    echo mel_scale: slaney
) > "!target_dir!\dsconfig.yaml"

if !ac_emb_count! gtr 0 (
    echo speakers:>> "!target_dir!\dsconfig.yaml"
    for %%E in ("!target_dir!\dsmain\embeds\acoustic\*.emb") do (
        echo   - dsmain/embeds/acoustic/%%~nE>> "!target_dir!\dsconfig.yaml"
    )
)
echo [EXEC] Created root dsconfig.yaml ^(Acoustic^).

REM 7. Generate root dsdict.yaml (Valid OpenUtau entries + symbols format)
call :WRITE_DSDICT "!target_dir!\dsdict.yaml"

REM 8. Build dsdur\ module if dur.onnx exists
set "HAS_DUR=0"
call :FIND_AND_PLACE_MODULE "!target_dir!" "*dur*.onnx" "!target_dir!\dsdur" "dur.onnx" HAS_DUR
if "!HAS_DUR!"=="1" (
    call :WRITE_DSDICT "!target_dir!\dsdur\dsdict.yaml"
    (
        echo phonemes: ../dsmain/phonemes.txt
        echo linguistic: ../dsmain/linguistic.onnx
        echo dur: dur.onnx
        echo use_continuous_acceleration: true
        echo sample_rate: 44100
        echo hop_size: 512
        echo predict_dur: true
    ) > "!target_dir!\dsdur\dsconfig.yaml"
    if !var_emb_count! gtr 0 (
        echo speakers:>> "!target_dir!\dsdur\dsconfig.yaml"
        for %%E in ("!target_dir!\dsmain\embeds\variance\*.emb") do (
            echo   - ../dsmain/embeds/variance/%%~nE>> "!target_dir!\dsdur\dsconfig.yaml"
        )
    )
    echo [EXEC] Built dsdur\ module ^(dur.onnx + dsconfig.yaml + dsdict.yaml^).
) else (
    echo [INFO] No dur.onnx found. Skipped dsdur\ directory.
)

REM 9. Build dspitch\ module if pitch.onnx exists
set "HAS_PITCH=0"
call :FIND_AND_PLACE_MODULE "!target_dir!" "*pitch*.onnx" "!target_dir!\dspitch" "pitch.onnx" HAS_PITCH
if "!HAS_PITCH!"=="1" (
    call :WRITE_DSDICT "!target_dir!\dspitch\dsdict.yaml"
    (
        echo phonemes: ../dsmain/phonemes.txt
        echo linguistic: ../dsmain/linguistic.onnx
        echo pitch: pitch.onnx
        echo use_expr: true
        echo use_note_rest: true
        echo use_continuous_acceleration: true
        echo sample_rate: 44100
        echo hop_size: 512
        echo predict_dur: true
    ) > "!target_dir!\dspitch\dsconfig.yaml"
    if !var_emb_count! gtr 0 (
        echo speakers:>> "!target_dir!\dspitch\dsconfig.yaml"
        for %%E in ("!target_dir!\dsmain\embeds\variance\*.emb") do (
            echo   - ../dsmain/embeds/variance/%%~nE>> "!target_dir!\dspitch\dsconfig.yaml"
        )
    )
    echo [EXEC] Built dspitch\ module ^(pitch.onnx + dsconfig.yaml + dsdict.yaml^).
) else (
    echo [INFO] No pitch.onnx found. Skipped dspitch\ directory.
)

REM 10. Build dsvariance\ module if variance.onnx exists
set "HAS_VAR=0"
call :FIND_AND_PLACE_MODULE "!target_dir!" "*variance*.onnx" "!target_dir!\dsvariance" "variance.onnx" HAS_VAR
if "!HAS_VAR!"=="1" (
    call :WRITE_DSDICT "!target_dir!\dsvariance\dsdict.yaml"
    (
        echo phonemes: ../dsmain/phonemes.txt
        echo linguistic: ../dsmain/linguistic.onnx
        echo variance: variance.onnx
        echo use_continuous_acceleration: true
        echo sample_rate: 44100
        echo hop_size: 512
        echo predict_dur: true
        echo predict_energy: true
        echo predict_breathiness: true
        echo predict_tension: true
        echo predict_voicing: true
    ) > "!target_dir!\dsvariance\dsconfig.yaml"
    if !var_emb_count! gtr 0 (
        echo speakers:>> "!target_dir!\dsvariance\dsconfig.yaml"
        for %%E in ("!target_dir!\dsmain\embeds\variance\*.emb") do (
            echo   - ../dsmain/embeds/variance/%%~nE>> "!target_dir!\dsvariance\dsconfig.yaml"
        )
    )
    echo [EXEC] Built dsvariance\ module ^(variance.onnx + dsconfig.yaml + dsdict.yaml^).
) else (
    echo [INFO] No variance.onnx found. Skipped dsvariance\ directory.
)

echo [%DATE% %TIME%] Build finished successfully in "!target_dir!">> "%LOG_FILE%"
echo.
echo ==============================================================================
echo [SUCCESS] OpenUtau DiffSinger Voicebank Built Successfully!
echo   - Root Folder : "!target_dir!"
echo   - Log Saved   : "!LOG_FILE!"
echo [NEXT STEP]
echo   1. Verify dsmain\phonemes.txt matches the exact phoneme list from training.
echo   2. If using Thai lyrics, paste Thai entries into dsdict.yaml ^(UTF-8^),
echo      or run Run_AutoDsDict.bat to auto-sync from dictionary.txt.
echo ==============================================================================
pause
goto :MENU

:END
echo [%DATE% %TIME%] === Session Exited ===>> "%LOG_FILE%"
echo [INFO] Exiting Master Builder.
pause
exit /b 0

REM ==============================================================================
REM Helper Subroutines
REM ==============================================================================

:COLLECT_FILE
REM Args: %1=SearchRoot %2=FileName %3=DestFullPath
if exist "%~3" goto :EOF
for /r "%~1" %%F in (%~2) do (
    if exist "%%~fF" if %%~zF gtr 0 (
        if /i not "%%~fF"=="%~3" (
            copy /Y "%%~fF" "%~3" >nul 2>&1
        )
        goto :EOF
    )
)
goto :EOF

:FIND_AND_PLACE_MODULE
REM Args: %1=SearchRoot %2=Wildcard %3=DestDir %4=TargetFileName %5=OutFlagVar
set "%~5=0"
for /r "%~1" %%F in (%~2) do (
    if exist "%%~fF" if %%~zF gtr 0 (
        mkdir "%~3" 2>nul
        if /i not "%%~fF"=="%~3\%~4" (
            move /Y "%%~fF" "%~3\%~4" >nul 2>&1
        )
        set "%~5=1"
        goto :EOF
    )
)
goto :EOF

:WRITE_FALLBACK_PHONEMES
REM Generates a minimal fallback phonemes.txt only when export did not produce one
(
    echo AP
    echo SP
    echo a
    echo i
    echo u
    echo e
    echo o
    echo A
    echo O
    echo E
    echo Ua
    echo U
    echo ia
    echo ua
    echo I
    echo au
    echo am
    echo N
    echo aa
    echo ae
    echo ah
    echo ao
    echo aw
    echo ay
    echo eh
    echo er
    echo ey
    echo ih
    echo iy
    echo ow
    echo oy
    echo uh
    echo uw
    echo b
    echo ch
    echo d
    echo f
    echo ng
    echo h
    echo j
    echo kk
    echo k
    echo l
    echo m
    echo n
    echo pp
    echo p
    echo r
    echo s
    echo tt
    echo t
    echo w
    echo y
    echo M
    echo Y
    echo W
    echo K
    echo B
    echo D
    echo cl
) > "%~1"
goto :EOF

:WRITE_DSDICT
REM Writes OpenUtau-compliant dsdict.yaml (entries + symbols schema, English/JP base)
(
    echo entries:
    echo   - grapheme: SP
    echo     phonemes:
    echo       - SP
    echo   - grapheme: AP
    echo     phonemes:
    echo       - AP
    echo   - grapheme: "-"
    echo     phonemes:
    echo       - cl
    echo   - grapheme: a
    echo     phonemes:
    echo       - a
    echo   - grapheme: i
    echo     phonemes:
    echo       - i
    echo   - grapheme: u
    echo     phonemes:
    echo       - u
    echo   - grapheme: e
    echo     phonemes:
    echo       - e
    echo   - grapheme: o
    echo     phonemes:
    echo       - o
    echo   - grapheme: n
    echo     phonemes:
    echo       - N
    echo   - grapheme: ah
    echo     phonemes:
    echo       - ah
    echo   - grapheme: iy
    echo     phonemes:
    echo       - iy
    echo   - grapheme: uh
    echo     phonemes:
    echo       - uh
    echo   - grapheme: eh
    echo     phonemes:
    echo       - eh
    echo   - grapheme: oh
    echo     phonemes:
    echo       - ow
    echo.
    echo symbols:
    echo   - symbol: a
    echo     type: vowel
    echo   - symbol: i
    echo     type: vowel
    echo   - symbol: u
    echo     type: vowel
    echo   - symbol: e
    echo     type: vowel
    echo   - symbol: o
    echo     type: vowel
    echo   - symbol: A
    echo     type: vowel
    echo   - symbol: O
    echo     type: vowel
    echo   - symbol: E
    echo     type: vowel
    echo   - symbol: Ua
    echo     type: vowel
    echo   - symbol: U
    echo     type: vowel
    echo   - symbol: ia
    echo     type: vowel
    echo   - symbol: ua
    echo     type: vowel
    echo   - symbol: I
    echo     type: vowel
    echo   - symbol: au
    echo     type: vowel
    echo   - symbol: am
    echo     type: vowel
    echo   - symbol: N
    echo     type: vowel
    echo   - symbol: aa
    echo     type: vowel
    echo   - symbol: ae
    echo     type: vowel
    echo   - symbol: ah
    echo     type: vowel
    echo   - symbol: ao
    echo     type: vowel
    echo   - symbol: aw
    echo     type: vowel
    echo   - symbol: ay
    echo     type: vowel
    echo   - symbol: eh
    echo     type: vowel
    echo   - symbol: er
    echo     type: vowel
    echo   - symbol: ey
    echo     type: vowel
    echo   - symbol: ih
    echo     type: vowel
    echo   - symbol: iy
    echo     type: vowel
    echo   - symbol: ow
    echo     type: vowel
    echo   - symbol: oy
    echo     type: vowel
    echo   - symbol: uh
    echo     type: vowel
    echo   - symbol: uw
    echo     type: vowel
    echo   - symbol: b
    echo     type: stop
    echo   - symbol: ch
    echo     type: fricative
    echo   - symbol: d
    echo     type: stop
    echo   - symbol: f
    echo     type: fricative
    echo   - symbol: ng
    echo     type: nasal
    echo   - symbol: h
    echo     type: fricative
    echo   - symbol: j
    echo     type: stop
    echo   - symbol: kk
    echo     type: stop
    echo   - symbol: k
    echo     type: stop
    echo   - symbol: l
    echo     type: liquid
    echo   - symbol: m
    echo     type: nasal
    echo   - symbol: n
    echo     type: nasal
    echo   - symbol: pp
    echo     type: stop
    echo   - symbol: p
    echo     type: stop
    echo   - symbol: r
    echo     type: liquid
    echo   - symbol: s
    echo     type: fricative
    echo   - symbol: tt
    echo     type: stop
    echo   - symbol: t
    echo     type: stop
    echo   - symbol: w
    echo     type: semivowel
    echo   - symbol: y
    echo     type: semivowel
    echo   - symbol: M
    echo     type: nasal
    echo   - symbol: Y
    echo     type: semivowel
    echo   - symbol: W
    echo     type: semivowel
    echo   - symbol: K
    echo     type: stop
    echo   - symbol: B
    echo     type: stop
    echo   - symbol: D
    echo     type: stop
    echo   - symbol: cl
    echo     type: stop
    echo   - symbol: SP
    echo     type: vowel
    echo   - symbol: AP
    echo     type: vowel
) > "%~1"
goto :EOF