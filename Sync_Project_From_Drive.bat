@echo off
REM ==============================================================================
REM 1. Date     : 20/12/2569 BE (20 December 2026 CE)
REM 2. File     : Sync_Project_From_Drive.bat
REM 3. Version  : 1.2
REM 4. Credits  : Made And Checked By DELTA SYNTH [Patiphat Wongyai] & All Code Agentic AI Engine
REM               Original by "DELTA SYNTH"
REM 5. Location : Sync_Project_From_Drive.bat (Project Root Directory)
REM 6. Changes  :
REM    - v1.0: Initial smart Drive-to-local in-place sync script.
REM    - v1.1: Enforce 6-field header, run chcp 65001 before logging, enable
REM            DisableDelayedExpansion, exclude runtime/logs/__pycache__/.venv
REM            and Windows junk (desktop.ini/thumbs.db) to protect runtime/,
REM            and log completion exit code.
REM    - v1.2: Prioritize Google Drive 'My Computer (2)' sync root paths.
REM ==============================================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title DELTA SYNTH - Smart Project Sync (In-Place Zero-Clutter v1.2)

set "SYNC_BAT=%~f0"
set "SYNC_DEST=%~dp0"
if "%SYNC_DEST:~-1%"=="\" set "SYNC_DEST=%SYNC_DEST:~0,-1%"
set "SYNC_SELF=%~nx0"
set "SYNC_SRC=%~1"

if not exist "%SYNC_DEST%\logs" mkdir "%SYNC_DEST%\logs" >nul 2>&1
set "LOG_FILE=%SYNC_DEST%\logs\Sync_Project_From_Drive.log"
>>"%LOG_FILE%" echo [START] %date% %time% - Running Sync_Project_From_Drive.bat (v1.2)

powershell -NoProfile -ExecutionPolicy Bypass -Command "$c=[IO.File]::ReadAllText($env:SYNC_BAT,[Text.Encoding]::UTF8); $m='#__PS'+'_START__'; $p=$c.IndexOf($m); if($p -ge 0){ Invoke-Expression $c.Substring($p+$m.Length) }"
set "EXIT_CODE=%ERRORLEVEL%"
>>"%LOG_FILE%" echo [END] %date% %time% - Exited with code %EXIT_CODE%

echo.
pause
endlocal & exit /b %EXIT_CODE%

#__PS_START__
$ErrorActionPreference = 'Stop'

$dest = $env:SYNC_DEST.TrimEnd('\')
$self = $env:SYNC_SELF
$cfg  = Join-Path $dest '.sync_source_path'
$src  = $env:SYNC_SRC

Write-Host '======================================================================' -ForegroundColor White
Write-Host '  DELTA SYNTH - Smart Drive-to-Project Sync (In-Place Zero-Clutter)' -ForegroundColor Cyan
Write-Host '======================================================================' -ForegroundColor White
Write-Host ('[*] Target Project Folder : ' + $dest) -ForegroundColor Gray
Write-Host ''

# 1. Resolve Source Path (Argument -> Saved Config -> Auto-Detect Drive -> Prompt)
if (-not [string]::IsNullOrWhiteSpace($src)) {
    $src = $src.Trim('"', ' ')
} elseif (Test-Path -LiteralPath $cfg) {
    $src = (Get-Content -LiteralPath $cfg -Raw -Encoding UTF8).Trim('"', ' ', "`r", "`n")
}

if ([string]::IsNullOrWhiteSpace($src) -or -not (Test-Path -LiteralPath $src)) {
    $leaf = Split-Path -Leaf $dest
    $candidates = @(
        ('G:\Other computers\My Computer (2)\' + $leaf),
        ('G:\Other computers\My Computer (2)\Thai_RVC_WebUI'),
        ('G:\My Drive\' + $leaf),
        (Join-Path $env:USERPROFILE ('Google Drive\' + $leaf))
    )
    if (Test-Path -LiteralPath 'G:\') {
        foreach ($sub in (Get-ChildItem -LiteralPath 'G:\' -Directory -ErrorAction SilentlyContinue)) {
            $candidates += (Join-Path $sub.FullName $leaf)
        }
    }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) {
            $src = $c
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($src) -or -not (Test-Path -LiteralPath $src)) {
    Write-Host '[!] Source Drive folder was not found automatically.' -ForegroundColor Yellow
    $src = (Read-Host 'Enter source Drive folder path (e.g. G:\My Drive\Thai_RVC_WebUI_v1)').Trim('"', ' ')
    if ([string]::IsNullOrWhiteSpace($src) -or -not (Test-Path -LiteralPath $src)) {
        Write-Host '[ERROR] Invalid or missing source folder. Operation canceled.' -ForegroundColor Red
        exit 1
    }
    Set-Content -LiteralPath $cfg -Value $src -Encoding UTF8 -NoNewline
    Write-Host '[OK] Source path saved to .sync_source_path for future runs.' -ForegroundColor Green
}

$srcFull  = (Resolve-Path -LiteralPath $src).Path.TrimEnd('\')
$destFull = (Resolve-Path -LiteralPath $dest).Path.TrimEnd('\')

if ($srcFull -eq $destFull) {
    Write-Host '[ERROR] Source and destination folders cannot be the same.' -ForegroundColor Red
    exit 1
}

Write-Host ('[1/4] Source (Drive) : ' + $srcFull) -ForegroundColor Cyan
Write-Host '[2/4] Scanning project files (excluding runtime, logs, caches)...' -ForegroundColor Cyan

$excludeDirs = @('.git', '.vs', '.venv', 'bin', 'obj', 'Publish', 'runtime', 'logs', '__pycache__', 'AI_Agent_Commands_And_Archive')
$excludeNames = @($self, '.sync_source_path', 'desktop.ini', 'thumbs.db')
$srcFiles = @(Get-ChildItem -LiteralPath $srcFull -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
    $relPath = $_.FullName.Substring($srcFull.Length).TrimStart('\')
    $parts   = $relPath -split '\\'
    $skipDir = $false
    foreach ($part in $parts[0..($parts.Length - 2)]) {
        if ($excludeDirs -contains $part) { $skipDir = $true; break }
    }
    (-not $skipDir) -and ($excludeNames -notcontains $_.Name.ToLowerInvariant()) -and ($_.Name -ne $self)
})

$total = $srcFiles.Count
if ($total -eq 0) {
    Write-Host '[!] No files found in source folder.' -ForegroundColor Yellow
    exit 0
}

Write-Host ('[3/4] Comparing content (Older / Current / Newer) for ' + $total + ' files...') -ForegroundColor Cyan

$cntNew        = 0
$cntUpdated    = 0
$cntCurrent    = 0
$cntLocalNewer = 0
$cntErr        = 0
$idx           = 0

foreach ($sf in $srcFiles) {
    $idx++
    $rel    = $sf.FullName.Substring($srcFull.Length).TrimStart('\')
    $dfPath = Join-Path $destFull $rel
    $pct    = [int](($idx * 100) / $total)

    Write-Progress -Activity 'DELTA SYNTH Smart Project Sync' -Status ('[' + $idx + '/' + $total + '] ' + $rel) -PercentComplete $pct

    try {
        if (-not (Test-Path -LiteralPath $dfPath)) {
            $parent = Split-Path -Parent $dfPath
            if (-not (Test-Path -LiteralPath $parent)) {
                New-Item -ItemType Directory -Path $parent -Force | Out-Null
            }
            Copy-Item -LiteralPath $sf.FullName -Destination $dfPath -Force
            (Get-Item -LiteralPath $dfPath).LastWriteTimeUtc = $sf.LastWriteTimeUtc
            $cntNew++
            Write-Host ('  [NEW      ] ' + $rel + ' (New file -> Copied)') -ForegroundColor Green
            continue
        }

        $df = Get-Item -LiteralPath $dfPath
        $sameContent = $false

        # Check file size first for speed, then verify SHA-256 when sizes match
        if ($sf.Length -eq $df.Length) {
            $sh = (Get-FileHash -LiteralPath $sf.FullName -Algorithm SHA256).Hash
            $dh = (Get-FileHash -LiteralPath $df.FullName -Algorithm SHA256).Hash
            if ($sh -eq $dh) {
                $sameContent = $true
            }
        }

        if ($sameContent) {
            $cntCurrent++
            Write-Host ('  [CURRENT  ] ' + $rel + ' (Up-to-date -> Skipped)') -ForegroundColor DarkGray
        } elseif ($sf.LastWriteTimeUtc -ge $df.LastWriteTimeUtc) {
            Copy-Item -LiteralPath $sf.FullName -Destination $dfPath -Force
            (Get-Item -LiteralPath $dfPath).LastWriteTimeUtc = $sf.LastWriteTimeUtc
            $cntUpdated++
            Write-Host ('  [UPDATED  ] ' + $rel + ' (Source newer -> Replaced in-place)') -ForegroundColor Yellow
        } else {
            $cntLocalNewer++
            Write-Host ('  [LOCAL-NEW] ' + $rel + ' (Local newer -> Skipped)') -ForegroundColor Magenta
        }
    } catch {
        $cntErr++
        Write-Host ('  [ERROR    ] ' + $rel + ' : ' + $_.Exception.Message) -ForegroundColor Red
    }
}

Write-Progress -Activity 'DELTA SYNTH Smart Project Sync' -Completed
Write-Host ''
Write-Host '======================================================================' -ForegroundColor White
Write-Host '[4/4] Sync Complete Summary' -ForegroundColor Cyan
Write-Host ('  - New files added (NEW)          : ' + $cntNew) -ForegroundColor Green
Write-Host ('  - Replaced in-place (UPDATED)    : ' + $cntUpdated) -ForegroundColor Yellow
Write-Host ('  - Already identical (CURRENT)    : ' + $cntCurrent) -ForegroundColor Gray
Write-Host ('  - Local file newer (LOCAL-NEW)   : ' + $cntLocalNewer) -ForegroundColor Magenta
Write-Host ('  - Errors (ERRORS)                : ' + $cntErr) -ForegroundColor Red
Write-Host '======================================================================' -ForegroundColor White
if ($cntErr -gt 0) { exit 2 }
exit 0
