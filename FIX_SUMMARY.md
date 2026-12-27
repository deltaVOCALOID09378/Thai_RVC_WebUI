# Thai RVC WebUI - Dependency & Lock Fix Summary (v1.1)

## Project Location
- **Thai RVC WebUI**: `E:\Thai_RVC_WebUI\Thai_RVC_WebUI`
- **Isolated Python Runtime**: `E:\Thai_RVC_WebUI\Thai_RVC_WebUI\runtime\python.exe` (Protected Read-Only Directory)

## Root Causes Resolved
1. **`OSError: [WinError 5] Access is denied: '...\_yaml.cp310-win_amd64.pyd'` (`Install-File.bat` v2.6 / `Start-The-Program.bat` v3.2)**:
   - Caused by running `pip install --ignore-installed` on binary `.pyd` C-extensions (`PyYAML`, `Cython`, `numpy`, `ml_dtypes`) while an active `runtime\python.exe` process (Port `9378` WebUI) held `_yaml.cp310-win_amd64.pyd` mapped in memory.
   - Added active `runtime\python.exe` lock detection before `pip` operations and removed `--ignore-installed` from C-extension wheels so satisfied `.pyd` binaries are preserved without forced in-place overwrite.
2. **`WARNING: The script wheel.exe is installed in '...\runtime\Scripts' which is not on PATH`**:
   - Replaced invalid `PIP_NO_WARN_SCRIPT_LOCATION=1` with `PIP_WARN_SCRIPT_LOCATION=0` + `--no-warn-script-location` and prepended `%ROOT_DIR%\runtime\Scripts` to `PATH`.
3. **Package Conflict Alignment (`setuptools`, `httpx`/`h11`, `PyYAML`/`omegaconf`, `torch-directml`)**:
   - Unified `setuptools>=77.0.3,<81` + `backports.tarfile>=1.2.0` across `Install-File.bat` (v2.6), `Start-The-Program.bat` (v3.2), `fix_pip_env.bat` (v1.1), `Install_Environment.bat` (v1.3), and `Install_Missing_Tools.bat` (v1.5).
   - Tightened `httpx>=0.27.0,<0.28.0` + `h11>=0.16.0` across all `requirements*.txt` manifests to eliminate `httpcore2` vs `h11 0.14.0` conflicts.
   - Added automatic `torch==2.4.1` alignment check in `Install-File.bat` when `torch-directml 0.2.5.dev240914` is installed on Python 3.10, plus safe CPU fallback in `extract_feature_print.py` (v3.1).

## Target Compatible Package Baseline
| Package | Compatible Pin | Notes |
|---|---|---|
| `setuptools` | `>=77.0.3,<81` | Preserves `pkg_resources` while satisfying modern `torch` |
| `PyYAML` | `>=6.0.1,<7.0` | Pre-built C-extension wheel (`6.0.5`) |
| `omegaconf` | `==2.3.0` | With `antlr4-python3-runtime==4.9.3` |
| `numpy` | `==1.26.4` | With `ml_dtypes>=0.5.4,<0.6.0` (`<2.0` for Numba/RVC) |
| `httpx` / `h11` | `>=0.27.0,<0.28.0` / `>=0.16.0` | Compatible with `gradio==3.34.0` and `httpcore2` |
| `av` | `>=12.0.0,<16` | Pre-built binary wheel only (`--only-binary=:all:`) |

## Status: ✅ RESOLVED
Close any open RVC/DiffSinger WebUI windows and run `Install-File.bat` (v2.6) once if package alignment is needed, then start normally via `Start-The-Program.bat` (v3.2).
