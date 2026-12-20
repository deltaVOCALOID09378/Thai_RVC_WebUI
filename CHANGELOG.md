# Changelog

All notable changes to **DELTA SYNTH — Thai RVC WebUI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Program.py (v5.4)** & **infer/modules/session_manager.py (v1.1)**: Detached all long-running WebUI tasks (`vc_single_bg`, `batch_render_bg`, `uvr_bg`, `preprocess_dataset_bg`, `extract_f0_feature_bg`, `click_train_bg`, `train_index_bg`, `train1key_bg`) into `BackgroundJobManager` (`daemon=False` threads) with live stream polling and full status/output restoration on browser reconnect.

### Fixed
- **infer/modules/vc/pipeline.py (v2.9)** & **infer/lib/studio_audio_clean.py (v1.3)**: Fixed catastrophic audio gain explosion and square-wave distortion (`92.5%` clipped samples, `-0.34 dBFS` RMS) caused by premature `* 32768` PCM16 scaling inside `Pipeline.vc()` before float-domain `change_rms()` and `studio_vocal_polish()`. Raised `change_rms()` `rms2` floor from `1e-6` to `1e-3` with a `3.5x` max envelope gain clamp, added a defensive PCM16/over-unity scale guard and $C^1$-continuous soft-knee headroom limiter (`knee=0.85`, `ceiling=0.95`, `drive=1.0`) in `studio_vocal_polish()`, and enforced `-0.45 dBFS` (`0.95`) true-peak headroom.
- **realtime_gui.py (v2.4)**, **infer/lib/infer_pack/onnx_inference.py (v1.4)**, **infer/modules/uvr5/preprocess.py (v1.7)** & **infer/modules/uvr5/mdxnet.py (v1.7)**: Added `3.5x` RMS envelope gain clamping and `0.85–0.95` soft-knee output protection for real-time WASAPI streaming, `np.clip` int16 overflow wrap-around protection in ONNX inference, and `0.95` headroom scaling in UVR5/MDX-Net stem exports.
- **Program.py (v5.3)**: Added `_WinProactorConnectionResetFilter` on the `asyncio` logger on Windows to suppress harmless `_ProactorBasePipeTransport._call_connection_lost` `ConnectionResetError` (`WinError 10054`) client-disconnect noise.
- **Program.py (v5.2)**: Guarded `from dotenv import load_dotenv` with an explicit `ImportError` handler, actionable log guidance (`Install-File.bat` / `Install_Missing_Tools.bat`), and a lightweight built-in `.env` fallback loader so missing `python-dotenv` never crashes WebUI startup.
- **infer/modules/train/extract_feature_print.py (v2.9)** & **tools/infer/infer-pm-index256.py (v2.2)**: Allowlisted `fairseq.data.dictionary.Dictionary` via `torch.serialization.add_safe_globals` before `load_model_ensemble_and_task` for PyTorch 2.6+ `weights_only=True` compatibility.
- **infer/lib/train/utils.py (v1.5)**, **tools/calc_rvc_model_similarity.py (v1.2)** & **tools/export_onnx.py (v2.2)**: Added `weights_only=False` to `torch.load` calls for trusted local checkpoints under PyTorch 2.6+.

## [3.0.11] - 2026-12-15

### Changed
- **Start-The-Program.bat (v2.12)** & **DiffSinger/Start_DiffSinger.bat (v1.1)**: Enforced strict role separation as pure WebUI launchers (removed inline `pip` / repair logic and `runtime/` mutations).
- **Install-File.bat (v2.4)** & **Install_Missing_Tools.bat (v1.4)**: Consolidated all dependency installation, `site-packages` cleanup (`desktop.ini` and hollow `.dist-info`), and recovery workflows.
- **requirements.txt (v2.4)**: Updated master dependency manifest (`av>=12.0.0,<16`, `packaging>=20.0,<25.0`, `backports.tarfile>=1.2.0`, `omegaconf>=2.3.0,<2.4.0`, `hydra-core>=1.3.2`, `python-dotenv>=1.0.0`).
