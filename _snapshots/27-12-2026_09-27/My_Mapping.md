# My_Mapping — แผนที่โครงสร้างโปรเจกต์

- **โปรเจกต์:** Thai_RVC_WebUI (My Computer (2)\Thai_RVC_WebUI)
- **อัปเดตล่าสุด:** 26-12-2026 เวลา 14:01 น.
- **อ้างอิงแบบแผนจาก:** AGENTS.md (v6.0), About-Project.md (v7.1), SPARK_THAI_RVC_BLUEPRINT.md (v3.4.0)
- **ไฟล์ในขอบเขตการสแกนทั้งโปรเจกต์:** 1,609 ไฟล์ (หลังล้างไฟล์ว่าง 0 ไบต์ 2 ไฟล์) | สแกนครบ 1,609/1,609 (100%) | ยกเว้นพื้นที่พิเศษ Read-only / Generated / External (ดูหัวข้อ 5)

## 1. โครงสร้างโฟลเดอร์ (Directory Tree)
```text
Thai_RVC_WebUI/                         # [Active Sync] Google Drive > My Computer (2) > Thai_RVC_WebUI
├── AGENTS.md                           # มาตรฐานแม่บทการพัฒนาและตรวจสอบคุณภาพ (v6.0)
├── About-Project.md                    # แผนแม่บทและทะเบียนซอร์สโค้ดหลัก (v7.0)
├── My_Mapping.md                       # แผนที่โครงสร้างโปรเจกต์และทะเบียนไฟล์ (v1.0)
├── Handoff.md                          # บันทึกสถานะส่งต่องานล่าสุด (v1.0)
├── SPARK_THAI_RVC_BLUEPRINT.md         # พิมพ์เขียวสถาปัตยกรรมและแผนผังซิงค์ (v3.4.0)
├── .gitignore                          # กฎกรองไฟล์ขยะ แคช ไบนารี และความลับ (v2.7.0)
├── Start-The-Program.bat               # ตัวเปิดโปรแกรมหลักผ่าน runtime\python.exe (v3.2)
├── Install-File.bat                    # ตัวติดตั้งและซ่อมแซมไลบรารีหลักแบบป้องกัน .pyd Lock (v2.6)
├── fix_pip_env.bat                     # ตัวซ่อมสภาพแวดล้อม pip ด่วนแบบ Isolated Runtime (v1.1)
├── Install_Environment.bat             # ตัวติดตั้งสภาพแวดล้อมและ PyTorch อัตโนมัติ (v1.3)
├── Install_Missing_Tools.bat           # ตัวตรวจซ่อมไลบรารีที่ขาดหายพร้อม Fairseq cp310 Fallback (v1.5)
├── Sync_Project_From_Drive.bat         # สคริปต์ซิงค์จาก My Computer (2) (v1.2)
├── Update_From_Drive.bat               # ตัวดึงอัปเดตอัตโนมัติพร้อม AST Check (v1.7.2)
├── run_thai_finetune.bat               # ตัวเรียก Fine-Tune ภาษาไทย (v1.1)
├── run_thai_finetune.py                # ไปป์ไลน์ Fine-Tune ภาษาไทยครบวงจร (v1.3)
├── utils.py                            # ระบบ Log, Hardware Guard และ Exception Handler (v3.5)
├── infer/
│   ├── modules/train/
│   │   ├── train.py                    # ลูปฝึกสอน RVC หลัก + Pretrain v1/v2 Guard (v3.4)
│   │   ├── rvc_train_utils.py          # Checkpoint & Smart Pretrain Loader (v2.0)
│   │   ├── preprocess.py               # เตรียมชุดข้อมูลเสียง WAV + กรองไฟล์ขยะ (v3.4)
│   │   ├── extract_feature_print.py    # สกัดเวกเตอร์ HuBERT/ContentVec (v3.0)
│   │   └── extract/
│   │       ├── extract_f0_print.py     # สกัด Pitch F0 Multi-Method (v2.7)
│   │       ├── extract_f0_rmvpe.py     # สกัด F0 RMVPE (CUDA/CPU) (v2.7)
│   │       └── extract_f0_rmvpe_dml.py # สกัด F0 RMVPE (AMD DirectML) (v2.6)
│   └── lib/train/
│       ├── data_utils.py               # Dataset Loader & Bucket Sampler (v1.4)
│       ├── utils.py                    # HParams & Training Helpers (v1.6)
│       ├── losses.py                   # Generator/Discriminator/KL Losses (v1.4)
│       ├── mel_processing.py           # STFT & Mel-Spectrogram Pipeline (v1.4)
│       └── process_ckpt.py             # ส่งออกน้ำหนักโมเดล .pth (v1.5)
├── DiffSinger/                         # ระบบฝึกสอนและส่งออก DiffSinger 2.5.1 (Port 20320)
├── tools/                              # เครื่องมือเสริมและรายงานสแกน (tools/reports/)
├── history/                            # บันทึกประวัติการทำงานตามมาตรฐาน save-and-summary
└── runtime/                            # [Read-only] Embedded Python 3.10.11 / 3.12.10 ห้ามแก้ไข
```

## 2. ทะเบียนไฟล์ (File Registry)
| Path | ประเภท | หน้าที่ | เวอร์ชัน | พึ่งพา (Depends on) | ถูกใช้โดย (Used by) | สถานะ |
|---|---|---|---|---|---|---|
| `About-Project.md` | Markdown | แผนแม่บทและทะเบียนซอร์สโค้ดหลัก | v7.0 | `AGENTS.md` | ทีมพัฒนา / AI Agent | Active |
| `My_Mapping.md` | Markdown | แผนที่ตำแหน่งไฟล์และความครอบคลุม 100% | v1.0 | `About-Project.md` | ทีมพัฒนา / AI Agent | Active |
| `Handoff.md` | Markdown | บันทึกสถานะส่งต่องานล่าสุด | v1.0 | `history/` | ทีมพัฒนา / AI Agent | Active |
| `SPARK_THAI_RVC_BLUEPRINT.md` | Markdown | พิมพ์เขียวสถาปัตยกรรมและซิงค์ | v3.4.0 | `AGENTS.md` | ทีมพัฒนา / AI Agent | Active |
| `.gitignore` | Config | กรองไฟล์ขยะ แคช ไบนารี และความลับ | v2.7.0 | — | Git / GitHub | Active |
| `Start-The-Program.bat` | Batch | ตัวเปิดโปรแกรมหลัก Isolated Runtime (ไร้ `--ignore-installed` บน `.pyd`) | v3.2 | `runtime\python.exe`, `Program.py` | ผู้ใช้งาน | Active |
| `Install-File.bat` | Batch | ตัวติดตั้ง/ซ่อมแซมแพ็กเกจพร้อมระบบตรวจจับ `.pyd` Process Lock | v2.6 | `runtime\python.exe`, `requirements.txt` | ผู้ใช้งาน / `Start-The-Program.bat` | Active |
| `fix_pip_env.bat` | Batch | ตัวซ่อมแซมสภาพแวดล้อม pip ด่วนแบบ Isolated Runtime | v1.1 | `runtime\python.exe` | ผู้ใช้งาน | Active |
| `Install_Environment.bat` | Batch | ตัวติดตั้งสภาพแวดล้อมและ PyTorch อัตโนมัติ | v1.3 | `runtime\python.exe`, `requirements.txt` | ผู้ใช้งาน | Active |
| `Install_Missing_Tools.bat` | Batch | ตัวซ่อมแซมไลบรารีที่ขาดหายพร้อม `fairseq` cp310 wheel | v1.5 | `runtime\python.exe`, `requirements.txt` | ผู้ใช้งาน | Active |
| `Program.DeltaSynth_Portable_Py310_Runtime_Setup.bat` | Batch | ตัวตั้งค่า Portable Python 3.10.11 + DirectML Guard | v1.1 | `runtime\python.exe` | ผู้ใช้งาน | Active |
| `requirements.txt` | Build | รายการแพ็กเกจหลัก (`setuptools<81`, `httpx>=0.27`, `h11>=0.16`, `PyYAML>=6.0.1`) | v2.6 | — | `Install-File.bat` | Active |
| `requirements_core.txt` | Build | รายการแพ็กเกจคอร์แบบ Pre-built Wheels | v1.3 | — | ผู้ใช้งาน / Installer | Active |
| `requirements-amd.txt` | Build | รายการแพ็กเกจสำหรับ AMD DirectML | v2.0 | — | ผู้ใช้งาน / Installer | Active |
| `Sync_Project_From_Drive.bat` | Batch | ซิงค์โปรเจกต์จาก `My Computer (2)` | v1.2 | `runtime\python.exe` | ผู้ใช้งาน | Active |
| `Update_From_Drive.bat` | Batch | ดึงอัปเดตไฟล์หลักจาก Google Drive | v1.7.2 | `runtime\python.exe`, Google Drive | ผู้ใช้งาน | Active |
| `run_thai_finetune.bat` | Batch | ตัวเรียกไปป์ไลน์ Fine-Tune ภาษาไทย | v1.1 | `runtime\python.exe`, `run_thai_finetune.py` | ผู้ใช้งาน | Active |
| `run_thai_finetune.py` | Python | ไปป์ไลน์ Preprocess -> Train -> Index | v1.3 | `preprocess.py`, `train.py`, `extract_*` | `run_thai_finetune.bat` | Active |
| `utils.py` | Python | Log, Hardware Guard & Exception Handler | v3.5 | `configs/config.py` | `Program.py`, `infer-web.py` | Active |
| `infer/modules/train/train.py` | Python | ลูปฝึกสอน RVC หลัก + Pretrain Guard + Startup Disk Guard + Best-Studio State Fix | v3.9 | `rvc_train_utils.py`, `infer/lib/train/*` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/rvc_train_utils.py` | Python | Checkpoint, Smart Pretrain, Auto-Rebuild Filelist & Disk-Space/Retry Guard | v2.3 | `torch` | `train.py` | Active |
| `infer/modules/train/preprocess.py` | Python | แบ่งช่วงและทำความสะอาดเสียง WAV (`float32` ตรงต้นฉบับ RVC 1:1) | v3.5 | `scipy`, `librosa`, `infer/lib/audio.py` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract_feature_print.py` | Python | สกัดเวกเตอร์ HuBERT/ContentVec พร้อม DirectML Safe Fallback | v3.1 | `fairseq` / `transformers`, `torch` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract/extract_f0_print.py` | Python | สกัด Pitch F0 (PM/Harvest/Dio/RMVPE) | v2.7 | `pyworld`, `parselmouth` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract/extract_f0_rmvpe.py` | Python | สกัด F0 ด้วย RMVPE (CUDA/CPU) | v2.7 | `infer/lib/rmvpe.py`, `torch` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract/extract_f0_rmvpe_dml.py` | Python | สกัด F0 ด้วย RMVPE (AMD DirectML) | v2.6 | `infer/lib/rmvpe.py`, `torch_directml` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/lib/train/data_utils.py` | Python | Dataset Loader, Bucket Sampler & Spec Cache Guard | v1.5 | `mel_processing.py`, `utils.py` | `train.py` | Active |
| `infer/lib/train/utils.py` | Python | HParams, PCM16-Safe Audio Loader & Training Helpers | v1.7 | `torch`, `json` | `train.py`, `data_utils.py` | Active |
| `infer/lib/train/losses.py` | Python | Generator/Discriminator/KL Losses | v1.4 | `torch` | `train.py` | Active |
| `infer/lib/train/mel_processing.py` | Python | STFT & Mel-Spectrogram Pipeline | v1.4 | `torch`, `librosa` | `train.py`, `data_utils.py` | Active |
| `infer/lib/train/process_ckpt.py` | Python | ส่งออกและบีบอัดไฟล์โมเดล `.pth` พร้อม Pre-write Disk Guard & Stale Tmp Cleanup | v1.7 | `torch` | `train.py`, `Program.py` | Active |
| `history/20-12-2026_05-07.น.md` | Markdown | บันทึกประวัติปิดงานรอบล่าสุด | v1.0 | — | `Handoff.md` | Active |

## 3. จุดเริ่มต้นและเส้นทางการทำงานหลัก (Entry Points & Main Flows)
- **เปิดใช้งาน WebUI:** `Start-The-Program.bat` -> `runtime\python.exe` -> `Program.py` (Port 9378) -> `utils.py`
- **อัปเดตไฟล์จาก Google Drive:** `Update_From_Drive.bat` (v1.3.0) -> `My Computer (2)\Thai_RVC_WebUI` -> AST/Compile Verify -> Atomic Replace
- **ฝึกสอนโมเดล RVC ภาษาไทย:** `run_thai_finetune.bat` -> `run_thai_finetune.py` -> `preprocess.py` -> `extract_f0_*.py` -> `extract_feature_print.py` -> `train.py` (`rvc_train_utils.py` + `infer/lib/train/*`) -> `process_ckpt.py` -> FAISS `.index`

## 4. แผนผังความเชื่อมโยงโมดูล (Module Dependency Map)
- `infer/lib/train/*` <- `infer/modules/train/train.py`
- `infer/modules/train/rvc_train_utils.py` <- `infer/modules/train/train.py`
- `infer/modules/train/*` <- `run_thai_finetune.py`, `Program.py`
- `utils.py` <- `Program.py`, `infer-web.py`
- `*.bat` -> `runtime\python.exe` (Isolated Environment, `PYTHONNOUSERSITE=1`)

## 5. พื้นที่พิเศษ (Read-only / Generated / External / Excluded)
| Path | ประเภท | เหตุผล |
|---|---|---|
| `runtime/` | Read-only | Embedded Python 3.10.11 / 3.12.10 — ห้ามแก้ไขตามกฎเหล็ก `AGENTS.md` |
| `.venv/` | External | Virtual Environment ภายนอก — ละเว้นใน `.gitignore` |
| `assets/` | Binary / Model | น้ำหนักโมเดล `.pth`, `.onnx`, `.index` ขนาดใหญ่ (>100MB) |
| `logs/` | Generated | Log และไฟล์ชั่วคราวระหว่างเทรน (`0_gt_wavs`..`3_feature*`, `G_*.pth`, `D_*.pth`) |
| `Output/` | Generated | ไฟล์เสียงผลลัพธ์จากการเรนเดอร์ |
| `AI_Agent_Commands_And_Archive/` | Archive | คลังเก็บสคริปต์และไฟล์สำรองเก่า |

## 6. บันทึกการย้าย เปลี่ยนชื่อ และลบไฟล์ (Relocation Log — ต่อท้ายเท่านั้น)
| วันที่ | Path เดิม | Path ใหม่ / การดำเนินการ | เหตุผล | จุดอ้างอิงที่อัปเดตแล้ว |
|---|---|---|---|---|
| 20-12-2026 | `Google Drive > Thai_RVC_WebUI_v1` (เครื่อง OS เดิม) | `Google Drive > My Computer (2) > Thai_RVC_WebUI` (ย้ายศูนย์กลางซิงค์) | ผู้ใช้เปลี่ยน OS ใหม่และต้องการซิงค์ผ่าน `My Computer (2)` | `Update_From_Drive.bat` (v1.3.0), `Sync_Project_From_Drive.bat` (v1.2), `SPARK_THAI_RVC_BLUEPRINT.md` (v3.4.0), `About-Project.md` (v7.0), `My_Mapping.md` (v1.0) |
| 23-12-2026 | `12.0.0`, `3.11.0` (0 ไบต์ ที่ Root) และ `tmp_pip/` | สำรองใน `_snapshots/23-12-2026_00-40/` แล้วลบออกจาก Root | ไฟล์ว่าง 0 ไบต์ที่เกิดจาก shell redirection `>=12.0.0` / `>=3.11.0` เก่าและโฟลเดอร์แคชชั่วคราวที่ค้างตอน `WinError 5` | ตรวจสอบแล้วไม่มีโค้ดหรือคอนฟิกใดอ้างถึงไฟล์ว่างทั้งสอง |
| 24-12-2026 | `fix_pip_env.bat` | Updated comment to reference AGENTS.md R-AGT-02 compliance | Comment updated for code hygiene | `fix_pip_env.bat` |
| 24-12-2026 | `Start-The-Program.bat` | Updated comment to reference AGENTS.md compliance | Comment updated for code hygiene | `Start-The-Program.bat` |
| 27-12-2026 | `ffmpeg.exe`, `ffprobe.exe` (Root) | `runtime/bin/ffmpeg.exe`, `runtime/bin/ffprobe.exe` (ย้ายตามคำสั่งผู้ใช้) | รวมศูนย์ไบนารีภายนอกเข้า `runtime\bin\` (166.95 MB) | `Program.py` (v6.1), `Start-The-Program.bat` (v3.4), `Install-File.bat` (v2.8), `Install_Environment.bat` (v1.5), `Install_Missing_Tools.bat` (v1.7), `update_runtime.bat` (v1.3), `DiffSinger\*.bat` |
| 27-12-2026 | `DiffSinger/requirements.txt`, `DiffSinger/requirements-onnx.txt`, `DiffSinger/MakeDiffSinger/variance-temp-solution/requirements.txt` | สำรองใน `_snapshots/27-12-2026_07-21/` แล้วลบออก | หลอมรวมทุก manifest เหลือ `requirements.txt` (v3.2) ที่ Root ไฟล์เดียว | `Install-File.bat` (v2.8), `DiffSinger\Install-File.bat` (v1.3), `Update_From_Drive.bat` (v1.7.4) |
| 27-12-2026 | `TEMP/`, `tmp_pip/`, `tools/flag.txt`, `__pycache__/` (71 แฟ้ม) | ลบไฟล์ขยะ/แคชตามอนุมัติผู้ใช้ | ทำความสะอาดโปรเจกต์ให้กระชับและลดไฟล์ค้าง | ไม่กระทบซอร์สโค้ดหรือ `runtime/` |

## 7. หมายเหตุจากผู้ใช้ (Manual Notes — ห้ามลบ)
- โฟลเดอร์ `My Computer (2)` มีโฟลเดอร์ `Thai_RVC_WebUI` ว่างเปล่าซ้ำอยู่อีก 1 โฟลเดอร์ สามารถลบออกได้เพื่อป้องกัน Google Drive for Desktop สับสน
## อัปเดตแผนที่ไฟล์ระบบเรนเดอร์ (20/12/2569 BE — v1.2)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในไปป์ไลน์เรนเดอร์ | สถานะ |
|---|---:|---|---|
| `Program.py` | v5.3 | WebUI, `vc_single_safe`, `batch_render_tracker`, `start_batch_render_background` | Audited & Synced |
| `infer/modules/vc/modules.py` | v2.1 | คลาส `VC` (`get_vc`, `vc_single`, `vc_multi`, Smart Batch Resume) | Audited & Synced |
| `infer/modules/vc/pipeline.py` | v2.9 | `Pipeline` (F0 Extraction, FAISS Index, HuBERT, `net_g.infer`, RMS & Polish) | Audited & Synced |
| `infer/modules/vc/utils.py` | v1.9 | `get_index_path_from_model`, `load_hubert` | Audited & Synced |
| `infer/lib/audio.py` | v1.8 | `load_audio`, `audio2`, `wav2` (PyAV 11+ & FFmpeg fallback) | Audited & Synced |
| `infer/lib/studio_audio_clean.py` | v1.3 | `clean_vocal_studio`, `studio_vocal_polish` (DSP สตูดิโอ) | Audited & Synced |

## อัปเดตแผนที่ไฟล์รอบตรวจสอบทั้งโปรเจกต์ (20-12-2026 เวลา 06:15 น. — v1.3)
| พาธในโปรเจกต์ | เวอร์ชัน | หน้าที่หลัก | สถานะ |
|---|---:|---|---|
| `infer/modules/uvr5/modules.py` | v1.9 | แยกเสียงร้อง/ดนตรี UVR5 & MDXNet Dereverb | Audited & Synced |
| `tools/rvc_for_realtime.py` | v2.3 | เอนจินแปลงเสียงเรียลไทม์ (Real-Time VC) | Audited & Synced |
| `tools/export_onnx.py` | v2.3 | ส่งออกโมเดล `.pth` (v1/v2) เป็น `.onnx` | Audited & Synced |
| `tools/infer_cli.py` | v1.2 | แปลงเสียงเดี่ยวผ่าน Command Line | Audited & Synced |
| `tools/infer_batch_rvc.py` | v1.2 | แปลงเสียงแบบชุดผ่าน Command Line | Audited & Synced |
| `DiffSinger/autoclean.py` | — | ทำความสะอาดเสียงอัตโนมัติสำหรับ DiffSinger | Audited & Synced |
| `Update_From_Drive.bat` | v1.6.0 | สคริปต์ดึงอัปเดตทุกไฟล์จาก Google Drive (0 dead IDs) | Audited & Synced |

## อัปเดตแผนที่ไฟล์รอบซ่อมระบบฝึกสอน RVC (22-12-2026 เวลา 18:58 น. — v1.4)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการแก้ไขรอบนี้ | สถานะ |
|---|---:|---|---|
| `infer/lib/train/utils.py` | v1.7 | ปรับสเกล WAV PCM (`int16`/`int32`/`uint8`) เป็น `[-1.0, 1.0]` ใน `load_wav_to_torch` | Verified |
| `infer/lib/train/data_utils.py` | v1.5 | ตรวจจับและสร้างไฟล์แคช `.spec.pt` ใหม่อัตโนมัติเมื่อสเกลเกินมาตรฐาน | Verified |
| `infer/modules/train/train.py` | v3.5 | คืนค่า `commons.clip_grad_value_`, ยกเลิก artificial warmup, แก้ `bucket_boundaries`, FP32 mel loss | Verified |
| `infer/modules/train/preprocess.py` | v3.4 | คืนค่า RVC soft peak normalization (`max=0.9, alpha=0.75`) และผ่อนปรนตัวกรองเสียงร้อง | Verified |
| `Program.py` | v5.5 | ป้องกันโปรเซสเทรนซ้อนทับ + ปุ่ม Stop Training + ซิงก์ `config.json` + แก้ log ซ้ำ 2 รอบ | Verified |

## อัปเดตแผนที่ไฟล์รอบซิงก์ต้นฉบับ `All RVC Original Code.md` (22-12-2026 เวลา 19:48 น. — v1.5)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการปรับให้ตรงต้นฉบับ RVC 1:1 | สถานะ |
|---|---:|---|---|
| `infer/modules/train/preprocess.py` | v3.5 | เขียน `float32` WAV แบบ Atomic, ใช้ `load_audio` + `butter(5, 48Hz)` + Slicer `-42dB/1500/400/15/500` | Verified |
| `infer/modules/train/train.py` | v3.6 | ปิด `cudnn.benchmark=False` สำหรับ batch ความยาวแปรผัน + คืนค่า TensorBoard scalar logging | Verified |
| `infer/modules/train/rvc_train_utils.py` | v2.2 | สร้างไฟล์ `logs/mute/0_gt_wavs/mute*.wav` เป็น `float32` สอดคล้องต้นฉบับ | Verified |

## อัปเดตแผนที่ไฟล์รอบตรวจและแก้บั๊กทั้งโปรเจกต์ `WinError 5` & DiffSinger Merge Conflicts (23-12-2026 เวลา 00:43 น. — v1.6)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการแก้ไขรอบนี้ | สถานะ |
|---|---:|---|---|
| `Install-File.bat` | v2.6 | แก้ `[WinError 5] Access is denied` บน `_yaml.cp310-win_amd64.pyd` (ตรวจจับ `runtime\python.exe` ที่เปิดค้าง + ยกเลิก `--ignore-installed` บน `.pyd` + เพิ่ม `runtime\Scripts` เข้า `PATH` + แก้ `<81` และ `&` ใน `echo`) | Verified |
| `Start-The-Program.bat` | v3.2 | ยกเลิก `--ignore-installed` บน `numpy`/`ml_dtypes` ใน quick-repair + ปรับ `httpx>=0.27.0,<0.28.0` & `h11>=0.16.0` | Verified |
| `fix_pip_env.bat` | v1.1 | แก้ Syntax Quote ขาดบรรทัด 66, ลบ `pip install` ว่างบรรทัด 59, แยก `runtime\python.exe` + บันทึก `logs\fix_pip_env.log` | Verified |
| `Install_Environment.bat` / `Install_Missing_Tools.bat` | v1.3 / v1.5 | ปรับ `setuptools>=77.0.3,<81` + `backports.tarfile` + `fairseq` cp310 wheel fallback | Verified |
| `Program.DeltaSynth_Portable_Py310_Runtime_Setup.bat` | v1.1 | ดัก `ImportError` ของ `torch_directml` ตอนตรวจสอบและแก้ไขบรรทัด `\r\r\n` | Verified |
| `requirements.txt` / `requirements_core.txt` / `requirements-amd.txt` / `DiffSinger/requirements.txt` | v2.6 / v1.3 / v2.0 / v2.2 | ปรับ `httpx>=0.27.0,<0.28.0` + `h11>=0.16.0` ขจัดความขัดแย้งกับ `httpcore2` | Verified |
| `infer/modules/train/extract_feature_print.py` / `utils.py` | v3.1 / v3.5 | เพิ่ม DirectML Safe CPU Fallback ในการสกัด HuBERT และอัปเดตคำแนะนำ `setuptools>=77.0.3,<81` | Verified |
| `DiffSinger/modules/pe/__init__.py` | v2.2 | แก้ Git Merge Conflict และรวม `initialize_pe()` รองรับทั้ง 0 และ 1–3 พารามิเตอร์ | Verified |
| `DiffSinger/preprocessing/variance_binarizer.py` | v2.2 | แก้ Git Merge Conflict และกำหนดค่า `utt_lang = _infer_utterance_lang(...)` ป้องกัน `NameError` | Verified |
| `DiffSinger/utils/base_binarizer.py` / `binarizer_utils.py` / `phoneme_utils.py` | v1.1 / v2.1 / v2.2 | แก้ Git Merge Conflict ทั้งหมด และรองรับหน่วยเสียงญี่ปุ่นไร้ prefix (`a` -> `ja/a`) ใน `merged_phoneme_groups` | Verified |
| `DiffSinger/configs/acoustic_thai_finetune.yaml` / `variance_thai_finetune.yaml` | v4.1 | แก้ Git Merge Conflict รวม 48 จุด และเปิด `predict_dur: true` สำหรับ OpenUtau | Verified |
| `DiffSinger/data/Kochujang/config_acoustic.yaml` (+2 ไฟล์สำเนา) | — | แก้ไวยากรณ์ YAML บรรทัด `datasets:` ที่ทำให้ Parser ล้มเหลว | Verified |
| `DiffSinger/Thai_DiffSinger_Colab_Train.ipynb` / `Thai_RVC_WebUI_v1_Full_Colab.ipynb` | v4.2 / — | แก้ Git Merge Conflict JSON ในสมุดโน้ต Colab และอัปเดต `setuptools>=77.0.3,<81` | Verified |
| `DiffSinger/Pack_Voicebank_DragDrop.bat` / `Run_DiffSinger_Train_DragDrop.bat` / `Install-File.bat` / `run_*.bat` | v1.1.0 / v4.1.0 / v1.1 / v1.1–1.2 | ปรับเป็นภาษาอังกฤษ ASCII 100% + escape `&` + เพิ่มระบบ Log มาตรฐาน `AGENTS.md` | Verified |
| `tools/verify_project_health.py` | v1.0 | สคริปต์ตรวจสุขภาพทั้งโปรเจกต์แบบ Read-only (Python AST/Compile, Batch ASCII/BOM, YAML/JSON/Notebook, Core Imports) | Verified |
| `history/23-12-2026_00-53.น.md` | v1.0 | บันทึกประวัติปิดงานรอบแก้ `[WinError 5]` และตรวจสอบทั้งโปรเจกต์ 100% | Active |

## อัปเดตแผนที่ไฟล์รอบเพิ่มการแจ้งเตือนฝึกสอน RVC ออก CMD เต็มระบบ (23-12-2026 เวลา 23:00 น. — v1.7)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการแก้ไขรอบนี้ | สถานะ |
|---|---:|---|---|
| `Program.py` | v5.7 | Dual-Channel CMD + WebUI mirroring ทุกขั้นตอน (`[PREPROCESS]`, `[F0]`, `[HUBERT]`, `[TRAIN]`, `[INDEX]`, `train1key`, `stop_active_training`) พร้อมเวลา/จำนวนไฟล์/ขนาดไฟล์ | Verified |
| `infer/modules/train/train.py` | v3.8 | แนบ idempotent CMD `StreamHandler` + เพิ่มรายละเอียด `mel/disc/gen/kl/lr/avg_mel` ออกทั้ง `train.log` และ CMD | Verified |

## อัปเดตแผนที่ไฟล์รอบแก้ปัญหาดิสก์เต็ม & Atomic Save (26-12-2026 เวลา 14:01 น. — v1.8)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการแก้ไขรอบนี้ | สถานะ |
|---|---:|---|---|
| `infer/lib/train/process_ckpt.py` | v1.7 | เพิ่ม Pre-write Disk Space Guard, ล้าง `*.tmp.pth` ค้าง, Windows retry ลบไฟล์ชั่วคราว และแปลง error เป็น `OSError(ENOSPC)` ภาษาไทย+อังกฤษ | Verified |
| `infer/modules/train/rvc_train_utils.py` | v2.3 | เพิ่ม `cleanup_stale_tmp_pth`, `get_free_disk_mb`, `is_disk_full_error`, Windows retry `os.replace`/`os.remove` และ Pre-write Disk Guard ใน `CheckpointHelper.save_checkpoint` | Verified |
| `infer/modules/train/train.py` | v3.9 | เพิ่ม Startup Disk-Space Pre-Check + ล้าง `*.tmp.pth`, แจ้งเตือน `[DISK-FULL]` ชัดเจน และอัปเดต `best_mel_ema` เฉพาะเมื่อส่งออกโมเดลสำเร็จ | Verified |
| `Program.py` | v5.9 | เพิ่ม Pre-flight Disk-Space Guard & ล้าง `*.tmp.pth` ใน `click_train()` ก่อนเปิด `train.py` และระบุสาเหตุ `[DISK-FULL]` ทันทีเมื่อฝึกสอนล้มเหลว | Verified |

## อัปเดตแผนที่ไฟล์รอบตรวจสอบและแก้ไข `scan_cpu_gpu.py` (27-12-2026 เวลา 06:37 น. — v1.9)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการแก้ไขรอบนี้ | สถานะ |
|---|---:|---|---|
| `scan_cpu_gpu.py` | v1.2 | สแกน CPU, GPU, PCIe Riser, USB 3.0 และ ONNX Runtime — เพิ่ม PowerShell timeout (`20s`), `CREATE_NO_WINDOW`, ป้องกัน `JSONDecodeError`, Null-safe helpers, กรอง `Win32_PnPEntity` ใน PowerShell โดยตรง, รวม 3 CIM queries เป็น 1 รอบ, แจ้งเตือน `[WRN]` เมื่อ CIM ถูกจำกัดสิทธิ์, ดัก `(ImportError, OSError, RuntimeError)` ของ ONNX Runtime, และหัวไฟล์ 6 ช่อง + docstring 2 ภาษา | Verified |

## อัปเดตแผนที่ไฟล์รอบจัดระเบียบระบบ รวมศูนย์ Runtime และหลอมรวม Requirements (27-12-2026 เวลา 07:21 น. — v2.0)
| พาธในโปรเจกต์ | เวอร์ชัน | บทบาทหลักในการแก้ไขรอบนี้ | สถานะ |
|---|---:|---|---|
| `requirements.txt` | v3.2 | ไฟล์ requirements หลักเพียงไฟล์เดียวทั้งโปรเจกต์ (7 หมวด, `numpy==1.26.4`, `omegaconf==2.3.0`, Zero-Conflict) | Verified |
| `runtime/bin/ffmpeg.exe` & `ffprobe.exe` | — | ย้ายจาก Root เข้าสู่ `runtime\bin\` ตามคำสั่งผู้ใช้ (166.95 MB, ทดสอบ `-version` ผ่าน `rc=0`) | Verified |
| `update_runtime.bat` | v1.3 | ตัวจัดการ Python 3.10.11/3.12.8/3.12.10, pip, `requirements.txt`, ONNX Backend และตรวจ `runtime\bin` พร้อม `logs\update_runtime.log` | Verified |
| `Program.py` | v6.1 | เพิ่ม `runtime\bin` เข้า `PATH` และ Windows DLL search directory อัตโนมัติ | Verified |
| `Start-The-Program.bat` / `Install-File.bat` / `Install_Environment.bat` / `Install_Missing_Tools.bat` / `Update_From_Drive.bat` | v3.4 / v2.8 / v1.5 / v1.7 / v1.7.4 | เพิ่ม `runtime\bin` ใน `PATH`, ลบ absolute path เก่า, ชี้ใช้ `requirements.txt` ไฟล์เดียว | Verified |
| `DiffSinger/Install-File.bat` / `Master_Diffsinger_Builder.bat` / `Run_Export_ONNX_Local.bat` / `Start-The-Program.bat` | v1.3 / v1.8 / v1.2 / v1.3 | ลบ hardcoded drive paths, ชี้ใช้ `..\runtime\python.exe` + `..\runtime\bin` + `..\requirements.txt` | Verified |


