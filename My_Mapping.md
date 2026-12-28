# My_Mapping — แผนที่โครงสร้างโปรเจกต์

- **โปรเจกต์:** Thai_RVC_WebUI (My Computer (2)\Thai_RVC_WebUI)
- **อัปเดตล่าสุด:** 28-12-2026 เวลา 14:31 น.
- **อ้างอิงแบบแผนจาก:** AGENTS.md (v6.0 + §21), About-Project.md (v7.1), SPARK_THAI_RVC_BLUEPRINT.md (v3.4.0)
- **ไฟล์ในขอบเขตการสแกน:** 438 ไฟล์หลัก (765 ไฟล์ทั้งระบบรวม Submodule) | สแกนครบ 438/438 (100%) | ยกเว้นพื้นที่พิเศษตามหัวข้อ 5

## 1. โครงสร้างโฟลเดอร์ (Directory Tree)
```text
Thai_RVC_WebUI/                         # [Active Sync] Google Drive > My Computer (2) > Thai_RVC_WebUI
├── AGENTS.md                           # มาตรฐานแม่บทการพัฒนาและตรวจสอบคุณภาพ (v6.0)
├── About-Project.md                    # แผนแม่บทและทะเบียนซอร์สโค้ดหลัก (v7.0)
├── My_Mapping.md                       # แผนที่โครงสร้างโปรเจกต์และทะเบียนไฟล์ (v1.0)
├── Handoff.md                          # บันทึกสถานะส่งต่องานล่าสุด (v1.0)
├── SPARK_THAI_RVC_BLUEPRINT.md         # พิมพ์เขียวสถาปัตยกรรมและแผนผังซิงค์ (v3.4.0)
├── .gitignore                          # กฎกรองไฟล์ขยะ แคช ไบนารี และความลับ (v2.7.0)
├── Start-The-Program.bat               # ตัวเปิดโปรแกรมหลักผ่าน runtime\python.exe (v3.0)
├── Sync_Project_From_Drive.bat         # สคริปต์ซิงค์จาก My Computer (2) (v1.2)
├── Update_From_Drive.bat               # ตัวดึงอัปเดตอัตโนมัติพร้อม AST Check (v1.3.0)
├── run_thai_finetune.bat               # ตัวเรียก Fine-Tune ภาษาไทย (v1.1)
├── run_thai_finetune.py                # ไปป์ไลน์ Fine-Tune ภาษาไทยครบวงจร (v1.3)
├── utils.py                            # ระบบ Log แยก WebUI/CMD, Hardware Guard และ Exception Handler (v3.6)
├── staff.py                            # เซิร์ฟเวอร์หลังบ้าน + Hot-Reload ASGI Host + High-Concurrency Queue (v1.3)
├── Program.py                          # หน้าเว็บ Gradio UI (16 กล่องดำ + oto/.ds/.csv + ONNX 2 โหมด/.emb + Acoustic .ckpt->.pth) (v6.3)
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
│       └── process_ckpt.py             # ส่งออกน้ำหนักโมเดล .pth และแปลง Acoustic Model .ckpt -> .pth (v1.7)
├── tools/                              # เครื่องมือเสริม (export_onnx.py, infer_cli.py ฯลฯ)
├── history/                            # บันทึกประวัติการทำงานตามมาตรฐาน save-and-summary
└── runtime/                            # [Read-only] Embedded Python 3.12.10 ห้ามแก้ไข
```

## 2. ทะเบียนไฟล์ (File Registry)
| Path | ประเภท | หน้าที่ | เวอร์ชัน | พึ่งพา (Depends on) | ถูกใช้โดย (Used by) | สถานะ |
|---|---|---|---|---|---|---|
| `About-Project.md` | Markdown | แผนแม่บทและทะเบียนซอร์สโค้ดหลัก | v7.1 | `AGENTS.md` | ทีมพัฒนา / AI Agent | Active |
| `My_Mapping.md` | Markdown | แผนที่ตำแหน่งไฟล์และความครอบคลุม 100% | v1.8 | `About-Project.md` | ทีมพัฒนา / AI Agent | Active |
| `HANDOFF.md` | Markdown | บันทึกสถานะส่งต่องานล่าสุด | v1.0 | `history/` | ทีมพัฒนา / AI Agent | Active |
| `SPARK_THAI_RVC_BLUEPRINT.md` | Markdown | พิมพ์เขียวสถาปัตยกรรมและซิงค์ | v3.4.0 | `AGENTS.md` | ทีมพัฒนา / AI Agent | Active |
| `.gitignore` | Config | กรองไฟล์ขยะ แคช ไบนารี และความลับ | v2.7.0 | — | Git / GitHub | Active |
| `Start-The-Program.bat` | Batch | ตัวเปิดโปรแกรมหลัก Isolated Runtime (`staff.py` + `Program.py` fallback, `httpx<1.0`) | v3.3 | `runtime\python.exe`, `staff.py`, `Program.py` | ผู้ใช้งาน | Active |
| `Sync_Project_From_Drive.bat` | Batch | ซิงค์โปรเจกต์จาก `My Computer (2)` | v1.2 | `runtime\python.exe` | ผู้ใช้งาน | Active |
| `Update_From_Drive.bat` | Batch | ดึงอัปเดตไฟล์หลักจาก Google Drive | v1.8.0 | `runtime\python.exe`, Google Drive | ผู้ใช้งาน | Active |
| `update_runtime.bat` | Batch | จัดการ Portable Python, Pip และ Multi-GPU Backend (Pure CRLF + ASCII) | v1.4 | `runtime\python.exe`, `requirements.txt` | ผู้ใช้งาน | Active |
| `tools/app.py` | Python | Gradio Live Demo สำหรับ RVC Single Inference (AGENTS.md §21 Prefix Guard) | v2.3 | `configs/config.py`, `infer/modules/vc/modules.py` | ผู้ใช้งาน | Active |
| `.vscode/settings.json` | JSONC | การตั้งค่า VS Code Workspace และตัวแปรแวดล้อม (`index_root=assets/indices`) | v1.1 | `AGENTS.md §21` | VS Code / Antigravity | Active |
| `.vscode/launch.json` | JSONC | การตั้งค่าดีบักโปรแกรม (`index_root=assets/indices`) | v1.2 | `AGENTS.md §21` | VS Code Debugger | Active |
| `run_thai_finetune.bat` | Batch | ตัวเรียกไปป์ไลน์ Fine-Tune ภาษาไทย | v1.1 | `runtime\python.exe`, `run_thai_finetune.py` | ผู้ใช้งาน | Active |
| `run_thai_finetune.py` | Python | ไปป์ไลน์ Preprocess -> Train -> Index | v1.3 | `preprocess.py`, `train.py`, `extract_*` | `run_thai_finetune.bat` | Active |
| `staff.py` | Python | Backend Server, StaffHub & Hot-Reload ASGI Host (Port 9379 DDP Reserve, Fast Port Lock, AI Provider Status) | v1.4 | `Program.py`, `configs/config.py`, `infer/modules/vc/modules.py` | `Start-The-Program.bat`, ผู้ใช้งาน | Active |
| `Program.py` | Python | Gradio WebUI (16 Black Consoles + oto/.ds/.csv + Dual-Mode ONNX/.emb + Acoustic CKPT->PTH + job_mgr Guard) | v6.4 | `staff.py`, `utils.py`, `infer/modules/vc/*`, `infer/modules/onnx/*`, `infer/modules/train/*` | `staff.py`, ผู้ใช้งาน | Active |
| `utils.py` | Python | Log แยก WebUI/CMD (`web_event`), Hardware Guard, AGENTS.md §21 & Exception Handler | v3.6 | `configs/config.py` | `Program.py`, `infer/modules/vc/modules.py` | Active |
| `infer/modules/train/train.py` | Python | ลูปฝึกสอน RVC หลัก + Pretrain Guard | v3.4 | `rvc_train_utils.py`, `infer/lib/train/*` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/rvc_train_utils.py` | Python | Checkpoint, Smart Pretrain & Auto-Rebuild Filelist | v2.1 | `torch` | `train.py` | Active |
| `infer/modules/train/preprocess.py` | Python | แบ่งช่วงและทำความสะอาดเสียง WAV | v3.4 | `scipy`, `librosa`, `infer/lib/audio.py` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract_feature_print.py` | Python | สกัดเวกเตอร์ HuBERT/ContentVec | v3.0 | `fairseq` / `transformers`, `torch` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract/extract_f0_print.py` | Python | สกัด Pitch F0 (PM/Harvest/Dio/RMVPE) | v2.7 | `pyworld`, `parselmouth` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract/extract_f0_rmvpe.py` | Python | สกัด F0 ด้วย RMVPE (CUDA/CPU) | v2.7 | `infer/lib/rmvpe.py`, `torch` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/modules/train/extract/extract_f0_rmvpe_dml.py` | Python | สกัด F0 ด้วย RMVPE (AMD DirectML) | v2.6 | `infer/lib/rmvpe.py`, `torch_directml` | `Program.py`, `run_thai_finetune.py` | Active |
| `infer/lib/train/data_utils.py` | Python | Dataset Loader & Bucket Sampler | v1.4 | `mel_processing.py`, `utils.py` | `train.py` | Active |
| `infer/lib/train/utils.py` | Python | HParams & Training Helpers | v1.6 | `torch`, `json` | `train.py`, `data_utils.py` | Active |
| `infer/lib/train/losses.py` | Python | Generator/Discriminator/KL Losses | v1.4 | `torch` | `train.py` | Active |
| `infer/lib/train/mel_processing.py` | Python | STFT & Mel-Spectrogram Pipeline | v1.4 | `torch`, `librosa` | `train.py`, `data_utils.py` | Active |
| `infer/lib/train/process_ckpt.py` | Python | ส่งออกโมเดล `.pth` และแปลง Acoustic Model `.ckpt` -> `.pth` | v1.7 | `torch` | `train.py`, `Program.py` | Active |
| `infer/modules/vc/modules.py` | Python | คลาส VC + โอนไฟล์ประกอบ `oto.ini`, `.ds`, `.csv` ทันทีแบบ Atomic | v2.3 | `utils.py`, `pipeline.py` | `Program.py`, `staff.py` | Active |
| `infer/modules/onnx/export.py` | Python | ส่งออก RVC ONNX 2 โหมด (Standard และ DiffSinger AI Variance + `.emb` + `dsconfig.yaml`) | v2.6 | `torch`, `numpy`, `models_onnx.py` | `Program.py` | Active |
| `tools/gemini_live_assistant.py` | Python | ตัวเชื่อมต่อผู้ช่วย AI สองเส้นทาง (Gemini Live/Text + OpenRouter Failover Bridge) | v1.1.0 | `google-genai`, `httpx` | `staff.py`, ผู้ใช้งาน | Active |
| `history/28-12-2026_00-05.น.md` | Markdown | บันทึกประวัติปิดงานรอบแก้บั๊ก Gradio Queue/การแจ้งเตือนไม่ตอบสนอง + §21 | v1.0 | — | `HANDOFF.md` | Active |
| `history/28-12-2026_07-10.น.md` | Markdown | บันทึกประวัติปิดงานรอบตรวจสอบทั้งโปรเจกต์ (`check-and-fix-all-bug2` Phase 0–8) | v1.0 | — | `HANDOFF.md` | Active |
| `history/28-12-2026_07-54.น.md` | Markdown | บันทึกประวัติปิดงานรอบอัปเกรดกล่องดำ WebUI 15 จุด แยก CMD และตอบสนอง < 1 วินาที (`Program.py` v6.2) | v1.0 | — | `HANDOFF.md` | Active |
| `history/28-12-2026_09-00.น.md` | Markdown | บันทึกประวัติเพิ่มโอนไฟล์ `oto.ini/.ds/.csv`, ONNX 2 โหมด + `.emb` และแปลง Acoustic `.ckpt` -> `.pth` (`Program.py` v6.3) | v1.0 | — | `HANDOFF.md` | Active |
| `history/28-12-2026_11-45.น.md` | Markdown | บันทึกประวัติปรับสมดุลระบบทั้งโปรเจกต์ (`staff.py` v1.4) และเพิ่ม OpenRouter AI Bridge (`gemini_live_assistant.py` v1.1.0) | v1.0 | — | `HANDOFF.md` | Active |
| `history/28-12-2026_14-31.น.md` | Markdown | บันทึกประวัติจูนระบบขั้นสุดท้าย (`/check-and-fix-all-bug` 446 ไฟล์ 0 Error, `httpx<1.0`, `§21`, `job_mgr` Guard) | v1.0 | — | `HANDOFF.md` | Active |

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
| `runtime/` | Read-only | Embedded Python 3.12.10 — ห้ามแก้ไขตามกฎเหล็ก `AGENTS.md` |
| `.venv/` | External | Virtual Environment ภายนอก — ละเว้นใน `.gitignore` |
| `assets/` | Binary / Model | น้ำหนักโมเดล `.pth`, `.onnx`, `.index` ขนาดใหญ่ (>100MB) |
| `logs/` | Generated | Log และไฟล์ชั่วคราวระหว่างเทรน (`0_gt_wavs`..`3_feature*`, `G_*.pth`, `D_*.pth`) |
| `Output/` | Generated | ไฟล์เสียงผลลัพธ์จากการเรนเดอร์ |
| `AI_Agent_Commands_And_Archive/` | Archive | คลังเก็บสคริปต์และไฟล์สำรองเก่า |

## 6. บันทึกการย้าย เปลี่ยนชื่อ และลบไฟล์ (Relocation Log — ต่อท้ายเท่านั้น)
| วันที่ | Path เดิม | Path ใหม่ / การดำเนินการ | เหตุผล | จุดอ้างอิงที่อัปเดตแล้ว |
|---|---|---|---|---|
| 20-12-2026 | `Google Drive > Thai_RVC_WebUI_v1` (เครื่อง OS เดิม) | `Google Drive > My Computer (2) > Thai_RVC_WebUI` (ย้ายศูนย์กลางซิงค์) | ผู้ใช้เปลี่ยน OS ใหม่และต้องการซิงค์ผ่าน `My Computer (2)` | `Update_From_Drive.bat` (v1.3.0), `Sync_Project_From_Drive.bat` (v1.2), `SPARK_THAI_RVC_BLUEPRINT.md` (v3.4.0), `About-Project.md` (v7.0), `My_Mapping.md` (v1.0) |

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


## อัปเดตสถาปัตยกรรมแยกศูนย์ควบคุมหลังบ้าน (27-12-2026)
- `staff.py` (v1.2) — ศูนย์เปิดเซิร์ฟเวอร์หลังบ้าน (`StaffHub` + `initialized=True`), `SubprocessCoordinator.terminate_all()`, หน้าควบคุม `/staff`, API `/api/staff/*`, DiffSinger AI (`:20320`), และ `index_root=assets/indices` (`AGENTS.md §21`)
- `Program.py` (v6.1) — หน้าเว็บ UI & 3-Slot Ordered Batch Render Queue (`#1 -> #2 -> #3` พร้อมเส้นคั่นและเลือกโมเดลล่วงหน้า), ส่งออก `oto.ini` ทันที, มาตรฐาน FAISS `assets/indices/<model_name>.index`, และ Graceful Save-and-Stop
- `infer/lib/audio.py` (v2.0) — Lazy-load PyAV (`_get_av()`) ป้องกันบล็อกสตาร์ทอัพ/Hot-Reload
- `infer/modules/vc/modules.py` (v2.2) & `infer/modules/vc/utils.py` (v2.0) — `ensure_model_loaded()`, `export_oto_companions()` (`oto.ini` export), และค้นหาดัชนีเฉพาะ `assets/indices/`
- `infer/modules/train/preprocess.py` (v3.4), `train.py` (v3.5), `extract_f0_*.py` (v2.7/v2.8), `extract_feature_print.py` (v3.1), `infer/lib/train/utils.py` (v1.7), `data_utils.py` (v1.5), `process_ckpt.py` (v1.6) — ชุดเทรน RVC มาตรฐาน float32, ป้องกันแคชเก่า (`mtime`), ป้องกัน `int16` ระเบิด, และบันทึกโมเดลเมื่อหยุดกลางคัน
- `tools/verify_project_health.py` (v1.1) — ตัวตรวจสอบสุขภาพโค้ดเบสทั้งระบบ (ข้ามโฟลเดอร์ไบนารี/checkpoint ขนาดใหญ่)
- `DiffSinger/` (Submodule -> `https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger.git` @ `af8dff3`) — หลอมโค้ดโลคอลและ Remote เป็นหนึ่งเดียวพร้อม `.gitignore` ฉบับสมบูรณ์
- `Start-The-Program.bat` (v3.2) — สคริปต์เปิดตัวหลักเรียก `staff.py` บนพอร์ต `9378` (พร้อม fallback `Program.py`)
- `Update_From_Drive.bat` (v1.8.0) — อัปเดตรายการซิงก์ครบชุดรวม `staff.py`, `Program.py`, `Start-The-Program.bat`
