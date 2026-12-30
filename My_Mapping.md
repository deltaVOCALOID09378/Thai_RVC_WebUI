# My_Mapping — แผนที่โครงสร้างโปรเจกต์

- **โปรเจกต์:** Thai_RVC_WebUI (My Computer (2)\Thai_RVC_WebUI)
- **อัปเดตล่าสุด:** 20-12-2026 เวลา 05:07 น.
- **อ้างอิงแบบแผนจาก:** AGENTS.md (v6.0), About-Project.md (v7.0), SPARK_THAI_RVC_BLUEPRINT.md (v3.4.0)
- **ไฟล์ในขอบเขตชุดอัปเดต:** 24 ไฟล์ | สแกนครบ 24/24 (100%) | ยกเว้น 6 พื้นที่พิเศษ (ดูหัวข้อ 5)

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
├── utils.py                            # ระบบ Log, Hardware Guard และ Exception Handler (v3.4)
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
├── tools/                              # เครื่องมือเสริม (export_onnx.py, infer_cli.py ฯลฯ)
├── history/                            # บันทึกประวัติการทำงานตามมาตรฐาน save-and-summary
└── runtime/                            # [Read-only] Embedded Python 3.12.10 ห้ามแก้ไข
```

## 2. ทะเบียนไฟล์ (File Registry)
| Path | ประเภท | หน้าที่ | เวอร์ชัน | พึ่งพา (Depends on) | ถูกใช้โดย (Used by) | สถานะ |
|---|---|---|---|---|---|---|
| `About-Project.md` | Markdown | แผนแม่บทและทะเบียนซอร์สโค้ดหลัก | v7.0 | `AGENTS.md` | ทีมพัฒนา / AI Agent | Active |
| `My_Mapping.md` | Markdown | แผนที่ตำแหน่งไฟล์และความครอบคลุม 100% | v1.0 | `About-Project.md` | ทีมพัฒนา / AI Agent | Active |
| `Handoff.md` | Markdown | บันทึกสถานะส่งต่องานล่าสุด | v1.0 | `history/` | ทีมพัฒนา / AI Agent | Active |
| `SPARK_THAI_RVC_BLUEPRINT.md` | Markdown | พิมพ์เขียวสถาปัตยกรรมและซิงค์ | v3.4.0 | `AGENTS.md` | ทีมพัฒนา / AI Agent | Active |
| `.gitignore` | Config | กรองไฟล์ขยะ แคช ไบนารี และความลับ | v2.7.0 | — | Git / GitHub | Active |
| `Start-The-Program.bat` | Batch | ตัวเปิดโปรแกรมหลัก Isolated Runtime | v3.1 | `runtime\python.exe`, `Program.py` | ผู้ใช้งาน | Active |
| `Sync_Project_From_Drive.bat` | Batch | ซิงค์โปรเจกต์จาก `My Computer (2)` | v1.2 | `runtime\python.exe` | ผู้ใช้งาน | Active |
| `Update_From_Drive.bat` | Batch | ดึงอัปเดตไฟล์หลักจาก Google Drive | v1.4.0 | `runtime\python.exe`, Google Drive | ผู้ใช้งาน | Active |
| `run_thai_finetune.bat` | Batch | ตัวเรียกไปป์ไลน์ Fine-Tune ภาษาไทย | v1.1 | `runtime\python.exe`, `run_thai_finetune.py` | ผู้ใช้งาน | Active |
| `run_thai_finetune.py` | Python | ไปป์ไลน์ Preprocess -> Train -> Index | v1.3 | `preprocess.py`, `train.py`, `extract_*` | `run_thai_finetune.bat` | Active |
| `utils.py` | Python | Log, Hardware Guard & Exception Handler | v3.4 | `configs/config.py` | `Program.py`, `infer-web.py` | Active |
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
| `infer/lib/train/process_ckpt.py` | Python | ส่งออกและบีบอัดไฟล์โมเดล `.pth` | v1.5 | `torch` | `train.py`, `Program.py` | Active |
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
| 30-12-2026 | `Export The Project/Thai_RVC_DiffSinger_Pretrained_All.zip.tmp` | ลบออก (ได้รับอนุมัติจากผู้ใช้) | คืนพื้นที่ดิสก์ 3,056.29 MB (~2.98 GiB) จากไฟล์ชั่วคราวค้าง (`ORG-001`) | `HANDOFF.md`, `My_Mapping.md` |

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

## อัปเดตแผนที่ไฟล์รอบตรวจสอบโหมด Standalone (30-12-2026 เวลา 19:31 น. — v1.4)
- **โหมดที่ใช้งานจริง:** Standalone (`Program.py` v5.4 + ชุด 46 ไฟล์จาก `Thai_RVC_WebUI_Complete_Update_46files_MyComputer2.zip` — ไม่มี `staff.py`)
- **ความครอบคลุมการสแกน:** `1,427 / 1,427` ไฟล์ (`797` Scanned + `630` Excluded Binary/Asset Read-only) = **100.0%**

| พาธในโปรเจกต์ | เวอร์ชัน | หน้าที่หลัก | สถานะ |
|---|---:|---|---|
| `About-Project.md` | v8.0 | แผนแม่บท 12 หัวข้อ รายงานผลการวิจัย และมาตรฐานถาวร STD-01..STD-10 | Updated & Verified |
| `Program.py` | v5.8 | WebUI หลักโหมด Standalone (พอร์ต 9378 — รักษาตรรกะเทรนเดิม + `§21` + ขานรับทันที Zero-Silence) | Updated & Verified |
| `infer/modules/session_manager.py` | v1.5 | Session Auto-Save & BackgroundJobManager พร้อม Live CMD Echo ทุกขั้นตอน | Updated & Verified |
| `Start-The-Program.bat` | v3.1 | ตัวเปิด `Program.py` ผ่าน `runtime\python.exe` (ASCII 100%, No BOM) | Preserved & Verified |
| `infer/modules/vc/utils.py` | v2.1 | โหลด HuBERT & ค้นหาดัชนี `.index` เฉพาะใน `assets/indices/` (`AGENTS.md §21`) | Updated & Verified |
| `utils.py` | v3.6 | `PoliteLogger`, Hardware Guard & ค้นหาดัชนี `.index` เฉพาะใน `assets/indices/` (`§21`) | Updated & Verified |
| `scan_cpu_gpu.py` | v1.4 | สแกน CPU/GPU/PCIe/ONNX แบบ Standalone 100% (ไม่ import `Program.py`) | Fixed & Verified |
| `Prepare_Pretrained_Models.py` | v1.2 | จัดเตรียม/ตรวจ/แพ็กโมเดล Pretrain RVC+DiffSinger แบบ Standalone 100% | Fixed & Verified |
| `tools/verify_assistant_and_hub.py` | v1.9 | สคริปต์ตรวจ AST/Config/`§21`/AI Assistant/Standalone Tools (รองรับ Standalone & StaffHub) | Fixed & Verified |
| `.vscode/settings.json` | v1.2 | คอนฟิก VS Code JSONC (เพิ่ม `::1` ใน `NO_PROXY`/`no_proxy` ให้ตรงกับ `launch.json`) | Fixed & Verified |
| `history/30-12-2026_19-39.น.md` | v1.0 | บันทึกประวัติปิดงานและรายงานผลปรับ `§21` + ซิงก์ GitHub | Active |


