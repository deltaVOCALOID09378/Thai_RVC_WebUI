<!-- ============================================================================

1. Date        : 20/12/2569 BE (20 December 2026 CE)

2. File Name   : About-Project.md

3. Version     : v7.1 (+0.1 per update)

4. Target Path : /About-Project.md (My Computer (2)\Thai_RVC_WebUI\About-Project.md)

5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
   Original by Patiphat Wongyai (Delta)

6. Purpose     : แผนแม่บทและรายชื่อไฟล์ซอร์สโค้ดหลักทั้งหมดของโปรเจกต์ Thai_RVC_WebUI /
   Master project blueprint and active primary source code file registry
   ============================================================================ -->

# ══════════════════════════════════════════════════════════════════

# 📋 About-Project — Thai_RVC_WebUI

# 🎙️ DELTA RVC Studio x DiffSinger 2.5.1 Unified Voice Engine

# ══════════════════════════════════════════════════════════════════

> ### ⚠️ คำสั่งบังคับและกฎเหล็กประจำโปรเจกต์ (Mandatory Directives)
>
> 1. **Preserve Before Replace**: โค้ดเดิมที่ผ่านการทดสอบและทำงานได้ถูกต้องถือเป็น Primary Reference ห้ามรื้อหรือเขียนใหม่ยกชุด ให้ใช้วิธีแก้ไขเฉพาะจุดที่ต้นเหตุ (Surgical Edit)
>
> 2. **Strict Root Hygiene**: โฟลเดอร์ Root (`My Computer (2)\Thai_RVC_WebUI\`) ต้องมีเฉพาะไฟล์ Entry Point หลัก, Batch Launcher และ Config สำคัญเท่านั้น ไฟล์สำรอง/สคริปต์ตรวจสอบต้องอยู่ใน `AI_Agent_Commands_And_Archive/` และไฟล์ขยะทั้งหมดต้องถูกกรองด้วย `.gitignore` (v2.7.0)
>
> 3. **Isolated Python Runtime**: การรันสคริปต์ ML, Feature Extraction, Binarize, Training และ WebUI ต้องใช้ `runtime\python.exe` เป็นหลักเสมอ และห้ามแก้ไขไฟล์ใดๆ ภายใน `runtime/`
>
> 4. **Resource & VRAM Safety**: เคลียร์แคช VRAM/RAM ทุกครั้งหลังเสร็จสิ้นกระบวนการ Inference หรือ Training ด้วย `clear_vram_safe()` ป้องกัน Out-of-Memory (OOM)
>
> 5. **Multi-Model Safe Guarding**: ห้ามฮาร์ดโค้ด Path ตัวอักษรไดรฟ์ ให้ใช้ไดนามิกพาท (`PROJECT_ROOT`, `now_dir`) และส่งผ่านชื่อโมเดล (`sid`) เข้าฟังก์ชัน Inference ทุกครั้งเพื่อป้องกันโมเดลสูญหาย
>
> 6. **Autonomous Verification**: ทุกการแก้ไขต้องพิสูจน์ด้วยการตรวจสอบไวยากรณ์ (`ast.parse`, `py_compile`) และการทดสอบจริงก่อนส่งมอบ ห้ามสรุปผลจากการอ่านโค้ดเพียงอย่างเดียว
>
> 7. **Zero Known Defects**: มุ่งสู่ความสมบูรณ์แบบสูงสุด ทุกปุ่ม ทุกแท็บ และทุกฟังก์ชันต้องประสานงานร่วมกันได้อย่างราบรื่น ไร้บั๊กและไร้การแจ้งเตือนที่จุกจิกเกินจำเป็น

## §0 — สถานะเบื้องต้น (Initial Status)

| ข้อมูลหลัก (Key) | รายละเอียด (Specification) | 
| ----- | ----- | 
| **ชื่อโปรเจกต์ (Project Name)** | Thai_RVC_WebUI (DELTA RVC Studio x DiffSinger Unified Engine) | 
| **เวอร์ชันปัจจุบัน (Current Version)** | v7.1 / Release v2.6.0 (My Computer (2) Unified Sync & Zero-Defect Training Edition) | 
| **วันที่อัปเดตล่าสุด (Last Updated)** | 20 ธันวาคม 2569 (20 December 2026) | 
| **โฟลเดอร์ซิงค์หลัก (Active Drive Sync)** | Google Drive > `My Computer (2)` > `Thai_RVC_WebUI` | 
| **ระบบปฏิบัติการเป้าหมาย (Target OS)** | Windows 10 / 11 (64-bit) | 
| **สภาพแวดล้อมรันไทม์ (Runtime)** | Embedded Python 3.12.10 (`runtime\python.exe`) — Protected Directory | 
| **สแต็กเทคโนโลยี (Tech Stack)** | PyTorch (CUDA / DirectML / IPEX / CPU), Fairseq, Gradio, FAISS, Librosa, SoundFile, ONNX Runtime | 
| **พอร์ตบริการเริ่มต้น (Dedicated Ports)** | **Thai RVC Server = `09378` (`9378`)** และ **Thai DiffSinger Server = `20320`** (DDP `9379`) | 
| **สถานะการทำงาน (Operational Status)** | 🟢 พร้อมใช้งานเต็มรูปแบบ (ไฟล์หลัก 19 ชิ้น + เอกสารควบคุม + `.gitignore` อัปเดตตรงกันบน `My Computer (2)`) | 

## §1 — ประเภทของโปรแกรม (Program Type)

โปรแกรมประเภท **Unified AI Voice Conversion & Vocal Synthesis Studio (Desktop WebUI)** ที่รวม 2 เอนจินเสียงระดับโลกเข้าไว้ด้วยกันในหน้าต่างเดียว:

1. **RVC (Retrieval-based Voice Conversion) v1/v2**: ระบบแปลงเนื้อเสียงจากเสียงต้นฉบับไปสู่เสียงเป้าหมายด้วยความแม่นยำสูง รองรับอัลกอริทึม Pitch หลากหลาย (RMVPE, PM, Harvest, Dio, Crepe) และระบบเทรนที่รองรับทั้ง CUDA, AMD DirectML และ CPU

2. **DiffSinger (Diffusion Song Synthesizer) 2.5.1**: ระบบฝึกสอนและสร้างโมเดลขับร้องด้วย AI สังเคราะห์เนื้อเสียงและพิตช์ตามโน้ตเพลง เชื่อมต่อกับ OpenUtau

3. **UVR5 Audio Separator**: ระบบแยกเสียงร้อง (Vocal) และดนตรี (Instrumental) อัตโนมัติ

4. **OpenUtau Voicebank & Phonemizer Studio**: เครื่องมือแพ็กเกจ Voicebank และคำนวณการจัดระเบียบสระ/พยัญชนะภาษาไทยตามมาตรฐานเสียง DELTA SYNTH

## §2 — ที่มาและความสำคัญ (Origin & Context)

โปรเจกต์นี้ได้รับการพัฒนาขึ้นโดย **DELTA SYNTH (Patiphat Wongyai)** เพื่อตอบโจทย์การทำ AI Vocaloid, Utau, และ Voice Conversion ภาษาไทยอย่างสมบูรณ์แบบ โดยแก้ปัญหาที่พบในเวอร์ชันดั้งเดิม:

* รวบรวมเวิร์กโฟลว์ที่กระจัดกระจาย (การแยกเสียง, การแปลงเสียง, การตัดคำ, การสร้างไฟล์ `.index`, การฝึกสอน DiffSinger) มารวมอยู่ใน WebUI เดียว

* แก้ไขปัญหา Path ภาษาไทย, Pretrained v1/v2 Shape Mismatch, และบั๊กการรันบน Windows

* รองรับการ Resume การเรนเดอร์เสียงแบบชุด (Smart Batch Resume) และระบบดึงอัปเดตจาก Google Drive (`My Computer (2)`) อัตโนมัติ

## §3 — ส่วนประกอบและรายชื่อซอร์สโค้ดหลัก (Active Primary Source Code Tree)

```text
Thai_RVC_WebUI/   [Google Drive Active Sync: My Computer (2)\Thai_RVC_WebUI\]
├── AGENTS.md                        # [v6.0] มาตรฐานแม่บทการพัฒนาและตรวจสอบคุณภาพ DELTA SYNTH
├── About-Project.md                 # [v7.1] แผนแม่บทและรายชื่อซอร์สโค้ดหลักทั้งหมด (ไฟล์นี้)
├── My_Mapping.md                    # [v1.0] แผนที่โครงสร้างไฟล์และทะเบียนความครอบคลุม 100%
├── Handoff.md                       # [v1.0] บันทึกสถานะส่งต่องานและงานคงค้างล่าสุด
├── SPARK_THAI_RVC_BLUEPRINT.md      # [v3.4.0] พิมพ์เขียวสถาปัตยกรรมและแผนผังการซิงค์ My Computer (2)
├── .gitignore                       # [v2.7.0] กฎกรองไฟล์ขยะ แคช ไบนารี และไฟล์ชั่วคราวทั้งหมด
├── Program.py                       # [Core WebUI] ศูนย์กลาง WebUI หลักของระบบ DELTA SYNTH (Port 9378)
├── infer-web.py                     # [Production Entry] ทางเลือกสำหรับ WebUI มาตรฐาน RVC
├── realtime_gui.py                  # [GUI] หน้าต่างแปลงเสียงแบบเรียลไทม์
├── utils.py                         # [v3.4] ระบบจัดการ Log, Hardware Guard, และ Exception Handler กลาง
├── run_thai_finetune.py             # [v1.3] ไปป์ไลน์ Fine-Tune ภาษาไทยแบบครบวงจร (Preprocess -> Train -> Index)
├── Start-The-Program.bat            # [v3.0] ตัวเรียกเปิดโปรแกรมหลัก (runtime\python.exe, Isolated Env)
├── run_thai_finetune.bat            # [v1.1] ตัวเรียกไปป์ไลน์ Fine-Tune ภาษาไทย (100% ASCII, CRLF)
├── Sync_Project_From_Drive.bat      # [v1.2] สคริปต์ซิงค์โปรเจกต์จาก My Computer (2)\Thai_RVC_WebUI
├── Update_From_Drive.bat            # [v1.4.0] สคริปต์ดึงไฟล์อัปเดตทั้ง 21 ไฟล์หลักจาก My Computer (2) อัตโนมัติ
├── requirements_core.txt            # รายการแพ็กเกจ Python หลัก
├── requirements-amd.txt             # รายการแพ็กเกจสำหรับ AMD DirectML
├── configs/                         # การตั้งค่าโมเดล ฮาร์ดแวร์ และ YAML สำหรับ RVC & DiffSinger
├── infer/                           # โมดูลการอนุมานและการฝึกสอน RVC (Primary Core)
│   ├── modules/
│   │   ├── vc/modules.py            # คอร์เอนจิน RVC Inference (get_vc, vc_single, vc_multi)
│   │   ├── uvr5/                    # คอร์เอนจิน UVR5 Separation (AudioPre, AudioPreDeEcho)
│   │   └── train/                   # โมดูลฝึกสอน RVC (Audited Zero-Defect Pipeline)
│   │       ├── train.py             # [v3.3] ลูปฝึกสอนหลัก + Pretrained v1/v2 Guard + Graceful Resume
│   │       ├── rvc_train_utils.py   # [v2.1] ตัวจัดการ Checkpoint, Smart Pretrain Loader, Safe State Dict
│   │       ├── preprocess.py        # [v3.3] ตัดแบ่งและทำความสะอาดไฟล์เสียง Dataset (Anti-Junk Guard)
│   │       ├── extract_feature_print.py  # [v3.0] สกัดฟีเจอร์ HuBERT/ContentVec (v1 256 / v2 768)
│   │       └── extract/
│   │           ├── extract_f0_print.py      # [v2.7] สกัดค่า Pitch F0 (PM/Harvest/Dio/RMVPE)
│   │           ├── extract_f0_rmvpe.py      # [v2.7] สกัดค่า F0 ด้วย RMVPE (CUDA/CPU)
│   │           └── extract_f0_rmvpe_dml.py  # [v2.6] สกัดค่า F0 ด้วย RMVPE สำหรับ AMD DirectML
│   └── lib/
│       ├── uvr5_pack/               # โครงข่ายประสาทเทียม UVR5 (lib_v5/nets)
│       └── train/                   # ไลบรารีคอร์ฝึกสอน RVC (Audited Zero-Defect Lib)
│           ├── data_utils.py        # [v1.4] Dataset Loader & Distributed Bucket Sampler
│           ├── utils.py             # [v1.6] HParams, Checkpoint & Training Helpers
│           ├── losses.py            # [v1.4] Feature, Generator, Discriminator & KL Losses
│           ├── mel_processing.py    # [v1.4] STFT & Mel-Spectrogram Pipeline
│           └── process_ckpt.py      # [v1.5] ส่งออกและบีบอัดไฟล์น้ำหนักโมเดล .pth
├── tools/                           # เครื่องมือเสริม (export_onnx.py, infer_cli.py, pymss_webui.py ฯลฯ)
├── DiffSinger_Training/             # คอร์โฟลเดอร์ DiffSinger (data, checkpoints, scripts)
├── assets/                          # คลังโมเดล (weights, indices, uvr5_weights, pretrained_v2) [Ignored in Git]
├── Output/                          # โฟลเดอร์ปลายทางสำหรับผลลัพธ์การเรนเดอร์ทั้งหมด [Ignored in Git]
├── history/                         # บันทึกประวัติการพัฒนาตามมาตรฐาน save-and-summary [Ignored in Git]
├── runtime/                         # Python 3.12.10 Isolated Environment [Protected & Ignored in Git]
└── AI_Agent_Commands_And_Archive/   # คลังจัดเก็บสคริปต์และไฟล์สำรอง [Ignored in Git]


```

## §4 — รูปแบบการทำงานและกลไกการประสานงาน (Workflow & Coordination Mechanisms)

ทุกโมดูลในระบบสามารถประสานงานร่วมกันแบบ **Closed-Loop AI Vocal Production Pipeline** ดังนี้:

```mermaid
flowchart TD
    A["เพลงต้นฉบับ (Original Song Audio)"] --> B["🎛️ แท็บ UVR5 Separation"]
    B -->|"แยกดนตรี (Instrumental)"| C["ไฟล์ดนตรีสำหรับมิกซ์เสียง"]
    B -->|"แยกเสียงร้องเดี่ยว (Isolated Vocal)"| D["🎙️ แท็บ RVC Inference (Single / Batch)"]

    E["คลังโมเดลภายนอก (Raw Model Files)"] --> F["📦 แท็บ Smart Model Router"]
    F -->|"RVC .pth & .index"| G["assets/weights & assets/indices"]
    F -->|"DiffSinger Checkpoints"| H["DiffSinger_Training/checkpoints"]

    G --> D
    D -->|"เรนเดอร์เสียงใหม่ (Converted Vocals)"| I["โฟลเดอร์ Output/"]

    J["ชุดเสียงฝึกสอน (Dataset WAVs)"] --> K["⚙️ Preprocess -> F0 -> HuBERT Feature"]
    K -->|"train.py + rvc_train_utils.py"| L["โมเดล RVC .pth + FAISS .index"]
    L --> G

    M["เนื้อเพลงภาษาไทย + โน้ต (Lyrics & Notes)"] --> N["🇹🇭 OpenUtau Thai Phonemizer Studio"]
    N -->|"Phoneme Seq & Durations"| O["🎶 DiffSinger Studio & Pipeline"]
    H --> O
    O -->|"Binarization & Train"| P["ส่งออกโมเดล .onnx (ONNX Voicebank)"]

    P --> Q["🎤 OpenUtau Voicebank Studio"]
    I --> Q
    Q -->|"แพ็กเกจอัตโนมัติ"| R["ไฟล์ติดตั้งสำเร็จรูป (.zip Voicebank สำหรับ OpenUtau)"]


```

### การประสานงานระหว่างกลไกหลัก:

1. **Drive Coordination (`My Computer (2)`)**: ใช้ `Update_From_Drive.bat` (v1.3.0) หรือ `Sync_Project_From_Drive.bat` (v1.2) เพื่อดึงไฟล์ซอร์สโค้ดหลักทั้ง 19 ไฟล์จาก `My Computer (2)\Thai_RVC_WebUI` ลงเครื่องพร้อมสำรองไฟล์เดิมอัตโนมัติใน `_drive_update_backups/`

2. **Training Pipeline (Anti-Phantom Indexing)**: บังคับลำดับ `1. preprocess.py -> 2. extract_f0_*.py -> 3. extract_feature_print.py -> 4. train.py -> 5. train_index` พร้อมตรวจสอบความตรงกันของเวอร์ชันโมเดล v1 (256-dim) / v2 (768-dim) อัตโนมัติ

3. **Model Router ➔ RVC Inference**: จัดส่งไฟล์ `.pth` และ `.index` เข้าสู่ตำแหน่งมาตรฐาน และสั่งรีเฟรช Dropdown ในแท็บ Inference ได้ทันที

4. **UVR5 ➔ RVC Single / Batch Render**: เสียงร้องที่แยกออกมาจะถูกส่งต่อเข้าแท็บ Inference ได้โดยตรง

5. **Auto-Load & Memory Sentinel**: โหลดโมเดลเข้า VRAM แบบ On-Demand และเคลียร์หน่วยความจำหลังทำงานเสร็จทุกครั้ง

## §5 — แผนการทำงานและสถานะการพัฒนา (Development Plan & Milestones)

| รหัส | รายการงาน (Task / Milestone) | สถานะ (Status) | รายละเอียดผลลัพธ์ | 
| ----- | ----- | ----- | ----- | 
| **M1** | บูรณาการ RVC WebUI เข้ากับธีม DELTA SYNTH | ✅ สำเร็จแล้ว | ออกแบบโทนสี #CC2200, ฟอนต์ Leelawadee UI, สองภาษา TH/EN | 
| **M2** | Smart Model Router (Auto-Detect v1/v2/DS) | ✅ สำเร็จแล้ว | แยกโฟลเดอร์โมเดลอัตโนมัติ ไม่ต้องคัดลอกไฟล์ด้วยมือ | 
| **M3** | แก้ปัญหา UVR5 Import Failure (`vr_network`) | ✅ สำเร็จแล้ว | ซ่อมแซม `preprocess.py` นำเข้าโมดูล `uvr5_pack` ถูกต้อง | 
| **M4** | ซ่อมแซมระบบเรนเดอร์ RVC Single & Batch | ✅ สำเร็จแล้ว | เพิ่มพารามิเตอร์ `sid0`, Auto-Model Loading, แก้บั๊ก 400% Progress | 
| **M5** | ระบบป้องกันไฟล์ขยะของ Windows Sentinel | ✅ สำเร็จแล้ว | กรองไฟล์ `desktop.ini`, `thumbs.db` ไม่ให้รบกวน Dataset | 
| **M6** | DiffSinger 1-Click Pipeline Automation | ✅ สำเร็จแล้ว | รวม Binarize ➔ Train ➔ Export ONNX เป็นกระบวนการเดียว | 
| **M7** | Thai Phonemizer Studio & Pitch Tuning | ✅ สำเร็จแล้ว | จำลองหน่วยเสียง CCV/VC/Vibrato ตามกฎสรีระภาษาไทย | 
| **M8** | Gemini Evolution Consolidation & Root Hygiene Cleanup | ✅ สำเร็จแล้ว | แก้ไข `infer-web.py`, บูรณาการสคริปต์ซิงก์ GitHub, ล้างขยะ 4,644 ไฟล์ | 
| **M9** | Dual-Server Separation (09378 & 20320) & Studio Audio Engine v2.6.0 | ✅ สำเร็จแล้ว | แยกพอร์ต RVC (`09378`) และ DiffSinger (`20320`), ปรับสมดุลเสียงร้องระดับสตูดิโอ | 
| **M10** | Full 19-File Zero-Defect Audit, `My Computer (2)` Sync & `.gitignore` v2.7.0 | ✅ สำเร็จแล้ว | ตรวจสอบและแก้ไขบั๊กไฟล์ระบบเทรน 12 ไฟล์ + ไฟล์ Root 7 ไฟล์ครบชุด, ย้ายศูนย์กลางซิงค์ไป `My Computer (2)\Thai_RVC_WebUI`, อัปเดต `About-Project.md` (v6.8) และ `.gitignore` (v2.7.0) | 
| **R1** | เพิ่มตัวเลือก Real-time Preview สำหรับ F0 Method | ⏳ Roadmap ถัดไป | ฟังเปรียบเทียบเสียงผลลัพธ์ของ RMVPE vs Harvest ก่อนเรนเดอร์จริง | 
| **R2** | Standalone Batch Audio Converter Daemon | ⏳ Roadmap ถัดไป | รองรับการเรนเดอร์ใน Background ผ่าน REST API | 

## §6 — ข้อบังคับการปรับปรุงโค้ด (Optimization & Maintenance Protocol)

ทุกครั้งที่มีการแก้ไข ให้ปฏิบัติตามมาตรฐานกลาง 4 ขั้นตอน:

1. **ANALYZE**: ตรวจสอบ Log, ค่าตัวแปร, การเชื่อมโยง Function Signature และ Exception จริง

2. **PLAN**: ใช้แนวทาง Smallest Safe Change ไม่แก้ไขส่วนที่ทำงานดีอยู่แล้ว

3. **EXECUTE**: แก้ที่ Root Cause ไม่เขียน Patch ซ้อน Patch และรักษาโครงสร้างเดิม

4. **VERIFY**: รันตรวจสอบจริงผ่าน `runtime\python.exe` (`ast.parse`, `py_compile`) ทั้งกรณีปกติและกรณีผิดพลาด

## §7 — ตารางรายชื่อซอร์สโค้ดหลักและไฟล์วิกฤต (Primary Source Code & Critical Files Registry)

### 7.1 ไฟล์ควบคุมหลักและตัวเรียกใช้งาน (Root Entry Points, Launchers & Docs)

| ไฟล์ (File Path) | เวอร์ชัน | ระดับความสำคัญ | หน้าที่และข้อควรระวัง | 
| ----- | ----- | ----- | ----- | 
| `Program.py` | v2.6.0 | 🔴 วิกฤตสูงสุด | ไฟล์หลักของ WebUI ควบคุม UI Layout, Gradio Events, และ Wrappers ห้ามลบแท็บเดิม | 
| `infer-web.py` | v2.6.0 | 🔴 วิกฤตสูงสุด | ไฟล์ WebUI ทางเลือก RVC ควบคุมการอนุมาน การฝึก และ UVR5 | 
| `Start-The-Program.bat` | v3.0 | 🔴 วิกฤตสูงสุด | ตัวเรียกโปรแกรมหลักผ่าน `runtime\python.exe` พร้อมแยกสภาพแวดล้อม (`PYTHONNOUSERSITE=1`) | 
| `utils.py` | v3.4 | 🔴 วิกฤต | ระบบจัดการ Log, Hardware Detection, และ Global Diagnostic Exception Handler | 
| `run_thai_finetune.py` | v1.3 | 🔴 วิกฤต | ไปป์ไลน์ Fine-Tune ภาษาไทยแบบอัตโนมัติตั้งแต่เตรียมข้อมูลจนถึงสร้าง `.index` | 
| `run_thai_finetune.bat` | v1.1 | 🟡 สำคัญมาก | สคริปต์รัน `run_thai_finetune.py` ด้วย `runtime\python.exe` (100% ASCII, CRLF) | 
| `Update_From_Drive.bat` | v1.4.0 | 🟡 สำคัญมาก | ดึงไฟล์อัปเดตครบทุกไฟล์หลักรวม About-Project.md และ .gitignoreจาก `My Computer (2)\Thai_RVC_WebUI` พร้อมสำรองอัตโนมัติ | 
| `Sync_Project_From_Drive.bat` | v1.2 | 🟡 สำคัญมาก | ซิงค์โครงสร้างโปรเจกต์จาก `My Computer (2)\Thai_RVC_WebUI` ลงเครื่อง | 
| `SPARK_THAI_RVC_BLUEPRINT.md` | v3.4.0 | 🟡 สำคัญมาก | เอกสารพิมพ์เขียวสถาปัตยกรรมและแผนผังไฟล์สำหรับ AI Agent และนักพัฒนา | 
| `AGENTS.md` | v6.0 | 🟡 สำคัญมาก | มาตรฐานแม่บทการเขียนโค้ด การตรวจสอบ และการส่งมอบงาน DELTA SYNTH | 
| `About-Project.md` | v7.1 | 🟡 สำคัญมาก | แผนแม่บทและทะเบียนรายชื่อซอร์สโค้ดหลักทั้งหมดของโปรเจกต์ |
| `My_Mapping.md` | v1.0 | 🟡 สำคัญมาก | แผนที่ตำแหน่งไฟล์ ทะเบียนความครอบคลุม 100% และ Relocation Log |
| `Handoff.md` | v1.0 | 🟡 สำคัญมาก | บันทึกสถานะส่งต่องานล่าสุด ข้อควรระวัง และแผนงานถัดไป | 
| `.gitignore` | v2.7.0 | 🟡 สำคัญมาก | รายชื่อไฟล์ขยะ แคช ไบนารี และไฟล์ชั่วคราวที่ต้องละเว้นจาก Git | 

### 7.2 ไฟล์คอร์ระบบฝึกสอนและประมวลผลเสียง (Audited RVC Training & Inference Core — 12 ไฟล์หลัก)

| ไฟล์ (File Path) | เวอร์ชัน | ระดับความสำคัญ | หน้าที่และข้อควรระวัง | 
| ----- | ----- | ----- | ----- | 
| `infer/modules/train/train.py` | v3.3 | 🔴 วิกฤตสูงสุด | ลูปฝึกสอนหลัก (Generator/Discriminator), ป้องกัน v1/v2 Pretrain Shape Mismatch และ Checkpoint Resume | 
| `infer/modules/train/rvc_train_utils.py` | v2.1 | 🔴 วิกฤตสูงสุด | ระบบค้นหา Checkpoint ล่าสุดและโหลด Pretrained Weights แบบปลอดภัย | 
| `infer/modules/train/preprocess.py` | v3.3 | 🔴 วิกฤตสูงสุด | แบ่งช่วงและปรับระดับเสียง Dataset WAV พร้อมกรองไฟล์ขยะ | 
| `infer/modules/train/extract_feature_print.py` | v3.0 | 🔴 วิกฤตสูงสุด | สกัดเวกเตอร์เสียง HuBERT / ContentVec (256-dim สำหรับ v1 / 768-dim สำหรับ v2) | 
| `infer/modules/train/extract/extract_f0_print.py` | v2.7 | 🔴 วิกฤต | สกัดเส้น Pitch F0 แบบ Multi-Method (PM, Harvest, Dio, RMVPE) | 
| `infer/modules/train/extract/extract_f0_rmvpe.py` | v2.7 | 🔴 วิกฤต | สกัดค่า F0 ด้วย RMVPE บน CUDA / CPU | 
| `infer/modules/train/extract/extract_f0_rmvpe_dml.py` | v2.6 | 🔴 วิกฤต | สกัดค่า F0 ด้วย RMVPE สำหรับการ์ดจอ AMD DirectML (`torch-directml`) | 
| `infer/lib/train/data_utils.py` | v1.4 | 🔴 วิกฤต | Dataset Loader, TextAudioLoader และ DistributedBucketSampler | 
| `infer/lib/train/utils.py` | v1.6 | 🔴 วิกฤต | ตัวช่วยจัดการ HParams, Audio I/O และ Checkpoint ฝั่งไลบรารี | 
| `infer/lib/train/losses.py` | v1.4 | 🟡 สำคัญมาก | ฟังก์ชันคำนวณ Loss (Feature, Discriminator, Generator, KL Divergence) | 
| `infer/lib/train/mel_processing.py` | v1.4 | 🟡 สำคัญมาก | การคำนวณ STFT และ Mel-Spectrogram มาตรฐาน RVC | 
| `infer/lib/train/process_ckpt.py` | v1.5 | 🟡 สำคัญมาก | ส่งออกและบันทึกน้ำหนักโมเดล `.pth` สำหรับนำไปใช้งาน Inference | 
| `infer/modules/vc/modules.py` | Core | 🔴 วิกฤตสูงสุด | คอร์เอนจิน RVC Inference ควบคุมการโหลดโมเดลและการแปลงเสียง | 
| `infer/modules/uvr5/preprocess.py` | Core | 🔴 วิกฤตสูงสุด | คลาสแยกเสียงร้อง/ดนตรี UVR5 เชื่อมต่อกับ `infer.lib.uvr5_pack.lib_v5` | 
| `configs/config.py` | Core | 🔴 วิกฤต | ตรวจจับอุปกรณ์ฮาร์ดแวร์ (CUDA / DirectML / CPU) และตั้งค่า Path สภาพแวดล้อม | 

## §8 — มาตรฐานส่วนต่อประสานผู้ใช้ (UI Standard)

โปรเจกต์นี้ใช้มาตรฐาน **DELTA SYNTH UI Standard**:

* **แบบอักษร (Typography)**: `Leelawadee UI`, `Segoe UI`, `Tahoma`, sans-serif

* **โทนสีหลัก (Color Palette)**:

  * DELTA Red (Accent): `#CC2200`

  * DELTA Dark Background: `#1A1A1A`

  * High Contrast White Text: `#F0F0F0`

  * Button Hover: `#FF4422`

  * Button Pressed: `#991100`

* **ป้ายกำกับ (Bilingual Labels)**: แสดงผลสองภาษา `ภาษาไทย (English)` ในทุกองค์ประกอบ

* **กล่องข้อความสถานะ (Status Box)**: แสดงเส้นคั่น `====================================================================`, เวลาเริ่มต้น, เวลาสิ้นสุด และระยะเวลาที่ใช้ (⏱️ MM:SS)

## §9 — ประวัติการปรับปรุง (Work History)

| เวอร์ชัน (Ver.) | วันที่ (Date) | ผู้รับผิดชอบ (By) | รายละเอียดการปรับปรุง (Changelog) | 
| ----- | ----- | ----- | ----- | 
| **v5.0** | 10-10-2026 | DELTA SYNTH | รวม RVC v2 เข้ากับ DiffSinger 2.5.1 เริ่มต้นระบบ Unified WebUI | 
| **v5.4** | 19-10-2026 | DELTA SYNTH | เพิ่ม Smart Model Router และ Thai Phonemizer Studio | 
| **v6.0** | 22-10-2026 | DELTA SYNTH | เพิ่มระบบ Safe Process Tracking และ Windows Junk Sentinel | 
| **v6.1** | 25-10-2026 | DELTA SYNTH | ซ่อมแซม One-Click Pipeline, เพิ่ม Adaptive FAISS Guard | 
| **v6.2** | 26-10-2026 | DELTA SYNTH & AI | **[Zero-Defect Recovery]** ซ่อมแซม UVR5 Import Failure, เพิ่ม `sid0`, แก้ไข `batch_render_tracker` และกำจัดบั๊ก Progress Yield ซ้ำซ้อน | 
| **v6.3** | 02-11-2026 | DELTA SYNTH & All Code Agentic AI | **[Evolution Consolidation & Workspace Hygiene]** แก้ไข SyntaxError `infer-web.py`, ยกระดับ `Sync_And_Push_GitHub.bat`, ล้างไฟล์ขยะ 4,644 ไฟล์ | 
| **v6.4** | 02-11-2026 | DELTA SYNTH & gemini-memory-coordinator | **[Knowledge Graph & Multi-App Coordination]** เชื่อมโยง Knowledge Graph เข้ากับคลังเสียง Google Drive และจัดทำ `PROJECT_CONTEXT.md` | 
| **v6.5** | 03-11-2026 | DELTA SYNTH & Gemini Spark | **[Gemini Spark Blueprint Integration]** บูรณาการ `SPARK_THAI_RVC_BLUEPRINT.md` สู่ Root Directory | 
| **v6.6 (v2.6.0)** | 13-11-2026 | DELTA SYNTH & All Agentic AI | **[Dual-Server 09378/20320 & Studio Vocal Mastering]** แยกเซิร์ฟเวอร์ RVC (`09378`) และ DiffSinger (`20320`), เพิ่มระบบ Log แบบ 2 รูปแบบ และปรับสมดุลเสียงร้องระดับสตูดิโอ | 
| **v6.8** | 20-12-2026 | DELTA SYNTH & All Code Agentic AI | **[My Computer (2) Migration, 19-File Audit & Git Hygiene v2.7.0]** ตรวจสอบและแก้ไขบั๊กไฟล์ระบบเทรน 12 ไฟล์ + ไฟล์ควบคุม Root 7 ไฟล์ครบชุด (แก้ Pretrain v1/v2 Shape Mismatch, 0 bare `except:`, UTF-8 without BOM), ย้ายศูนย์กลางซิงค์ Google Drive ไปยัง `My Computer (2)\Thai_RVC_WebUI`, อัปเดตทะเบียนซอร์สโค้ดหลักใน `About-Project.md` (v6.8) และอัปเดต `.gitignore` (v2.7.0) ให้ครอบคลุมไฟล์ขยะทั้งหมด | 
| **v6.9** | 20-12-2026 | DELTA SYNTH & All Code Agentic AI | **[Full 21-File Cross-Audit & Canvas Markdown Fix]** แก้ไขรูปแบบ Markdown/Mermaid/Checkbox ที่ถูก escape ใน `About-Project.md`, อัปเดต `Update_From_Drive.bat` (v1.3.0) ให้ครอบคลุม `About-Project.md`, `.gitignore`, `SPARK_THAI_RVC_BLUEPRINT.md` และ `tools/` บน `My Computer (2)` พร้อมตรวจสอบ 0 บั๊ก 0 คำเตือนครบทั้ง 21 ไฟล์ | 
| **v7.1** | 20-12-2026 | DELTA SYNTH & All Code Agentic AI | **[Full-Coverage Audit v2, My_Mapping.md, Handoff.md & 24-File Complete Pack]** ตรวจสแกนครบ 100% ตามมาตรฐาน check-and-fix-all-bug2, สร้าง `My_Mapping.md` (v1.0) และ `Handoff.md` (v1.0), แก้ไขรูปแบบ Markdown/Mermaid/Checkbox ใน `About-Project.md`, แพ็กเกจอัปเดตครบชุด 24 ไฟล์ และรวมความจำระยะยาว (Memory Consolidation) |

## §10 — รายการตรวจสอบความสมบูรณ์ก่อนส่งมอบ (Verification Checklist)

- [x] ตรวจสอบไฟล์ระบบเทรน 12 ไฟล์ (`infer/modules/train/*`, `infer/lib/train/*`) ผ่าน `ast.parse` และ `py_compile` (0 errors, 0 bare `except:`)

- [x] ตรวจสอบไฟล์ควบคุม Root 7 ไฟล์ (`Start-The-Program.bat`, `Sync_Project_From_Drive.bat`, `Update_From_Drive.bat`, `run_thai_finetune.bat`, `run_thai_finetune.py`, `utils.py`, `SPARK_THAI_RVC_BLUEPRINT.md`) ครบถ้วนและประสานงานกันได้สมบูรณ์

- [x] อัปเดตปลายทางซิงค์หลักเป็น `My Computer (2)\Thai_RVC_WebUI` บน Google Drive และอัปโหลดเป็นไฟล์ต้นฉบับ (ไม่แปลงเป็น Google Docs)

- [x] อัปเดตรายชื่อซอร์สโค้ดหลักทั้ง 19 ไฟล์ลงใน `About-Project.md` (v6.8) เรียบร้อยแล้ว

- [x] เพิ่มรายชื่อไฟล์ขยะ แคช ไบนารี ไฟล์ซิงค์ และไฟล์ชั่วคราวทั้งหมดลงใน `.gitignore` (v2.7.0) เรียบร้อยแล้ว

- [x] ไม่มีการแก้ไขไฟล์ใดๆ ในโฟลเดอร์ `runtime/` ตามกฎเหล็ก `AGENTS.md`

- [x] บันทึกประวัติงานลงโฟลเดอร์ `history/` เรียบร้อยแล้ว
### บันทึกการตรวจสอบและแก้ไขระบบเรนเดอร์ (20/12/2569 BE — v7.2)
- **`infer/modules/vc/pipeline.py` (v2.9)**: แก้บั๊กวิกฤต Double-Scaling (`* 32768`) ใน `vc()` ที่ทำให้ `change_rms()` และ `studio_vocal_polish()` เกิดเสียงแตกพร่า (brickwall distortion), แก้ zero-pad slice เมื่อ `t_pad_tgt == 0`, รองรับพาธภาษาไทย/Unicode ของ FAISS, ตรวจ `k <= index.ntotal` และมิติ v1/v2, ใช้ `filter_radius` จริงใน `harvest` พร้อมกัน cache ค้าง และ sanitize NaN/Inf ก่อนแปลง `int16`
- **`infer/modules/vc/modules.py` (v2.1)**: เพิ่มการตรวจโครงสร้าง `.pth` ป้องกันโหลดไฟล์เทรนดิบ `G_*.pth`, กำหนด `self.n_spk`, แปลงพารามิเตอร์ตัวเลขแบบกัน `None`, ป้องกันการแทนที่ `trained->added` ทับไฟล์ที่มีอยู่จริง และปรับ `format1` ให้เป็นมาตรฐาน
- **`infer/modules/vc/utils.py` (v1.9)**: เพิ่ม Project Root fallback สำหรับ `assets/hubert/hubert_base.pt` และลบ silent `pass`
- **`infer/lib/audio.py` (v1.8)**: เพิ่ม `av.AudioResampler` + `frame.pts = None` + flush ใน `wav2()` แก้บั๊กส่งออก `.mp3`/`.m4a`/`.ogg` บน PyAV 11/12/13+ และจำกัดช่วง `[-1.0, 1.0]` ใน `load_audio()` tuple
- **`infer/lib/studio_audio_clean.py` (v1.3)**: ปรับ Header เป็นมาตรฐาน 6 ช่อง DELTA SYNTH และทดสอบ soft-knee limiter ร่วมกับ `pipeline.py` v2.9 ผ่านครบ
- **`Program.py` (v5.3)**: แก้บั๊กหน้าจอ Batch Render Tracker และงานพื้นหลังค้างที่ไฟล์ที่ 40 (เปลี่ยนจาก `lines[prev_lines_seen:]` เป็น sliding-window overlap diff), เพิ่ม auto-load โมเดลอัตโนมัติเมื่อ `vc.net_g is None` และแก้ `_on_select_model` ไม่ให้แสดงสถานะพร้อมใช้งานเมื่อโหลดล้มเหลว
