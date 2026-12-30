<div align="center" style="font-family: 'Inter', 'Noto Sans Thai', 'Segoe UI', 'Leelawadee UI', -apple-system, BlinkMacSystemFont, sans-serif; line-height: 1.7; font-size: 16px;">

<h1 style="font-size: 2.6em; font-weight: 800; letter-spacing: 0.5px; margin-bottom: 0.25em;">
  RVC & DiffSinger WebUI
</h1>
<p style="font-size: 1.25em; font-weight: 600; color: #CC2200; margin-top: 0;">
  by DELTA SYNTH — AI Master Studio
</p>
<p style="font-size: 1.1em; opacity: 0.9; max-width: 780px;">
  สตูดิโอสังเคราะห์และแปลงเสียงร้องอัจฉริยะแบบครบวงจร รวมพลังระหว่าง<br>
  <strong>Retrieval-based Voice Conversion (RVC)</strong> และ <strong>DiffSinger (OpenUtau)</strong> ไว้ในหนึ่งเดียว<br>
  ออกแบบเพื่อการใช้งานภาษาไทยและสากลอย่างสมบูรณ์แบบ
</p>

<br>

[![Made with Love](https://img.shields.io/badge/MADE_WITH-%E2%9D%A4-CC2200?style=for-the-badge&labelColor=1A1A1A)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
[![License MIT](https://img.shields.io/badge/LICENSE-MIT-2ea44f.svg?style=for-the-badge)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/LICENSE)
[![Hugging Face Models](https://img.shields.io/badge/🤗-MODELS_REPO-yellow.svg?style=for-the-badge)](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/)

<p style="font-size: 0.98em;">
  <strong>Credits:</strong> Made And Checked By <strong>DELTA SYNTH (Patiphat Wongyai) & Gemini AI</strong><br>
  Original RVC Framework by <strong>RVC-Project</strong>
</p>

<p>
  <a href="./docs/en/README.en.md"><strong>English</strong></a> |
  <a href="./README.md"><strong>ภาษาไทย</strong></a> |
  <a href="./docs/cn/README_CN.md"><strong>中文简体</strong></a> |
  <a href="./docs/jp/README.ja.md"><strong>日本語</strong></a> |
  <a href="./docs/kr/README.ko.md"><strong>한국어</strong></a> |
  <a href="./docs/fr/README.fr.md"><strong>Français</strong></a> |
  <a href="./docs/pt/README.pt.md"><strong>Português</strong></a>
</p>

</div>

---

<div style="font-family: 'Inter', 'Noto Sans Thai', 'Segoe UI', 'Leelawadee UI', sans-serif; font-size: 16px; line-height: 1.75;">

## ภาพรวมระบบ (Overview)

**RVC & DiffSinger WebUI by DELTA SYNTH** คือระบบแปลงและสังเคราะห์เสียงร้อง AI ระดับสตูดิโอที่พัฒนาต่อยอดจากโครงสร้าง **Retrieval-based Voice Conversion (RVC)** ผสานเข้ากับสายพานการทำงานของ **DiffSinger** และ **Thai OpenUtau** เพื่อให้ผู้สร้างสรรค์ผลงานเสียงสามารถทำได้ทุกขั้นตอน ตั้งแต่การเตรียมชุดข้อมูลเสียง การแยกเสียงร้อง การฝึกสอนโมเดล ไปจนถึงการส่งออก Voicebank ที่พร้อมใช้งานจริง

> โมเดลฐาน (Base Model) ฝึกสอนจากชุดข้อมูลโอเพนซอร์สคุณภาพสูง **VCTK** ความยาวเกือบ 50 ชั่วโมง มั่นใจได้ด้านลิขสิทธิ์และสามารถนำไปต่อยอดใช้งานได้อย่างไร้กังวล

---

## หน้าต่างการทำงานหลัก (Studio Interfaces)

| โหมดการทำงาน | ไฟล์เรียกใช้งาน | พอร์ตเริ่มต้น | รายละเอียด |
| :--- | :--- | :---: | :--- |
| **Thai RVC WebUI** | `Start-The-Program.bat` (v3.5) / `Program.py` (v9.5 All-in-One) | `9378` | แปลงเสียงร้อง 9 แท็บ, 19 Consoles, `/staff` WCAG 2.1 AA, เตรียม Dataset, เทรนโมเดล RVC และสร้าง Faiss Index |
| **DiffSinger WebUI** | `DiffSinger/Start-The-Program.bat` / `DiffSinger/app.py` | `20320` (DDP `9379`) | เตรียมข้อมูล `.lab`, ฝึกสอน Acoustic / Variance และส่งออก ONNX |
| **Realtime Voice Changer** | `tools/rvc_for_realtime.py` | — | แปลงเสียงแบบเรียลไทม์ ความหน่วงต่ำ ~170ms (หรือ ~90ms ผ่าน ASIO) |
| **Runtime & Hardware Tools** | `Install-File.bat` (v2.8) / `update_runtime.bat` (v1.4) / `scan_cpu_gpu.py` (v1.3) | — | ติดตั้งและซ่อมแพ็กเกจ, จัดการ Python/pip/ONNX Backend และสแกน CPU, GPU, PCIe Riser & USB 3.0 |

---

## จุดเด่นและคุณสมบัติสำคัญ (Key Features)

* **การแปลงเสียงที่แม่นยำและเป็นธรรมชาติ** — ใช้การค้นคืนเวกเตอร์แบบ **Top-1 Retrieval** แทนที่ฟีเจอร์ต้นทางด้วยฟีเจอร์จากชุดข้อมูลฝึกสอน ลดปัญหาเสียงเพี้ยนและป้องกันการปะปนของเนื้อเสียงเดิม
* **สกัดระดับเสียงอัจฉริยะ (RMVPE)** — ขับเคลื่อนด้วยอัลกอริทึม **InterSpeech 2023 - RMVPE** ที่ช่วยลดปัญหาเสียงขาดหาย รวดเร็ว และใช้ทรัพยากรเครื่องน้อย
* **ระบบแยกเสียงร้องยุคใหม่ (PyMSS / MSST)** — แยกเสียงร้องและดนตรีได้อย่างคมชัด รวดเร็ว รองรับการใช้งานทั้งไฟล์เดี่ยวและแบบชุด
* **รองรับทั้งภาษาไทยและสากลเต็มรูปแบบ** — แยกพจนานุกรมหน่วยเสียงอย่างเป็นระบบ (`thai_vccv_dict.txt`, `thai_arpasing.txt`, `english_dict.txt`) เพื่อป้องกันความขัดแย้งระหว่างเอนจิน DiffSinger และ UTAU VCCV
* **Smart Batch Resume** — เมื่อเรนเดอร์ไฟล์จำนวนมาก ระบบจะตรวจสอบและข้ามไฟล์ที่ประมวลผลเสร็จแล้วโดยอัตโนมัติ ประหยัดเวลาและทรัพยากร
* **เชื่อมต่อสู่ OpenUtau ได้โดยตรง** — มีระบบ **DiffSinger to RVC Bridge** สำหรับยกระดับความสมจริงของเนื้อเสียง และจัดโครงสร้างโฟลเดอร์ส่งออก (`character.txt`, `dsconfig.yaml`, `acoustic.onnx`, `variance.onnx`) พร้อมใช้งานใน **Thai OpenUtau**
* **การแจ้งเตือนที่ชัดเจน** — แสดงสถานะการเรนเดอร์ลงบนหน้าเว็บโดยตรง และแสดงความคืบหน้าการเทรนโมเดลทั้งบนหน้าเว็บและหน้าต่าง CMD ควบคู่กัน

---

## การเตรียมสภาพแวดล้อม (Environment Setup)

ระบบใช้ **Embedded Isolated Runtime** (`runtime\python.exe` — Python 3.10.11 / 3.12.x) ควบคู่กับไบนารีเครื่องมือรวมศูนย์ใน **`runtime\bin\`** (`ffmpeg.exe`, `ffprobe.exe`) และใช้ไฟล์รายการแพ็กเกจหลักเพียงไฟล์เดียวคือ **`requirements.txt` (v3.3)** สำหรับทั้ง RVC, DiffSinger, Hardware Scanner และ Studio AI Assistant

### การติดตั้งและเปิดใช้งานสำหรับ Windows (แนะนำ)
1. ดับเบิลคลิก **`Install-File.bat` (v2.8)** เพื่อติดตั้งและซ่อมแซมแพ็กเกจทั้งหมดจาก `requirements.txt` (v3.3)
2. หากต้องการอัปเดต Python Runtime หรือสลับ ONNX Backend (DirectML / CUDA / CPU) ให้เรียกใช้ **`update_runtime.bat` (v1.4)** (ดูบันทึกที่ `logs\update_runtime.log`)
3. เปิดใช้งานโปรแกรมหลักผ่าน **`Start-The-Program.bat` (v3.5)** (สำหรับ RVC พอร์ต `9378` และ `/staff` WCAG 2.1 AA) หรือ **`DiffSinger\Start-The-Program.bat`** (สำหรับ DiffSinger พอร์ต `20320`)

### ศูนย์กลางโมเดลและไฟล์สำคัญ (Unified Paths)

| ส่วนประกอบ (Component) | ตำแหน่งหลัก (Canonical Path) | หมายเหตุ |
| :--- | :--- | :--- |
| **RMVPE Pitch Extractor** | `assets\rmvpe\rmvpe.onnx` & `assets\rmvpe\rmvpe.pt` | ศูนย์กลางร่วมกันทั้งระบบ RVC และ DiffSinger |
| **FFmpeg / FFprobe** | `runtime\bin\ffmpeg.exe` & `runtime\bin\ffprobe.exe` | โหลดเข้า `PATH` อัตโนมัติจาก `Program.py` และ `.bat` ทุกตัว |
| **Unified Requirements** | `requirements.txt` (v3.3) | หลอมรวมทุกภาคส่วน (`numpy==1.26.4`, `omegaconf==2.3.0`, `google-genai`) |
| **AutoDsDict / Thai UI** | `DiffSinger\dt_modules\autodsdict.py` & `DiffSinger\strings\TH-th.yaml` | ไฟล์ตัวหลักเพียง 1 เดียวต่อบทบาท (ตรวจสอบรายชื่อทั้งหมดใน `My_Mapping.md`) |

#### ตัวอย่างคำสั่งติดตั้งผ่าน Embedded Runtime (Manual Setup)
```bash
runtime\python.exe -m pip install -r requirements.txt
```

</div>