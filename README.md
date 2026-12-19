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
| **Thai RVC WebUI** | `go-web.bat` / `Program.py` | `9378` (หรือ `7897`) | แปลงเสียงร้อง, เตรียม Dataset, เทรนโมเดล RVC และสร้าง Faiss Index |
| **DiffSinger WebUI** | `DiffSinger/app.py` | `20320` (DDP `9379`) | เตรียมข้อมูล `.lab`, ฝึกสอน Acoustic / Variance และส่งออก ONNX |
| **Realtime Voice Changer** | `go-realtime_gui.bat` | — | แปลงเสียงแบบเรียลไทม์ ความหน่วงต่ำ ~170ms (หรือ ~90ms ผ่าน ASIO) |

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

ระบบรองรับ **Python 3.12 x64** (แนะนำบน Windows 10/11 หรือ Ubuntu 24.04 x86_64) และมี **Embedded Runtime** (`runtime\python.exe`) เป็นตัวเลือกหลักเพื่อความเสถียรสูงสุด

### การติดตั้งสำหรับ Windows (แนะนำ)
1. ดับเบิลคลิกไฟล์ **`Install_Environment.bat`** เพื่อตรวจสอบและติดตั้งไลบรารีที่จำเป็นทั้งหมดโดยอัตโนมัติ
2. ตรวจสอบประวัติการติดตั้งได้ที่ `logs\Install_Environment.log`
3. เมื่อติดตั้งเสร็จสิ้น เปิดใช้งานโปรแกรมผ่าน **`go-web.bat`**

### การเลือกไลบรารีตามฮาร์ดแวร์ (Manual Setup)

| ฮาร์ดแวร์ (Hardware) | แนวทางการติดตั้ง |
| :--- | :--- |
| **CPU / AMD / Intel** | ติดตั้งจาก `requirments_cpu_py312.txt` (Windows รองรับ DirectML) |
| **NVIDIA RTX 50 Series** | ติดตั้ง PyTorch **CUDA 12.8** ตามด้วย `requirments_cu128_py312.txt` |
| **NVIDIA รุ่นก่อน RTX 50** | ติดตั้ง PyTorch **CUDA 11.8** ตามด้วย `requirments_cu118_py312.txt` |

#### ตัวอย่างคำสั่งติดตั้งสำหรับ NVIDIA RTX 50 Series (CUDA 12.8)
```bash
python -m pip install torch==2.7.1+cu128 torchaudio==2.7.1+cu128 \

กรณีศึกษา,ตัวอย่างชื่อการทดลอง,Sample Rate,Version,Batch Size,Save Freq,Total Epochs,สเปกเครื่องที่แนะนำ
เคส A: มาตรฐานเสียงไทย,KochujangAI_v3,40k,v2,6,40,200,NVIDIA VRAM 6–8 GB
เคส B: เครื่องประหยัดทรัพยากร,Andromeda_CPU,40k,v2,2,25,150,CPU หรือ GPU VRAM 4 GB
เคส C: คุณภาพสตูดิโอสูงสุด,DeltaVocal_48k,48k,v2,8,50,300,NVIDIA VRAM 12 GB ขึ้นไป
  --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128) \
  --extra-index-url [https://pypi.org/simple](https://pypi.org/simple)
python -m pip install -r requirments_cu128_py312.txt
