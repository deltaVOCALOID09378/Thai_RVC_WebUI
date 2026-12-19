# คู่มือการติดตั้งและใช้งานเบื้องต้น Thai_RVC_WebUI

**Thai / English User Guide**  
**Version:** 1.0  
**Made And Checked By DELTA SYNTH & Gemini AI**  
**Original by Patiphat Wongyai (Delta) & RVC Project**

---

## 1. ภาพรวม / Overview

`Thai_RVC_WebUI` คือ WebUI สำหรับการแปลงเสียงด้วยเทคโนโลยี Retrieval-based Voice Conversion (RVC) โดยรองรับการอนุมานเสียง การเตรียมข้อมูล การฝึกโมเดล การสร้างดัชนี และเครื่องมือที่เกี่ยวข้องกับการแยกเสียงตามไฟล์และโมเดลที่ติดตั้งในโปรเจกต์

`Thai_RVC_WebUI` is a web-based application for Retrieval-based Voice Conversion (RVC). Depending on the installed models and dependencies, it supports voice inference, dataset preparation, model training, index generation, and related vocal-separation workflows.

คู่มือนี้อ้างอิง workflow ปัจจุบันของโปรเจกต์ ซึ่งใช้ `Install_Environment.bat` สำหรับติดตั้ง dependency และใช้ `go-web.bat` เป็น launcher มาตรฐานที่เรียก `webui.py` บนพอร์ต `7897`

This guide follows the current project workflow: use `Install_Environment.bat` to install dependencies, then use `go-web.bat` as the standard launcher. The WebUI is started from `webui.py` on port `7897`.

> **ข้อควรทราบ / Important:** ควรเปิดโปรแกรมผ่าน `go-web.bat` แทนการเรียก `Program.py` โดยตรง เพราะ launcher มาตรฐานจะเลือก `runtime\python.exe` ก่อน และตรวจสอบ dependency ที่จำเป็นก่อนเริ่ม WebUI

---

## 2. สิ่งที่ต้องเตรียม / Prerequisites

| รายการ / Item | รายละเอียด / Details |
|---|---|
| ระบบปฏิบัติการ / Operating system | Windows 10 หรือ Windows 11 64-bit เป็นหลัก / Windows 10 or Windows 11 64-bit recommended |
| Python | ใช้ `runtime\python.exe` ของโปรเจกต์ก่อน หากไม่มีจึงใช้ Python ใน PATH / The bundled runtime is preferred; system Python is used as fallback |
| พื้นที่จัดเก็บ / Storage | ควรมีพื้นที่ว่างเพียงพอสำหรับ Python packages, โมเดล, cache และผลลัพธ์เสียง / Reserve space for packages, models, cache, and generated audio |
| อินเทอร์เน็ต / Internet | ต้องใช้ระหว่างติดตั้งแพ็กเกจและดาวน์โหลด dependency / Required during package installation and dependency downloads |
| GPU | NVIDIA, AMD, Intel หรือ CPU ตาม backend ที่ติดตั้ง / NVIDIA, AMD, Intel, or CPU depending on the installed backend |
| สิทธิ์ Windows / Windows permissions | แนะนำให้วางโปรเจกต์ในโฟลเดอร์ที่ผู้ใช้งานมีสิทธิ์เขียนไฟล์ / Place the project in a writable folder |

โปรเจกต์มี dependency สำคัญ เช่น PyTorch, `fairseq`, `faiss-cpu`, Gradio, librosa, NumPy, SciPy, scikit-learn และไลบรารีสนับสนุนอื่น ๆ โดย version หลักให้ยึดตาม `requirements.txt` ของโปรเจกต์เสมอ

The project includes important dependencies such as PyTorch, `fairseq`, `faiss-cpu`, Gradio, librosa, NumPy, SciPy, scikit-learn, and other support libraries. Always treat the project `requirements.txt` as the primary version reference.

---

## 3. โครงสร้างไฟล์ที่ควรรู้ / Important Files and Folders

| ไฟล์หรือโฟลเดอร์ / File or folder | หน้าที่ / Purpose |
|---|---|
| `Install_Environment.bat` | ติดตั้งหรืออัปเดต Python packages และตรวจสอบ dependency / Installs or updates Python packages and verifies dependencies |
| `go-web.bat` | Launcher มาตรฐานสำหรับเปิด WebUI / Standard WebUI launcher |
| `webui.py` | Entry point หลักของ WebUI / Main WebUI entry point |
| `Program.py` | สคริปต์ workflow ขนาดใหญ่เดิมของโปรเจกต์ ไม่ควรใช้แทน launcher มาตรฐานโดยไม่จำเป็น / Legacy large workflow script; do not use as the standard launcher unless specifically required |
| `requirements.txt` | รายการ package และ version ที่โปรเจกต์ต้องการ / Declared package requirements and versions |
| `runtime\python.exe` | Embedded Python environment หากมีอยู่ / Bundled Python interpreter when present |
| `assets\weights` | ตำแหน่งโมเดล RVC / RVC model directory |
| `assets\uvr5_weights` | ตำแหน่งโมเดล UVR5 / UVR5 model directory |
| `logs` | log, index และ installer log ตาม workflow / Logs, indexes, and installer logs depending on the workflow |
| `logs\Thai_RVC_WebUI_Paths.txt` | manifest เส้นทางจริงของโปรเจกต์, Python, package, model และ log / Path manifest for the project, Python, packages, models, and logs |
| `TEMP` | ไฟล์ชั่วคราวระหว่างการประมวลผล / Temporary processing files |

---

## 4. การติดตั้งครั้งแรก / First-time Installation

### ขั้นที่ 1: เตรียมโฟลเดอร์ / Step 1: Prepare the project folder

แตกไฟล์โปรเจกต์ให้เรียบร้อย โดยต้องคงโครงสร้างโฟลเดอร์เดิมไว้ ไม่ควรย้ายไฟล์ภายในแบบแยกส่วน เพราะ launcher และสคริปต์จะอ้างอิง path จากตำแหน่งของไฟล์ `.bat`

Extract the project completely and preserve its folder structure. Do not move individual files because the launchers resolve paths relative to their own location.

ตัวอย่างโครงสร้างขั้นต่ำ / Example minimum structure:

```text
Thai_RVC_WebUI\
├─ Install_Environment.bat
├─ go-web.bat
├─ webui.py
├─ requirements.txt
├─ infer\
├─ configs\
├─ assets\
└─ runtime\python.exe        (ถ้ามี / if available)
```

### ขั้นที่ 2: ติดตั้ง dependency / Step 2: Install dependencies

ดับเบิลคลิกไฟล์ `Install_Environment.bat` หรือคลิกขวาแล้วเลือก **Run** ตามสิทธิ์ที่เหมาะสม ระบบจะทำงานตามลำดับต่อไปนี้:

1. เลือก `runtime\python.exe` ก่อน และ fallback ไปยัง `python` ใน PATH หากไม่มี embedded runtime
2. ตรวจสอบ pip และเรียก `ensurepip` หากจำเป็น
3. อัปเดต pip
4. ติดตั้ง dependency จาก `requirements.txt`
5. ติดตั้ง compatibility packages ที่กำหนดไว้ใน installer
6. ตรวจสอบการ import ของ `fairseq`, `torch`, `gradio` และ `numpy`
7. เรียก `pip check` เพื่อตรวจ dependency conflict

The installer performs the following sequence:

1. Prefer `runtime\python.exe`, then fall back to `python` from PATH
2. Check pip and run `ensurepip` when needed
3. Upgrade pip
4. Install dependencies from `requirements.txt`
5. Install the compatibility packages declared by the installer
6. Verify imports for `fairseq`, `torch`, `gradio`, and `numpy`
7. Run `pip check` to detect dependency conflicts

ระบบจะ retry การดาวน์โหลดสูงสุด 5 ครั้ง และใช้ timeout 120 วินาทีต่อการเชื่อมต่อ โดยบันทึกรายละเอียดไว้ที่:

```text
logs\Install_Environment.log
```

The installer retries downloads up to five times and uses a 120-second connection timeout. Details are saved to:

```text
logs\Install_Environment.log
```

ระบบจะสร้างไฟล์ manifest เส้นทางอัตโนมัติที่ `logs\Thai_RVC_WebUI_Paths.txt` โดยบันทึก `ProjectRoot`, Python interpreter, `requirements.txt`, runtime site-packages, RVC weights, UVR5 weights, logs และโฟลเดอร์ชั่วคราว ไฟล์นี้ใช้ตรวจสอบว่า installer กำลังทำงานกับเส้นทางใดโดยไม่ต้องเดาจาก PATH ของ Windows

The installer also creates `logs\Thai_RVC_WebUI_Paths.txt`. It records `ProjectRoot`, the selected Python interpreter, `requirements.txt`, runtime site-packages, RVC weights, UVR5 weights, logs, and the temporary directory. Use this manifest to confirm the actual paths selected by the installer.

> **ห้ามปิดหน้าต่างระหว่างติดตั้ง / Do not close the installer window:** การปิดก่อนจบอาจทำให้ package ติดตั้งไม่ครบ ควรรอจนเห็นข้อความว่าการติดตั้งและการตรวจสอบเสร็จสมบูรณ์

### ขั้นที่ 3: ตรวจสอบกรณีติดตั้งไม่สำเร็จ / Step 3: Check failed installation

หาก installer แสดง `[ERROR]` ให้เปิด `logs\Install_Environment.log` แล้วตรวจสอบ error แรกที่เกิดขึ้น ไม่ควรดูเฉพาะข้อความท้ายสุด เพราะ error ท้ายสุดอาจเป็นผลต่อเนื่องจาก package ก่อนหน้า

If the installer displays `[ERROR]`, open `logs\Install_Environment.log` and inspect the first meaningful error. The last error may only be a consequence of an earlier package failure.

สาเหตุทั่วไป ได้แก่ อินเทอร์เน็ตไม่เสถียร พื้นที่ไม่เพียงพอ Python ไม่ตรง architecture สิทธิ์เขียนโฟลเดอร์ไม่เพียงพอ หรือ package เก่าไม่รองรับ Python รุ่นที่ใช้งานอยู่

Common causes include an unstable connection, insufficient storage, an incompatible Python architecture, insufficient folder permissions, or an old package that does not support the selected Python version.

---

## 5. การรันโปรแกรม / Running the WebUI

### วิธีมาตรฐาน / Standard method

1. ตรวจสอบว่า installer ทำงานสำเร็จแล้ว
2. ดับเบิลคลิก `go-web.bat`
3. รอจน Terminal แสดงว่าระบบเริ่มต้น WebUI แล้ว
4. เปิดเว็บเบราว์เซอร์ไปที่ [http://127.0.0.1:7897](http://127.0.0.1:7897)
5. เมื่อใช้งานเสร็จ ให้กลับไปที่หน้าต่าง Terminal และกด `Ctrl+C` หรือปิดด้วยวิธีปกติ

1. Confirm that the installer completed successfully.
2. Double-click `go-web.bat`.
3. Wait until the terminal reports that the WebUI has started.
4. Open [http://127.0.0.1:7897](http://127.0.0.1:7897) in a browser.
5. When finished, return to the terminal and press `Ctrl+C`, or close the application normally.

`go-web.bat` จะใช้ `runtime\python.exe` หากมีอยู่ และเรียก `webui.py` ด้วยพอร์ต `7897` หากไม่พบ runtime จะ fallback ไปยัง Python ใน PATH

`go-web.bat` uses `runtime\python.exe` when available and starts `webui.py` on port `7897`. If the bundled runtime is missing, it falls back to the Python executable available in PATH.

### การเปิดผ่าน Terminal / Terminal launch

เปิด Command Prompt แล้วใช้คำสั่งต่อไปนี้:

```bat
cd /d A:\Thai_RVC_WebUI
go-web.bat
```

หากติดตั้งด้วย runtime ในโปรเจกต์และต้องการตรวจสอบ Python:

```bat
runtime\python.exe --version
runtime\python.exe -m pip show fairseq
```

หากไม่มี runtime:

```bat
python --version
python -m pip show fairseq
```

> เปลี่ยน `A:\Thai_RVC_WebUI` ให้ตรงกับตำแหน่งจริงของโปรเจกต์บนเครื่องของท่าน / Replace `A:\Thai_RVC_WebUI` with the actual project path on your computer.

---

## 6. การเตรียมโมเดลและไฟล์เสียง / Preparing Models and Audio

ก่อนเริ่ม conversion ต้องมีโมเดล RVC ที่ตรงกับเสียงเป้าหมาย โดยทั่วไปไฟล์โมเดล `.pth` ให้วางไว้ใน:

```text
assets\weights\
```

หากมี index file `.index` ให้วางไว้ใน `logs\` หรือตำแหน่งที่กำหนดใน workflow ของโปรเจกต์ และควรตรวจสอบว่า index เป็นของโมเดลเดียวกันหรือชุดข้อมูลเดียวกัน

For inference, place the target RVC `.pth` model in:

```text
assets\weights\
```

If an `.index` file is available, place it in `logs\` or the location configured by the project workflow. The index should correspond to the same model or dataset.

ไฟล์เสียงต้นฉบับควรเป็น WAV ที่อ่านได้ มีระดับเสียงไม่แตก และไม่มี silence ยาวเกินความจำเป็น คุณภาพไฟล์ต้นฉบับมีผลต่อความชัดเจนและ artifact ของผลลัพธ์

Input audio should be a readable WAV file with no clipping and no unnecessary long silence. Source quality directly affects clarity and artifacts in the result.

สำหรับโมเดลแยกเสียง UVR5 ให้ตรวจสอบโฟลเดอร์:

```text
assets\uvr5_weights\
```

For UVR5 separation models, check:

```text
assets\uvr5_weights\
```

> ตรวจสอบ license และสิทธิ์การใช้งานของโมเดล เสียงต้นฉบับ และผลลัพธ์ก่อนเผยแพร่หรือใช้งานเชิงพาณิชย์ / Check the license and usage rights of models, source audio, and generated output before redistribution or commercial use.

---

## 7. ขั้นตอนใช้งาน Conversion เบื้องต้น / Basic Conversion Workflow

หลังเปิด WebUI แล้ว ให้เลือกแท็บหรือส่วนที่เกี่ยวข้องกับการอนุมานเสียง จากนั้นดำเนินการตามลำดับทั่วไปดังนี้:

After the WebUI starts, open the inference-related tab or section and follow this general sequence:

1. เลือกไฟล์โมเดลเสียงเป้าหมาย / Select the target voice model.
2. เลือกไฟล์เสียงต้นฉบับ / Select the source audio.
3. เลือกวิธีสกัด pitch หรือ F0 ตามลักษณะเสียง / Select an appropriate pitch or F0 extraction method.
4. ปรับ transpose เมื่อช่วงเสียงต้นฉบับไม่ตรงกับโมเดล / Adjust transpose when the source register does not match the model.
5. ตั้งค่า index rate อย่างระมัดระวัง หากมี index / Adjust index rate carefully when an index is available.
6. เริ่ม conversion และรอผลลัพธ์ / Start conversion and wait for the output.
7. ฟังผลลัพธ์และปรับค่าทีละตัวแปร / Listen to the output and adjust one variable at a time.

ควรเริ่มจากค่าพื้นฐานก่อน แล้วจึงปรับทีละรายการ เพราะการเปลี่ยนหลายค่าพร้อมกันทำให้วิเคราะห์สาเหตุของเสียงผิดปกติได้ยาก

Start with the default values and change one parameter at a time. Changing many parameters simultaneously makes it difficult to identify the cause of artifacts.

---

## 8. การแก้ปัญหาเบื้องต้น / Troubleshooting

| อาการ / Symptom | สาเหตุที่เป็นไปได้ / Possible cause | แนวทางแก้ / Recommended action |
|---|---|---|
| `ModuleNotFoundError: No module named 'fairseq'` | ยังไม่ได้ติดตั้งใน interpreter ที่ใช้จริง / Missing from the active interpreter | รัน `Install_Environment.bat` แล้วเปิดผ่าน `go-web.bat`; ตรวจ `runtime\python.exe -m pip show fairseq` |
| โปรแกรมใช้ Python ผิดตัว | เรียก `python` จาก PATH แทน runtime / PATH selected a different Python | ตรวจว่ามี `runtime\python.exe`; ใช้ launcher มาตรฐานและอ่านบรรทัด `[INFO] Python ที่เลือก` |
| pip ดาวน์โหลด timeout | เครือข่ายหรือ mirror มีปัญหา / Network or package mirror issue | ตรวจอินเทอร์เน็ต รอแล้วรัน installer ซ้ำ ระบบจะใช้ pip cache และ retry ที่กำหนด |
| `pip check` ไม่ผ่าน | package version ขัดแย้ง / Dependency conflict | เปิด `logs\Install_Environment.log` ตรวจ package แรกที่ conflict และหลีกเลี่ยงการติดตั้ง package แบบสุ่มทับ environment |
| WebUI เปิดแล้วปิดทันที | import error หรือ package ไม่ครบ / Import error or incomplete installation | เปิดผ่าน Terminal เพื่อดู traceback และตรวจ log installer ก่อน |
| เปิด `127.0.0.1:7897` ไม่ได้ | server ยังไม่พร้อมหรือพอร์ตถูกใช้งาน / Server not ready or port is occupied | รอข้อความ startup ตรวจ Terminal และปิดโปรแกรมที่ใช้พอร์ตเดียวกัน |
| เสียงมี noise หรือ artifact | input ไม่สะอาด, pitch/F0 ไม่เหมาะ หรือ index rate สูงเกินไป / Poor input, unsuitable F0, or excessive index rate | ใช้เสียงต้นฉบับคุณภาพดี ปรับ F0 และลด index rate ทีละขั้น |
| GPU ไม่ถูกใช้งาน | backend หรือ driver ไม่ตรง / Backend or driver mismatch | ตรวจ PyTorch/backend ที่ติดตั้งและ driver ของ GPU; ทดสอบ CPU เพื่อแยกสาเหตุ |

### ตรวจสอบ fairseq ด้วยตนเอง / Manually verify fairseq

```bat
cd /d A:\Thai_RVC_WebUI
runtime\python.exe -c "import fairseq; print(fairseq.__file__)"
```

หากไม่มี `runtime\python.exe`:

```bat
python -c "import fairseq; print(fairseq.__file__)"
```

### ตรวจสอบแพ็กเกจสำคัญ / Verify key packages

```bat
runtime\python.exe -c "import fairseq, torch, gradio, numpy; print('fairseq OK'); print('torch', torch.__version__); print('gradio', gradio.__version__); print('numpy', numpy.__version__)"
```

---

## 9. แนวทางใช้งานอย่างปลอดภัย / Safe Usage Practices

ควรสำรองไฟล์โมเดล, index, configuration และผลลัพธ์เสียงที่สำคัญก่อนอัปเดต dependency หรือเปลี่ยน Python environment การลบ `TEMP` และ cache ควรทำเมื่อเข้าใจผลกระทบแล้วเท่านั้น

Back up important models, indexes, configurations, and generated audio before updating dependencies or changing the Python environment. Delete `TEMP` or caches only when the consequences are understood.

ไม่ควรติดตั้ง package สำคัญด้วย `pip` แบบไม่ระบุ interpreter เพราะอาจติดตั้งลง Python คนละตัวกับที่ WebUI ใช้งาน และไม่ควรลด version ของ `setuptools` เพียงเพื่อซ่อนคำเตือน `pkg_resources`

Do not install important packages using an unqualified `pip` command because it may target a different Python environment. Do not downgrade `setuptools` merely to hide the `pkg_resources` warning.

---

## 10. ขั้นตอนปิดโปรแกรม / Shutdown Procedure

ให้หยุด server จากหน้าต่าง Terminal ที่เปิด `go-web.bat` โดยกด `Ctrl+C` แล้วรอให้ process ปิดอย่างเรียบร้อย หากมีงาน conversion หรือ training กำลังทำงานอยู่ ควรหยุดจาก UI ก่อนเพื่อป้องกันไฟล์ผลลัพธ์ไม่สมบูรณ์

Stop the server from the terminal running `go-web.bat` by pressing `Ctrl+C`, then wait for the process to exit cleanly. If conversion or training is active, stop it from the UI first to avoid incomplete output files.

---

## 11. สรุปคำสั่งสำคัญ / Quick Command Summary

| งาน / Task | คำสั่ง / Command |
|---|---|
| ติดตั้ง dependency / Install dependencies | ดับเบิลคลิก `Install_Environment.bat` |
| เปิด WebUI / Start WebUI | ดับเบิลคลิก `go-web.bat` |
| เปิดหน้าเว็บ / Open WebUI | `http://127.0.0.1:7897` |
| ตรวจ Python runtime / Check runtime | `runtime\python.exe --version` |
| ตรวจ fairseq / Check fairseq | `runtime\python.exe -m pip show fairseq` |
| ตรวจ dependency conflict / Check conflicts | `runtime\python.exe -m pip check` |
| ดู installer log / View installer log | `logs\Install_Environment.log` |
| ดู path manifest / View path manifest | `logs\Thai_RVC_WebUI_Paths.txt` |

---

## References

[1]: https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI "RVC Project — Retrieval-based Voice Conversion WebUI"
[2]: https://pytorch.org/get-started/locally/ "PyTorch — Get Started Locally"

---

**Made And Checked By DELTA SYNTH & Gemini AI**  
**Original by Patiphat Wongyai (Delta) & RVC Project**
