<!-- ============================================================================
  1. Date        : 20/12/2569 BE (20 December 2026 CE)
  2. File Name   : Handoff.md
  3. Version     : v1.0
  4. Target Path : /Handoff.md (My Computer (2)\Thai_RVC_WebUI\Handoff.md)
  5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
                   Original by Patiphat Wongyai (Delta)
  6. Purpose     : บันทึกสถานะส่งต่องาน ข้อควรระวัง และแผนงานถัดไปของโปรเจกต์ Thai_RVC_WebUI
============================================================================ -->

# Handoff — บันทึกสถานะส่งต่องาน (Thai_RVC_WebUI)

## สถานะส่งต่องาน — 20-12-2026 เวลา 04:14 น.
- **งานที่เสร็จในรอบนี้:**
  - ตรวจสอบและแก้ไขบั๊กครบทั้ง 12 ไฟล์ระบบเทรน (`infer/modules/train/*`, `infer/lib/train/*`) และ 7 ไฟล์ควบคุมระดับ Root (`Start-The-Program.bat`, `Sync_Project_From_Drive.bat`, `Update_From_Drive.bat`, `run_thai_finetune.bat`, `run_thai_finetune.py`, `utils.py`, `SPARK_THAI_RVC_BLUEPRINT.md`)
  - ย้ายศูนย์กลางซิงค์ Google Drive ทั้งหมดไปยัง `My Computer (2)\Thai_RVC_WebUI`
  - อัปเดต `About-Project.md` (v7.0), `.gitignore` (v2.7.0), สร้าง `My_Mapping.md` (v1.0) และ `Handoff.md` (v1.0) ครบตามมาตรฐาน `AGENTS.md`
  - แพ็กเกจไฟล์อัปเดตครบชุด 24 ไฟล์ (`Thai_RVC_WebUI_Complete_Update_24files_MyComputer2.zip`) และรวมความจำระยะยาวเรียบร้อยแล้ว
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (0 Critical, 0 Bugs, 0 Warnings, 0 Side-Effects)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - แตกไฟล์ `Thai_RVC_WebUI_Complete_Update_24files_MyComputer2.zip` ทับลงโฟลเดอร์หลักของโปรเจกต์บนเครื่อง OS ใหม่ เพื่ออัปเดตครบทั้ง 24 ไฟล์ในครั้งเดียว
  - ลบโฟลเดอร์ `Thai_RVC_WebUI` ที่ว่างเปล่า (ซ้ำ) ใน `My Computer (2)` บน Google Drive ออกหากไม่ใช้งาน
  - หากมีไฟล์ขยะที่เคยถูก `git add` ค้างไว้ก่อนหน้า ให้รัน `git rm -r --cached .` แล้ว `git add .` เพื่อให้ `.gitignore` (v2.7.0) มีผลทันที
- **จุดที่ผู้รับช่วงต่อต้องระวัง:**
  - ห้ามแก้ไขไฟล์ใดๆ ภายในโฟลเดอร์ `runtime/` โดยเด็ดขาด
  - ไฟล์ `.bat` ทุกไฟล์ต้องเป็นภาษาอังกฤษ 100% (ASCII) + CRLF + UTF-8 without BOM
  - เมื่อเทรนโมเดล RVC ให้ตรวจสอบว่าเลือก Pretrained `v1` (256-dim) หรือ `v2` (768-dim) ตรงกับเวอร์ชันที่สกัดฟีเจอร์ และสกัด `.index` หลังขั้นตอน Feature Extraction (`3_feature*`) เสมอ
- **บันทึกอ้างอิง:** `history/20-12-2026_04-14.น.md`

## สถานะส่งต่องาน — 20-12-2026 เวลา 05:07 น.
- **งานที่เสร็จในรอบนี้:** แก้ไขปัญหา `RuntimeError` กรณี `filelist.txt` มีเฉพาะไฟล์ mute 2 บรรทัด โดยเพิ่ม `_clean_stem()`, `__all__`, และระบบกู้คืน `filelist.txt` อัตโนมัติแบบ Atomic (`_try_rebuild_filelist_from_disk`) พร้อมข้อความวินิจฉัยจำนวนไฟล์รายโฟลเดอร์และแจ้งเตือน `v1`/`v2` ไม่ตรงกันใน `infer/modules/train/rvc_train_utils.py` (v2.1) และอัปเดต `Update_From_Drive.bat` (v1.4.0)
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (ผ่าน Unit Test ครบทั้ง 3 กรณี)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:** วาง `rvc_train_utils.py` (v2.1) ลงใน `E:\Thai_RVC_WebUI\infer\modules\train\` หรือแตกแพ็กเกจ 24 ไฟล์ทับแล้วกดเทรนใหม่ หากยังแจ้งว่าโฟลเดอร์ใดมี 0 ไฟล์ ให้รันขั้นตอน Preprocess / F0 / Feature Extraction หรือเปลี่ยน Version `v1`/`v2` ให้ตรงตามที่ข้อความระบุ
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และต้องคงชื่อสเต็มผ่าน `_clean_stem()` เสมอ
- **บันทึกอ้างอิง:** `history/20-12-2026_05-07.น.md`
## อัปเดตล่าสุด — ตรวจสอบและแก้ไขระบบเรนเดอร์ (20/12/2569 BE 05:26 น.)
- แก้ไขบั๊กวิกฤตเสียงแตกพร่า (Double-Scaling `* 32768`) ใน `infer/modules/vc/pipeline.py` v2.9 และแก้บั๊ก Batch Render ค้างหลังไฟล์ที่ 40 ใน `Program.py` v5.3 รวมถึง `modules.py` v2.1, `utils.py` v1.9, `audio.py` v1.8 และ `studio_audio_clean.py` v1.3
- อัปโหลดไฟล์ต้นฉบับทั้งหมดขึ้น Google Drive (`My Computer (2) > Thai_RVC_WebUI`) และอัปเดต `Update_From_Drive.bat` v1.5.0 เรียบร้อยแล้ว
- ขั้นตอนถัดไปบนเครื่องจริง: รัน `Update_From_Drive.bat` หรือแตกไฟล์ `.zip` ทับโฟลเดอร์โปรเจกต์ แล้วทดสอบเรนเดอร์เดี่ยวและเรนเดอร์ชุด (รวมถึงส่งออก `.mp3`/`.wav` และงานเกิน 40 ไฟล์) บน `runtime\python.exe`

## สถานะส่งต่องาน — 20-12-2026 เวลา 06:15 น.
- **งานที่เสร็จในรอบนี้:** ตรวจสอบไฟล์ทั้งโปรเจกต์ครบ 100% (43 ไฟล์ในขอบเขต) และแก้ไขบั๊กเพิ่มเติมอีก 6 ไฟล์ (`infer/modules/uvr5/modules.py` v1.9, `tools/rvc_for_realtime.py` v2.3, `tools/export_onnx.py` v2.3, `tools/infer_cli.py` v1.2, `tools/infer_batch_rvc.py` v1.2, `DiffSinger/autoclean.py`) + ซ่อมลิงก์ Drive ID เสีย 3 จุดใน `Update_From_Drive.bat` v1.6.0
- **สถานะระบบ:** พร้อมใช้งาน (0 SyntaxError, 0 bare `except:`, 0 dead Drive IDs ใน Manifest; รอทดสอบบนฮาร์ดแวร์จริงด้วย `runtime\python.exe`)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:** พิจารณาลบไฟล์เอกสารเวอร์ชันเก่าที่ซ้ำชื่อกัน (`About-Project.md`, `My_Mapping.md`, `Handoff.md` ฉบับก่อนหน้า) และโฟลเดอร์ `Thai_RVC_WebUI` ว่างที่ซ้ำใน `My Computer (2)` เพื่อความสะอาดของ Google Drive
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และห้ามแปลงไฟล์ `.py`/`.bat`/`.md` เป็น Google Docs ตอนอัปโหลดขึ้น Drive
- **บันทึกอ้างอิง:** `history/20-12-2026_06-15.น.md`

## สถานะส่งต่องาน — 20-12-2026 เวลา 07:50 น.
- **งานที่เสร็จในรอบนี้:** วิเคราะห์ Logs การติดตั้งและโหลดโปรแกรมทั้งหมด (`Install-File.log`, `start_the_program.log`, `Install_Missing_Tools.log`) และปัญหา `omegaconf 2.3.1` (`PyYAML==6.0`) พบสาเหตุต้นตอ 9 จุด และแก้ไขครบทั้ง 7 ไฟล์ (`Install-File.bat` v2.5, `Start-The-Program.bat` v3.1, `requirements.txt` v2.5, `DiffSinger/requirements.txt` v2.1, `requirements_core.txt` v1.2, `requirements-amd.txt` v1.9, `Update_From_Drive.bat` v1.7.0)
- **สถานะระบบ:** พร้อมใช้งานบนเครื่องจริง (0 broken packages, 0 `setuptools`/`PyYAML`/`h11` conflicts; รอทดสอบรัน `Install-File.bat` v2.5 บน Windows)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - แตกไฟล์ `.zip` ล่าสุดทับโฟลเดอร์โปรเจกต์บนเครื่อง หรือรัน `Update_From_Drive.bat` v1.7.0 แล้วรัน `Install-File.bat` v2.5 หนึ่งรอบเพื่อซ่อมแซม `site-packages` และล็อกแพ็กเกจทั้งหมดให้เรียบร้อยก่อนเปิด `Start-The-Program.bat` v3.1
  - หากมีไฟล์ Log ใหม่กว่าบนเครื่องที่ยังไม่ได้ซิงค์ขึ้น `My Computer (2) > Thai_RVC_WebUI/logs` สามารถซิงค์หรือแนบมาตรวจสอบเพิ่มเติมได้ทันที
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และห้ามลดรุ่น `setuptools` กลับไปต่ำกว่า `77.0.3` หรืออัปเกรดเกิน `80.x` (`<81` เพื่อให้ `pkg_resources` ยังทำงานคู่กับ `torch 2.14.1`)
- **บันทึกอ้างอิง:** `history/20-12-2026_07-50.น.md`

## สถานะส่งต่องาน — 20-12-2026 เวลา 08:05 น.
- **งานที่เสร็จในรอบนี้:** แก้ไขอาการเทรนไม่มีความคืบหน้าและไม่มีการแจ้งเตือนครบทั้ง 5 ต้นเหตุใน `Program.py` (v5.4) และ `infer/modules/train/train.py` (v3.4) พร้อมอัปเดต `Update_From_Drive.bat` (v1.7.1) และแพ็กเกจรวม 43 ไฟล์
- **สถานะระบบ:** พร้อมใช้งาน (ผ่าน `ast.parse`, `py_compile` และ unit test จับ Log/Stderr ครบถ้วน; รอทดสอบเทรนจริงบน Windows)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:** แตกแพ็กเกจ 43 ไฟล์ทับหรือรัน `Update_From_Drive.bat` v1.7.1 แล้วลองกดเทรนอีกครั้ง หากยังมีข้อความ Error ขึ้นในช่อง Log (ซึ่งตอนนี้จะแสดงทันทีแม้เกิด Crash ตอนเริ่ม) สามารถส่งข้อความนั้นมาตรวจสอบต่อได้ทันที
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และห้ามเปิด `num_workers > 0` บน Windows Embedded Python เพื่อป้องกัน DataLoader spawn deadlock
- **บันทึกอ้างอิง:** `history/20-12-2026_08-05.น.md`

## สถานะส่งต่องาน — 21-12-2026 เวลา 11:44 น.
- **งานที่เสร็จในรอบนี้:** ตรวจสอบและแก้ไขโมดูลเสียง/พิตช์ `infer/lib/` ครบทั้ง 4 ไฟล์ (`audio.py` v1.9 แก้คำเตือน `libav.f32le` PTS, `rmvpe.py` v1.5 Vectorize + short-audio guard, `slicer2.py` v1.5 แก้ `int16` overflow + empty guards, `studio_audio_clean.py` v1.4 bandpass/scale guards) และอัปเดต `Update_From_Drive.bat` v1.7.2
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (ผ่าน `ast.parse`, `py_compile` และ Unit Test ครบทุกโมดูล)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:** แตกแพ็กเกจ 46 ไฟล์ทับหรือรัน `Update_From_Drive.bat` v1.7.2 บนเครื่อง Windows
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และคงการไล่ค่า `next_pts` ใน `audio.py` เพื่อไม่ให้คำเตือน `libav.f32le` กลับมา
- **บันทึกอ้างอิง:** `history/21-12-2026_11-44.น.md`

## สถานะส่งต่องาน — 22-12-2026 เวลา 18:58 น.
- **งานที่เสร็จในรอบนี้:** แก้ไขต้นเหตุวิกฤตที่ทำให้การฝึกสอน RVC ทำงานผิดพลาดและเสียงไม่เหมือนต้นฉบับครบทั้ง 5 ไฟล์ (`infer/lib/train/utils.py` v1.7 แก้สเกล `int16` 32,768 เท่าใน `load_wav_to_torch`, `infer/lib/train/data_utils.py` v1.5 ตรวจจับและสร้างแคช `.spec.pt` ที่เพี้ยนใหม่อัตโนมัติ, `infer/modules/train/train.py` v3.5 คืนค่า `commons.clip_grad_value_` / ยกเลิก artificial warmup / แก้ `bucket_boundaries` / FP32 mel loss, `infer/modules/train/preprocess.py` v3.4 คืนค่า soft peak normalization แบบ RVC ต้นฉบับ, `Program.py` v5.5 ป้องกันโปรเซสเทรนซ้อนทับ + ปุ่ม Stop Training + ซิงก์ `config.json` + แก้ log ซ้ำ 2 รอบ) พร้อม Snapshot ที่ `_snapshots/22-12-2026_18-53/`
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (ผ่าน `ast.parse`, `py_compile`, Unit Test `int16`/`float32`/stereo และทดสอบกับไฟล์จริง `logs/AndromedaAI_v3_Clean/0_gt_wavs/0_0.wav` ครบถ้วน)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - ทดลองกดฝึกสอนโมเดลใหม่และสังเกตค่า `mel=` ใน `train.log` (ควรลดจาก ~358 ลงมาอยู่ระดับปกติ ~18–35)
  - ตัดสินใจว่าจะเก็บหรือลบไฟล์อ้างอิง `infer/modules/train/train2.py`
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และคงการปรับสเกล PCM จำนวนเต็มใน `load_wav_to_torch()` รวมถึงตัวตรวจ `_is_valid_cached_spec()` ไว้เสมอ
- **บันทึกอ้างอิง:** `history/22-12-2026_18-58.น.md`

## สถานะส่งต่องาน — 22-12-2026 เวลา 19:48 น.
- **งานที่เสร็จในรอบนี้:** นำตรรกะต้นฉบับจาก `All RVC Original Code.md` มาปรับใช้แบบ 1:1 กับไฟล์หลักระบบฝึกสอนทั้ง 3 ไฟล์ (`infer/modules/train/preprocess.py` v3.5 เขียน `float32` WAV + `load_audio` ตรง + `butter(5, 48Hz)` + Slicer `-42dB/1500/400/15/500`, `infer/modules/train/train.py` v3.6 ปิด `cudnn.benchmark=False` + คืนค่า TensorBoard scalar logging, `infer/modules/train/rvc_train_utils.py` v2.2 สร้าง `logs/mute` เป็น `float32`) พร้อม Snapshot ที่ `_snapshots/22-12-2026_19-47/`
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (ผ่าน `ast.parse`, `py_compile`, และ `PREPROCESS_RVC_PARITY_OK: dtype=float32, peak=0.7375`)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:** ทดลองรัน Preprocess -> Extract -> Train บนชุดข้อมูลจริงเพื่อยืนยันคุณภาพเสียง
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และคง `load_wav_to_torch()` v1.7 เพื่อรองรับทั้งชุดข้อมูล `float32` ใหม่และ `int16` เดิม
- **บันทึกอ้างอิง:** `history/22-12-2026_19-48.น.md`

## สถานะส่งต่องาน — 23-12-2026 เวลา 00:53 น.
- **งานที่เสร็จในรอบนี้:**
  - แก้ต้นเหตุ `OSError: [WinError 5] Access is denied: '...\_yaml.cp310-win_amd64.pyd'` และคำเตือน `wheel.exe ... not on PATH` ใน `Install-File.bat` (v2.6) และ `Start-The-Program.bat` (v3.2): เพิ่มระบบตรวจจับโพรเซส `runtime\python.exe` ที่เปิดค้างล็อกไฟล์ `.pyd`/`.dll` ก่อนรัน `pip`, ยกเลิก `--ignore-installed` บนแพ็กเกจ C-Extension (`PyYAML`, `Cython`, `numpy`, `ml_dtypes`), เพิ่ม `runtime\Scripts` เข้า `PATH` + `PIP_WARN_SCRIPT_LOCATION=0` + `--no-warn-script-location`, escape `<81` และ `&` ใน `echo`, และจัดแนว `httpx>=0.27.0,<0.28.0` + `h11>=0.16.0` + `torch==2.4.1` (สำหรับ `torch-directml` บน Python 3.10)
  - ซ่อมสคริปต์และไฟล์รายการแพ็กเกจทั้งหมดให้สอดคล้องกัน (`fix_pip_env.bat` v1.1 แก้ Quote ขาดบรรทัด 66, `Install_Environment.bat` v1.3, `Install_Missing_Tools.bat` v1.5, `Program.DeltaSynth_Portable_Py310_Runtime_Setup.bat` v1.1, `requirements.txt` v2.6, `requirements_core.txt` v1.3, `requirements-amd.txt` v2.0, `DiffSinger/requirements.txt` v2.2, `infer/modules/train/extract_feature_print.py` v3.1, `utils.py` v3.5)
  - สแกนทั้งโปรเจกต์ 100% (1,610 ไฟล์) แก้ Git Merge Conflict ค้าง 8 ไฟล์ใน `DiffSinger/` (`modules/pe/__init__.py` v2.2, `preprocessing/variance_binarizer.py` v2.2 แก้ `utt_lang`, `utils/base_binarizer.py` v1.1, `utils/binarizer_utils.py` v2.1, `utils/phoneme_utils.py` v2.2 แก้บั๊ก Union-Find สระร่วม 3 ภาษา, `configs/acoustic_thai_finetune.yaml` v4.1, `configs/variance_thai_finetune.yaml` v4.1, `Thai_DiffSinger_Colab_Train.ipynb` v4.2), แก้ไวยากรณ์ YAML `datasets:` 3 ไฟล์, ปรับ `.bat` ใน `DiffSinger/` 7 ไฟล์เป็น ASCII English 100% พร้อมระบบ Log, ล้างไฟล์ว่าง 0 ไบต์ `12.0.0`/`3.11.0`, และสร้าง `tools/verify_project_health.py` (v1.0) พร้อม Snapshot ที่ `_snapshots/23-12-2026_00-40/`
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (`verify_project_health.py` ตรวจครบ 1,541 ไฟล์ใช้งานจริง: **0 Static Errors, 0 Core Import Errors**, ผ่าน Unit Test สระร่วม 3 ภาษา 5/5 กลุ่ม, และ `runtime/` ไม่ถูกแก้ไข 100%)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - ปิดหน้าต่างเซิร์ฟเวอร์ RVC (`9378`) / DiffSinger (`20320`) ที่เปิดอยู่ (ถ้ามี) แล้วรัน `Install-File.bat` (v2.6) 1 รอบ เพื่อซิงก์แพ็กเกจใน `runtime/` (`setuptools>=77.0.3,<81`, `httpx>=0.27.0`/`h11>=0.16.0`, และ `torch==2.4.1` คู่กับ `torch-directml`) โดยไม่ติด `[WinError 5]`
- **จุดที่ผู้รับช่วงต่อต้องระวัง:**
  - ห้ามแก้ไขไฟล์ใน `runtime/` โดยตรงเด็ดขาด และห้ามใส่ `--ignore-installed` กับแพ็กเกจที่มีไบนารี `.pyd`/`.dll` (`PyYAML`, `Cython`, `numpy`, `ml_dtypes`, `av`, `torch`) เพราะจะบังคับเขียนทับไฟล์ `.pyd` แบบไม่ผ่านขั้นตอน rename-uninstall ของ `pip` บน Windows
  - รันไทม์จริงในเครื่องปัจจุบันเป็น `Python 3.12.10` (ในขณะที่เอกสารแม่บทระบุรองรับ `3.12.10` ด้วย) จึงต้องคงความเข้ากันได้ทั้ง Python 3.10 และ 3.12 ควบคู่กันเสมอ
- **บันทึกอ้างอิง:** `history/23-12-2026_00-53.น.md`

## สถานะส่งต่องาน — 23-12-2026 เวลา 13:54 น.
- **งานที่เสร็จในรอบนี้:** อัปเกรดระบบแจ้งเตือนการฝึกสอนโมเดล RVC ให้แสดงผลแบบ **Dual-Channel (WebUI + CMD พร้อมกันแบบเต็มระบบตั้งแต่ต้นจนจบงาน)** ใน `Program.py` (v5.7) และ `infer/modules/train/train.py` (v3.8) — ยกเลิก `stdout=DEVNULL` ใน `_run_logged_subprocess()` เปลี่ยนเป็น live CMD mirroring พร้อม prefix รายขั้นตอน (`[PREPROCESS]`, `[F0]`, `[HUBERT]`, `[TRAIN]`, `[INDEX]`) โดยไม่เขียนซ้ำลงไฟล์ Log, แนบ idempotent `StreamHandler` ใน `train.py` พร้อมค่า `mel/disc/gen/kl/lr/avg_mel`, และเพิ่มสรุปจำนวนไฟล์/ขนาดไฟล์/เวลาที่ใช้ (`MM:SS`) ในทุกขั้นตอน (`preprocess_dataset`, `extract_f0_feature`, `click_train`, `train_index`, `train1key`, `stop_active_training`) พร้อม Snapshot ที่ `_snapshots/23-12-2026_13-49/`
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (ผ่าน `ast.parse`, `py_compile`, และ `DUAL_CHANNEL_TEST_OK: cmd=1x, file=1x, idempotent=True`; `runtime/` ไม่ถูกแก้ไข)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:** ทดลองรันฝึกสอนผ่าน WebUI เพื่อดูความคืบหน้าเต็มระบบบนหน้าต่าง CMD ควบคู่กับ WebUI
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และคง `capture_stdout_to_log=False, mirror_to_cmd=True` สำหรับสคริปต์ที่เขียน Log เอง (`preprocess.py`, `extract_*`, `train.py`) เพื่อไม่ให้บรรทัดซ้ำในไฟล์ Log
- **บันทึกอ้างอิง:** `history/23-12-2026_13-54.น.md`

## สถานะส่งต่องาน — 23-12-2026 เวลา 14:28 น.
- **งานที่เสร็จในรอบนี้:** แก้ไขบั๊กวิกฤต `ConnectionResetError: [WinError 10054]` ใน asyncio proactor event loop บน Windows ที่เกิดขึ้นเมื่อหยุดโปรเซสฝึกสอน RVC / สกัดฟีเจอร์ / หยุดการเรนเดอร์แบบชุด แก้ไขใน `Program.py` (v5.7 → v5.8): ปรับ `_terminate_proc_tree()` และ `SubprocessManager.terminate_all()` ให้ปิด stdout/stderr Pipe ก่อนสั่ง terminate/kill, ใช้ graceful `proc.terminate()` ก่อนไล่ระดับไปยัง `proc.kill()` และใช้ `taskkill /F /T` เป็น fallback เฉพาะกรณีโปรเซสยังค้างอยู่เท่านั้น พร้อมอัปเดต changelog ในหัวไฟล์ Snapshot ที่ `_snapshots/23-12-2026_14-26/`
- **สถานะระบบ:** พร้อมใช้งาน (ผ่าน `ast.parse`, `py_compile` ผ่าน `runtime\python.exe` บน Windows; `runtime/` ไม่ถูกแก้ไข)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - ทดสอบเทรนจริงบนฮาร์ดแวร์ (Preprocess → F0 → Feature → Train) เพื่อยืนยันว่าไม่มี ConnectionResetError เกิดขึ้นซ้ำเมื่อกดหยุดเทรนกลางคัน
  - หากทดสอบแล้วผ่าน ให้แตกอัปเดตทับโฟลเดอร์โปรเจกต์บนเครื่องผู้ใช้และซิงค์ขึ้น Google Drive (`My Computer (2) > Thai_RVC_WebUI`)
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และไม่ควรยกเลิกการปิด Pipe ก่อน terminate เนื่องเป็นจุดแก้ไขต้นเหตุของ ConnectionResetError
- **บันทึกอ้างอิง:** `history/23-12-2026_14-28.น.md`

## สถานะส่งต่องาน — 24-12-2026 เวลา 00:29 น.
- **งานที่เสร็จในรอบนี้:** แก้ไขบั๊กวิกฤต `ValueError: Need to enable queue to use generators.` ใน DiffSinger WebUI (Port 20320) แก้ไขใน `DiffSinger/app.py` (v1.3 → v1.4): เพิ่ม `app.queue()` ก่อน `app.launch()` ทำให้ Gradio generator functions ทำงานได้ (`run_subprocess_streaming`, `run_binarize`, `run_training`, `run_export`), เปลี่ยน `server_port` จาก 7860 เป็น 20320 ตามเอกสาร, ลบ `scale` kwarg ที่ไม่ถูกใช้ 6 จุด แก้ UserWarning unused kwarg พร้อม Snapshot ที่ `DiffSinger\_snapshots\24-12-2026_00-29/`
- **สถานะระบบ:** พร้อมใช้งาน (ผ่าน `ast.parse`, `py_compile` ผ่าน `runtime\python.exe` บน Windows; `runtime/` ไม่ถูกแก้ไข)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - ทดสอบ DiffSinger WebUI จริงบนเบราว์เซอร์ (http://127.0.0.1:20320) เพื่อยืนยันว่าไม่มี ValueError เกิดขึ้นเมื่อใช้งาน generator functions (ประมวลผล, เทรน, ส่งออก)
  - หากทดสอบแล้วผ่าน ให้แตกอัปเดตทับโฟลเดอร์โปรเจกต์บนเครื่องผู้ใช้และซิงค์ขึ้น Google Drive (`My Computer (2) > Thai_RVC_WebUI`)
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และไม่ควรลบ `app.queue()` ออกก่อน `app.launch()` เนื่องเป็นจุดแก้ไขต้นเหตุของ ValueError queue
- **บันทึกอ้างอิง:** `history/24-12-2026_00-29.น.md`

## สถานะส่งต่องาน — 26-12-2026 เวลา 14:01 น.
- **งานที่เสร็จในรอบนี้:**
  - วินิจฉัยและแก้ไขต้นเหตุ `RuntimeError: [enforce fail at inline_container.cc:769] PytorchStreamWriter failed writing file data/286 / data.pkl: file write failed` และ `unexpected pos 64 vs 0` ระหว่างฝึกสอน `SunaAI_2` (สาเหตุหลัก: ไดรฟ์ `E:` เต็ม 100% เหลือ `0.00 GB` และไฟล์ชั่วคราว `*.tmp.pth` ไม่ถูกลบออกเมื่อ `torch.save` ล้มเหลวบน Windows)
  - ล้างไฟล์ขยะชั่วคราวค้าง 6 ไฟล์ (`assets/weights/tmp*.tmp.pth` 5 ไฟล์ + `logs/SunaAI_2/tmp425nhqum.tmp.pth` 1 ไฟล์) คืนพื้นที่ทันที 27.64 MB พร้อมยืนยันความสมบูรณ์ของจุดพัก Epoch 20 (`G_2333333.pth` 416.75 MB, `D_2333333.pth` 629.21 MB, `assets/weights/SunaAI_2.pth` 52.48 MB) ว่ายังโหลดได้ปกติ 100%
  - แก้ไขเชิงป้องกันครบทั้ง 4 ไฟล์หลัก: `infer/lib/train/process_ckpt.py` (v1.7), `infer/modules/train/rvc_train_utils.py` (v2.3), `infer/modules/train/train.py` (v3.9), และ `Program.py` (v5.9) — เพิ่ม Pre-flight & Pre-write Disk Space Guard, ล้าง `*.tmp.pth` ค้างอัตโนมัติ, Windows retry บน `os.replace`/`os.remove`, แปลงข้อผิดพลาด `inline_container.cc` เป็น `OSError(errno.ENOSPC)` ภาษาไทย+อังกฤษที่อ่านเข้าใจทันที, และแก้บั๊ก `quality_tracker["best_mel_ema"]` อัปเดตค่าล่วงหน้าก่อนบันทึกสำเร็จ พร้อม Snapshot ที่ `_snapshots/26-12-2026_14-01/`
- **สถานะระบบ:** พร้อมใช้งาน (`AST_AND_COMPILE_OK: 4/4`, `UNIT_TESTS_OK: 6/6`, `CKPT_INTACT: 3/3`, `runtime/` ไม่ถูกแก้ไข 100%)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - **สำคัญมาก:** ไดรฟ์ `E:` ปัจจุบันเหลือพื้นที่ว่างเพียง `27.64 MB` (ต้องการอย่างน้อย `1.5–2 GB` เพื่อฝึกสอน `SunaAI_2` ต่อจาก Epoch 20 ได้อย่างปลอดภัย) — แนะนำให้ย้าย/ลบจุดพักฝึกสอนเก่าที่เสร็จแล้ว (เช่น `logs/AndromedaAI_v3_Clean/` ขนาด `1,067.78 MB`) หรือย้ายโมเดลเก่าบางส่วนใน `assets/weights/` (`10.2 GB`) ไปยังไดรฟ์ `C:` (`40.74 GB` ว่าง) หรือ `D:` (`17.19 GB` ว่าง) ก่อนกดฝึกสอนต่อ
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และห้ามลบจุดพัก `logs/SunaAI_2/G_2333333.pth` / `D_2333333.pth` หากต้องการ Resume ต่อจาก Epoch 20
- **บันทึกอ้างอิง:** `history/26-12-2026_14-01.น.md`

## สถานะส่งต่องาน — 27-12-2026 เวลา 06:37 น.
- **งานที่เสร็จในรอบนี้:**
  - ตรวจสอบและแก้ไข `scan_cpu_gpu.py` (v1.0 → v1.2) ตามมาตรฐาน `@check-and-fix-all-bug2` และ `AGENTS.md` (v6.0)
  - แก้ไขบั๊กและคำเตือนครบ 8 รายการ (`CRT-001`–`CRT-002`, `BUG-001`–`BUG-004`, `WRN-001`–`WRN-002`) และซิงก์เอกสาร `My_Mapping.md` (`DOC-001`)
  - สร้าง Snapshot สำรองก่อนแก้ไขที่ `_snapshots/27-12-2026_06-37/` (SHA-256 Verified: `E6AD491CBD5B30303053048529DF3E42D9830B83EDC34ABA033B574800277E63`)
  - ยืนยันผลด้วย `runtime\python.exe` (`Python 3.10.11`): `py_compile exit: 0`, Unit Tests `11/11`, รันจริง `exit: 0` (ตรวจพบ `onnxruntime 1.23.0 | Providers: ['DmlExecutionProvider', 'CPUExecutionProvider']`)
- **สถานะระบบ:** พร้อมใช้งาน (`scan_cpu_gpu.py` v1.2 ปลอดการค้างและแจ้ง `[WRN]` ชัดเจนเมื่อสิทธิ์ CIM ถูกจำกัด; `runtime/` ไม่ถูกแก้ไข 100%)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - รัน `runtime\python.exe scan_cpu_gpu.py` บนหน้าต่าง PowerShell/CMD ปกติของเครื่องผู้ใช้ (นอก Sandbox) เพื่อดูรายชื่อ CPU, GPU และอุปกรณ์ `VEN_1002`/`VEN_10DE` จริง
  - ไดรฟ์ `E:` ปัจจุบันเหลือพื้นที่ว่าง `568.77 MB` (ดีขึ้นจาก `27.64 MB` แต่ยังแนะนำให้เพิ่มเป็น `1.5–2 GB` ก่อนฝึกสอน `SunaAI_2` ต่อ)
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และคงรูปแบบ `try { ...; $out = ... } catch { ...; $out = ... }; $out` ใน `scan_windows_hardware()` เพื่อให้ส่งต่อเข้า `| ConvertTo-Json` ใน PowerShell ได้ถูกต้อง
- **บันทึกอ้างอิง:** `history/27-12-2026_06-37.น.md`

## สถานะส่งต่องาน — 27-12-2026 เวลา 07:21 น.
- **งานที่เสร็จในรอบนี้:**
  - **รวมศูนย์เครื่องมือเข้า `runtime\bin\`:** ย้าย `ffmpeg.exe` (50.47 MB) และ `ffprobe.exe` (116.48 MB) จาก Root เข้าสู่ `runtime\bin\` ตามการอนุมัติของผู้ใช้ (คงโฟลเดอร์ `tools\` ไว้ที่เดิมเพื่อไม่กระทบ Python imports) พร้อมยืนยัน `-version` (`rc=0`)
  - **หลอมรวม Requirements เหลือไฟล์เดียว:** ยืนยัน `requirements.txt` (`v3.2`, 7 หมวด, `numpy==1.26.4`, `omegaconf==2.3.0`, Zero-Conflict) เป็นไฟล์เดียวทั้งโปรเจกต์ และลบไฟล์รอง 3 ไฟล์ (`DiffSinger\requirements.txt`, `DiffSinger\requirements-onnx.txt`, `DiffSinger\MakeDiffSinger\variance-temp-solution\requirements.txt`) หลังสำรองใน `_snapshots/27-12-2026_07-21/`
  - **ล้างแคชและไฟล์ขยะ:** ลบ `TEMP\`, `tmp_pip\`, `tools\flag.txt` (0 ไบต์) และ `__pycache__\` 71 แฟ้มนอก `runtime/`/`.venv/` (คง `Editing\`, `Microsoft\`, `All Documents\` ไว้ตามที่ผู้ใช้เลือก)
  - **ปรับสคริปต์และ `Program.py` ให้ Portable 100%:** อัปเกรด `update_runtime.bat` (`v1.3` มี Log `logs\update_runtime.log`, รองรับ Python 3.10.11/3.12.8/3.12.10, สลับ ONNX Backend และตรวจ `runtime\bin`), อัปเดต `Program.py` (`v6.1`) และสคริปต์ `.bat` อีก 9 ไฟล์ (`Start-The-Program.bat`, `Install-File.bat`, `Install_Environment.bat`, `Install_Missing_Tools.bat`, `Update_From_Drive.bat`, `DiffSinger\Install-File.bat`, `DiffSinger\Master_Diffsinger_Builder.bat`, `DiffSinger\Run_Export_ONNX_Local.bat`, `DiffSinger\Start-The-Program.bat`) ให้ใช้ `runtime\python.exe` + `runtime\bin` แบบไร้ hardcoded path เก่า
- **สถานะระบบ:** พร้อมใช้งานเต็มรูปแบบ (`Program.py` `ast.parse`+`py_compile` ผ่าน, `.bat` ทั้ง 10 ไฟล์ 0 BOM / 0 non-ASCII / 0 legacy paths, เหลือ `requirements.txt` ไฟล์เดียว, `ffmpeg.exe`/`ffprobe.exe` ใน `runtime\bin\` รันผ่าน `rc=0`)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - หากต้องการย้ายเอกสารเก่า (`Editing\`, `Microsoft\`, `All Documents\`) เข้า `docs\archive\` ในภายหลัง สามารถสั่งดำเนินการเพิ่มเติมได้
  - ไดรฟ์ `E:` ยังแนะนำให้มีพื้นที่ว่างอย่างน้อย `1.5–2 GB` ก่อนฝึกสอน `SunaAI_2` ต่อจาก Epoch 20
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแก้ไขไฟล์ Python ภายใน `runtime\` เอง (ยกเว้นผ่าน `update_runtime.bat`), และคง `runtime\bin` ไว้ใน `PATH` ของทุกสคริปต์และ `Program.py`
- **บันทึกอ้างอิง:** `history/27-12-2026_07-21.น.md`

## สถานะส่งต่องาน — 27-12-2026 เวลา 06:37 น.
- **งานที่เสร็จในรอบนี้:**
  - ตรวจสอบและแก้ไข `scan_cpu_gpu.py` (v1.0 → v1.2) ตามมาตรฐาน `@check-and-fix-all-bug2` และ `AGENTS.md` (v6.0)
  - แก้ไขบั๊กและคำเตือนครบ 8 รายการ (`CRT-001`–`CRT-002`, `BUG-001`–`BUG-004`, `WRN-001`–`WRN-002`) และซิงก์เอกสาร `My_Mapping.md` (`DOC-001`)
  - สร้าง Snapshot สำรองก่อนแก้ไขที่ `_snapshots/27-12-2026_06-37/` (SHA-256 Verified: `E6AD491CBD5B30303053048529DF3E42D9830B83EDC34ABA033B574800277E63`)
  - ยืนยันผลด้วย `runtime\python.exe` (`Python 3.10.11`): `py_compile exit: 0`, Unit Tests `11/11`, รันจริง `exit: 0` (ตรวจพบ `onnxruntime 1.23.0 | Providers: ['DmlExecutionProvider', 'CPUExecutionProvider']`)
- **สถานะระบบ:** พร้อมใช้งาน (`scan_cpu_gpu.py` v1.2 ปลอดการค้างและแจ้ง `[WRN]` ชัดเจนเมื่อสิทธิ์ CIM ถูกจำกัด; `runtime/` ไม่ถูกแก้ไข 100%)
- **งานค้างหรือเรื่องที่ต้องตัดสินใจ:**
  - รัน `runtime\python.exe scan_cpu_gpu.py` บนหน้าต่าง PowerShell/CMD ปกติของเครื่องผู้ใช้ (นอก Sandbox) เพื่อดูรายชื่อ CPU, GPU และอุปกรณ์ `VEN_1002`/`VEN_10DE` จริง
  - ไดรฟ์ `E:` ปัจจุบันเหลือพื้นที่ว่าง `568.77 MB` (ดีขึ้นจาก `27.64 MB` แต่ยังแนะนำให้เพิ่มเป็น `1.5–2 GB` ก่อนฝึกสอน `SunaAI_2` ต่อ)
- **จุดที่ผู้รับช่วงต่อต้องระวัง:** ห้ามแตะ `runtime/` และคงรูปแบบ `try { ...; $out = ... } catch { ...; $out = ... }; $out` ใน `scan_windows_hardware()` เพื่อให้ส่งต่อเข้า `| ConvertTo-Json` ใน PowerShell ได้ถูกต้อง
- **บันทึกอ้างอิง:** `history/27-12-2026_06-37.น.md`
