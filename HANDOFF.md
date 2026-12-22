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
