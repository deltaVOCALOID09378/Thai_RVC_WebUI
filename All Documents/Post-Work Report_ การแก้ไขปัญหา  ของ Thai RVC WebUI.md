# Post-Work Report: การแก้ไขปัญหา `fairseq` ของ Thai RVC WebUI

**ผู้ดำเนินการ:** Manus AI  
**ผู้รับงาน:** ท่านเดลต้า  
**สถานะ:** แก้ไขเชิงป้องกันใน launcher แล้ว แต่ยังไม่สามารถยืนยัน smoke test บน Windows ได้เนื่องจากช่องทางคำสั่งของเครื่องปลายทางปิดการเชื่อมต่อ

## สรุปผล

ต้นเหตุที่ยืนยันได้จากไฟล์โปรเจกต์คือ `requirements.txt` ประกาศ `fairseq==0.12.2` แต่ environment ที่ใช้เปิดโปรแกรมไม่มีแพ็กเกจดังกล่าว ทำให้ `Program.py` หยุดตั้งแต่ `import fairseq` และไม่สามารถเข้าสู่ขั้นตอนเริ่ม WebUI ได้

ได้แก้ไข `go-web.bat` แบบ surgical edit ให้เลือก interpreter เดียวกับ launcher ก่อน จากนั้นตรวจสอบ `import fairseq` และติดตั้ง `fairseq==0.12.2` เฉพาะเมื่อยังไม่มีแพ็กเกจ แล้วจึงเรียก `webui.py` ต่อไป การตรวจสอบใช้ `python -m pip` ผ่าน interpreter ที่เลือก เพื่อป้องกันการติดตั้งผิด environment โดยไม่ได้เพิ่มการ pin `setuptools<81` และไม่ได้แก้ logic ของโมเดลหรือ UI

## [Files Changed]

| ไฟล์ | การเปลี่ยนแปลง |
|---|---|
| `A:\Thai_RVC_WebUI\go-web.bat` | เพิ่มการเลือก `runtime\python.exe` หรือ system `python`, ตรวจ `import fairseq`, ติดตั้ง `fairseq==0.12.2` เมื่อขาด และหยุดพร้อมข้อความผิดพลาดที่ชัดเจนหากติดตั้งไม่สำเร็จ |
| `requirements.txt` | ไม่เปลี่ยนแปลง เพราะมี `fairseq==0.12.2` อยู่แล้ว |
| `Program.py` | ไม่เปลี่ยนแปลง เพื่อรักษา behavior เดิมและไม่ทำให้ dependency ที่ถูกใช้งานจริงกลายเป็น optional |
| `webui.py` | ไม่เปลี่ยนแปลง เพราะเป็น entry point ที่ launcher มาตรฐานเรียกใช้อยู่แล้ว |

## [Logic Altered]

ก่อนแก้ launcher เรียก `webui.py` ทันทีหลังเลือกเส้นทาง runtime แต่ไม่มี dependency bootstrap ทำให้ environment ที่ยังไม่สมบูรณ์ล้มเหลวด้วย `ModuleNotFoundError`

หลังแก้ launcher จะทำงานตามลำดับดังนี้:

1. เลือก `runtime\python.exe` หากมีอยู่ มิฉะนั้นใช้ `python` จาก PATH
2. เรียก `import fairseq` ด้วย interpreter ที่เลือก
3. หาก import ไม่สำเร็จ ให้เรียก `interpreter -m pip install fairseq==0.12.2`
4. หากติดตั้งสำเร็จ จึงเปิด `webui.py`; หากล้มเหลว ให้หยุดพร้อมรหัสผิดพลาดและข้อความที่ระบุสาเหตุ

การติดตั้งจะเกิดขึ้นเฉพาะเมื่อ import ไม่สำเร็จ จึงไม่ดาวน์โหลดซ้ำทุกครั้งที่เปิดโปรแกรมเมื่อ environment สมบูรณ์แล้ว

## [Performance / Stability Impact]

เมื่อ `fairseq` ถูกติดตั้งแล้ว การเปิดครั้งถัดไปจะเพิ่มเพียงการตรวจสอบ import ขนาดเล็กก่อนเริ่ม WebUI และไม่เพิ่มงาน inference, training, GPU allocation หรือ concurrency ใด ๆ

ในครั้งแรกที่ dependency ขาด launcher จะใช้เวลาเพิ่มตามการดาวน์โหลดและติดตั้งแพ็กเกจ ซึ่งเป็นต้นทุนที่จำเป็นเพื่อแก้ root cause การติดตั้งถูกผูกกับ interpreter เดียวกับการรันเพื่อลดความเสี่ยงของการติดตั้งลง Python คนละตัว

## [Verification Method]

ตรวจสอบแบบอ่านอย่างเดียวแล้วว่า `requirements.txt` ระบุ `fairseq==0.12.2`, `go-web.bat` ใช้ `runtime\python.exe` ก่อน system Python และ `webui.py` เป็น entry point มาตรฐาน จากนั้นตรวจทานเนื้อหา launcher หลังแก้ไขแล้ว พบว่าลำดับเลือก interpreter, import check, conditional install และ launch path อยู่ครบถ้วน

ยังไม่สามารถรันคำสั่งต่อไปนี้บนเครื่อง Windows ได้ เพราะช่องทาง remote command ปิดการเชื่อมต่อระหว่างการดำเนินงาน:

```bat
runtime\python.exe -c "import fairseq; print(fairseq.__file__)"
```

และ smoke test การเปิดพอร์ต 7897 ผ่าน `go-web.bat` ดังนั้นจึงยังไม่อ้างว่า runtime ติดตั้งสำเร็จหรือ WebUI เปิดใช้งานผ่านการทดสอบจริงแล้ว

## [Compatibility]

การแก้ไขคง version `fairseq==0.12.2` ให้ตรงกับ manifest เดิมและชุด DirectML ที่ระบุใน `environment_dml.yaml` โดยไม่บังคับ `setuptools<81` คำเตือน `pkg_resources` จึงยังอาจปรากฏจากภายในแพ็กเกจเก่า แต่ไม่ได้ถูกใช้เป็นเหตุผลให้ลด version ของ setuptools ซึ่งอาจกระทบ dependency อื่น

launcher ยังคงใช้ `webui.py` และ port 7897 เหมือนเดิม ไม่เปลี่ยน data format, model path, UI contract หรือ workflow การทำงานของ RVC

## [Residual Risks]

ความเสี่ยงหลักที่ยังค้างคือยังไม่ได้ยืนยันว่า embedded runtime หรือ system Python บนเครื่องจริงมี Python version และ architecture ที่ติดตั้ง `fairseq==0.12.2` ได้ รวมทั้งยังไม่ได้ยืนยัน compatibility ระหว่าง fairseq, Torch และ NumPy ของ environment นั้นแบบ runtime จริง

หากผู้ใช้ยังเรียก `Program.py` โดยตรงแทน `go-web.bat`, การแก้ launcher นี้จะไม่ถูกเรียกใช้ และ `Program.py` อาจยังพบ `ModuleNotFoundError` ใน environment ที่ขาด fairseq การใช้งานมาตรฐานจึงควรเริ่มผ่าน `go-web.bat` ซึ่งเรียก `webui.py` ตามโครงสร้างปัจจุบันของโปรเจกต์

## Files Not Changed

ไม่ได้เปลี่ยน `AGENT.md`, `CLAUDE.md`, `requirements.txt`, `Program.py`, `webui.py`, โมเดล, asset, หรือโฟลเดอร์ runtime โดยตรง นอกจากการเปลี่ยนแปลงข้อความใน launcher ที่ระบุไว้ข้างต้น

