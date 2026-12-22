# Police Gold Store — Detection Demo (V3)

เว็บเดโมสำหรับตรวจจับวัตถุจากภาพและวิดีโอ CCTV ของร้านทอง โดยใช้ YOLO11n และ FastAPI สำหรับการสาธิตการตรวจจับ 3 คลาส: `knife`, `weapon`, `helmet`.

## 1. ติดตั้งและรัน (เครื่องใหม่)

ต้องมี Git, Python 3.12 และอินเทอร์เน็ตสำหรับดาวน์โหลด dependency และส่วนประกอบ UI จาก CDN. ใช้คำสั่งที่ตรงกับระบบปฏิบัติการของคุณ:

**macOS / Linux**

```bash
git clone -b feature/police-overfit-v3 https://github.com/tangIwza/Police_Gold_store_Project.git
cd Police_Gold_store_Project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-demo.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8076
```

**Windows (PowerShell)**

```powershell
git clone -b feature/police-overfit-v3 https://github.com/tangIwza/Police_Gold_store_Project.git
cd Police_Gold_store_Project
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8076
```

เปิด [http://localhost:8076](http://localhost:8076) ในเบราว์เซอร์บนเครื่องที่รันเซิร์ฟเวอร์. รุ่น V3 ถูกตั้งเป็นค่าเริ่มต้นเมื่อเริ่มเซิร์ฟเวอร์ใหม่ (หากต้องการเปรียบเทียบให้เลือก V2 จาก Model selector). หากพอร์ตถูกใช้งานอยู่แล้ว ให้ใช้เว็บที่เปิดอยู่หรือตรวจสอบว่าเป็นเซิร์ฟเวอร์ของโปรเจกต์นี้ก่อนเปิดอีก instance. ตรวจสุขภาพจาก [API status](http://localhost:8076/api/status) ได้; ตรวจสอบว่า `model_name` เป็น `clip_overfit_yolo11n_reviewed_v3.pt` และ `classes` มี knife/weapon/helmet.

## 2. โมเดลที่รวมอยู่ใน branch

| File | คำอธิบาย |
| --- | --- |
| `models/clip_overfit_yolo11n_reviewed_v2.pt` | รุ่นเดิมสำหรับเปรียบเทียบ |
| `models/clip_overfit_yolo11n_reviewed_v3.pt` | รุ่นปรับ label เพิ่มจากคลิปเป้าหมาย 4 คลิป (30 epochs) |

V3 เทรนจากชุดทดลอง 58 ภาพ ซึ่งรวมเฟรมภาพเต็ม ภาพ crop และตัวอย่างแก้ false positive จาก V2 เพื่อปรับปรุงการสาธิตบนคลิปเดิม ไม่จำเป็นต้องเทรนโมเดลใหม่เพื่อเปิดเดโม

## 3. วิดีโอสำหรับเดโม (ดาวน์โหลดเฉพาะ 4 ไฟล์นี้)

แหล่งไฟล์: [Google Drive — Video](https://drive.google.com/drive/folders/1zBm3nBaX0Wt2LSREYqDtvuUQpteNq64U).

เลือกดาวน์โหลดเฉพาะ MP4 สี่ไฟล์ในตาราง ไม่ต้องดาวน์โหลดโมเดล ONNX, notebook, รูป หรือไฟล์รายงานจาก Drive (โมเดลที่ใช้มีใน Git อยู่แล้ว). นำทั้งสี่ไฟล์ไปใส่ในโฟลเดอร์ `uploads/` ของโปรเจกต์ (สร้างโฟลเดอร์หากยังไม่มี) และเปลี่ยนชื่อตามคอลัมน์ขวา:

| ไฟล์ต้นทาง Google Drive | ชื่อไฟล์ปลายทางใน `uploads/` |
| --- | --- |
| `EBZgbTbBiEg_00m18s-00m42s.mp4` | `Drive_01_ร้านทอง_เคาน์เตอร์.mp4` |
| `hmOw0i250T4_01m45s-02m00s.mp4` | `Drive_02_ร้านทอง_ในร้าน.mp4` |
| `jd5Il6zSxAU_00m25s-00m35s.mp4` | `Drive_03_ร้านทอง_มุมสูง.mp4` |
| `pvqNOwUUMAk_00m23s-00m33s.mp4` | `Drive_04_หน้าร้าน.mp4` |

ตรวจสอบชื่อไฟล์จาก [Video API](http://localhost:8076/api/videos) หลังวางไฟล์ จากนั้น Refresh หน้าเว็บ → เลือกโมเดล V3 → เลือกคลิป Drive_01 ถึง Drive_04 → กดเล่น (หรือใช้ปุ่มอัปโหลดวิดีโอ). ทดสอบที่ confidence threshold `0.25` เพื่อเทียบผลเดิม. ไม่ต้องอัปโหลดคลิปซ้ำเข้า GitHub และไม่ต้องอัปโหลดไฟล์อื่นนอกเหนือจากไฟล์ที่ใช้สำหรับเดโม. โฟลเดอร์ต้นทางเป็นแบบแชร์ตามลิงก์; กรุณาอย่าแก้ไขหรือลบต้นฉบับ

## 4. ผลเปรียบเทียบจากเฟรมที่ตรวจทานในชุดคลิปเดโม

เปรียบเทียบที่ confidence threshold 0.25 และ IoU >= 0.5 บนตัวอย่างเฟรมที่มี label ตรวจทานแล้ว (13 เฟรมจากทั้ง 4 คลิป):

| คลาส | V2 | V3 |
| --- | ---: | ---: |
| Weapon (matched boxes) | 5/12 | 11/12 |
| Helmet (matched boxes) | 2/6 | 6/6 |

**ข้อจำกัด:** จุดประสงค์ของการเทรนนี้เป็นการ overfit เพื่อสาธิตบนคลิปที่กำหนด โดย train และ validation ใช้ชุดเดียวกัน ผลข้างต้นจึงไม่ใช่ความแม่นยำกับวิดีโอใหม่หรือการรับรองการใช้งานจริง ต้องทดสอบกับชุดข้อมูลแยกก่อนนำไปใช้งานในสถานการณ์จริง
