# Police Gold Store — Detection Demo (V3)

เว็บเดโมสำหรับตรวจจับวัตถุจากภาพและวิดีโอ CCTV ของร้านทอง โดยใช้ YOLO11n และ FastAPI สำหรับการสาธิตการตรวจจับ 3 คลาส: `knife`, `weapon`, `helmet`.

## 1. ติดตั้งและรันบน Mac

```bash
git clone -b feature/police-overfit-v3 https://github.com/tangIwza/Police_Gold_store_Project.git
cd Police_Gold_store_Project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r results/yolov5/requirements.txt
python -m pip install 'torch==2.7.0' 'ultralytics==8.3.134' fastapi uvicorn python-multipart
python -m uvicorn server:app --host 127.0.0.1 --port 8076
```

เปิด [http://localhost:8076](http://localhost:8076) บนเครื่องที่รันเซิร์ฟเวอร์ แล้วเลือกโมเดล `clip_overfit_yolo11n_reviewed_v3.pt` จากตัวเลือกโมเดล หากมีเซิร์ฟเวอร์พอร์ตนี้รันอยู่แล้ว ไม่ต้องเปิดอีกตัว

## 2. โมเดลที่รวมอยู่ใน branch

| File | คำอธิบาย |
| --- | --- |
| `models/clip_overfit_yolo11n_reviewed_v2.pt` | รุ่นเดิมสำหรับเปรียบเทียบ |
| `models/clip_overfit_yolo11n_reviewed_v3.pt` | รุ่นปรับ label เพิ่มจากคลิปเป้าหมาย 4 คลิป (30 epochs) |

V3 เทรนจากชุดทดลอง 58 ภาพ ซึ่งรวมเฟรมภาพเต็ม ภาพ crop และตัวอย่างแก้ false positive จาก V2 เพื่อปรับปรุงการสาธิตบนคลิปเดิม ไม่จำเป็นต้องเทรนโมเดลใหม่เพื่อเปิดเดโม

## 3. วิดีโอสำหรับเดโม

ดาวน์โหลดคลิปต้นฉบับทั้ง 4 จาก Google Drive ของโปรเจกต์ (ลิงก์รอการยืนยันจากผู้ดูแล) แล้วนำไฟล์ MP4 ไปวางในโฟลเดอร์ `uploads/` ของโปรเจกต์ โดยใช้ชื่อดังนี้:

- `Drive_01_ร้านทอง_เคาน์เตอร์.mp4`
- `Drive_02_ร้านทอง_ในร้าน.mp4`
- `Drive_03_ร้านทอง_มุมสูง.mp4`
- `Drive_04_หน้าร้าน.mp4`

หากชื่อไฟล์ที่ดาวน์โหลดแตกต่าง ให้เปลี่ยนชื่อให้ตรงตามรายการนี้หรืออัปโหลดคลิปที่ต้องการผ่านหน้าเว็บ จากนั้นเปิดเว็บ เลือก V3 แล้วเลือกวิดีโอที่ต้องการตรวจสอบ คลิปไม่ได้รวมอยู่ใน commit นี้

## 4. ผลเปรียบเทียบจากเฟรมที่ตรวจทานในชุดคลิปเดโม

เปรียบเทียบที่ confidence threshold 0.25 และ IoU >= 0.5 บนตัวอย่างเฟรมที่มี label ตรวจทานแล้ว (13 เฟรมจากทั้ง 4 คลิป):

| คลาส | V2 | V3 |
| --- | ---: | ---: |
| Weapon (matched boxes) | 5/12 | 11/12 |
| Helmet (matched boxes) | 2/6 | 6/6 |

**ข้อจำกัด:** จุดประสงค์ของการเทรนนี้เป็นการ overfit เพื่อสาธิตบนคลิปที่กำหนด โดย train และ validation ใช้ชุดเดียวกัน ผลข้างต้นจึงไม่ใช่ความแม่นยำกับวิดีโอใหม่หรือการรับรองการใช้งานจริง ต้องทดสอบกับชุดข้อมูลแยกก่อนนำไปใช้งานในสถานการณ์จริง
