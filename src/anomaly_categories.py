"""
หมวดหมู่ Anomaly Detection ในวิดีโอ Surveillance
===============================================

1. 🏃‍♂️ พฤติกรรมเคลื่อนไหวผิดแบบ (Abnormal Motion)
   - วิ่งในพื้นที่เดิน (running in pedestrian area)
   - ขี่จักรยาน (cycling)
   - กระโดด (jumping)
   - เดินย้อนทิศทาง (walking against flow)
   - เดินเร็วผิดปกติ (abnormally fast walking)
   - เดินช้า/หยุดนิ่งนาน (loitering)

2. 📦 วัตถุผิดที่ผิดทาง (Object Anomalies)
   - กระเป๋าวางทิ้งไว้ (abandoned bags)
   - กล่อง/วัตถุตก (dropped objects)
   - รถขับผ่านในที่คนเดิน (vehicle in pedestrian area)
   - วัตถุแปลกปลอม (suspicious objects)

3. 🧍‍♂️ ความหนาแน่นผิดปกติ (Crowd Anomalies)
   - คนรวมตัวจำนวนมาก (crowd gathering)
   - คนล้มลงบนพื้น (person falling)
   - ความหนาแน่นผิดปกติ (abnormal density)
   - การแยกตัวจากกลุ่ม (separation from crowd)

4. 🔫 การกระทำผิดกฎหมาย (Illegal Activities)
   - การชกต่อย (fighting)
   - การขโมย (theft)
   - การใช้ปืนหรืออาวุธ (weapon use)
   - การทำลายทรัพย์สิน (vandalism)

5. 🔥 เหตุการณ์อันตราย (Dangerous Events)
   - ไฟไหม้ (fire)
   - ควัน (smoke)
   - น้ำท่วม (flooding)
   - การทะเลาะวิวาท (altercation)

6. 🧍‍♂️➡️🚶 การเคลื่อนไหวผิดเวลา (Temporal Anomalies)
   - คนเดินกลางคืนในพื้นที่ปิด (night activity in closed area)
   - เคลื่อนไหวผิดช่วงเวลา (activity at wrong time)
   - การเข้าออกผิดปกติ (abnormal entry/exit)

7. 🎭 พฤติกรรมทางสังคมผิดปกติ (Social Behavior Anomalies)
   - การติดตาม (stalking)
   - การรบกวน (harassment)
   - การแสดงออกผิดปกติ (abnormal gestures)

8. 🏗️ โครงสร้าง/สภาพแวดล้อมผิดปกติ (Structural Anomalies)
   - การเปลี่ยนแปลงโครงสร้าง (structural changes)
   - การปิดกั้นทางเดิน (blocked pathways)
   - ความเสียหายของสิ่งอำนวยความสะดวก (facility damage)
"""

# ตัวอย่างการตรวจจับ anomaly ใน UCSD dataset
UCSD_ANOMALIES = {
    "UCSDped1": {
        "normal": [
            "คนเดินปกติในทางเดิน",
            "คนเดินช้าๆ",
            "คนหยุดชั่วคราว"
        ],
        "anomaly": [
            "คนวิ่ง",
            "คนขี่จักรยาน", 
            "รถขับผ่าน",
            "คนลากกระเป๋า",
            "คนเดินย้อนทิศทาง",
            "คนกระโดด",
            "คนล้ม"
        ]
    },
    "UCSDped2": {
        "normal": [
            "คนเดินในทางเดิน",
            "คนหยุดรอ",
            "คนเดินช้า"
        ],
        "anomaly": [
            "คนวิ่ง",
            "รถขับผ่าน",
            "คนขี่สกู๊ตเตอร์",
            "คนลากกระเป๋าใหญ่",
            "คนเดินย้อนทิศทาง"
        ]
    }
}

def get_anomaly_description(anomaly_type):
    """
    รับคำอธิบายของ anomaly type
    """
    descriptions = {
        "running": "คนวิ่ง - พฤติกรรมเคลื่อนไหวผิดแบบ",
        "cycling": "คนขี่จักรยาน - วัตถุผิดที่ผิดทาง", 
        "vehicle": "รถขับผ่าน - วัตถุผิดที่ผิดทาง",
        "falling": "คนล้ม - ความหนาแน่นผิดปกติ",
        "loitering": "คนหยุดนิ่งนาน - พฤติกรรมเคลื่อนไหวผิดแบบ",
        "crowd": "คนรวมตัว - ความหนาแน่นผิดปกติ",
        "reverse_walking": "เดินย้อนทิศทาง - พฤติกรรมเคลื่อนไหวผิดแบบ"
    }
    return descriptions.get(anomaly_type, "ไม่ทราบประเภท")

def get_detection_methods():
    """
    วิธีการตรวจจับ anomaly ต่างๆ
    """
    return {
        "motion_based": {
            "description": "ตรวจจับจากการเคลื่อนไหว",
            "methods": ["optical flow", "motion vectors", "trajectory analysis"],
            "suitable_for": ["running", "cycling", "falling", "reverse_walking"]
        },
        "appearance_based": {
            "description": "ตรวจจับจากลักษณะภายนอก",
            "methods": ["autoencoder", "GAN", "feature extraction"],
            "suitable_for": ["vehicle", "abandoned_objects", "weapons"]
        },
        "temporal_based": {
            "description": "ตรวจจับจากเวลา",
            "methods": ["LSTM", "temporal modeling", "sequence analysis"],
            "suitable_for": ["loitering", "night_activity", "abnormal_timing"]
        },
        "crowd_based": {
            "description": "ตรวจจับจากกลุ่มคน",
            "methods": ["density estimation", "crowd flow", "social force models"],
            "suitable_for": ["crowd_gathering", "crowd_dispersion", "abnormal_density"]
        }
    } 