from ultralytics import YOLO
import cv2
import pandas as pd
import numpy as np
import os
from datetime import datetime
import math

# ==========================================
# CONFIG
# ==========================================

MODEL = "yolov8n.pt"

VIDEO_SOURCE = 0
# VIDEO_SOURCE = "assets/traffic.mp4"(if you want to use a video file instead of webcam)

LINE_Y = 400

PIXEL_TO_METER = 0.05

os.makedirs("outputs/screenshots", exist_ok=True)
os.makedirs("outputs/recordings", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# ==========================================
# LOAD MODEL
# ==========================================

model = YOLO(MODEL)

# ==========================================
# VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_SOURCE)


width = int(cap.get(3))
height = int(cap.get(4))

writer = cv2.VideoWriter(
    "outputs/recordings/output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    20,
    (width,height)
)

# ==========================================
# TRACKING DATA
# ==========================================

counted_ids = set()

speed_data = {}

vehicle_count = 0

vehicle_stats = {
    "car":0,
    "bus":0,
    "truck":0,
    "motorcycle":0
}

# COCO IDs

VEHICLES = [2,3,5,7]

# ==========================================
# LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml"
    )

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        cls = results[0].boxes.cls.cpu().numpy()

        for box,track_id,class_id in zip(
            boxes,
            ids,
            cls
        ):

            if int(class_id) not in VEHICLES:
                continue

            x1,y1,x2,y2 = map(int,box)

            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)

            track_id = int(track_id)

            label = model.names[int(class_id)]

            # Vehicle stats

            if label in vehicle_stats:
                vehicle_stats[label] += 1

            # Speed Estimation

            if track_id not in speed_data:

                speed_data[track_id] = {
                    "time":datetime.now(),
                    "pos":cy
                }

            else:

                dt = (
                    datetime.now() -
                    speed_data[track_id]["time"]
                ).total_seconds()

                dy = abs(
                    cy -
                    speed_data[track_id]["pos"]
                )

                meters = dy * PIXEL_TO_METER

                speed = (meters/max(dt,0.01))*3.6

                speed_data[track_id] = {
                    "time":datetime.now(),
                    "pos":cy
                }

                cv2.putText(
                    frame,
                    f"{speed:.1f} km/h",
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,255),
                    2
                )

            # Counting

            if cy > LINE_Y:

                if track_id not in counted_ids:

                    counted_ids.add(track_id)
                    vehicle_count += 1

                    cv2.imwrite(
                        f"outputs/screenshots/{track_id}.jpg",
                        frame
                    )

                    log = pd.DataFrame([[
                        datetime.now(),
                        track_id,
                        label
                    ]])

                    log.to_csv(
                        "logs/vehicle_log.csv",
                        mode="a",
                        header=not os.path.exists(
                            "logs/vehicle_log.csv"
                        ),
                        index=False
                    )

            cv2.rectangle(
                frame,
                (x1,y1),
                (x2,y2),
                (0,255,0),
                2
            )

            cv2.putText(
                frame,
                f"{label} #{track_id}",
                (x1,y2+20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,255,255),
                2
            )

    cv2.line(
        frame,
        (0,LINE_Y),
        (width,LINE_Y),
        (0,0,255),
        3
    )

    cv2.rectangle(
        frame,
        (0,0),
        (420,220),
        (0,0,0),
        -1
    )

    cv2.putText(
        frame,
        f"Vehicles Counted: {vehicle_count}",
        (10,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Cars: {vehicle_stats['car']}",
        (10,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        f"Trucks: {vehicle_stats['truck']}",
        (10,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        f"Bus: {vehicle_stats['bus']}",
        (10,160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        f"Motorcycle: {vehicle_stats['motorcycle']}",
        (10,200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    writer.write(frame)

    cv2.imshow(
        "Day 19 Pro Max Smart Traffic System",
        frame
    )

    if cv2.waitKey(1) == 27:
        break

cap.release()
writer.release()

cv2.destroyAllWindows()