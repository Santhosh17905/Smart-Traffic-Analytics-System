import cv2
import numpy as np
import pandas as pd
import imutils
import os
from datetime import datetime
from collections import OrderedDict
import math

# ==========================================================
# CONFIGURATION
# ==========================================================

CASCADE_PATH = "cars.xml"

FRAME_WIDTH = 1000

TRAFFIC_THRESHOLD_LOW = 5
TRAFFIC_THRESHOLD_MEDIUM = 10
TRAFFIC_THRESHOLD_HIGH = 15

AUTO_SAVE_SCREENSHOT = True

SCREENSHOT_FOLDER = "traffic_snapshots"
LOG_FILE = "traffic_log.csv"

os.makedirs(SCREENSHOT_FOLDER, exist_ok=True)

# ==========================================================
# CENTROID TRACKER
# ==========================================================

class CentroidTracker:

    def __init__(self, max_disappeared=30):

        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared

    def register(self, centroid):

        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):

        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):

        if len(rects) == 0:

            for objectID in list(self.disappeared.keys()):

                self.disappeared[objectID] += 1

                if self.disappeared[objectID] > self.max_disappeared:
                    self.deregister(objectID)

            return self.objects

        inputCentroids = np.zeros((len(rects), 2), dtype="int")

        for (i, (startX, startY, endX, endY)) in enumerate(rects):

            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)

            inputCentroids[i] = (cX, cY)

        if len(self.objects) == 0:

            for i in range(len(inputCentroids)):
                self.register(inputCentroids[i])

        else:

            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            D = np.linalg.norm(
                np.array(objectCentroids)[:, np.newaxis] -
                inputCentroids,
                axis=2
            )

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):

                if row in usedRows or col in usedCols:
                    continue

                objectID = objectIDs[row]

                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0

                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)

            if D.shape[0] >= D.shape[1]:

                for row in unusedRows:

                    objectID = objectIDs[row]
                    self.disappeared[objectID] += 1

                    if self.disappeared[objectID] > self.max_disappeared:
                        self.deregister(objectID)

            else:

                for col in unusedCols:
                    self.register(inputCentroids[col])

        return self.objects


# ==========================================================
# LOGGER
# ==========================================================

if not os.path.exists(LOG_FILE):

    pd.DataFrame(columns=[
        "Timestamp",
        "Vehicle_Count",
        "Traffic_Status"
    ]).to_csv(LOG_FILE, index=False)

# ==========================================================
# LOAD MODEL
# ==========================================================

car_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if car_cascade.empty():

    print("ERROR: cars.xml not loaded")
    exit()

# ==========================================================
# CAMERA
# ==========================================================

cap = cv2.VideoCapture(0)

tracker = CentroidTracker()

frame_count = 0
fps = 0

tick = cv2.getTickCount()

last_status = ""

# ==========================================================
# MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = imutils.resize(frame, width=FRAME_WIDTH)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cars = car_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(60, 60)
    )

    rects = []

    for (x, y, w, h) in cars:

        rects.append((x, y, x + w, y + h))

    objects = tracker.update(rects)

    # Draw detections
    for (x, y, w, h) in cars:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Draw IDs
    for (objectID, centroid) in objects.items():

        text = f"ID {objectID}"

        cv2.putText(
            frame,
            text,
            (centroid[0]-10, centroid[1]-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.circle(
            frame,
            tuple(centroid),
            4,
            (255, 0, 0),
            -1
        )

    vehicle_count = len(objects)

    # Traffic Analysis

    if vehicle_count < TRAFFIC_THRESHOLD_LOW:

        traffic_status = "LOW"
        color = (0,255,0)

    elif vehicle_count < TRAFFIC_THRESHOLD_MEDIUM:

        traffic_status = "MEDIUM"
        color = (0,255,255)

    elif vehicle_count < TRAFFIC_THRESHOLD_HIGH:

        traffic_status = "HIGH"
        color = (0,165,255)

    else:

        traffic_status = "CRITICAL"
        color = (0,0,255)

    # Auto Screenshot

    if AUTO_SAVE_SCREENSHOT and traffic_status == "CRITICAL":

        filename = os.path.join(
            SCREENSHOT_FOLDER,
            f"traffic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        )

        cv2.imwrite(filename, frame)

    # CSV Logging

    if traffic_status != last_status:

        df = pd.DataFrame([[
            datetime.now(),
            vehicle_count,
            traffic_status
        ]])

        df.to_csv(
            LOG_FILE,
            mode='a',
            header=False,
            index=False
        )

        last_status = traffic_status

    # FPS

    frame_count += 1

    if frame_count >= 10:

        fps = frame_count / (
            (cv2.getTickCount() - tick)
            / cv2.getTickFrequency()
        )

        frame_count = 0
        tick = cv2.getTickCount()

    # Dashboard

    cv2.rectangle(frame,(0,0),(350,150),(0,0,0),-1)

    cv2.putText(
        frame,
        f"Vehicles : {vehicle_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Traffic : {traffic_status}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.putText(
        frame,
        f"FPS : {fps:.2f}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    cv2.imshow(
        "Premium Vehicle Detection & Tracking",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()