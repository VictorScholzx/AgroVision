import cv2
import os
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

class VideoMonitor:
    def __init__(self):
        source = os.getenv("CAMERA_SOURCE", "0")

        try:
            source = int(source)
        except:
            pass

        self.cap = cv2.VideoCapture(source)
        self.model = YOLO("yolov8n.pt")  # modelo leve

    def get_frame(self):
        success, frame = self.cap.read()
        if not success:
            return None

        results = self.model(frame)

        annotated_frame = results[0].plot()

        _, buffer = cv2.imencode('.jpg', annotated_frame)
        return buffer.tobytes()

    def is_opened(self):
        return self.cap.isOpened()