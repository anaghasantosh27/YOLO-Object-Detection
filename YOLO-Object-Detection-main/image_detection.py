import cv2
import numpy as np
from ultralytics import YOLO

def detect_image(image):
    model = YOLO("yolov8n.pt")
    results = model(image)
    annotated = results[0].plot()
    return annotated
