import os
import cv2
import json
from typing import List, Tuple

def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def get_haar_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    return cv2.CascadeClassifier(cascade_path)

def detect_faces(gray: cv2.Mat, scale_factor: float = 1.1, min_neighbors: int = 5, min_size: Tuple[int, int] = (60, 60)) -> List[Tuple[int, int, int, int]]:
    cascade = get_haar_cascade()
    faces = cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size)
    return faces

def crop_face(gray: cv2.Mat, rect: Tuple[int, int, int, int]) -> cv2.Mat:
    x, y, w, h = rect
    return gray[y:y+h, x:x+w]

def draw_boxes(frame: cv2.Mat, faces: List[Tuple[int, int, int, int]], labels: List[str] = None) -> cv2.Mat:
    for idx, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        if labels and idx < len(labels):
            cv2.putText(frame, labels[idx], (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

def save_label_map(path: str, label_map: dict) -> None:
    with open(path, "w") as f:
        json.dump(label_map, f)

def load_label_map(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)
