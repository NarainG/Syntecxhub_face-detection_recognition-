import os
import argparse
import cv2
from utils import detect_faces, crop_face, draw_boxes, load_label_map

def load_model(model_path: str):
    if not hasattr(cv2, "face"):
        raise SystemExit("opencv-contrib-python is required for LBPH. pip install opencv-contrib-python")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)
    return recognizer

def name_from_id(label_map: dict, idx: int) -> str:
    inv = {v: k for k, v in label_map.items()}
    return inv.get(idx, "unknown")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/lbph_model.yml")
    parser.add_argument("--labels", default="models/label_map.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=80.0)
    args = parser.parse_args()

    label_map = load_label_map(args.labels)
    if not os.path.exists(args.model):
        raise SystemExit("model not found. run train_recognizer.py to generate models")
    recognizer = load_model(args.model)
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        raise SystemExit("camera failed to initialize. check permissions and try a different --device index")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        labels = []
        for rect in faces:
            face = crop_face(gray, rect)
            face = cv2.resize(face, (200, 200))
            pred, conf = recognizer.predict(face)
            lbl = name_from_id(label_map, pred) if conf <= args.threshold else "unknown"
            labels.append(f"{lbl} ({conf:.1f})")
        vis = draw_boxes(frame.copy(), faces, labels)
        cv2.imshow("Recognition", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
