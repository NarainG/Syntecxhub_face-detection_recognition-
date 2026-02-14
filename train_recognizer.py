import os
import argparse
import cv2
import numpy as np
from utils import ensure_dir, save_label_map

def list_persons(root: str):
    return [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]

def load_images(root: str, persons):
    images = []
    labels = []
    label_map = {}
    for idx, name in enumerate(persons):
        label_map[name] = idx
        pdir = os.path.join(root, name)
        for fn in sorted(os.listdir(pdir)):
            if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                img = cv2.imread(os.path.join(pdir, fn), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
                    labels.append(idx)
    return images, np.array(labels), label_map

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--model_name", default="lbph_model.yml")
    args = parser.parse_args()

    if not hasattr(cv2, "face"):
        raise SystemExit("opencv-contrib-python is required for LBPH. pip install opencv-contrib-python")

    persons = list_persons(args.data)
    if not persons:
        raise SystemExit("no data found")

    images, labels, label_map = load_images(args.data, persons)
    if not images:
        raise SystemExit("no images found")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, labels)

    ensure_dir(args.model_dir)
    model_path = os.path.join(args.model_dir, args.model_name)
    recognizer.write(model_path)
    save_label_map(os.path.join(args.model_dir, "label_map.json"), label_map)
    print(model_path)

if __name__ == "__main__":
    main()
