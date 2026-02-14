# Syntecxhub Face Detection & Recognition

Lightweight face detection (Haar cascades) and recognition (LBPH) using OpenCV. Supports multiple faces, bounding boxes, labels, and simple data capture to register new people.

## Features
- Face detection on images/video using Haar cascades (CPU-friendly).
- Real-time recognition with LBPH; shows names and confidence.
- Capture script to register new people; easy retraining.
- Works offline; minimal dependencies.

## Requirements
- Python 3.9+
- macOS camera permission enabled for your terminal/IDE
- Packages (pinned for stability): see `requirements.txt`

## Setup
```bash
cd /Users/macbook/Desktop/face
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify:
```bash
python3 -c "import numpy, cv2; print(numpy.__version__, cv2.__version__, hasattr(cv2,'face'))"
# Expected: numpy 1.26.4, opencv 4.9.0, cv2.face available: True
```

## Register People
```bash
source .venv/bin/activate
python3 capture_register.py --name Alice --samples 30
python3 capture_register.py --name Bob --samples 30
```
Notes:
- If webcam access fails, try `--device 0` or provide a video file:
  ```bash
  python3 capture_register.py --name Bob --video /path/to/video.mp4 --samples 30
  ```
- Images are saved under `data/{name}/` as 200x200 grayscale crops.

## Train Recognizer
```bash
python3 train_recognizer.py
```
Outputs:
- `models/lbph_model.yml`
- `models/label_map.json`

## Real-Time Recognition
```bash
python3 recognize_video.py
```
Options:
- `--threshold 65` for stricter recognition (default 80.0).
- Use `--device` to select camera index.

## Detect Faces on Media
```bash
python3 detect_media.py --image /path/to/image.jpg
python3 detect_media.py --video /path/to/video.mp4
```

## Troubleshooting
- If `cv2.face` is not available, ensure opencv-contrib is installed (see requirements).
- If the camera fails to open, check macOS privacy settings and try `--device 0`.
- If recognition shows “model not found”, run training after capturing data.

## Repo Hygiene
- `.gitignore` excludes `data/` and `models/`; train artifacts and samples are not committed.
- Pin dependencies via `requirements.txt` to avoid NumPy/OpenCV ABI issues.

## Deploy to GitHub
Replace `<REPO_URL>` with your repository (e.g., `https://github.com/NarainG/Syntecxhub_face-detection_recognition-.git`):
```bash
cd /Users/macbook/Desktop/face
git init
git add .
git commit -m "Initial commit: face detection & recognition"
git branch -M main
git remote add origin <REPO_URL>
git push -u origin main
```
