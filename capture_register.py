import os
import time
import argparse
import cv2
from utils import ensure_dir, detect_faces, crop_face, draw_boxes

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", default="data")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--video", help="optional path to a video file to capture from")
    args = parser.parse_args()

    person_dir = os.path.join(args.output, args.name)
    ensure_dir(person_dir)

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit("failed to open video source. check --video path")
    else:
        cap = cv2.VideoCapture(args.device)
        if not cap.isOpened():
            if args.device != 0:
                cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise SystemExit("camera failed to initialize. check permissions and try different device index or use --video")
    captured = 0
    last_ts = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        frame_vis = draw_boxes(frame.copy(), faces)

        if len(faces) > 0 and (time.time() - last_ts) >= args.interval and captured < args.samples:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            face_img = crop_face(gray, (x, y, w, h))
            face_img = cv2.resize(face_img, (200, 200))
            fname = os.path.join(person_dir, f"{captured:03d}.png")
            cv2.imwrite(fname, face_img)
            captured += 1
            last_ts = time.time()

        cv2.putText(frame_vis, f"{args.name}: {captured}/{args.samples}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Capture", frame_vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if captured >= args.samples:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
