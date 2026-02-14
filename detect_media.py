import argparse
import cv2
from utils import detect_faces, draw_boxes

def run_image(path: str):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit("invalid image path")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    vis = draw_boxes(img.copy(), faces)
    cv2.imshow("Image Detection", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_video(path: str):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        vis = draw_boxes(frame.copy(), faces)
        cv2.imshow("Video Detection", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image")
    parser.add_argument("--video")
    args = parser.parse_args()
    if args.image:
        run_image(args.image)
    elif args.video:
        run_video(args.video)
    else:
        raise SystemExit("provide --image or --video")

if __name__ == "__main__":
    main()
