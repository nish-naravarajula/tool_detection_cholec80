import sys
from pathlib import Path
import cv2

DATA_DIR = Path("data")
VIDEO_DIR = DATA_DIR / "videos"
FRAME_DIR = DATA_DIR / "frames"
FPS = 25
SIZE = 224


def extract_video(video_id):
    out_dir = FRAME_DIR / f"video{video_id:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_DIR / f"video{video_id:02d}.mp4"))
    frame_idx = 0
    saved = 0

    while cap.grab():                       
        if frame_idx % FPS == 0:                           
            ok, frame = cap.retrieve()      
            if ok:
                second = frame_idx // FPS
                small = cv2.resize(frame, (SIZE,SIZE))   
                path = out_dir / f"{second:05d}.jpg"
                cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
        frame_idx += 1

    cap.release()
    return saved


if __name__ == "__main__":
    # usage: python src/extract_frames.py 1 2 41 42
    videos = [int(v) for v in sys.argv[1:]] or list(range(1, 81))
    for v in videos:
        n = extract_video(v)
        print(f"video{v:02d}: saved {n} frames")