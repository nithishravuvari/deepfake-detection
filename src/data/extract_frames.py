import cv2
import os
from tqdm import tqdm


def extract_frames(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    if fps == 0:
        cap.release()
        return

    frame_id = 0
    saved = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % fps == 0:  # 1 frame per second
            frame_path = os.path.join(output_dir, f"frame_{saved:04d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved += 1

        frame_id += 1

    cap.release()


def process_folder(input_dir, output_root):
    videos = [v for v in os.listdir(input_dir) if v.endswith(".mp4")]
    print(f"Found {len(videos)} videos in {input_dir}")

    for video in tqdm(videos):
        video_path = os.path.join(input_dir, video)
        out_dir = os.path.join(output_root, video.replace(".mp4", ""))
        extract_frames(video_path, out_dir)


if __name__ == "__main__":
    process_folder("data/raw/real", "data/raw_frames/real")
    process_folder("data/raw/fake", "data/raw_frames/fake")
    print("Frame extraction complete.")