import os
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
from tqdm import tqdm

mtcnn = MTCNN(image_size=224, margin=20, keep_all=False, post_process=False)

def crop_faces(input_dir, output_dir, video_name):
    os.makedirs(output_dir, exist_ok=True)
    images = [f for f in os.listdir(input_dir) if f.endswith(".jpg")]

    for img_name in images:
        img_path = os.path.join(input_dir, img_name)
        try:
            img = Image.open(img_path).convert("RGB")
            face = mtcnn(img)

            if face is not None:
                face_np = face.permute(1, 2, 0).numpy().astype("uint8")
                # prefix with video name to avoid filename collisions
                save_name = f"{video_name}__{img_name}"
                Image.fromarray(face_np).save(os.path.join(output_dir, save_name))
        except Exception:
            continue

def process_all(frames_root, output_root):
    for label in ["real", "fake"]:
        label_dir = os.path.join(frames_root, label)
        if not os.path.exists(label_dir):
            print(f"Skipping {label_dir} — not found.")
            continue

        video_folders = [f for f in os.listdir(label_dir)
                         if os.path.isdir(os.path.join(label_dir, f))]
        print(f"Processing {len(video_folders)} folders for label: {label}")

        for folder in tqdm(video_folders):
            in_dir = os.path.join(label_dir, folder)
            out_dir = os.path.join(output_root, label)
            crop_faces(in_dir, out_dir, video_name=folder)

if __name__ == "__main__":
    process_all("data/raw_frames", "data/processed_faces")
    print("Face detection and cropping complete.")