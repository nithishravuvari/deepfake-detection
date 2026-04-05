import os
import shutil
from collections import defaultdict
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def get_video_name(filename):
    # filename format: video_001__frame_0000.jpg
    # extract everything before '__'
    return filename.split("__")[0]


def split_and_copy(src_dir, dst_root, label, val_size=0.15, test_size=0.15):
    all_images = [f for f in os.listdir(src_dir) if f.endswith(".jpg")]

    # Group images by video
    video_to_frames = defaultdict(list)
    for img in all_images:
        video_name = get_video_name(img)
        video_to_frames[video_name].append(img)

    video_ids = list(video_to_frames.keys())
    print(f"\n  [{label}] {len(all_images)} images across {len(video_ids)} videos")

    # Split at video level
    train_vids, temp_vids = train_test_split(
        video_ids, test_size=(val_size + test_size), random_state=42
    )
    val_vids, test_vids = train_test_split(
        temp_vids,
        test_size=test_size / (val_size + test_size),
        random_state=42
    )

    splits = {
        "train": train_vids,
        "val":   val_vids,
        "test":  test_vids
    }

    for split, vids in splits.items():
        split_dir = os.path.join(dst_root, split, label)
        os.makedirs(split_dir, exist_ok=True)

        frames = [f for vid in vids for f in video_to_frames[vid]]
        for img in tqdm(frames, desc=f"  {split}/{label}"):
            shutil.copy(
                os.path.join(src_dir, img),
                os.path.join(split_dir, img)
            )

        print(f"    {split}: {len(vids)} videos → {len(frames)} frames")


if __name__ == "__main__":
    for label in ["real", "fake"]:
        src = os.path.join("data/processed_faces", label)
        if not os.path.exists(src):
            print(f"Skipping {label} — not found.")
            continue
        split_and_copy(src, "data/processed", label)

    print("\nDataset split complete.")
    print("\nFinal counts:")
    for split in ["train", "val", "test"]:
        for label in ["real", "fake"]:
            path = os.path.join("data/processed", split, label)
            count = len([f for f in os.listdir(path) if f.endswith(".jpg")])
            print(f"  {split}/{label}: {count} images")