"""Create a tiny synthetic classification dataset for a local smoke run."""
import csv
from pathlib import Path

from PIL import Image


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    data.mkdir(exist_ok=True)
    train, test = data / "train.csv", data / "test.csv"
    if train.exists() or test.exists():
        raise SystemExit("Demo setup requires data/train.csv and data/test.csv to be absent.")
    images = data / "demo_images"
    images.mkdir()
    with train.open("x", newline="", encoding="utf-8") as train_file, test.open("x", newline="", encoding="utf-8") as test_file:
        train_writer, test_writer = csv.writer(train_file), csv.writer(test_file)
        train_writer.writerow(["image_path", "label"])
        test_writer.writerow(["id", "image_path"])
        for label in range(2):
            for index in range(8):
                image_id = f"{label}-{index}"
                path = f"demo_images/{image_id}.png"
                color = (180 + index, 20, 20) if label == 0 else (20, 20, 180 + index)
                Image.new("RGB", (32, 32), color).save(data / path)
                if index < 6:
                    train_writer.writerow([path, label])
                else:
                    test_writer.writerow([image_id, path])


if __name__ == "__main__":
    main()
