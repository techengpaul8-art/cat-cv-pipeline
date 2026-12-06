# Generates fake (but realistic-looking) Cat jobsite data for the pipeline:
#   - camera images  (.jpg)
#   - LiDAR sweeps   (.npy  -> rows of x, y, z, intensity)
#   - annotations    (COCO-style JSON: images, labels, bounding boxes)
#
# A few problems are planted on purpose so the pipeline has something to catch.
# Run:  python src/generate_data.py

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

random.seed(7)
np.random.seed(7)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DATE = "2026-12-01"
MACHINES = ["EXC-320-001", "DOZ-D6-101", "TRK-797-301"]
FRAMES_PER_MACHINE = 4
WIDTH, HEIGHT = 640, 480

CLASSES = {1: "person", 2: "haul_truck", 3: "excavator", 4: "traffic_cone"}
COLORS = {1: (230, 60, 60), 2: (240, 190, 40), 3: (250, 160, 20), 4: (255, 120, 0)}


def machine_folder(machine, sensor):
    # partitioned like a real data lake: machine / date / sensor
    folder = RAW / f"machine={machine}" / f"date={DATE}" / sensor
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def make_image(path, boxes):
    # dirt-colored background with a few colored "objects"
    img = Image.new("RGB", (WIDTH, HEIGHT), (150, 120, 85))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, WIDTH, 160], fill=(140, 180, 220))  # sky
    for class_id, (x, y, w, h) in boxes:
        draw.rectangle([x, y, x + w, y + h], fill=COLORS[class_id])
    img.save(path, quality=90)


def make_lidar(path, n_points):
    # each row = one laser point: x, y, z (meters) and intensity (0-1)
    points = np.column_stack([
        np.random.uniform(-50, 50, n_points),
        np.random.uniform(-50, 50, n_points),
        np.random.uniform(-2, 8, n_points),
        np.random.uniform(0, 1, n_points),
    ]).astype("float32")
    np.save(path, points)


def random_boxes(n):
    boxes = []
    for _ in range(n):
        class_id = random.choice(list(CLASSES))
        w, h = random.randint(40, 160), random.randint(40, 120)
        x, y = random.randint(0, WIDTH - w), random.randint(170, HEIGHT - h)
        boxes.append((class_id, (x, y, w, h)))
    return boxes


def main():
    coco = {
        "categories": [{"id": i, "name": n} for i, n in CLASSES.items()],
        "images": [],
        "annotations": [],
    }
    image_id = 0
    ann_id = 0

    for machine in MACHINES:
        cam = machine_folder(machine, "camera")
        lidar = machine_folder(machine, "lidar")

        for frame in range(1, FRAMES_PER_MACHINE + 1):
            image_id += 1
            name = f"frame_{frame:04d}.jpg"
            rel_path = f"machine={machine}/date={DATE}/camera/{name}"
            boxes = random_boxes(random.randint(1, 3))
            make_image(cam / name, boxes)

            coco["images"].append({
                "id": image_id, "file_name": rel_path,
                "width": WIDTH, "height": HEIGHT, "machine": machine,
            })
            for class_id, bbox in boxes:
                ann_id += 1
                coco["annotations"].append({
                    "id": ann_id, "image_id": image_id,
                    "category_id": class_id, "bbox": list(bbox),
                })

            # normal sweep is ~100k points (about 1.6 MB)
            make_lidar(lidar / f"sweep_{frame:04d}.npy", 100_000)

    # ---------- planted problems ----------
    # 1. an image with NO annotations
    dozer_cam = machine_folder("DOZ-D6-101", "camera")
    make_image(dozer_cam / "frame_0099.jpg", random_boxes(2))
    image_id += 1
    coco["images"].append({
        "id": image_id, "file_name": f"machine=DOZ-D6-101/date={DATE}/camera/frame_0099.jpg",
        "width": WIDTH, "height": HEIGHT, "machine": "DOZ-D6-101",
    })

    # 2. a box that goes outside the image
    coco["annotations"][0]["bbox"] = [600, 400, 120, 150]

    # 3. an unknown class id
    coco["annotations"][1]["category_id"] = 99

    # 4. a corrupt "image" (not really a jpg)
    exc_cam = machine_folder("EXC-320-001", "camera")
    (exc_cam / "frame_0050.jpg").write_bytes(b"this is not an image")

    # 5. an exact duplicate image (same bytes, different name)
    src = machine_folder("TRK-797-301", "camera") / "frame_0001.jpg"
    (src.parent / "frame_0001_copy.jpg").write_bytes(src.read_bytes())

    # 6. one very LARGE LiDAR sweep (~2M points, ~32 MB) -> too big for the light path
    make_lidar(machine_folder("TRK-797-301", "lidar") / "sweep_9999.npy", 2_000_000)

    (RAW / "annotations.json").write_text(json.dumps(coco, indent=2))

    n_files = sum(1 for p in RAW.rglob("*") if p.is_file())
    print(f"Created {n_files} files in {RAW}")
    print(f"{len(coco['images'])} images listed, {len(coco['annotations'])} annotations")


if __name__ == "__main__":
    main()