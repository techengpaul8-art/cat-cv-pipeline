# Checks the COCO-style annotation file before the data goes to the CV team.
# Each check is a small function, so each one can be unit tested on its own.
# Run:  python src/validate_annotations.py

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "output"


def check_unknown_classes(coco):
    # every label must use a class from the agreed list
    valid_ids = {c["id"] for c in coco["categories"]}
    return [
        {"annotation_id": a["id"], "image_id": a["image_id"], "problem": "UNKNOWN_CLASS"}
        for a in coco["annotations"]
        if a["category_id"] not in valid_ids
    ]


def check_boxes_inside_image(coco):
    # a bounding box [x, y, width, height] must sit fully inside its image
    sizes = {img["id"]: (img["width"], img["height"]) for img in coco["images"]}
    problems = []
    for a in coco["annotations"]:
        if a["image_id"] not in sizes:
            continue  # handled by check_orphan_annotations
        img_w, img_h = sizes[a["image_id"]]
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            problems.append({"annotation_id": a["id"], "image_id": a["image_id"], "problem": "EMPTY_BOX"})
        elif x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            problems.append({"annotation_id": a["id"], "image_id": a["image_id"], "problem": "BOX_OUTSIDE_IMAGE"})
    return problems


def check_images_without_labels(coco):
    # an image nobody labeled can't be used for training
    labeled = {a["image_id"] for a in coco["annotations"]}
    return [
        {"annotation_id": None, "image_id": img["id"], "problem": "NO_ANNOTATIONS"}
        for img in coco["images"]
        if img["id"] not in labeled
    ]


def check_orphan_annotations(coco):
    # a label pointing to an image that isn't in the list
    image_ids = {img["id"] for img in coco["images"]}
    return [
        {"annotation_id": a["id"], "image_id": a["image_id"], "problem": "ORPHAN_ANNOTATION"}
        for a in coco["annotations"]
        if a["image_id"] not in image_ids
    ]


def check_files_exist(coco, raw_dir):
    # every image listed in the JSON must actually be in storage
    return [
        {"annotation_id": None, "image_id": img["id"], "problem": "FILE_MISSING"}
        for img in coco["images"]
        if not (raw_dir / img["file_name"]).exists()
    ]


def validate(coco, raw_dir=None):
    problems = (
        check_unknown_classes(coco)
        + check_boxes_inside_image(coco)
        + check_images_without_labels(coco)
        + check_orphan_annotations(coco)
    )
    if raw_dir is not None:
        problems += check_files_exist(coco, raw_dir)
    df = pd.DataFrame(problems, columns=["annotation_id", "image_id", "problem"])
    # Int64 (capital I) allows empty values without turning ids into 2.0, 3.0 ...
    return df.astype({"annotation_id": "Int64", "image_id": "Int64"})


def main():
    coco = json.loads((RAW / "annotations.json").read_text())
    problems = validate(coco, RAW)

    OUT.mkdir(exist_ok=True)
    problems.to_csv(OUT / "annotation_problems.csv", index=False)

    total = len(coco["annotations"])
    bad = problems["annotation_id"].dropna().nunique()
    print(f"Checked {len(coco['images'])} images and {total} annotations")
    print(f"Clean annotations: {total - bad} of {total}\n")
    print("Problems found:")
    print(problems.to_string(index=False))


if __name__ == "__main__":
    main()