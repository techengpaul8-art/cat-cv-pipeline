# Profiles every raw file and builds a metadata catalog.
# For each file: which machine / date / sensor, format, size, a content hash,
# basic checks, and which pipeline it should go to (light vs heavy).
# Run:  python src/profile_data.py

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "output"

# files bigger than this go to the heavy path (containers), not Lambda
HEAVY_LIMIT_MB = 20


def file_hash(path, chunk_size=1024 * 1024):
    # read in 1 MB chunks so a huge file never has to fit in memory
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def parse_partitions(path):
    # machine=EXC-320-001/date=2026-12-01/camera/frame_0001.jpg -> dict
    info = {}
    for part in path.relative_to(RAW).parts:
        if "=" in part:
            key, value = part.split("=", 1)
            info[key] = value
    return info


def check_image(path):
    try:
        with Image.open(path) as img:
            img.verify()  # checks the file structure without decoding every pixel
        with Image.open(path) as img:
            return {"width": img.width, "height": img.height, "is_valid": True, "problem": None}
    except Exception:
        return {"width": None, "height": None, "is_valid": False, "problem": "CORRUPT_IMAGE"}


def check_lidar(path):
    # mmap_mode="r" reads only the header, not all the points -> tiny memory use
    points = np.load(path, mmap_mode="r")
    return {"n_points": points.shape[0], "is_valid": points.shape[1] == 4, "problem": None}


def profile_file(path):
    size_mb = path.stat().st_size / (1024 * 1024)
    row = {
        "file_path": str(path.relative_to(RAW)).replace("\\", "/"),
        **parse_partitions(path),
        "sensor": path.parent.name,
        "format": path.suffix.lstrip("."),
        "size_mb": round(size_mb, 3),
        "md5": file_hash(path),
        "route": "heavy" if size_mb > HEAVY_LIMIT_MB else "light",
    }
    if row["format"] == "jpg":
        row.update(check_image(path))
    elif row["format"] == "npy":
        row.update(check_lidar(path))
    return row


def main():
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.suffix in (".jpg", ".npy"))
    catalog = pd.DataFrame([profile_file(p) for p in files])

    # duplicates: same content (same hash) under different names
    dup = catalog.duplicated(subset="md5", keep="first")
    catalog.loc[dup, "problem"] = "DUPLICATE_FILE"

    OUT.mkdir(exist_ok=True)
    catalog.to_parquet(OUT / "catalog.parquet", index=False)

    print(f"Profiled {len(catalog)} files\n")
    print("Files and size by sensor:")
    print(catalog.groupby("sensor").agg(files=("file_path", "count"),
                                        total_mb=("size_mb", "sum")).round(1))
    print("\nRouting:")
    print(catalog["route"].value_counts())
    print("\nProblems found:")
    print(catalog[catalog["problem"].notna()][["file_path", "problem"]].to_string(index=False))
    print("\nHeavy files (need containers, not Lambda):")
    print(catalog[catalog["route"] == "heavy"][["file_path", "size_mb"]].to_string(index=False))


if __name__ == "__main__":
    main()
    