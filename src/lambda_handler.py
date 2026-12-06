# AWS Lambda: runs when a new file lands in s3://<bucket>/raw/
# It profiles the file WITHOUT downloading it, then writes one catalog row
# (Parquet) to s3://<bucket>/catalog/ so Athena can query it right away.
#
# How it stays light on memory:
#   - size comes from head_object (metadata only, no download)
#   - content hash comes from the S3 ETag (S3 already computed it)
#   - images: read only the first 3 bytes to check it's really a JPEG
#   - LiDAR:  read only the first 256 bytes (the .npy header) to count points

import io
import urllib.parse

import numpy as np
import pandas as pd

HEAVY_LIMIT_MB = 20
JPEG_START = b"\xff\xd8\xff"   # every real JPEG starts with these bytes

_s3 = None


def get_s3():
    # created once and reused across warm invocations; easy to swap out in tests
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def read_first_bytes(bucket, key, n):
    # HTTP range request -> S3 returns only bytes 0..n-1 of the object
    obj = get_s3().get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{n - 1}")
    return obj["Body"].read()


def parse_partitions(key):
    # raw/machine=EXC-320-001/date=2026-12-01/camera/frame_0001.jpg
    info = {}
    for part in key.split("/"):
        if "=" in part:
            k, v = part.split("=", 1)
            info[k] = v
    return info


def check_jpeg(bucket, key):
    ok = read_first_bytes(bucket, key, 3) == JPEG_START
    return {"is_valid": ok, "problem": None if ok else "CORRUPT_IMAGE"}


def check_npy(bucket, key):
    header = io.BytesIO(read_first_bytes(bucket, key, 256))
    try:
        version = np.lib.format.read_magic(header)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(header)
        else:
            shape, _, _ = np.lib.format.read_array_header_2_0(header)
        return {"n_points": float(shape[0]), "is_valid": len(shape) == 2 and shape[1] == 4, "problem": None}
    except Exception:
        return {"n_points": None, "is_valid": False, "problem": "CORRUPT_LIDAR"}


def profile_object(bucket, key):
    head = get_s3().head_object(Bucket=bucket, Key=key)
    size_mb = head["ContentLength"] / (1024 * 1024)
    fmt = key.rsplit(".", 1)[-1].lower()

    row = {
        "file_path": key.removeprefix("raw/"),
        "machine": None, "date": None,
        **parse_partitions(key),
        "sensor": key.split("/")[-2],
        "format": fmt,
        "size_mb": round(size_mb, 3),
        "md5": head["ETag"].strip('"'),
        "route": "heavy" if size_mb > HEAVY_LIMIT_MB else "light",
        "width": None, "height": None,
        "is_valid": None, "problem": None, "n_points": None,
    }

    if row["route"] == "heavy":
        # too big for Lambda: in production this goes to AWS Batch / ECS
        row["problem"] = "SENT_TO_HEAVY_PATH"
        return row

    if fmt == "jpg":
        row.update(check_jpeg(bucket, key))
    elif fmt == "npy":
        row.update(check_npy(bucket, key))
    return row


def to_catalog_frame(rows):
    # same column types as the Athena table
    df = pd.DataFrame(rows)
    text_cols = ["file_path", "machine", "date", "sensor", "format", "md5", "route", "problem"]
    return df.astype({
        **{c: "string" for c in text_cols},
        "size_mb": "float64", "width": "float64", "height": "float64",
        "n_points": "float64", "is_valid": "boolean",
    })


def lambda_handler(event, context):
    rows = []
    for record in event["Records"]:
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])  # "=" arrives encoded
        if not key.endswith((".jpg", ".npy")):
            continue  # e.g. annotations.json is handled by the validator, not here
        rows.append(profile_object(bucket, key))

    if not rows:
        return {"profiled": 0}

    buf = io.BytesIO()
    to_catalog_frame(rows).to_parquet(buf, index=False)

    # one catalog file per invocation; unique name so nothing gets overwritten
    out_key = f"catalog/lambda_{context.aws_request_id}.parquet"
    get_s3().put_object(Bucket=bucket, Key=out_key, Body=buf.getvalue())

    summary = {"profiled": len(rows), "catalog_file": out_key,
               "heavy": sum(r["route"] == "heavy" for r in rows),
               "problems": [r["problem"] for r in rows if r["problem"]]}
    print(summary)
    return summary