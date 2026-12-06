# Tests for the Lambda, with S3 MOCKED: no AWS account or network needed.
# A fake S3 client returns the bytes we choose, so we can test every path.
# Run:  python -m pytest -v

import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import lambda_handler  # noqa: E402


def npy_bytes(n_points):
    buf = io.BytesIO()
    np.save(buf, np.zeros((n_points, 4), dtype="float32"))
    return buf.getvalue()


@pytest.fixture
def fake_s3(monkeypatch):
    """Fake S3: put files in `files` (key -> bytes) and the Lambda reads them."""
    files = {}
    s3 = MagicMock()

    def head_object(Bucket, Key):
        return {"ContentLength": len(files[Key]), "ETag": '"abc123"'}

    def get_object(Bucket, Key, Range):
        end = int(Range.split("-")[1])
        return {"Body": io.BytesIO(files[Key][: end + 1])}

    s3.head_object.side_effect = head_object
    s3.get_object.side_effect = get_object
    monkeypatch.setattr(lambda_handler, "_s3", s3)
    s3.files = files
    return s3


def event_for(*keys):
    return {"Records": [{"s3": {"bucket": {"name": "test-bucket"},
                                "object": {"key": k}}} for k in keys]}


CONTEXT = SimpleNamespace(aws_request_id="req-1")
JPG = "raw/machine=EXC-320-001/date=2026-12-01/camera/frame_0001.jpg"
NPY = "raw/machine=EXC-320-001/date=2026-12-01/lidar/sweep_0001.npy"


def written_catalog(fake_s3):
    body = fake_s3.put_object.call_args.kwargs["Body"]
    return pd.read_parquet(io.BytesIO(body))


def test_good_jpeg_is_valid(fake_s3):
    fake_s3.files[JPG] = b"\xff\xd8\xff" + b"0" * 5000
    lambda_handler.lambda_handler(event_for(JPG), CONTEXT)
    row = written_catalog(fake_s3).iloc[0]
    assert row["is_valid"] and row["route"] == "light" and row["machine"] == "EXC-320-001"


def test_corrupt_jpeg_is_caught(fake_s3):
    fake_s3.files[JPG] = b"this is not an image"
    lambda_handler.lambda_handler(event_for(JPG), CONTEXT)
    assert written_catalog(fake_s3).iloc[0]["problem"] == "CORRUPT_IMAGE"


def test_lidar_point_count_read_from_header_only(fake_s3):
    fake_s3.files[NPY] = npy_bytes(1000)
    lambda_handler.lambda_handler(event_for(NPY), CONTEXT)
    assert written_catalog(fake_s3).iloc[0]["n_points"] == 1000
    # proof we never downloaded the whole file: only a 256-byte range was asked for
    assert fake_s3.get_object.call_args.kwargs["Range"] == "bytes=0-255"


def test_big_file_goes_to_heavy_path_without_reading_it(fake_s3):
    fake_s3.files[NPY] = b"x" * (21 * 1024 * 1024)  # 21 MB > 20 MB limit
    lambda_handler.lambda_handler(event_for(NPY), CONTEXT)
    row = written_catalog(fake_s3).iloc[0]
    assert row["route"] == "heavy"
    fake_s3.get_object.assert_not_called()


def test_non_data_files_are_skipped(fake_s3):
    result = lambda_handler.lambda_handler(event_for("raw/annotations.json"), CONTEXT)
    assert result == {"profiled": 0}
    fake_s3.put_object.assert_not_called()


def test_url_encoded_key_is_decoded(fake_s3):
    # S3 events send "=" as "%3D"
    fake_s3.files[JPG] = b"\xff\xd8\xff" + b"0" * 10
    encoded = JPG.replace("=", "%3D")
    lambda_handler.lambda_handler(event_for(encoded), CONTEXT)
    assert written_catalog(fake_s3).iloc[0]["machine"] == "EXC-320-001"
    