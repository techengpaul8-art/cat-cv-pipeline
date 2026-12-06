# Unit tests for the annotation checks.
# Each test builds a tiny fake COCO dict, so the tests don't need real files.
# Run:  python -m pytest -v

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from validate_annotations import (  # noqa: E402
    check_boxes_inside_image,
    check_files_exist,
    check_images_without_labels,
    check_orphan_annotations,
    check_unknown_classes,
    validate,
)


@pytest.fixture
def good_coco():
    # one 100x100 image with one valid "person" box -> should pass every check
    return {
        "categories": [{"id": 1, "name": "person"}],
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
    }


# ---------- positive: clean data has no problems ----------

def test_clean_data_has_no_problems(good_coco):
    assert validate(good_coco).empty


# ---------- negative: each planted problem is caught ----------

def test_unknown_class_is_caught(good_coco):
    good_coco["annotations"][0]["category_id"] = 99
    problems = check_unknown_classes(good_coco)
    assert problems[0]["problem"] == "UNKNOWN_CLASS"


def test_box_outside_image_is_caught(good_coco):
    good_coco["annotations"][0]["bbox"] = [90, 90, 20, 20]  # ends at 110 > 100
    problems = check_boxes_inside_image(good_coco)
    assert problems[0]["problem"] == "BOX_OUTSIDE_IMAGE"


def test_image_without_labels_is_caught(good_coco):
    good_coco["annotations"] = []
    problems = check_images_without_labels(good_coco)
    assert problems[0]["problem"] == "NO_ANNOTATIONS"


def test_orphan_annotation_is_caught(good_coco):
    good_coco["annotations"][0]["image_id"] = 42  # no image 42
    problems = check_orphan_annotations(good_coco)
    assert problems[0]["problem"] == "ORPHAN_ANNOTATION"


def test_missing_file_is_caught(good_coco, tmp_path):
    # tmp_path is an empty temporary folder from pytest, so img1.jpg isn't there
    problems = check_files_exist(good_coco, tmp_path)
    assert problems[0]["problem"] == "FILE_MISSING"


# ---------- boundary / edge cases ----------

@pytest.mark.parametrize("bbox, expected", [
    ([80, 80, 20, 20], 0),   # touches the right/bottom edge exactly -> still OK
    ([0, 0, 100, 100], 0),   # box is the whole image -> OK
    ([-1, 0, 10, 10], 1),    # starts 1 pixel off the left edge -> problem
    ([81, 80, 20, 20], 1),   # 1 pixel past the edge -> problem
])
def test_box_edges(good_coco, bbox, expected):
    good_coco["annotations"][0]["bbox"] = bbox
    assert len(check_boxes_inside_image(good_coco)) == expected


def test_zero_size_box_is_empty_box(good_coco):
    good_coco["annotations"][0]["bbox"] = [10, 10, 0, 20]
    problems = check_boxes_inside_image(good_coco)
    assert problems[0]["problem"] == "EMPTY_BOX"


def test_no_annotations_at_all_does_not_crash():
    coco = {"categories": [], "images": [], "annotations": []}
    assert validate(coco).empty