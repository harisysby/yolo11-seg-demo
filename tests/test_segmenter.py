from pathlib import Path

import cv2
import numpy as np
import pytest

from cli import collect_images, main
from segmenter import format_counts, segment_image

SAMPLES = Path(__file__).parent.parent / "samples"


def test_format_counts_empty_returns_message():
    assert format_counts({}) == "Tidak ada objek terdeteksi."


def test_format_counts_lists_each_class():
    assert format_counts({"person": 2, "bus": 1}) == "person: 2\nbus: 1"


@pytest.mark.parametrize("bad", [np.zeros((10, 10)), np.zeros((10, 10, 4))])
def test_segment_image_rejects_non_rgb(bad):
    with pytest.raises(ValueError):
        segment_image(bad)


def test_segment_image_rejects_invalid_conf():
    with pytest.raises(ValueError):
        segment_image(np.zeros((32, 32, 3), dtype=np.uint8), conf=1.5)


def test_segment_bus_finds_people_and_bus():
    rgb = cv2.imread(str(SAMPLES / "bus.jpg"))[:, :, ::-1]
    result = segment_image(rgb)
    assert result.counts.get("bus") == 1
    assert result.counts.get("person", 0) >= 3
    assert result.annotated_rgb.shape == rgb.shape
    assert set(result.class_colors) == set(result.counts)


def test_blank_image_has_no_objects():
    result = segment_image(np.full((320, 320, 3), 127, dtype=np.uint8))
    assert result.num_objects == 0


def test_collect_images_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_images(tmp_path / "tidak_ada")


def test_cli_writes_output(tmp_path):
    assert main([str(SAMPLES / "zidane.jpg"), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "zidane_seg.jpg").exists()
