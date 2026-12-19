from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import MAX_UPLOAD_MB, app

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # menjalankan lifespan (pemanasan model)
        yield c


def post_image(client, path=SAMPLES / "bus.jpg", **form):
    with open(path, "rb") as f:
        return client.post("/api/segment", files={"file": (path.name, f, "image/jpeg")}, data=form)


def test_index_serves_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Segmentasi Objek" in res.text


def test_config_lists_models_and_samples(client):
    data = client.get("/api/config").json()
    assert [m["id"] for m in data["models"]] == ["yolo11n-seg.pt", "yolo11s-seg.pt"]
    assert "bus.jpg" in data["samples"]
    assert data["default_conf"] == 0.25


def test_static_and_sample_files_served(client):
    res = client.get("/static/app.js")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-cache"
    assert client.get("/samples/bus.jpg").status_code == 200


def test_segment_bus_returns_classes_with_colors(client):
    res = post_image(client)
    assert res.status_code == 200
    data = res.json()
    names = {c["name"]: c for c in data["classes"]}
    assert names["bus"]["count"] == 1
    assert names["person"]["count"] >= 3
    assert all(c["color"].startswith("#") and len(c["color"]) == 7 for c in data["classes"])
    assert data["image"].startswith("data:image/jpeg;base64,")
    assert (data["width"], data["height"]) == (810, 1080)
    assert data["num_objects"] == sum(c["count"] for c in data["classes"])


def test_higher_conf_finds_fewer_objects(client):
    low = post_image(client, conf="0.1").json()["num_objects"]
    high = post_image(client, conf="0.9").json()["num_objects"]
    assert high < low


def test_segment_rejects_unknown_model(client):
    assert post_image(client, model="yolo99.pt").status_code == 400


@pytest.mark.parametrize("conf", ["0.0", "0.99"])
def test_segment_rejects_conf_out_of_range(client, conf):
    assert post_image(client, conf=conf).status_code == 400


def test_segment_rejects_non_image(client):
    res = client.post("/api/segment", files={"file": ("catatan.txt", b"bukan gambar", "text/plain")})
    assert res.status_code == 415
    assert "JPG" in res.json()["detail"]


def test_segment_rejects_empty_file(client):
    res = client.post("/api/segment", files={"file": ("kosong.jpg", b"", "image/jpeg")})
    assert res.status_code == 400


def test_segment_rejects_oversized_file(client):
    big = b"\xff" * (MAX_UPLOAD_MB * 1024 * 1024 + 10)
    res = client.post("/api/segment", files={"file": ("besar.jpg", big, "image/jpeg")})
    assert res.status_code == 413
