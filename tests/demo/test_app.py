"""The demo service on fake models: uploads go in, a Dish's Estimate and its overlay come out."""

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fakes import FakeRecognizer, FakeReconstructor, FakeSegmenter, FixedAnchor
from synthetic import HEIGHT, WIDTH, top_down_scene
from weighealthy.demo.app import create_app
from weighealthy.demo.capture import MAX_SIDE_PX
from weighealthy.demo.service import OVERLAY_SIDE_PX, DemoService
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline import Pipeline, PipelineConfig
from weighealthy.pipeline.config import ScaleConfig, ViewsConfig
from weighealthy.scale import ScaleError

CONFIG = PipelineConfig(
    name="demo", scale=ScaleConfig(anchor="card"), views=ViewsConfig(top_down=True, side_count=0)
)


def _photo() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (WIDTH, HEIGHT), "white").save(buffer, "JPEG")
    return buffer.getvalue()


def _service(tmp_path, anchor=None, recognizes=True) -> tuple[DemoService, FakeRecognizer]:
    reconstruction, masks, _ = top_down_scene(units_per_meter=2.0)
    recognizer = FakeRecognizer(["rice"])
    pipeline = Pipeline(
        recognizer=recognizer,
        segmenter=FakeSegmenter(masks),
        reconstructor=FakeReconstructor(reconstruction),
        anchor=anchor or FixedAnchor(0.5),
        table=FoodTable.load().with_densities({"rice": 0.7}),
    )
    return DemoService(pipeline, CONFIG, tmp_path, recognizes=recognizes), recognizer


@pytest.fixture
def client(tmp_path) -> TestClient:
    return TestClient(create_app(_service(tmp_path)[0]))


def test_the_page_and_what_it_needs_are_served(client):
    assert "<form" in client.get("/").text
    info = client.get("/info").json()
    assert info["recognizes"] is True
    assert "rice" in info["vocabulary"] and "unknown" not in info["vocabulary"]
    assert info["shrink_to_px"] == MAX_SIDE_PX
    assert info["side_photos"] is False


def test_the_page_is_told_when_side_photos_are_measured(tmp_path):
    reconstruction, masks, _ = top_down_scene(units_per_meter=2.0)
    pipeline = Pipeline(
        recognizer=FakeRecognizer(["rice"]),
        segmenter=FakeSegmenter(masks),
        reconstructor=FakeReconstructor(reconstruction),
        anchor=FixedAnchor(0.5),
        table=FoodTable.load(),
    )
    config = CONFIG.model_copy(update={"views": ViewsConfig(top_down=True, side_count=8)})
    service = DemoService(pipeline, config, tmp_path)

    assert TestClient(create_app(service)).get("/info").json()["side_photos"] is True


def test_photos_are_sent_whole_when_their_focal_length_is_read(tmp_path):
    service, _ = _service(tmp_path)
    service.reads_focal_length = True

    assert TestClient(create_app(service)).get("/info").json()["shrink_to_px"] is None


def test_an_upload_returns_each_food_and_an_overlay(client, tmp_path):
    response = client.post("/estimate", files={"top": ("top.jpg", _photo(), "image/jpeg")})

    assert response.status_code == 200, response.text
    body = response.json()
    food = body["foods"][0]
    assert (food["name"], food["entry"]) == ("rice", "rice")
    assert food["density_g_per_ml"] == pytest.approx(0.7)
    assert food["mass_g"] == pytest.approx(food["volume_ml"] * 0.7)
    assert body["mass_g"] == pytest.approx(food["mass_g"])
    assert body["notes"] == []
    # The page lists the foods, each with the colour and ink of its marker on the overlay.
    assert (food["color"], food["ink"]) == ("#ff9830", "#1d1d1f")

    overlay = client.get(body["breakdown"])
    assert overlay.headers["content-type"] == "image/jpeg"
    drawn = Image.open(io.BytesIO(overlay.content))
    assert max(drawn.size) <= OVERLAY_SIDE_PX
    # So the overlay is the photo alone, without the panel a saved report has.
    assert drawn.width / drawn.height == pytest.approx(WIDTH / HEIGHT, rel=0.01)
    stored = json.loads((tmp_path / body["capture_id"] / "estimate.json").read_text())
    assert stored["mass_g"] == pytest.approx(body["mass_g"])


def test_named_foods_replace_recognition(tmp_path):
    service, recognizer = _service(tmp_path)
    response = TestClient(create_app(service)).post(
        "/estimate",
        files={"top": ("top.jpg", _photo(), "image/jpeg")},
        data={"foods": "Rice, century egg\n"},
    )

    assert response.status_code == 200, response.text
    assert recognizer.calls == 0
    assert response.json()["notes"] == ["No volume measured for: century egg"]


def test_side_photos_are_kept_with_the_capture(client, tmp_path):
    files = [("top", ("top.jpg", _photo(), "image/jpeg"))]
    files += [("sides", (f"{n}.jpg", _photo(), "image/jpeg")) for n in range(2)]
    body = client.post("/estimate", files=files).json()

    views = sorted(path.name for path in (tmp_path / body["capture_id"] / "views").iterdir())
    assert views == ["01.jpg", "02.jpg"]


def test_a_dish_that_cannot_be_measured_says_why(tmp_path):
    class NoCard:
        def meters_per_unit(self, reconstruction, masks):
            raise ScaleError("No View shows a card with the expected shape.")

    service, _ = _service(tmp_path, anchor=NoCard())
    response = TestClient(create_app(service)).post(
        "/estimate", files={"top": ("top.jpg", _photo(), "image/jpeg")}
    )

    assert response.status_code == 422
    assert "No View shows a card" in response.json()["detail"]


def test_a_file_that_is_no_photo_is_refused(client):
    response = client.post("/estimate", files={"top": ("top.jpg", b"text", "image/jpeg")})

    assert response.status_code == 422
    assert "not a photo" in response.json()["detail"]


def test_too_many_side_photos_are_refused(client):
    files = [("top", ("top.jpg", _photo(), "image/jpeg"))]
    files += [("sides", (f"{n}.jpg", b"", "image/jpeg")) for n in range(17)]

    assert client.post("/estimate", files=files).status_code == 422


def test_an_overlay_is_found_only_by_a_capture_id(client):
    assert client.get("/captures/..%2F..%2Fsecret/breakdown.jpg").status_code == 404
    assert client.get("/captures/20261111-120000-abcdef/breakdown.jpg").status_code == 404
