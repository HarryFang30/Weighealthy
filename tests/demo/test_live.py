"""Live captures on fake models: photos are segmented one at a time, then the Dish is measured."""

import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fakes import FakeRecognizer, FakeReconstructor, FakeSegmenter, FixedAnchor
from synthetic import HEIGHT, WIDTH, top_down_scene
from weighealthy.demo.app import create_app
from weighealthy.demo.live import CHECK_SIDE_PX
from weighealthy.demo.service import LIVE_CAPTURES_KEPT, DemoService
from weighealthy.domain import ViewMasks
from weighealthy.estimation.food_table import FoodTable
from weighealthy.pipeline import Pipeline, PipelineConfig
from weighealthy.pipeline.config import ScaleConfig, ViewsConfig

CONFIG = PipelineConfig(
    name="live", scale=ScaleConfig(anchor="card"), views=ViewsConfig(top_down=True, side_count=8)
)


def _photo() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (WIDTH, HEIGHT), "white").save(buffer, "JPEG")
    return buffer.getvalue()


def _card() -> np.ndarray:
    card = np.zeros((HEIGHT, WIDTH), dtype=bool)
    card[200:254, 300:386] = True
    return card


def _service(tmp_path, config=CONFIG, card=None) -> tuple[DemoService, FakeSegmenter]:
    reconstruction, masks, _ = top_down_scene(units_per_meter=2.0)
    top = masks["top"]
    if card is not None:
        top = ViewMasks(foods=top.foods, vessel=top.vessel, card=card)
    # Side photos show the same scene, which the fake Reconstruction leaves out.
    segmenter = FakeSegmenter({"top": top, "01": top, "02": top})
    pipeline = Pipeline(
        recognizer=FakeRecognizer(["rice"]),
        segmenter=segmenter,
        reconstructor=FakeReconstructor(reconstruction),
        anchor=FixedAnchor(0.5),
        table=FoodTable.load().with_densities({"rice": 0.7}),
    )
    return DemoService(pipeline, config, tmp_path, recognizes=False), segmenter


def _wait_for(condition, seconds: float = 5.0) -> None:
    """The overlay of a live capture is kept after the answer, so it may take a moment."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _open(client: TestClient, foods: str = "Rice") -> str:
    response = client.post("/live", data={"foods": foods})
    assert response.status_code == 200, response.text
    return response.json()["capture_id"]


def _send(client: TestClient, capture_id: str, slot: str):
    return client.post(
        f"/live/{capture_id}/photos/{slot}", files={"photo": ("photo.jpg", _photo(), "image/jpeg")}
    )


def test_each_photo_is_segmented_once_as_it_arrives(tmp_path):
    service, segmenter = _service(tmp_path)
    client = TestClient(create_app(service))
    opened = client.post("/live", data={"foods": "Rice"}).json()
    assert opened["foods"] == [{"name": "rice", "color": "#ff9830"}]
    capture_id = opened["capture_id"]

    check = _send(client, capture_id, "top").json()
    assert (check["view"], check["card"]) == ("top", False)
    [food] = check["foods"]
    assert (food["name"], food["color"]) == ("rice", "#ff9830")
    assert food["share"] == pytest.approx(80 * 100 / (WIDTH * HEIGHT))
    drawn = client.get(check["check"])
    assert drawn.headers["content-type"] == "image/jpeg"
    assert max(Image.open(io.BytesIO(drawn.content)).size) <= CHECK_SIDE_PX
    assert segmenter.calls == 1

    measured = client.post(f"/live/{capture_id}/measure")

    assert measured.status_code == 200, measured.text
    assert segmenter.calls == 1
    body = measured.json()
    assert body["capture_id"] == capture_id
    measured_food = body["foods"][0]
    assert measured_food["color"] == "#ff9830"
    # The page numbers each food on the photo's check, at the center of the food.
    assert measured_food["at"] == pytest.approx([199.5 / WIDTH, 149.5 / HEIGHT])
    _wait_for(lambda: client.get(body["breakdown"]).status_code == 200)
    whole = client.post(
        "/estimate", files={"top": ("top.jpg", _photo(), "image/jpeg")}, data={"foods": "rice"}
    ).json()
    assert body["mass_g"] == pytest.approx(whole["mass_g"])


def test_a_photo_taken_again_replaces_the_first(tmp_path):
    service, segmenter = _service(tmp_path)
    client = TestClient(create_app(service))
    capture_id = _open(client)

    _send(client, capture_id, "top")
    _send(client, capture_id, "top")

    assert segmenter.calls == 2
    assert sorted(path.name for path in (tmp_path / capture_id).glob("*.jpg")) == ["top.jpg"]


def test_side_photos_go_to_their_numbered_slots(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))
    capture_id = _open(client)

    assert _send(client, capture_id, "2").json()["view"] == "02"
    assert [path.name for path in (tmp_path / capture_id / "views").iterdir()] == ["02.jpg"]
    assert client.get(f"/live/{capture_id}/photos/2/check.jpg").status_code == 200
    assert client.get(f"/live/{capture_id}/photos/1/check.jpg").status_code == 404


def test_a_card_with_four_corners_can_be_measured(tmp_path):
    client = TestClient(create_app(_service(tmp_path, card=_card())[0]))
    capture_id = _open(client)

    assert _send(client, capture_id, "top").json()["card"] is True


def test_a_card_cut_off_by_the_frame_cannot(tmp_path):
    card = np.zeros((HEIGHT, WIDTH), dtype=bool)
    card[200:254, WIDTH - 40 :] = True
    client = TestClient(create_app(_service(tmp_path, card=card)[0]))
    capture_id = _open(client)

    assert _send(client, capture_id, "top").json()["card"] is False


def test_measuring_needs_the_photo_from_above(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))
    capture_id = _open(client)
    _send(client, capture_id, "1")

    response = client.post(f"/live/{capture_id}/measure")

    assert response.status_code == 422
    assert "photo from above" in response.json()["detail"]


def test_a_live_capture_needs_food_names(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))

    response = client.post("/live", data={"foods": " , "})

    assert response.status_code == 422
    assert "Name the foods" in response.json()["detail"]


def test_unknown_captures_and_slots_are_not_found(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))
    capture_id = _open(client)

    assert _send(client, "20261111-120000-abcdef", "top").status_code == 404
    assert client.post("/live/20261111-120000-abcdef/measure").status_code == 404
    assert _send(client, capture_id, "17").status_code == 404
    assert _send(client, capture_id, "front").status_code == 404
    assert client.get("/live/..%2Fsecret/photos/top/check.jpg").status_code == 404


def test_a_configuration_without_side_photos_refuses_them(tmp_path):
    config = CONFIG.model_copy(update={"views": ViewsConfig(top_down=True, side_count=0)})
    client = TestClient(create_app(_service(tmp_path, config=config)[0]))
    capture_id = _open(client)

    response = _send(client, capture_id, "1")

    assert response.status_code == 422
    assert "from above alone" in response.json()["detail"]


def test_only_the_latest_live_captures_stay_open(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))
    first = _open(client)
    for _ in range(LIVE_CAPTURES_KEPT):
        _open(client)

    assert _send(client, first, "top").status_code == 404


def test_a_photo_that_cannot_be_read_is_refused(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))
    capture_id = _open(client)

    response = client.post(
        f"/live/{capture_id}/photos/top", files={"photo": ("photo.jpg", b"text", "image/jpeg")}
    )

    assert response.status_code == 422
    assert "not a photo" in response.json()["detail"]


def test_warming_up_runs_the_models_without_keeping_a_capture(tmp_path):
    service, segmenter = _service(tmp_path / "runs")
    capture = tmp_path / "warm"
    (capture / "views").mkdir(parents=True)
    (capture / "top.jpg").write_bytes(_photo())

    assert service.warm_up(capture) >= 0
    assert segmenter.calls == 1
    assert not (tmp_path / "runs").exists()


def test_the_stage_page_and_the_configuration_name_are_served(tmp_path):
    client = TestClient(create_app(_service(tmp_path)[0]))

    assert "<video" in client.get("/stage").text
    assert client.get("/info").json()["config"] == "live"
