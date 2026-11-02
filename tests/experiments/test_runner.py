import json

import pytest

from weighealthy.domain import DirectEstimate, Dish, DishEstimate
from weighealthy.experiments.runner import load_records, run_estimator, shard, totals_frame


class _Estimator:
    def __init__(self) -> None:
        self.seen = []

    def estimate(self, dish: Dish) -> DishEstimate:
        self.seen.append(dish.id)
        if dish.id == "bad":
            raise ValueError("no food found")
        return DishEstimate(dish.id)


def _make_dish(dish_id: str) -> Dish:
    return Dish(dish_id, ())


def test_failed_dishes_count_as_zero_and_are_recorded(tmp_path):
    output = tmp_path / "predictions.jsonl"
    run_estimator(_Estimator(), ["good", "bad"], _make_dish, output)

    records = {r["dish_id"]: r for r in load_records(tmp_path)}
    assert records["good"]["failed"] is False
    assert records["bad"]["failed"] is True
    assert records["bad"]["mass_g"] == 0
    assert "no food found" in records["bad"]["error"]


def test_records_keep_the_direct_estimate(tmp_path):
    class WithDirect:
        def estimate(self, dish: Dish) -> DishEstimate:
            return DishEstimate(dish.id, direct=DirectEstimate(250.0, 400.0))

    run_estimator(WithDirect(), ["good"], _make_dish, tmp_path / "predictions.jsonl")

    [record] = load_records(tmp_path)
    assert record["direct"] == {"mass_g": 250.0, "energy_kcal": 400.0}
    assert record["mass_g"] == 0


def test_running_out_of_gpu_memory_stops_the_run_without_recording_the_dish(tmp_path):
    class OutOfMemory:
        def estimate(self, dish: Dish) -> DishEstimate:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    output = tmp_path / "predictions.jsonl"
    with pytest.raises(RuntimeError, match="out of memory"):
        run_estimator(OutOfMemory(), ["dish"], _make_dish, output)
    assert load_records(tmp_path) == []


def test_runs_resume_without_repeating_finished_dishes(tmp_path):
    output = tmp_path / "predictions.jsonl"
    output.write_text(json.dumps({"dish_id": "good"}) + "\n")
    estimator = _Estimator()
    run_estimator(estimator, ["good", "next"], _make_dish, output)
    assert estimator.seen == ["next"]


def test_shards_are_disjoint_and_complete():
    ids = [f"dish_{i}" for i in range(7)]
    parts = [shard(ids, index, 3) for index in range(3)]
    assert sorted(sum(parts, [])) == sorted(ids)


def test_totals_frame_indexes_by_dish(tmp_path):
    output = tmp_path / "predictions.shard0.jsonl"
    run_estimator(_Estimator(), ["good"], _make_dish, output)
    frame = totals_frame(load_records(tmp_path))
    assert frame.loc["good", "mass_g"] == 0
