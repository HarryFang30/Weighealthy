import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from sample_datasets import write_omnifood8k
from weighealthy.cli import app
from weighealthy.domain import UNKNOWN, DishEstimate, FoodEstimate, FoodLabel, ViewMasks
from weighealthy.experiments.calibration import Calibration
from weighealthy.pipeline.build import build_anchor
from weighealthy.pipeline.pipeline import PipelineResult
from weighealthy.scale import CardAnchor, FallbackAnchor, ScaleError

runner = CliRunner()
CONFIGS = Path(__file__).parents[1] / "configs"


def _write_labels(root) -> None:
    (root / "metadata").mkdir(parents=True)
    (root / "metadata" / "dish_metadata_cafe1.csv").write_text(
        "dish_1,100.0,200.0,1.0,2.0,3.0,ingr_1,rice,200.0,100.0,1.0,2.0,3.0\n"
        "dish_2,300.0,400.0,1.0,2.0,3.0,ingr_1,rice,400.0,300.0,1.0,2.0,3.0\n"
    )
    (root / "metadata" / "dish_metadata_cafe2.csv").write_text("")


def _write_run(run_dir, offset: float) -> None:
    run_dir.mkdir()
    lines = [
        {
            "dish_id": dish_id,
            "mass_g": mass + offset,
            "energy_kcal": energy,
            "fat_g": 1.0,
            "carb_g": 2.0,
            "protein_g": 3.0,
            "failed": False,
            "error": "",
            "foods": [],
            "direct": {"mass_g": mass, "energy_kcal": energy},
        }
        for dish_id, mass, energy in [("dish_1", 200.0, 100.0), ("dish_2", 400.0, 300.0)]
    ]
    (run_dir / "predictions.shard0.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")


def test_every_command_group_shows_help():
    for args in (["--help"], ["data", "--help"], ["benchmark", "--help"], ["baseline", "--help"]):
        assert runner.invoke(app, args).exit_code == 0


def test_benchmark_uses_a_fixed_dish_list(tmp_path, monkeypatch):
    seen = {}

    def fake_run(dataset, dish_ids, candidates, side_counts, views_root, device):
        seen["dish_ids"] = list(dish_ids)
        return pd.DataFrame({"model": ["vggt"], "side_views": [0]})

    monkeypatch.setattr("weighealthy.experiments.reconstruction_benchmark.run_benchmark", fake_run)
    monkeypatch.setattr(
        "weighealthy.experiments.reconstruction_benchmark.summarize", lambda results: results
    )
    dish_list = tmp_path / "dishes.txt"
    dish_list.write_text("dish_2\ndish_1\n")

    result = runner.invoke(
        app,
        [
            "benchmark",
            "reconstruction",
            "--root",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
            "--model",
            "vggt=facebook/VGGT-1B",
            "--side-views",
            "0",
            "--dish-list",
            str(dish_list),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["dish_ids"] == ["dish_2", "dish_1"]


def test_fallback_metric_option_reaches_the_scale_anchor(tmp_path, monkeypatch):
    seen = {}

    def stop(config, device, cache_dir=None):
        seen["anchor"] = build_anchor(config.scale)
        raise typer.Exit()

    monkeypatch.setattr("weighealthy.pipeline.build.build_pipeline", stop)
    args = ["run", "--config", str(CONFIGS / "capture_mcard.yaml"), "--output", str(tmp_path)]

    assert runner.invoke(app, args).exit_code == 0
    assert isinstance(seen["anchor"], CardAnchor)

    assert runner.invoke(app, [*args, "--fallback-metric"]).exit_code == 0
    assert isinstance(seen["anchor"], FallbackAnchor)


def test_estimate_reports_a_dish_it_cannot_measure(tmp_path, monkeypatch):
    class NoCard:
        def run(self, dish):
            raise ScaleError("No View shows a card with the expected shape.")

    monkeypatch.setattr(
        "weighealthy.pipeline.build.build_pipeline", lambda *args, **kwargs: NoCard()
    )
    capture = tmp_path / "lunch"
    capture.mkdir()
    Image.new("RGB", (8, 8)).save(capture / "top.jpg")

    result = runner.invoke(
        app,
        [
            "estimate",
            "--config",
            str(CONFIGS / "capture_mcard_single.yaml"),
            "--capture",
            str(capture),
            "--output",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 1
    assert "Could not estimate lunch: No View shows a card" in result.output


def test_estimate_takes_given_foods_and_lists_each_food(tmp_path, monkeypatch):
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:20, 10:20] = True
    rice = FoodEstimate(FoodLabel("white rice", "rice"), 300.0, 150.0, 195.0, 0.0, 0.0, 0.0)
    egg = FoodEstimate(FoodLabel("century egg", UNKNOWN), 40.0, 30.0, 45.0, 0.0, 0.0, 0.0)
    seen = {}

    class Given:
        def run(self, dish):
            return PipelineResult(
                estimate=DishEstimate(dish.id, (rice, egg)),
                labels=(rice.label, egg.label, FoodLabel("scallions", "scallions")),
                masks={"top": ViewMasks(foods={"white rice": mask, "century egg": mask})},
                reconstruction=None,
            )

    def build(config, device, cache_dir=None, food_names=None, densities=None):
        seen.update(food_names=food_names, densities=densities)
        return Given()

    monkeypatch.setattr("weighealthy.pipeline.build.build_pipeline", build)
    capture = tmp_path / "lunch"
    capture.mkdir()
    Image.new("RGB", (40, 40)).save(capture / "top.jpg")
    foods = ["white rice", "century egg", "scallions"]
    fitted = tmp_path / "densities.json"
    fitted.write_text(json.dumps({"densities": {"rice": 0.47}, "servings": {}, "unused": []}))

    result = runner.invoke(
        app,
        [
            "estimate",
            "--config",
            str(CONFIGS / "capture_mcard_single.yaml"),
            "--capture",
            str(capture),
            "--output",
            str(tmp_path / "out"),
            *(arg for food in foods for arg in ("--food", food)),
            "--densities",
            str(fitted),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["food_names"] == foods
    assert seen["densities"] == {"rice": 0.47}
    assert "180 g, 240 kcal" in result.output
    assert "white rice -> rice: 300 ml x 0.50 g/ml = 150 g" in result.output
    assert "No volume measured for: scallions" in result.output
    assert "a typical density, for: century egg" in result.output
    assert (tmp_path / "out" / "breakdown.png").exists()


def test_calibrate_reports_a_run_with_no_successes(tmp_path):
    _write_labels(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = {"dish_id": "dish_1", "failed": True, "foods": []}
    (run_dir / "predictions.shard0.jsonl").write_text(json.dumps(record) + "\n")

    result = runner.invoke(
        app,
        [
            "calibrate",
            "--run-dir",
            str(run_dir),
            "--root",
            str(tmp_path),
            "--output",
            str(tmp_path / "calibration.json"),
        ],
    )

    assert result.exit_code == 1
    assert "successful" in result.output


def test_serve_keeps_one_pipeline_behind_the_web_page(tmp_path, monkeypatch):
    seen = {}

    def build(config, device, cache_dir=None, food_names=None, recognize=True, densities=None):
        seen.update(recognize=recognize, densities=densities)
        return object()

    def run(web_app, host, port):
        seen.update(app=web_app, host=host, port=port)

    monkeypatch.setattr("weighealthy.pipeline.build.build_pipeline", build)
    monkeypatch.setattr("uvicorn.run", run)
    config = str(CONFIGS / "capture_mcard.yaml")
    args = ["serve", "--config", config, "--output", str(tmp_path), "--port", "8123"]
    result = runner.invoke(app, [*args, "--no-recognize"])

    assert result.exit_code == 0, result.output
    assert seen["recognize"] is False
    assert seen["densities"] is None
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8123)
    assert TestClient(seen["app"]).get("/info").json()["recognizes"] is False

    fitted = tmp_path / "densities.json"
    fitted.write_text(json.dumps({"densities": {"french fries": 0.47}}))
    assert runner.invoke(app, [*args, "--densities", str(fitted)]).exit_code == 0
    assert seen["densities"] == {"french fries": 0.47}


@pytest.mark.parametrize(
    "command",
    [
        ["estimate", "--capture", "lunch", "--output", "out"],
        ["serve", "--output", "out"],
        ["fit-densities", "--captures", "captures", "--output", "densities.json"],
        ["run", "--output", "out"],
    ],
)
def test_a_configuration_no_pipeline_can_be_built_from_ends_the_command(
    tmp_path, monkeypatch, command
):
    def refuse(*args, **options):
        raise ValueError("The rig anchor needs meters_per_unit.")

    monkeypatch.setattr("weighealthy.pipeline.build.build_pipeline", refuse)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "captures").mkdir()
    (tmp_path / "captures" / "foods.csv").write_text("dish_id,food,grams,names\n")
    result = runner.invoke(app, [*command, "--config", str(CONFIGS / "capture_mcard.yaml")])

    assert result.exit_code == 2
    assert "The rig anchor needs meters_per_unit." in result.output


def test_fit_densities_weighs_each_food_against_its_measured_volume(tmp_path, monkeypatch):
    volumes = {
        "fries_1": {"french fries": 150.0},
        "fries_2": {"french fries": 200.0},
        "burger": {"bun": 300.0, "beef": 5.0},
    }
    named = {}

    class Named:
        def __init__(self, names):
            self.names = list(names)

        def run(self, dish):
            named[dish.id] = self.names
            if dish.id == "no_card":
                raise ScaleError("No View shows a card with the expected shape.")
            foods = tuple(
                FoodEstimate(FoodLabel(name, name), volumes[dish.id][name], 1.0, 0.0, 0.0, 0.0, 0.0)
                for name in self.names
            )
            return PipelineResult(DishEstimate(dish.id, foods), (), {}, None)

    class Loaded:
        def with_foods(self, names):
            return Named(names)

    seen = {}

    def build(config, device, cache_dir=None, food_names=None, recognize=True):
        seen.update(cache_dir=cache_dir, recognize=recognize)
        return Loaded()

    monkeypatch.setattr("weighealthy.pipeline.build.build_pipeline", build)
    captures = tmp_path / "captures"
    for dish_id in (*volumes, "no_card"):
        (captures / dish_id).mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(captures / dish_id / "top.jpg")
    (captures / "foods.csv").write_text(
        "dish_id,food,grams\n"
        "fries_1,french_fries,75.0\n"
        "fries_2,french_fries,90.0\n"
        "burger,bun,45.0\n"
        "burger,beef,51.0\n"
        "no_card,rice,50.0\n"
    )
    output = tmp_path / "fit" / "densities.json"

    result = runner.invoke(
        app,
        [
            "fit-densities",
            "--config",
            str(CONFIGS / "capture_mcard.yaml"),
            "--captures",
            str(captures),
            "--output",
            str(output),
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (seen["cache_dir"], seen["recognize"]) == (tmp_path / "cache", False)
    assert named["burger"] == ["bun", "beef"]
    written = json.loads(output.read_text())
    # 75 g on 150 ml and 90 g on 200 ml: the median of 0.50 and 0.45.
    assert written["densities"] == {"bun": 0.15, "french fries": 0.475}
    assert [row["food"] for row in written["unused"]] == ["beef"]
    assert "Could not measure no_card: No View shows a card" in result.output
    assert "Not used: beef on burger: 10.20 g/ml is outside" in result.output
    assert "Mass error on 3 Dishes" in result.output


def test_fit_densities_stops_when_no_food_gives_a_density(tmp_path, monkeypatch):
    class Unmeasured:
        def with_foods(self, names):
            return self

        def run(self, dish):
            return PipelineResult(DishEstimate(dish.id, ()), (), {}, None)

    monkeypatch.setattr(
        "weighealthy.pipeline.build.build_pipeline", lambda *args, **kwargs: Unmeasured()
    )
    (tmp_path / "lunch").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "lunch" / "top.jpg")
    (tmp_path / "foods.csv").write_text("dish_id,food,grams\nlunch,rice,50.0\n")
    output = tmp_path / "densities.json"
    config = str(CONFIGS / "capture_mcard.yaml")

    result = runner.invoke(
        app, ["fit-densities", "--config", config, "--captures", str(tmp_path), "--output", output]
    )

    assert result.exit_code == 1
    assert "No weighed food gave a density." in result.output
    assert not output.exists()


def test_calibrate_fuses_direct_estimates_unless_told_not_to(tmp_path):
    _write_labels(tmp_path)
    _write_run(tmp_path / "run", offset=0.0)
    args = ["calibrate", "--run-dir", str(tmp_path / "run"), "--root", str(tmp_path)]

    fused = runner.invoke(app, [*args, "--output", str(tmp_path / "fused.json")])
    linear = runner.invoke(app, [*args, "--output", str(tmp_path / "linear.json"), "--no-fusion"])

    assert fused.exit_code == 0, fused.output
    assert "Fused" in fused.output
    assert Calibration.load(tmp_path / "fused.json").fused_mass is not None
    assert linear.exit_code == 0, linear.output
    assert Calibration.load(tmp_path / "linear.json").fused_mass is None


def test_evaluate_writes_metrics(tmp_path):
    _write_labels(tmp_path)
    run_dir = tmp_path / "run"
    _write_run(run_dir, offset=30.0)

    result = runner.invoke(app, ["evaluate", "--run-dir", str(run_dir), "--root", str(tmp_path)])

    assert result.exit_code == 0, result.output
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["mass_g_mae"] == 30.0
    assert metrics["mass_g_mae_pct"] == 10.0
    # The run names no Food Items, so each Dish misses all of its rice.
    assert metrics["food_error_g"] == 300.0
    assert "run" in result.output


def test_evaluate_names_the_metrics_after_the_calibration(tmp_path):
    _write_labels(tmp_path)
    run_dir = tmp_path / "run"
    _write_run(run_dir, offset=30.0)
    for name in ("calibration", "calibration_measured"):
        Calibration({}, mass_intercept=200.0).save(tmp_path / f"{name}.json")
        args = ["evaluate", "--run-dir", str(run_dir), "--root", str(tmp_path)]
        result = runner.invoke(app, [*args, "--calibration", str(tmp_path / f"{name}.json")])
        assert result.exit_code == 0, result.output

    assert (run_dir / "metrics_calibration.json").exists()
    assert (run_dir / "metrics_calibration_measured.json").exists()


def test_run_and_evaluate_an_omnifood8k_dish_list(tmp_path, monkeypatch):
    class Rice:
        def __init__(self) -> None:
            self.seen = []

        def estimate(self, dish):
            self.seen.append((dish.id, len(dish.views)))
            food = FoodEstimate(FoodLabel("rice", "rice"), 100.0, 150.0, 200.0, 0.0, 0.0, 0.0)
            return DishEstimate(dish.id, (food,))

    estimator = Rice()
    monkeypatch.setattr(
        "weighealthy.pipeline.build.build_pipeline", lambda *args, **options: estimator
    )
    root = write_omnifood8k(tmp_path / "omnifood8k")
    (tmp_path / "dishes.txt").write_text("omnifood8k_80\n")
    run_dir = tmp_path / "run"
    args = [
        "run",
        "--config",
        str(CONFIGS / "omnifood8k_omega_fused.yaml"),
        "--output",
        str(run_dir),
        "--omnifood8k",
        str(root),
        "--split",
        "test",
        "--dish-list",
        str(tmp_path / "dishes.txt"),
    ]
    assert runner.invoke(app, args).exit_code == 0
    assert estimator.seen == [("omnifood8k_80", 6)]

    result = runner.invoke(app, ["evaluate", "--run-dir", str(run_dir), "--omnifood8k", str(root)])

    assert result.exit_code == 0, result.output
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["mass_g_mae"] == pytest.approx(173.5 - 150.0)
    # Rice is 30 g over its 120 g, and the grapes were not named.
    assert metrics["food_error_g"] == pytest.approx(30.0 + 53.5)


def test_fit_factor_on_some_dishes_and_score_the_others(tmp_path):
    from weighealthy.estimation.food_table import FoodTable

    root = write_omnifood8k(tmp_path / "omnifood8k")
    density = FoodTable.load().record("rice").density_g_per_ml
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Each measured volume gives twice the weighed mass.
    lines = [
        {
            "dish_id": dish_id,
            "failed": False,
            "foods": [
                {
                    "label": {"name": "rice", "vocabulary_entry": "rice"},
                    "volume_ml": 2 * mass / density,
                }
            ],
            "direct": None,
        }
        for dish_id, mass in [
            ("omnifood8k_2", 106.8),
            ("omnifood8k_9", 50.0),
            ("omnifood8k_80", 173.5),
        ]
    ]
    (run_dir / "predictions.shard0.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    Calibration({}).save(tmp_path / "literature.json")
    (tmp_path / "fit.txt").write_text("omnifood8k_2\nomnifood8k_9\n")
    (tmp_path / "score.txt").write_text("omnifood8k_80\n")
    common = ["--run-dir", str(run_dir), "--omnifood8k", str(root)]

    fitted = runner.invoke(
        app,
        [
            "fit-factor",
            *common,
            "--calibration",
            str(tmp_path / "literature.json"),
            "--dish-list",
            str(tmp_path / "fit.txt"),
            "--output",
            str(tmp_path / "factor.json"),
        ],
    )
    assert fitted.exit_code == 0, fitted.output
    assert Calibration.load(tmp_path / "factor.json").mass_slope == pytest.approx(0.5)

    scored = runner.invoke(
        app,
        [
            "evaluate",
            *common,
            "--calibration",
            str(tmp_path / "factor.json"),
            "--dish-list",
            str(tmp_path / "score.txt"),
        ],
    )
    assert scored.exit_code == 0, scored.output
    metrics = json.loads((run_dir / "metrics_factor_score.json").read_text())
    assert metrics["dishes"] == 1
    assert metrics["mass_g_mae"] == pytest.approx(0.0, abs=1e-6)


def test_compare_prefers_the_better_run(tmp_path):
    _write_labels(tmp_path)
    _write_run(tmp_path / "good", offset=1.0)
    _write_run(tmp_path / "bad", offset=30.0)

    result = runner.invoke(
        app,
        [
            "compare",
            "--run-a",
            str(tmp_path / "good"),
            "--run-b",
            str(tmp_path / "bad"),
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "good minus bad = -29.00" in result.output


def test_compare_applies_a_calibration_to_one_run(tmp_path):
    _write_labels(tmp_path)
    _write_run(tmp_path / "good", offset=1.0)
    _write_run(tmp_path / "bad", offset=30.0)
    # With no Food Items to rescale, this calibration estimates 200 g for every Dish.
    Calibration({}, mass_slope=1.0, mass_intercept=200.0).save(tmp_path / "calibration.json")

    result = runner.invoke(
        app,
        [
            "compare",
            "--run-a",
            str(tmp_path / "good"),
            "--run-b",
            str(tmp_path / "bad"),
            "--root",
            str(tmp_path),
            "--calibration-a",
            str(tmp_path / "calibration.json"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "good minus bad = 70.00" in result.output


def _write_results(path) -> None:
    pd.DataFrame(
        [
            ["dish_1", "claude", "single", 220.0, 110.0, "opus", "2026-11-02"],
            ["dish_2", "claude", "single", 380.0, 290.0, "opus", "2026-11-02"],
        ],
        columns=["dish_id", "service", "mode", "mass_g", "energy_kcal", "model", "date"],
    ).to_csv(path, index=False)


def test_baseline_evaluate_scores_filled_rows(tmp_path):
    _write_labels(tmp_path)
    sheet = tmp_path / "results.csv"
    _write_results(sheet)

    result = runner.invoke(
        app, ["baseline", "evaluate", "--results", str(sheet), "--root", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert "claude_single" in result.output


def test_baseline_evaluate_compares_each_baseline_with_the_first_run(tmp_path):
    _write_labels(tmp_path)
    _write_results(tmp_path / "results.csv")
    _write_run(tmp_path / "multi", offset=0.0)

    result = runner.invoke(
        app,
        [
            "baseline",
            "evaluate",
            "--results",
            str(tmp_path / "results.csv"),
            "--root",
            str(tmp_path),
            "--compare-run",
            str(tmp_path / "multi"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Each baseline minus multi" in result.output
    assert "- claude_single: mass " in result.output


def test_baseline_evaluate_needs_one_calibration_per_run(tmp_path):
    _write_labels(tmp_path)
    _write_results(tmp_path / "results.csv")
    _write_run(tmp_path / "multi", offset=1.0)
    _write_run(tmp_path / "single", offset=1.0)
    Calibration({}).save(tmp_path / "calibration.json")

    result = runner.invoke(
        app,
        [
            "baseline",
            "evaluate",
            "--results",
            str(tmp_path / "results.csv"),
            "--root",
            str(tmp_path),
            "--compare-run",
            str(tmp_path / "multi"),
            "--compare-run",
            str(tmp_path / "single"),
            "--calibration",
            str(tmp_path / "calibration.json"),
        ],
    )

    assert result.exit_code == 1
    assert "one --calibration per --compare-run" in result.output
