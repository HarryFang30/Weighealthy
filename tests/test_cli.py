import json

import pandas as pd
from typer.testing import CliRunner

from weighealthy.cli import app

runner = CliRunner()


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
        }
        for dish_id, mass, energy in [("dish_1", 200.0, 100.0), ("dish_2", 400.0, 300.0)]
    ]
    (run_dir / "predictions.shard0.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")


def test_every_command_group_shows_help():
    for args in (["--help"], ["data", "--help"], ["benchmark", "--help"], ["baseline", "--help"]):
        assert runner.invoke(app, args).exit_code == 0


def test_evaluate_writes_metrics(tmp_path):
    _write_labels(tmp_path)
    run_dir = tmp_path / "run"
    _write_run(run_dir, offset=30.0)

    result = runner.invoke(app, ["evaluate", "--run-dir", str(run_dir), "--root", str(tmp_path)])

    assert result.exit_code == 0, result.output
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["mass_g_mae"] == 30.0
    assert metrics["mass_g_mae_pct"] == 10.0
    assert "run" in result.output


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


def test_baseline_evaluate_scores_filled_rows(tmp_path):
    _write_labels(tmp_path)
    sheet = tmp_path / "results.csv"
    pd.DataFrame(
        [
            ["dish_1", "claude", "single", 220.0, 110.0, "opus", "2026-11-02"],
            ["dish_2", "claude", "single", 380.0, 290.0, "opus", "2026-11-02"],
        ],
        columns=["dish_id", "service", "mode", "mass_g", "energy_kcal", "model", "date"],
    ).to_csv(sheet, index=False)

    result = runner.invoke(
        app, ["baseline", "evaluate", "--results", str(sheet), "--root", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert "claude_single" in result.output
