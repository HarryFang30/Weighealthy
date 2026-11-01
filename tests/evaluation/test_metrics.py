import pandas as pd
import pytest

from weighealthy.evaluation.metrics import error_metrics, metrics_table, paired_difference


def _frame(mass: list[float], energy: list[float], **extra) -> pd.DataFrame:
    ids = [f"d{i}" for i in range(len(mass))]
    return pd.DataFrame({"mass_g": mass, "energy_kcal": energy, **extra}, index=ids)


def test_mae_percent_uses_the_mean_of_the_ground_truth():
    truth = _frame([100.0, 300.0], [200.0, 200.0])
    predicted = _frame([110.0, 270.0], [200.0, 100.0], failed=[False, True])

    metrics = error_metrics(predicted, truth)

    assert metrics["mass_g_mae"] == pytest.approx(20.0)
    assert metrics["mass_g_mae_pct"] == pytest.approx(10.0)
    assert metrics["energy_kcal_mae"] == pytest.approx(50.0)
    assert metrics["failure_rate"] == pytest.approx(0.5)
    assert metrics["dishes"] == 2


def test_paired_difference_favors_the_more_accurate_run():
    truth = _frame([100.0] * 50, [100.0] * 50)
    accurate = _frame([101.0] * 50, [100.0] * 50)
    worse = _frame([120.0] * 50, [100.0] * 50)

    result = paired_difference(accurate, worse, truth, "mass_g")

    assert result["difference"] == pytest.approx(-19.0)
    assert result["ci_high"] < 0


def test_metrics_table_lists_each_run():
    truth = _frame([100.0], [100.0])
    table = metrics_table({"multi_view": error_metrics(truth, truth)})
    assert "multi_view" in table
    assert "0.0%" in table
