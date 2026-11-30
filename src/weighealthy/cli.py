"""Command line interface."""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    import pandas as pd

    from weighealthy.data.nutrition5k import DishLabel
    from weighealthy.domain import Dish
    from weighealthy.pipeline import Pipeline, PipelineConfig
    from weighealthy.pipeline.pipeline import DishEstimator

app = typer.Typer(no_args_is_help=True, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect datasets.")
benchmark_app = typer.Typer(no_args_is_help=True, help="Compare models on real data.")
baseline_app = typer.Typer(no_args_is_help=True, help="Run and score end-to-end baselines.")
app.add_typer(data_app, name="data")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(baseline_app, name="baseline")

DataRoot = Annotated[Path, typer.Option(envvar="WEIGHEALTHY_DATA", help="Nutrition5k directory.")]
# For commands that can read another dataset instead.
OptionalDataRoot = Annotated[
    Path | None, typer.Option(envvar="WEIGHEALTHY_DATA", help="Nutrition5k directory.")
]
OmniFood8KRoot = Annotated[
    Path | None,
    typer.Option(help="Use OmniFood8K from this folder, which holds 8036/; splits: train, test."),
]
ConfigPath = Annotated[Path, typer.Option(help="Pipeline configuration YAML.")]
RunDir = Annotated[Path, typer.Option(help="Directory holding a run's predictions.")]
FittedDensities = Annotated[
    Path | None,
    typer.Option(
        "--densities",
        help="Densities that `fit-densities` wrote for this setup's foods. The entries they "
        "name take them instead of the configuration's.",
    ),
]
FallbackMetric = Annotated[
    bool,
    typer.Option(
        help="If no MCard can be measured, use a metric model's scale. See docs/adr/0001."
    ),
]


@data_app.command("download")
def data_download(
    root: DataRoot,
    split: Annotated[list[str], typer.Option(help="Official split to fetch imagery for.")] = (),
    limit: Annotated[int | None, typer.Option(help="Fetch this many complete Dishes.")] = None,
    seed: int = 20261101,
    workers: int = 16,
) -> None:
    """Fetch labels and, for the given splits, side videos and top-down captures."""
    from weighealthy.data import download
    from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit

    download.download(download.label_files(), root, workers)
    if not split:
        return

    dataset = Nutrition5k(root)
    dish_ids = [dish_id for name in split for dish_id in dataset.split(OfficialSplit(name))]
    files = download.imagery_files(dish_ids)
    if limit is not None:
        complete = download.complete_dishes(files)
        chosen = set(random.Random(seed).sample(complete, limit))
        files = [item for item in files if item.dish_id in chosen]
    download.download(files, root, workers)


@benchmark_app.command("reconstruction")
def benchmark_reconstruction(
    root: DataRoot,
    output: Annotated[Path, typer.Option(help="Directory for results.csv and summary.csv.")],
    model: Annotated[list[str], typer.Option(help="Candidate as name=model; repeatable.")],
    side_views: Annotated[list[int], typer.Option(help="Side View counts; 0 is Top-down only.")],
    dish_list: Annotated[
        Path | None, typer.Option(help="File of Dish IDs to use instead of a random sample.")
    ] = None,
    dishes: int = 50,
    seed: int = 20261101,
    device: str = "cuda",
) -> None:
    """Compare reconstruction models against the overhead depth sensor on training Dishes."""
    from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit
    from weighealthy.experiments import reconstruction_benchmark as benchmark

    dataset = Nutrition5k(root)
    dish_ids = (
        dish_list.read_text().split()
        if dish_list
        else benchmark.benchmark_dishes(dataset, OfficialSplit.DEPTH_TRAIN, dishes, seed)
    )
    results = benchmark.run_benchmark(
        dataset,
        dish_ids,
        benchmark.parse_candidates(model),
        side_views,
        output / "views",
        device,
    )
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "results.csv", index=False)
    summary = benchmark.summarize(results)
    summary.to_csv(output / "summary.csv")
    typer.echo(summary.round(3).to_string())


@app.command("estimate")
def estimate(
    config: ConfigPath,
    capture: Annotated[Path, typer.Option(help="One Dish's capture directory.")],
    output: Annotated[Path, typer.Option(help="Directory for the overlay and JSON.")],
    food: Annotated[
        list[str],
        typer.Option(
            help="A food on the Dish in English, such as 'white rice'; repeatable. Given foods "
            "replace recognition, and each takes the density of its Vocabulary entry."
        ),
    ] = (),
    densities: FittedDensities = None,
    fallback_metric: FallbackMetric = False,
    device: str = "cuda",
) -> None:
    """Estimate one self-captured Dish and render its breakdown."""
    from weighealthy.data.captures import load_capture
    from weighealthy.domain import DishError
    from weighealthy.viz.report import estimate_notes, save_report

    pipeline_config = _load_config(config, fallback_metric)
    dish = load_capture(capture, pipeline_config.views.spec())
    pipeline = _build_pipeline(
        pipeline_config, device, food_names=list(food) or None, densities=_fitted(densities)
    )
    try:
        result = pipeline.run(dish)
    except DishError as error:
        typer.echo(f"Could not estimate {dish.id}: {error}", err=True)
        raise typer.Exit(1) from error

    save_report(dish, result, output)
    typer.echo(f"{result.estimate.mass_g:.0f} g, {result.estimate.energy_kcal:.0f} kcal")
    for item in result.estimate.foods:
        name, entry = item.label.name, item.label.vocabulary_entry
        density = item.mass_g / item.volume_ml
        typer.echo(
            f"  {name if entry == name else f'{name} -> {entry}'}: "
            f"{item.volume_ml:.0f} ml x {density:.2f} g/ml = {item.mass_g:.0f} g"
        )
    for note in estimate_notes(result):
        typer.echo(note)


@app.command("serve")
def serve(
    config: ConfigPath,
    output: Annotated[Path, typer.Option(help="Directory for uploaded captures and results.")],
    host: Annotated[
        str, typer.Option(help="Address to listen on; 0.0.0.0 lets other machines connect.")
    ] = "127.0.0.1",
    port: int = 8000,
    recognize: Annotated[
        bool,
        typer.Option(help="Load the vision-language model, to recognize foods left unnamed."),
    ] = True,
    densities: FittedDensities = None,
    fallback_metric: FallbackMetric = False,
    device: str = "cuda",
) -> None:
    """Serve a web page that estimates uploaded photos of a Dish, keeping the models loaded."""
    try:
        import uvicorn

        from weighealthy.demo.app import create_app
    except ImportError as error:
        typer.echo(f"The demo service needs requirements-demo.txt: {error}", err=True)
        raise typer.Exit(2) from error
    from weighealthy.demo.service import DemoService

    pipeline_config = _load_config(config, fallback_metric)
    pipeline = _build_pipeline(
        pipeline_config, device, recognize=recognize, densities=_fitted(densities)
    )
    service = DemoService(pipeline, pipeline_config, output, recognizes=recognize)
    uvicorn.run(create_app(service), host=host, port=port)


@app.command("fit-densities")
def fit_densities(
    config: ConfigPath,
    captures: Annotated[
        Path, typer.Option(help="Captures directory whose foods.csv gives each food's weight.")
    ],
    output: Annotated[Path, typer.Option(help="JSON file for the fitted densities.")],
    cache_dir: Annotated[
        Path | None, typer.Option(help="Keep Food Masks here, so a second fit skips them.")
    ] = None,
    device: str = "cuda",
) -> None:
    """Fit each food's density from captures whose foods were weighed one by one."""
    from weighealthy.data.captures import load_capture, load_weighed_foods
    from weighealthy.domain import DishError
    from weighealthy.estimation.food_table import FoodTable
    from weighealthy.experiments.serving_densities import (
        describe_fit,
        fit_serving_densities,
        measure_servings,
        save_fit,
    )

    pipeline_config = _load_config(config)
    weighed = load_weighed_foods(captures)
    pipeline = _build_pipeline(pipeline_config, device, cache_dir=cache_dir, recognize=False)
    servings = []
    for dish_id, foods in weighed.items():
        dish = load_capture(captures / dish_id, pipeline_config.views.spec())
        try:
            result = pipeline.with_foods(name for food in foods for name in food.names).run(dish)
        except DishError as error:
            typer.echo(f"Could not measure {dish_id}: {error}", err=True)
            continue
        servings.extend(measure_servings(dish_id, foods, result.estimate))
        typer.echo(f"{dish_id}: {result.estimate.mass_g:.0f} g measured")

    fit = fit_serving_densities(servings)
    if not fit.densities:
        typer.echo("No weighed food gave a density.", err=True)
        raise typer.Exit(1)
    save_fit(fit, output)
    typer.echo(describe_fit(servings, fit, FoodTable.load(pipeline_config.estimation.densities)))


@app.command("run")
def run(
    config: ConfigPath,
    output: RunDir,
    root: OptionalDataRoot = None,
    split: Annotated[str, typer.Option(help="fit, val or test.")] = "val",
    captures: Annotated[Path | None, typer.Option(help="Use this captures directory.")] = None,
    omnifood8k: OmniFood8KRoot = None,
    dish_list: Annotated[
        Path | None, typer.Option(help="File of Dish IDs to run instead of the whole split.")
    ] = None,
    shard_index: int = 0,
    shard_count: int = 1,
    limit: int | None = None,
    views_root: Annotated[Path | None, typer.Option(help="Where decoded views go.")] = None,
    cache: Annotated[Path | None, typer.Option(help="Stage cache directory.")] = None,
    fallback_metric: FallbackMetric = False,
    device: str = "cuda",
) -> None:
    """Run the pipeline over a dataset split or a captures directory."""
    pipeline_config = _load_config(config, fallback_metric)
    estimator = _build_pipeline(pipeline_config, device, cache_dir=cache)
    _run_estimator(
        estimator,
        pipeline_config,
        output,
        root,
        split,
        captures,
        shard_index,
        shard_count,
        limit,
        views_root,
        omnifood8k,
        dish_list,
    )


@app.command("calibrate")
def calibrate(
    run_dir: RunDir,
    root: DataRoot,
    output: Annotated[Path, typer.Option(help="Where to write calibration.json.")],
    fusion: Annotated[
        bool, typer.Option(help="Fuse the measured totals with the run's Direct Estimates.")
    ] = True,
    densities_only: Annotated[
        bool,
        typer.Option(help="Keep only Effective Density, for Dishes from another capture setup."),
    ] = False,
) -> None:
    """Fit Effective Density and the Dish-level correction from a run on the fit split."""
    from weighealthy.data.nutrition5k import Nutrition5k
    from weighealthy.estimation.food_table import FoodTable
    from weighealthy.experiments.calibration import Calibration, fit_calibration
    from weighealthy.experiments.runner import load_records

    try:
        calibration = fit_calibration(
            load_records(run_dir), Nutrition5k(root).labels(), FoodTable.load(), fusion
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    if densities_only:
        calibration = Calibration(calibration.densities)
    calibration.save(output)
    typer.echo(f"Measured density for {len(calibration.densities)} Vocabulary entries.")
    if calibration.fused_mass is not None:
        typer.echo("Fused the measured totals with the Direct Estimates.")


@app.command("evaluate")
def evaluate(
    run_dir: RunDir,
    root: OptionalDataRoot = None,
    captures: Annotated[Path | None, typer.Option(help="Score against labels.csv here.")] = None,
    omnifood8k: OmniFood8KRoot = None,
    calibration: Annotated[Path | None, typer.Option(help="Apply this calibration.")] = None,
    dish_list: Annotated[
        Path | None, typer.Option(help="Score only the Dishes listed in this file.")
    ] = None,
) -> None:
    """Score one run and write metrics.json next to its predictions.

    With a calibration or a Dish list the file is named after them, so one run can be scored in
    several ways. Nutrition5k and OmniFood8K runs are also scored per food, against each Dish's
    labeled parts.
    """
    from weighealthy.evaluation.metrics import error_metrics, food_metrics, metrics_table
    from weighealthy.experiments.runner import totals_frame

    records = _load_run(run_dir, calibration)
    if dish_list is not None:
        listed = set(dish_list.read_text().split())
        records = [record for record in records if record["dish_id"] in listed]
    predicted = totals_frame(records)
    metrics = error_metrics(predicted, _truth(root, captures, predicted.index, omnifood8k))
    if captures is None:
        from weighealthy.estimation.food_table import FoodTable

        table = FoodTable.load()
        groups = {name: table.record(name).group for name in table.names}
        metrics |= food_metrics(records, _dataset_labels(root, omnifood8k), groups)
    parts = ["metrics", *(path.stem for path in (calibration, dish_list) if path is not None)]
    (run_dir / f"{'_'.join(parts)}.json").write_text(json.dumps(metrics, indent=2))
    typer.echo(metrics_table({run_dir.name: metrics}))


@app.command("fit-factor")
def fit_factor(
    run_dir: RunDir,
    calibration: Annotated[Path, typer.Option(help="Calibration whose densities to keep.")],
    dish_list: Annotated[Path, typer.Option(help="File of the Dish IDs to fit on.")],
    output: Annotated[Path, typer.Option(help="Where to write the rescaled calibration.")],
    root: OptionalDataRoot = None,
    omnifood8k: OmniFood8KRoot = None,
) -> None:
    """Fit one factor each for mass and energy on a few Dishes from another capture setup."""
    from weighealthy.estimation.food_table import FoodTable
    from weighealthy.experiments.calibration import Calibration, fit_scale_factor
    from weighealthy.experiments.runner import load_records

    listed = set(dish_list.read_text().split())
    records = [record for record in load_records(run_dir) if record["dish_id"] in listed]
    try:
        rescaled = fit_scale_factor(
            records,
            _dataset_labels(root, omnifood8k),
            Calibration.load(calibration),
            FoodTable.load(),
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    rescaled.save(output)
    typer.echo(
        f"Factors on {len(records)} Dishes: mass {rescaled.mass_slope:.3f}, "
        f"energy {rescaled.energy_slope:.3f}."
    )


@app.command("compare")
def compare(
    run_a: RunDir,
    run_b: RunDir,
    root: OptionalDataRoot = None,
    omnifood8k: OmniFood8KRoot = None,
    field: str = "mass_g",
    calibration_a: Annotated[Path | None, typer.Option(help="Apply this calibration to A.")] = None,
    calibration_b: Annotated[Path | None, typer.Option(help="Apply this calibration to B.")] = None,
) -> None:
    """Compare two runs on their shared Dishes. A negative difference favors the first run."""
    from weighealthy.evaluation.metrics import paired_difference
    from weighealthy.experiments.runner import totals_frame

    frame_a = totals_frame(_load_run(run_a, calibration_a))
    frame_b = totals_frame(_load_run(run_b, calibration_b))
    truth = _truth(root, None, frame_a.index.intersection(frame_b.index), omnifood8k)
    result = paired_difference(frame_a, frame_b, truth, field)
    typer.echo(
        f"{field}: {run_a.name} minus {run_b.name} = {result['difference']:.2f} "
        f"(95% CI {result['ci_low']:.2f} to {result['ci_high']:.2f}, "
        f"{result['dishes']:.0f} Dishes)"
    )


@baseline_app.command("export")
def baseline_export(
    root: DataRoot,
    output: Annotated[Path, typer.Option(help="Directory for the kit.")],
    dishes: int = 50,
    side_count: int = 8,
    views_root: Annotated[Path | None, typer.Option(help="Where decoded views go.")] = None,
) -> None:
    """Write a kit for running baselines by hand on a fixed sample of test Dishes."""
    from weighealthy.baselines.manual_kit import export_kit, sample_dishes
    from weighealthy.data.nutrition5k import Nutrition5k
    from weighealthy.domain import ViewSetSpec
    from weighealthy.experiments.splits import DatasetSplit, split_dishes

    dataset = Nutrition5k(root)
    sampled = sample_dishes(split_dishes(dataset, DatasetSplit.TEST), dataset.labels(), dishes)
    spec = ViewSetSpec(top_down=True, side_count=side_count)
    decoded = views_root or output / "views"
    export_kit((dataset.dish(dish_id, spec, decoded) for dish_id in sampled), output)
    typer.echo(f"Wrote {len(sampled)} Dishes to {output}. Fill in {output / 'results.csv'}.")


@baseline_app.command("evaluate")
def baseline_evaluate(
    results: Annotated[Path, typer.Option(help="The filled-in results.csv.")],
    root: DataRoot,
    compare_run: Annotated[list[Path], typer.Option(help="Pipeline runs to score too.")] = (),
    calibration: Annotated[
        list[Path], typer.Option(help="One calibration per --compare-run, in the same order.")
    ] = (),
) -> None:
    """Score chat baselines, and pipeline runs on the same Dishes.

    With a pipeline run, each baseline is also compared with the first run by a paired bootstrap.
    A negative difference favors the baseline.
    """
    from weighealthy.baselines.manual_kit import load_results
    from weighealthy.evaluation.metrics import error_metrics, metrics_table, paired_difference
    from weighealthy.experiments.runner import totals_frame

    if calibration and len(calibration) != len(compare_run):
        typer.echo("Pass one --calibration per --compare-run, or none.", err=True)
        raise typer.Exit(1)

    frames = load_results(results)
    shared = sorted({dish_id for frame in frames.values() for dish_id in frame.index})
    truth = _truth(root, None, shared)
    rows = {name: error_metrics(frame, truth) for name, frame in frames.items()}
    calibrations = calibration or [None] * len(compare_run)
    runs = {}
    for run_dir, run_calibration in zip(compare_run, calibrations, strict=True):
        frame = totals_frame(_load_run(run_dir, run_calibration))
        runs[run_dir.name] = frame.loc[frame.index.intersection(shared)]
        rows[run_dir.name] = error_metrics(runs[run_dir.name], truth)
    typer.echo(metrics_table(rows))

    if not runs:
        return
    reference, reference_frame = next(iter(runs.items()))
    typer.echo(f"\nEach baseline minus {reference}, 95% CI by paired bootstrap:")
    for name, frame in frames.items():
        parts = []
        for field, unit in (("mass_g", "g"), ("energy_kcal", "kcal")):
            result = paired_difference(frame, reference_frame, truth, field)
            parts.append(
                f"{result['difference']:+.1f} {unit} "
                f"({result['ci_low']:+.1f} to {result['ci_high']:+.1f})"
            )
        typer.echo(f"- {name}: mass {parts[0]}, energy {parts[1]}")


@baseline_app.command("vlm")
def baseline_vlm(
    config: ConfigPath,
    output: RunDir,
    root: OptionalDataRoot = None,
    split: str = "test",
    captures: Annotated[Path | None, typer.Option(help="Use this captures directory.")] = None,
    shard_index: int = 0,
    shard_count: int = 1,
    limit: int | None = None,
    views_root: Annotated[Path | None, typer.Option(help="Where decoded views go.")] = None,
    device: str = "cuda",
) -> None:
    """Ask the vision-language model for Dish totals directly, with no geometry."""
    from weighealthy.baselines.vlm_direct import VlmDirectEstimator
    from weighealthy.recognition.qwen import QwenChat, QwenDirectEstimator

    pipeline_config = _load_config(config)
    chat = QwenChat(pipeline_config.recognizer.model, device)
    estimator = VlmDirectEstimator(QwenDirectEstimator(chat, pipeline_config.recognizer.max_views))
    _run_estimator(
        estimator,
        pipeline_config,
        output,
        root,
        split,
        captures,
        shard_index,
        shard_count,
        limit,
        views_root,
    )


def _load_config(config: Path, fallback_metric: bool = False) -> PipelineConfig:
    """Read a configuration, with --fallback-metric laid over it."""
    from weighealthy.pipeline import PipelineConfig

    pipeline_config = PipelineConfig.from_yaml(config)
    pipeline_config.scale.fallback_metric |= fallback_metric
    return pipeline_config


def _build_pipeline(config: PipelineConfig, device: str, **options: Any) -> Pipeline:
    """Load the models, ending the command on a configuration no pipeline can be built from."""
    from weighealthy.pipeline.build import build_pipeline

    try:
        return build_pipeline(config, device, **options)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error


def _fitted(densities: Path | None) -> dict[str, float] | None:
    from weighealthy.estimation.food_table import read_densities

    return read_densities(densities) if densities else None


def _run_estimator(
    estimator: DishEstimator,
    config: PipelineConfig,
    output: Path,
    root: Path | None,
    split: str,
    captures: Path | None,
    shard_index: int,
    shard_count: int,
    limit: int | None,
    views_root: Path | None,
    omnifood8k: Path | None = None,
    dish_list: Path | None = None,
) -> None:
    from weighealthy.experiments.runner import run_estimator, shard

    dish_ids, make_dish = _dish_source(
        config, root, split, captures, views_root or output / "views", omnifood8k
    )
    if dish_list is not None:
        dish_ids = dish_list.read_text().split()
    selected = shard(dish_ids[:limit], shard_index, shard_count)
    run_estimator(estimator, selected, make_dish, output / f"predictions.shard{shard_index}.jsonl")


def _dish_source(
    config: PipelineConfig,
    root: Path | None,
    split: str,
    captures: Path | None,
    views_root: Path,
    omnifood8k: Path | None = None,
) -> tuple[list[str], Callable[[str], Dish]]:
    """The Dish IDs of a dataset split or a captures directory, and how to load each."""
    from weighealthy.data.captures import load_capture
    from weighealthy.data.nutrition5k import Nutrition5k
    from weighealthy.experiments.splits import DatasetSplit, split_dishes

    if omnifood8k is not None:
        from weighealthy.data.omnifood8k import OmniFood8K

        dataset = OmniFood8K(omnifood8k)
        return dataset.split(split), dataset.dish

    if captures is not None:
        dish_ids = sorted(path.name for path in captures.iterdir() if path.is_dir())
        return dish_ids, lambda dish_id: load_capture(captures / dish_id, config.views.spec())

    dataset = Nutrition5k(root)
    return split_dishes(dataset, DatasetSplit(split)), lambda dish_id: dataset.dish(
        dish_id, config.views.spec(), views_root
    )


def _load_run(run_dir: Path, calibration: Path | None) -> list[dict]:
    """Read a run's records, as Calibrated Estimates when a calibration is given."""
    from weighealthy.experiments.runner import load_records

    records = load_records(run_dir)
    if calibration is None:
        return records

    from weighealthy.estimation.food_table import FoodTable
    from weighealthy.experiments.calibration import Calibration, apply_calibration

    return apply_calibration(records, Calibration.load(calibration), FoodTable.load())


def _truth(
    root: Path | None,
    captures: Path | None,
    dish_ids: Iterable[str],
    omnifood8k: Path | None = None,
) -> pd.DataFrame:
    """The labeled totals of these Dishes, from a captures directory or a dataset."""
    import pandas as pd

    from weighealthy.data.captures import load_capture_labels
    from weighealthy.evaluation.metrics import truth_frame

    if captures is not None:
        labels = load_capture_labels(captures)
        rows = {
            dish_id: {"mass_g": labels[dish_id].mass_g, "energy_kcal": labels[dish_id].energy_kcal}
            for dish_id in dish_ids
        }
        return pd.DataFrame.from_dict(rows, orient="index")
    return truth_frame(_dataset_labels(root, omnifood8k), dish_ids)


def _dataset_labels(root: Path | None, omnifood8k: Path | None) -> dict[str, DishLabel]:
    """Labels with weighed parts per Dish: Ingredients for Nutrition5k, dishes for OmniFood8K."""
    if omnifood8k is not None:
        from weighealthy.data.omnifood8k import OmniFood8K

        return OmniFood8K(omnifood8k).labels()
    from weighealthy.data.nutrition5k import Nutrition5k

    return Nutrition5k(root).labels()


if __name__ == "__main__":
    app()
