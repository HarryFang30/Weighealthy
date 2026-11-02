"""Command line interface."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect datasets.")
benchmark_app = typer.Typer(no_args_is_help=True, help="Compare models on real data.")
app.add_typer(data_app, name="data")
app.add_typer(benchmark_app, name="benchmark")

DataRoot = Annotated[Path, typer.Option(envvar="WEIGHEALTHY_DATA", help="Nutrition5k directory.")]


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
    dishes: int = 50,
    seed: int = 20261101,
    device: str = "cuda",
) -> None:
    """Compare reconstruction models against the overhead depth sensor on training Dishes."""
    from weighealthy.data.nutrition5k import Nutrition5k, OfficialSplit
    from weighealthy.experiments import reconstruction_benchmark as benchmark

    dataset = Nutrition5k(root)
    dish_ids = benchmark.benchmark_dishes(dataset, OfficialSplit.DEPTH_TRAIN, dishes, seed)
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


if __name__ == "__main__":
    app()
