"""Command line interface."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect datasets.")
app.add_typer(data_app, name="data")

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


if __name__ == "__main__":
    app()
