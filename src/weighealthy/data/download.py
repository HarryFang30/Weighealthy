"""Download Nutrition5k files from the public bucket over anonymous HTTPS."""

from __future__ import annotations

import json
import shutil
import time
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from weighealthy.data.nutrition5k import CAMERAS, DEPTH_FILENAME

BUCKET = "nutrition5k_dataset"
PREFIX = "nutrition5k_dataset/"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
OBJECT_URL = f"https://storage.googleapis.com/{BUCKET}/"
SIDE_PREFIX = f"{PREFIX}imagery/side_angles/"
TOP_DOWN_PREFIX = f"{PREFIX}imagery/realsense_overhead/"
LABEL_PREFIXES = (f"{PREFIX}metadata/", f"{PREFIX}dish_ids/", f"{PREFIX}scripts/")
TIMEOUT_SECONDS = 60
ATTEMPTS = 6


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int

    @property
    def relative_path(self) -> str:
        return self.name.removeprefix(PREFIX)

    @property
    def dish_id(self) -> str:
        return self.relative_path.split("/")[2]


def list_remote(prefix: str) -> Iterator[RemoteFile]:
    """Yield every object under a bucket prefix."""
    page_token = None
    while True:
        query = {"prefix": prefix, "fields": "nextPageToken,items(name,size)", "maxResults": "1000"}
        if page_token:
            query["pageToken"] = page_token
        page = _with_retries(_read_json, f"{LIST_URL}?{urllib.parse.urlencode(query)}")
        for item in page.get("items", []):
            if not item["name"].endswith("/"):
                yield RemoteFile(item["name"], int(item["size"]))
        page_token = page.get("nextPageToken")
        if not page_token:
            return


def label_files() -> list[RemoteFile]:
    return [item for prefix in LABEL_PREFIXES for item in list_remote(prefix)]


def imagery_files(dish_ids: Iterable[str]) -> list[RemoteFile]:
    """List side videos and top-down captures for the given Dishes."""
    wanted = set(dish_ids)
    files = [*list_remote(SIDE_PREFIX), *list_remote(TOP_DOWN_PREFIX)]
    return [item for item in files if item.dish_id in wanted]


def complete_dishes(files: Iterable[RemoteFile]) -> list[str]:
    """Return Dishes that have a top-down capture and all four side videos, in sorted order."""
    videos: Counter[str] = Counter()
    top_down: set[str] = set()
    for item in files:
        if item.name.startswith(SIDE_PREFIX):
            videos[item.dish_id] += 1
        elif item.name.endswith(f"/{DEPTH_FILENAME}"):
            top_down.add(item.dish_id)
    all_videos = len(CAMERAS)
    return sorted(
        dish_id for dish_id, count in videos.items() if count == all_videos and dish_id in top_down
    )


def download(files: Iterable[RemoteFile], root: Path, workers: int = 16) -> None:
    """Fetch files into root, skipping those already complete, so a stopped run can resume."""
    pending = [item for item in files if _local_size(root, item) != item.size]
    progress = tqdm(total=sum(item.size for item in pending), unit="B", unit_scale=True)

    def fetch(item: RemoteFile) -> None:
        _fetch(item, root)
        progress.update(item.size)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, pending))
    progress.close()


def _local_size(root: Path, item: RemoteFile) -> int:
    path = root / item.relative_path
    return path.stat().st_size if path.exists() else -1


def _fetch(item: RemoteFile, root: Path) -> None:
    path = root / item.relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    url = OBJECT_URL + urllib.parse.quote(item.name)

    def copy() -> None:
        with (
            urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response,
            open(partial, "wb") as handle,
        ):
            shutil.copyfileobj(response, handle)

    _with_retries(copy)
    partial.replace(path)


def _read_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)


def _with_retries[T](action: Callable[..., T], *args: str) -> T:
    for attempt in range(ATTEMPTS - 1):
        try:
            return action(*args)
        except OSError:
            time.sleep(2**attempt)
    return action(*args)
