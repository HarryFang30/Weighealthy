"""Tiny on-disk copies of datasets, shared by the tests."""

from __future__ import annotations

from pathlib import Path

import openpyxl
from PIL import Image

OMNIFOOD8K_HEADER = [
    "ID",
    "Total Weight",
    "Total Energy",
    "Total Protein",
    "Total Fat",
    "Total Carbohydrates",
]
# Sample 2 is one dish (ID 1, Mapo tofu). Sample 80 is two dishes, rice (ID 0) and grapes (f16).
# Sample 9 lists raw ingredients, and its fat column is broken, as in the released table.
OMNIFOOD8K_ROWS = [
    [2, 106.8, 854.4, 10.8, 15.3, 6.2, 1, 106.8, 854.4, 10.8, 15.3, 6.2],
    [
        80,
        173.5,
        1339.2,
        3.0,
        0.5,
        40.0,
        0,
        120.0,
        595.2,
        3.1,
        0.4,
        31.1,
        "f16",
        53.5,
        744.0,
        0,
        0.1,
        9,
    ],
    [9, 50.0, 418.4, 4.0, "l", 2.0, "Tofu", 50.0, 418.4, 4.0, 2.0, 2.0],
]
OMNIFOOD8K_SPLITS = {
    "train_new333.txt": "2\t106.8\t854.4\t10.8\t15.3\t6.2\n9\t50.0\t418.4\t4.0\t2.0\t2.0\n",
    "test_new333.txt": "80\t173.5\t1339.2\t3.0\t0.5\t40.0\n",
}


def write_omnifood8k(root: Path) -> Path:
    """Write three OmniFood8K samples with six tiny Views each and return the dataset folder."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(OMNIFOOD8K_HEADER)
    for row in OMNIFOOD8K_ROWS:
        sheet.append(row)
    root.mkdir(parents=True, exist_ok=True)
    book.save(root / "8k-result.xlsx")
    for name, text in OMNIFOOD8K_SPLITS.items():
        (root / name).write_text(text)
    for sample in ("2", "9", "80"):
        folder = root / "8036" / sample
        folder.mkdir(parents=True)
        for camera in range(6):
            Image.new("RGB", (8, 6)).save(folder / f"camera_{camera}.jpg")
    return root
