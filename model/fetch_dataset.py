#!/usr/bin/env python3
"""
fetch_dataset.py
================
Convenience downloader for the raw UCI dataset.

The raw CSV is intentionally *not* committed to the repository (only the
hold-out `test_data.csv` is). Run this once on a machine with internet access:

    python model/fetch_dataset.py

It drops `data/online_shoppers_intention.csv` into place, ready for
`model/train_models.py`.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
TARGET_FILE = DATA_DIR / "online_shoppers_intention.csv"

UCI_ZIP = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)


def main() -> int:
    if TARGET_FILE.exists():
        print(f"Already present: {TARGET_FILE}")
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {UCI_ZIP} …")

    try:
        request = urllib.request.Request(
            UCI_ZIP, headers={"User-Agent": "Mozilla/5.0 (assignment-2 fetcher)"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            blob = response.read()
    except Exception as exc:  # noqa: BLE001
        print(f"\nAutomatic download failed: {exc}\n")
        print("Please download the file manually instead:")
        print("  UCI    : https://archive.ics.uci.edu/dataset/468/"
              "online+shoppers+purchasing+intention+dataset")
        print("  Kaggle : https://www.kaggle.com/datasets/henrysue/"
              "online-shoppers-intention")
        print(f"\nSave it as: {TARGET_FILE}")
        return 1

    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not members:
            print("No CSV inside the downloaded archive.")
            return 1
        with archive.open(members[0]) as source:
            TARGET_FILE.write_bytes(source.read())

    size_kb = TARGET_FILE.stat().st_size / 1024
    print(f"Saved {TARGET_FILE}  ({size_kb:,.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
