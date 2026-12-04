"""Download the IAPR 2026 UNO Vision Challenge dataset from Kaggle.

Puts train_images/, test_images/, reference_images/, train.csv and
sample_submission.csv at the repository root, where train.py and main.py
expect them.

Requirements:
  pip install kaggle
  A Kaggle API token in ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token)
  You must have joined the competition / accepted its rules on Kaggle.
"""
import shutil
import sys
import zipfile
from pathlib import Path

COMPETITION = "iapr-26-uno-vision-challenge"
ROOT = Path(__file__).resolve().parent
WANTED = ["train_images", "test_images", "reference_images",
          "train.csv", "sample_submission.csv"]


def main():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("Install the Kaggle client first: pip install kaggle")

    api = KaggleApi()
    api.authenticate()

    tmp = ROOT / ".kaggle_download"
    tmp.mkdir(exist_ok=True)
    print(f"Downloading {COMPETITION} ...")
    api.competition_download_files(COMPETITION, path=str(tmp), quiet=False)

    for z in tmp.glob("*.zip"):
        print(f"Extracting {z.name} ...")
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp)
        z.unlink()

    for name in WANTED:
        dest = ROOT / name
        if dest.exists():
            print(f"  {name}: already present, skipped")
            continue
        found = sorted(tmp.rglob(name), key=lambda p: len(p.parts))
        if not found:
            print(f"  {name}: not found in the download")
            continue
        shutil.move(str(found[0]), dest)
        print(f"  {name}: ok")

    shutil.rmtree(tmp, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    main()
