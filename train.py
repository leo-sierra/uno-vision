"""
main.py — end-to-end pipeline for UNO card detection.

Running this script:
    1. Generates the real binary-mask dataset from raw training images.
    2. Builds the synthetic dataset by pasting cropped card masks on backgrounds.
    3. Trains TypeNet (multi-label CNN on binary masks).
    4. Runs inference on the test set with the active-player detector.
    5. Writes submission.csv.

Adjust the PATHS section below to match your folder layout.
"""

from pathlib import Path

import pandas as pd
import torch

from V_finale_finale_finale.src.data import generate_synthetic, save_zone_crops
from V_finale_finale_finale.src.model import train, generate_submission
from V_finale_finale_finale.src.player import token_searching

# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_ROOT   = Path("data")
TRAIN_DIR   = DATA_ROOT / "train_images"        # raw training images (jpg)
TEST_DIR    = DATA_ROOT / "test_images"         # raw test images   (jpg)
TRAIN_CSV   = DATA_ROOT / "train.csv"
OUT_CROPS   = DATA_ROOT / "zone_crops"
CARDS_DIR   = DATA_ROOT / "crops/cards"

OUT_SYNTH   = DATA_ROOT / "hsv/masks_synth"     # produced by generate_synthetic

SUBMISSION  = "submission.csv"
SAVE_PREFIX = "type_net"
DEFAULT_NOISY_PREFIXES = ("L10009",)


# ── Hyper-parameters ──────────────────────────────────────────────────────────

N_PER_KIND  = {"SINGLE": 1000, "SINGLE_NOISE": 500,
                    "DOUBLE": 600, "DOUBLE_NOISE": 300,
                    "TRIPLE": 300, "TRIPLE_NOISE": 150}
EPOCHS      = 100
BATCH_SIZE  = 128
LR          = 3e-3
PATIENCE    = 20
THRESHOLD   = 0.5


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", DEVICE)
    torch.backends.cudnn.enabled = False

    # 1. crops zones ---------------------------------------------------------
    save_zone_crops(TRAIN_DIR, OUT_CROPS, TRAIN_CSV,
                     noisy_prefixes=DEFAULT_NOISY_PREFIXES)

    # 2. Synthetic dataset ---------------------------------------------------
    print("\nGenerating synthetic dataset...")
    crops_df = pd.read_csv(OUT_CROPS/"crops.csv")

    generate_synthetic(
        cards_folder      = CARDS_DIR,
        crops_folder      = OUT_CROPS,
        crops_df           = crops_df,
        out_folder        = OUT_SYNTH,
        n_per_kind        = N_PER_KIND,
        balance           = True,
    )

    # 3. Train ---------------------------------------------------------------
    print("\nTraining TypeNet...")
    train(
        synth_csv  = OUT_SYNTH / "synthetic.csv",
        synth_dir  = OUT_SYNTH,
        device     = DEVICE,
        epochs     = EPOCHS,
        batch_size = BATCH_SIZE,
        lr         = LR,
        patience   = PATIENCE,
        save_prefix= SAVE_PREFIX,
    )
    print("\n Done")


if __name__ == "__main__":
    main()
