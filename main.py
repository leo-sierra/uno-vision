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

from V_finale_finale_finale.src.model import  generate_submission
from V_finale_finale_finale.src.player import token_searching

# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_ROOT   = Path("data")
TEST_DIR    = DATA_ROOT / "test_images"         # raw test images   (jpg)

SUBMISSION  = "submission.csv"
SAVE_PREFIX = "type_net"

THRESHOLD   = 0.5


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", DEVICE)
    torch.backends.cudnn.enabled = False

    # 4. Submission ----------------------------------------------------------
    print("Generating submission.csv...")
    generate_submission(
        test_dir        = TEST_DIR,
        device          = DEVICE,
        checkpoint      = f"{SAVE_PREFIX}_best_f1.pt",
        threshold       = THRESHOLD,
        player_detector = token_searching,
        output_path     = SUBMISSION,
    )

    print(f"\nDone. Submission written to {SUBMISSION}")


if __name__ == "__main__":
    main()
