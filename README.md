# UNO Vision

EPFL *Image Analysis and Pattern Recognition* (IAPR 2026) project, group 68 "Big band",
for the [UNO Vision Challenge](https://www.kaggle.com/competitions/iapr-26-uno-vision-challenge).

From a photo of an UNO table, the pipeline predicts the center card, the active
player and the cards in front of each of the four players.

## Approach

- Each image is cut into table zones; the cards are turned into HSV binary masks.
- `TypeNet`, a small residual CNN trained from scratch (< 12 M parameters, no
  pretrained weights), does multi-label classification of the card types in each zone.
- Training data is the real masks plus synthetic ones, made by pasting the
  hand-cut card templates in `crops/` onto backgrounds.
- The active player is found by searching for the token (`src/player.py`).

See `report.ipynb` for the full write-up.

## Setup

```bash
pip install -r requirements.txt kaggle
python download_data.py   # needs a Kaggle API token and the competition rules accepted
```

## Run

```bash
python train.py   # builds the datasets and trains TypeNet (writes type_net_*.pt)
python main.py    # runs inference on test_images/ and writes submission.csv
```

## History

The git history replays the project's iterations (V1 to V15, then the
submitted version), one commit per version.
