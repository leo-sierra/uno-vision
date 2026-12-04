# UNO Vision

Give the program one top-down photo of a UNO game. It answers with the card on the
pile, every card in each of the four hands, and whose turn it is.

Course project for *Image Analysis and Pattern Recognition* (EPFL, 2026), team of
three, for the [IAPR 2026 UNO Vision Challenge](https://www.kaggle.com/competitions/iapr-26-uno-vision-challenge).

**Score on the hidden test set: 0.867** (course deep-learning baseline: 0.659).
Built with Python, OpenCV and PyTorch.

<p align="center">
  <img src="docs/img/token-white-photo.webp" height="230" alt="A game on a white table">
  <img src="docs/img/token-jungle-photo.webp" height="230" alt="A game on a jungle-print tablecloth">
</p>
<p align="center"><sub>An easy photo (white table) and a hard one: the jungle tablecloth has the same reds and greens as the cards.</sub></p>

## The challenge

- Output per photo: the centre card, the cards in each player's hand (colour and
  type: `r_7`, `b_skip`, `wild`…), and the active player.
- Only 81 labelled photos, on two backgrounds.
- Rules: no external data, no pretrained models, and every network under
  12 million parameters.

## The idea: split colour from shape

A card is two independent facts: a **colour** (4 choices) and a **type** (15 choices:
0–9, skip, reverse, +2, wild, +4). Classical image processing is good at colour and bad
at shapes; a neural network is the opposite. So:

1. colour thresholds cut each photo into one black-and-white mask per colour,
2. a small network looks only at those shapes and says which card types are there,
3. the colour comes back from the mask the shape was found in.

One network with 15 outputs, run on four masks, replaces a 60-class classifier.

## Pipeline

### 1. Cut the table into zones

The camera never moves, so every photo is cut into the same five zones: four hands
and the pile. The side players' zones are rotated by 90° so every hand reaches the
network upright.

<p align="center"><img src="docs/img/zones.webp" width="720" alt="The five zones and what was found in each"></p>

### 2. Separate the colours

In HSV, hue is separated from brightness, and the card pixels form four tight clusters
far from the background, so one range per colour picks them out. Each zone gives four
masks (20 per photo), cleaned with a 5×5 morphological closing.

<p align="center">
  <img src="docs/img/hsv-scatter.webp" width="720" alt="Card pixels form four clusters in HSV">
</p>
<p align="center">
  <img src="docs/img/masks-colour.webp" height="150" alt="A hand after colour detection">
  <img src="docs/img/masks-rgby.webp" height="150" alt="The same hand as four binary masks">
</p>
<p align="center"><sub>A hand after colour detection, and what the network actually sees: one mask per colour.</sub></p>

On the jungle tablecloth, leaves leak into the red and green masks. Instead of more
filtering, the network is also trained on noisy masks so it learns to ignore them.

<p align="center"><img src="docs/img/mask-jungle-noise.webp" height="200" alt="A jungle mask with cards and leaf shapes"></p>

### 3. Train on cards that never existed

81 photos are not enough, and rare cards like +4 barely appear. Every card was cut out
of a clean photo (`crops/`), and its mask pasted onto real masks from the game photos,
on both backgrounds, at random positions, overlapping other cards. Layouts have one,
two or three cards, on clean and noisy backgrounds (about 11,000 masks), and rare types
are drawn more often.

<p align="center">
  <img src="docs/img/card-red4.webp" height="170" alt="A single red 4 card">
  <img src="docs/img/synth-overlap.webp" height="170" alt="Synthetic mask, overlapping cards">
  <img src="docs/img/synth-double.webp" height="170" alt="Synthetic mask, a 4 over a +2">
  <img src="docs/img/synth-partial.webp" height="170" alt="Synthetic mask, card next to another">
</p>

### 4. TypeNet: a small network that reads shapes

- Compact ResNet-style CNN, **2.8 M parameters**, input a 224×224 binary mask,
  15 independent yes/no outputs (a hand can hold several types).
- Focal loss (γ = 2), because most masks are empty or easy.
- AdamW + one-cycle learning rate (max 3e-3), 100 epochs from scratch, keeping the
  checkpoint with the best validation F1.

On a held-out 20 % of the synthetic masks it reaches an F1 of 0.96 (macro 0.96 across
types). Special cards are easiest; the hardest are digits such as 8, 2 and 4.

<p align="center">
  <img src="docs/img/training.webp" width="440" alt="Training curves">
  <img src="docs/img/per-class.webp" width="440" alt="F1 per card type">
</p>

### 5. Wild cards: one card, four colours

Wild and +4 cards contain all four colours, so they show up in every mask and were
reported four times. They have no colour of their own, so the first mask that finds one
reports it and the other three are skipped.

<p align="center">
  <img src="docs/img/photo-jungle-wild.webp" height="200" alt="A +4 card on the jungle tablecloth">
  <img src="docs/img/wild-dedup.webp" height="200" alt="Wild card reported four times without dedup, once with it">
</p>

### 6. Whose turn is it?

The active player is marked by a token. No network, just geometry (`src/player.py`):

- the mean colour of the photo gives the table: white table → black token,
  jungle → yellow token;
- black token: threshold the grey image, keep the largest blob;
- yellow token: among large yellow shapes, keep the roundest one (compactness
  4πA/P² close to 1), which rejects yellow cards;
- the region the token's centre falls in gives the player.

<p align="center">
  <img src="docs/img/token-white-zones.webp" height="220" alt="Token found and zone decided">
  <img src="docs/img/token-jungle-threshold.webp" height="220" alt="Jungle: only yellow pixels, the round one is the token">
</p>

## Results

<p align="center">
  <img src="docs/img/pred-white.webp" width="720" alt="Predictions on a white-table game">
  <img src="docs/img/pred-jungle.webp" width="720" alt="Predictions on a jungle-background game">
</p>

0.867 on the course's hidden test set, against 0.659 for the deep-learning baseline.
The full write-up is in [`report.ipynb`](report.ipynb).

## Setup

```bash
pip install -r requirements.txt kaggle
python download_data.py   # needs a Kaggle API token and the competition rules accepted
```

## Run

```bash
python train.py   # builds the zone masks and synthetic data, trains TypeNet (type_net_*.pt)
python main.py    # predicts on test_images/ and writes submission.csv
```

## Repository

| Path | Content |
|---|---|
| `train.py`, `main.py` | Training and inference entry points |
| `src/data.py` | Zone cropping, HSV masks, synthetic data generation |
| `src/model.py` | TypeNet, training loop, submission |
| `src/player.py` | Token detection and active player |
| `crops/` | Hand-cut card templates used to make synthetic data |
| `report.ipynb` | Project report |

The git history replays the project's iterations (V1 to V15, then the submitted
version), one commit per version.
