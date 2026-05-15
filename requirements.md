# UNO Detection Project — Requirements

## Rules & Constraints

- No external datasets
- No pretrained models — all models trained from scratch using only provided train and/or reference images
- Test set must not be used for training, fine-tuning, or augmentation
- Models must have fewer than 12 million parameters

---

## Evaluation Metrics

### 1. Center Card Accuracy
Per image: `CenterAcc_i = 1[ĉ_i = c_i]`
Final: `CenterAcc = (1/N) Σ CenterAcc_i`

### 2. Active Player Accuracy
Per image: `ActiveAcc_i = 1[â_i = a_i]`
Final: `ActiveAcc = (1/N) Σ ActiveAcc_i`

### 3. Card Prediction Score (Multiset F1)
Cards are treated as **multisets** (order doesn't matter, duplicates allowed).
For each player p:
- `G_p`: ground truth cards
- `P_p`: predicted cards

```
TP = Σ_p |G_p ∩ P_p|
FP = Σ_p |P_p \ G_p|
FN = Σ_p |G_p \ P_p|
F1_i = 2TP / (2TP + FP + FN)
F1 = (1/N) Σ F1_i
```

---

## Data

### Training data
- 81 labeled game frames (`train.csv`)
  - Columns: `image_id, center_card, active_player, player_1_cards, player_2_cards, player_3_cards, player_4_cards`
  - Player cards are `;`-separated, or `EMPTY`
- 4 reference images showing individual cards laid out in a grid (L1000765–L1000768)
- Clean background images: L1000770–L1000899 (42 frames)
- Noisy/complex background images: L1000900–L1000999 (39 frames)

### Card vocabulary (55 tokens)
- 4 colors (r, y, g, b) × 13 values (0–9, skip, reverse, draw_2) = 52 colored cards
- `wild`, `draw_4`
- `EMPTY`

---

## Pipeline

### 1. Zone cropping (`data.py`)

ZONES = {
    "player1": (1000, 1774, 2000, 888),
    "player2": (3112,  331,  888, 2000),
    "player3": (1000,    0, 2000,  888),
    "player4": (   0,  331,  888, 2000),
    "center":  (1000,  887, 2000,  888),
}

- `crop_zone(IMAGE_DIR)` — crop 5 fixed zones (player1–4 + center)
  - Player2 and Player4 are rotated (90° CW / 90° CCW) to orient cards upright
    returns images named by player / center

- `hsv mask` 
  - returns 4 masked zones binary png
  COLOR_RANGES = {
    "r": [((0, 160, 230), (5, 255, 255)),
          ((175, 175, 210), (180, 255, 255))],
    "b": [((95, 80, 80), (120, 255, 255))],
    "g": [((45, 80, 140), (70, 255, 255))],
    "y": [((20, 135, 220), (30, 255, 255))],
}

- `generate_data(TRAINING_DIR, CROPS_DIR, CARDS_DIR, SYNTHETIC_DIR, SYNTHETIC_CSV_DIR, TRAIN_CSV_DIR, list of wanted samples)` crops zones from each game frame of training and stores them in the CROPS_DIR, then takes 
a random card crop from CARDS_DIR adds it either to a EMPTY, SINGLE, SINGLE_NOISE, DOUBLE etc and passes that through hsv masking and then saves the 4 masks.
Save the csv with the names corresponding to masks

- `data_preview(DIR, number of images to preview)` — visualise zone boxes from dir show
  - random zone original image and mixed hsv so added 4 masks colored to r,g,b,y of full frame




---

## Model Architecture (`model.py`)

### CardNet
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.skip  = (nn.Sequential(
                          nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                          nn.BatchNorm2d(out_ch))
                      if in_ch != out_ch or stride != 1 else nn.Identity())

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.skip(x))


class TypeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem   = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(ResBlock(64,  64),        ResBlock(64,  64))
        self.layer2 = nn.Sequential(ResBlock(64,  128, 2),    ResBlock(128, 128))
        self.layer3 = nn.Sequential(ResBlock(128, 256, 2),    ResBlock(256, 256))
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.head   = nn.Linear(256, NUM_TYPES)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.head(self.pool(x).flatten(1))
---

## Training

### Loss
- focal loss or other if deemed better fit


### training settings
- Optimiser: Adam, `lr=5e-3` with weight decay
- Scheduler: 
- Train / val split: 60 / 40 (random, per stage)
- Early stopping: patience=20 epochs on val loss
- optional starting_weights.pt file
- save best val_loss and best f1 score during training

- log metrics at each step (overwrite the file each step)

---

### plot history
- plots history of logged metrics

## Inference & Submission

### `predict`
- Runs the model on all 5 zone crops for a given image
- Center: argmax of sigmoid probabilities
- Players: all classes above `player_thr`

### `generate_submission`
- Crops and masks test images on the fly
- Runs model
- calls token_searching (prexisting function, given in params)
- Outputs `submission.csv` matching Kaggle format:
  `image_id, center_card, active_player, player_1_cards, player_2_cards, player_3_cards, player_4_cards`
  - Player cards joined by `;`, empty zones written as `EMPTY`

---

## Deliverables

### Required for report
1. Design choices: architecture, loss, data processing
2. Insights into what the model learned:
   - Attention heatmaps showing model focuses on card regions
   - Comparison of heatmaps on clean vs noisy backgrounds
3. Failure case analysis with reasons for errors

### Files
- `data.py` — all data preparation
- `model.py` — CardNet, training, inference, heatmap
- `main.ipynb` — orchestration notebook