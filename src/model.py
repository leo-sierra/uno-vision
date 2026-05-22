"""
TypeNet — multi-label CNN that detects which card types are present
in a single-channel binary mask.

Public API
----------
TypeNet           : the ResNet-like architecture
MaskDataset       : dataset wrapper around the m_labels.csv / synthetic.csv
train             : full training loop with focal loss + early stopping
plot_history      : training curves
predict_zone      : run inference on one BGR zone crop
predict_preview   : visualise predictions on all 5 zones of one frame
generate_submission : full inference -> submission.csv
"""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data import COLORS, ROTATE, ZONES, _hsv_mask, _zone_crop

# ── Constants ─────────────────────────────────────────────────────────────────

CARD_TYPES  = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
               "draw_2", "reverse", "skip", "wild", "draw_4"]
TYPE_TO_IDX = {t: i for i, t in enumerate(CARD_TYPES)}
NUM_TYPES   = len(CARD_TYPES)
INPUT_SIZE  = 224

TRAIN_TFMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

VAL_TFMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


# ── Dataset ───────────────────────────────────────────────────────────────────

class MaskDataset(Dataset):
    """
    Loads binary mask images + multi-label targets.

    The DataFrame must have columns: filename | m_label | dir
    (dir = folder containing the file).
    """
    def __init__(self, df, tfms):
        self.df   = df.reset_index(drop=True)
        self.tfms = tfms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(Path(row["dir"]) / row["filename"]).convert("L")
        x   = self.tfms(img)
        y   = torch.zeros(NUM_TYPES, dtype=torch.float32)
        lbl = str(row["m_label"])
        if lbl != "EMPTY":
            for t in lbl.split(";"):
                if t in TYPE_TO_IDX:
                    y[TYPE_TO_IDX[t]] = 1.0
        return x, y


# ── Architecture ──────────────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """Two 3x3 conv layers with BN + ReLU and a residual skip connection."""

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
    """
    Compact ResNet-ish backbone:
        stem (1->64)  ->  layer1 (64) -> layer2 (128) -> layer3 (256)
        -> global avg pool -> linear NUM_TYPES.

    Single-channel input (binary mask), multi-label logits output.
    ~3.5 M parameters.
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(ResBlock(64,  64),       ResBlock(64,  64))
        self.layer2 = nn.Sequential(ResBlock(64,  128, 2),   ResBlock(128, 128))
        self.layer3 = nn.Sequential(ResBlock(128, 256, 2),   ResBlock(256, 256))
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.head   = nn.Linear(256, NUM_TYPES)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.head(self.pool(x).flatten(1))


# ── Training ──────────────────────────────────────────────────────────────────

def _focal_loss(logits, y, gamma=2.0):
    """
    Focal loss for multi-label classification.
    Down-weights easy examples (gamma=2) to focus on rare / hard ones,
    which matches our long-tail label distribution.
    """
    p   = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    pt  = y * p + (1 - y) * (1 - p)
    return ((1 - pt).pow(gamma) * bce).sum() / y.sum().clamp(min=1)


def train(device,
          synth_csv=None, synth_dir=None,
          epochs=50, batch_size=128, lr=3e-3, patience=20,
          save_prefix="type_net"):
    """
    Train TypeNet on real (and optionally synthetic) binary masks.

    Saves two checkpoints:
      <save_prefix>_best_loss.pt   — best validation loss
      <save_prefix>_best_f1.pt     — best validation F1 (returned)

    Returns
    -------
    TypeNet  loaded with the best-F1 weights.
    """
    df = pd.read_csv(synth_csv); df["dir"] = str(synth_dir)


    # 80/20 split, fixed seed
    train_df = df.sample(frac=0.8, random_state=42)
    val_df   = df.drop(train_df.index)

    train_dl = DataLoader(MaskDataset(train_df, TRAIN_TFMS),
                          batch_size=batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, prefetch_factor=4)
    val_dl   = DataLoader(MaskDataset(val_df, VAL_TFMS),
                          batch_size=batch_size, shuffle=False,
                          num_workers=8, pin_memory=True, persistent_workers=True)

    model = TypeNet().to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_dl))

    history     = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_loss   = float("inf")
    best_f1     = 0.0
    pat_counter = 0

    for ep in range(1, epochs + 1):
        # ── train ────────────────────────────────────────────────────────────
        model.train()
        total_tr = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = _focal_loss(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total_tr += loss.item()

        # ── validate ─────────────────────────────────────────────────────────
        model.eval()
        vl, tp, fp, fn = 0.0, 0, 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y   = x.to(device), y.to(device)
                logits = model(x)
                vl    += _focal_loss(logits, y).item()
                preds  = (torch.sigmoid(logits) > 0.5).float()
                tp    += ((preds == 1) & (y == 1)).sum().item()
                fp    += ((preds == 1) & (y == 0)).sum().item()
                fn    += ((preds == 0) & (y == 1)).sum().item()

        val_loss = vl / len(val_dl)
        prec     = tp / max(1, tp + fp)
        rec      = tp / max(1, tp + fn)
        f1       = 2 * prec * rec / max(1e-9, prec + rec)

        history["train_loss"].append(total_tr / len(train_dl))
        history["val_loss"].append(val_loss)
        history["val_f1"].append(f1)

        print(f"Ep {ep:02d} | val_loss {val_loss:.4f} | F1 {f1:.4f} | pat {pat_counter}/{patience}")

        improved = False
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), f"{save_prefix}_best_loss.pt")
            improved = True
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), f"{save_prefix}_best_f1.pt")
            improved = True

        if improved:
            pat_counter = 0
        else:
            pat_counter += 1
            if pat_counter >= patience:
                print("Early stopping.")
                break

    with open(f"{save_prefix}_log.json", "w") as f:
        json.dump(history, f)

    model.load_state_dict(torch.load(f"{save_prefix}_best_f1.pt", map_location=device))
    return model


def plot_history(log_path="type_net_log.json"):
    """Plot training/validation loss and F1 score on a twin-axis figure."""
    with open(log_path) as f:
        h = json.load(f)
    epochs = range(1, len(h["train_loss"]) + 1)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Focal Loss", color="tab:red")
    ax1.plot(epochs, h["train_loss"], "--", color="tab:red", alpha=0.7, label="Train Loss")
    ax1.plot(epochs, h["val_loss"],         color="tab:red", linewidth=2,  label="Val Loss")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.set_ylabel("F1 Score", color="tab:blue")
    ax2.plot(epochs, h["val_f1"], color="tab:blue", linewidth=2, label="Val F1")
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    lines  = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="center right")
    plt.title("TypeNet Training History")
    fig.tight_layout()
    plt.savefig("training_history.png")
    plt.show()
    print("Saved training_history.png")


# ── Inference ─────────────────────────────────────────────────────────────────

def _predict_mask(model, mask_gray, device, threshold):
    """Run the model on a single-channel binary mask, return list of type strings."""
    pil = Image.fromarray(mask_gray).convert("L")
    with torch.no_grad():
        probs = torch.sigmoid(model(VAL_TFMS(pil).unsqueeze(0).to(device)))[0].cpu()
    return [CARD_TYPES[i] for i, p in enumerate(probs) if p >= threshold]


def predict_zone(zone_bgr, model, device, threshold=0.5):
    """
    Given a BGR crop of one zone, run the model once per colour channel and
    combine results.

    Returns
    -------
    list of full card names, e.g. ["r_5", "g_reverse", "wild"].
    Wild / draw_4 are deduplicated so they appear at most once.
    """
    cards = []
    seen  = set()

    for color in COLORS:
        mask  = _hsv_mask(zone_bgr, color)
        types = _predict_mask(model, mask, device, threshold)
        for t in types:
            key = t if t in ("wild", "draw_4") else f"{color}_{t}"
            if key not in seen:
                seen.add(key)
                cards.append(key)
    return cards


def predict_preview(image_path, model, device, threshold=0.5):
    """
    Show all 5 zone crops of a single full image, with predicted card labels.
    """
    model.eval()
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[Warning] Cannot read {image_path}")
        return

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"Predictions | {Path(image_path).stem}")

    for ax, zone in zip(axes, ZONES.keys()):
        crop = _zone_crop(img, zone)
        if crop.size == 0:
            ax.set_title(f"{zone}\n[no crop]")
            ax.axis("off")
            continue
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.axis("off")
        cards = predict_zone(crop, model, device, threshold)
        ax.set_title(f"{zone}\n{';'.join(cards) if cards else 'EMPTY'}", fontsize=8)

    plt.tight_layout()
    plt.show()


def generate_submission(test_dir, device,
                        checkpoint="type_net_best_f1.pt",
                        threshold=0.5,
                        player_detector=None,
                        output_path="submission.csv"):
    """
    Iterate over test images, crop zones, predict cards per zone, and write
    submission.csv in the format expected by Kaggle.

    Parameters
    ----------
    player_detector : callable image_path -> str  (e.g. "p1") or None.
                      If None, the active_player column is filled with "p1".
    """
    model = TypeNet().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    test_dir = Path(test_dir)
    rows     = []

    for img_path in sorted(p for p in test_dir.iterdir()
                           if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        image_id = img_path.stem
        img_bgr  = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # Crop all 5 zones
        zone_crops = {}
        for zone in ZONES:
            crop = _zone_crop(img_bgr, zone)
            if crop.size:
                zone_crops[zone] = crop

        active = player_detector(str(img_path)) if player_detector is not None else "p1"
        if active is None:
            active = "p1"

        # Center card (single card expected -> take first)
        center_cards = predict_zone(zone_crops.get("center",
                                    np.zeros((1, 1, 3), dtype=np.uint8)),
                                    model, device, threshold)
        center_card  = center_cards[0] if center_cards else "EMPTY"

        # Player cards
        player_cards = []
        for i in range(1, 5):
            crop = zone_crops.get(f"player{i}")
            if crop is not None:
                cards = predict_zone(crop, model, device, threshold)
                player_cards.append(";".join(cards) if cards else "EMPTY")
            else:
                player_cards.append("EMPTY")

        rows.append({
            "image_id":       image_id,
            "center_card":    center_card,
            "active_player":  active,
            "player_1_cards": player_cards[0],
            "player_2_cards": player_cards[1],
            "player_3_cards": player_cards[2],
            "player_4_cards": player_cards[3],
        })

    df_out = pd.DataFrame(rows, columns=[
        "image_id", "center_card", "active_player",
        "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards"])
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} rows -> {output_path}")
    return df_out
