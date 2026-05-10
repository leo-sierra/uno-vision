"""
TypeNet v2 — ResNet-style, ~1.2M params, GPU-optimized.

Designed for HSV-masked zone images (card colours on black background).
Multi-label: 13 card types (0-9, skip, reverse, draw_2).

GPU features: mixed precision, large batch, OneCycleLR.
"""

import json
from pyexpat import model
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from old.V_awesome.crop import COLOR_RANGES, _color_mask


# ── Config ────────────────────────────────────────────────────────────────────

CARD_TYPES  = ["0","1","2","3","4","5","6","7","8","9",
               "draw_2","reverse","skip","wild", "draw_4"]
TYPE_TO_IDX = {t: i for i, t in enumerate(CARD_TYPES)}
NUM_TYPES   = len(CARD_TYPES)

INPUT_SIZE  = 224

TRAIN_TFMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.RandomAffine(0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

VAL_TFMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])


# ── Model (~1.2M params) ─────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """Basic residual block with optional downsampling."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.skip  = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch or stride != 1 else nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class TypeNet(nn.Module):
    def __init__(self, num_types=NUM_TYPES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),           # 56×56
        )
        self.layer1 = nn.Sequential(ResBlock(64,  64),  ResBlock(64,  64))    # 56×56
        self.layer2 = nn.Sequential(ResBlock(64,  128, 2), ResBlock(128, 128))  # 28×28
        self.layer3 = nn.Sequential(ResBlock(128, 256, 2), ResBlock(256, 256))  # 14×14
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.drop   = nn.Dropout(0.3)
        self.head   = nn.Linear(256, num_types)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        return self.head(self.drop(x))


def count_parameters(model):
    n = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n:,}  ({n/1e6:.2f}M)")
    return n


# ── Dataset ───────────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


class HSVDataset(Dataset):
    def __init__(self, img_paths, labels, tfms):
        self.paths  = img_paths
        self.labels = labels
        self.tfms   = tfms

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tfms(img), self.labels[i]


def build_dataset(hsv_dir, empty_ratio=0.3):
    """
    Read hsv_labels.csv → (paths, multi_hot_labels).
    Caps empty zones so they don't exceed empty_ratio of total.
    """
    hsv_dir  = Path(hsv_dir)
    csv_path = hsv_dir / "hsv_labels.csv"
    if not csv_path.exists():
        print(f"[warn] {csv_path} not found"); return [], []

    df       = pd.read_csv(csv_path)
    nonempty = df[df["card_types"] != "EMPTY"]
    empty    = df[df["card_types"] == "EMPTY"]
    max_empty = int(len(nonempty) * empty_ratio / max(0.01, 1 - empty_ratio))
    if len(empty) > max_empty:
        empty = empty.sample(max_empty, random_state=42)
    df = pd.concat([nonempty, empty]).reset_index(drop=True)

    paths, labels = [], []
    counts = Counter()
    for _, row in df.iterrows():
        p = hsv_dir / row["filename"]
        if not p.exists(): continue
        mh = torch.zeros(NUM_TYPES, dtype=torch.float32)
        ct = str(row["card_types"]).strip()
        if ct != "EMPTY":
            for t in ct.split(";"):
                t = t.strip()
                if t in TYPE_TO_IDX:
                    mh[TYPE_TO_IDX[t]] = 1.0
                    counts[t] += 1
        paths.append(p)
        labels.append(mh)

    print(f"Real dataset: {len(nonempty)} with cards + {len(empty)} empty = {len(df)}")
    for t in CARD_TYPES:
        print(f"  {t}: {counts.get(t, 0)}")
    return paths, labels


def build_synthetic_dataset(synthetic_dir, size=None):
    """Read synthetic.csv → (paths, multi_hot_labels)."""
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"
    if not csv_path.exists():
        print(f"[warn] {csv_path} not found"); return [], []

    df = pd.read_csv(csv_path)
    if size is not None and size < len(df):
        df = df.sample(size, random_state=42).reset_index(drop=True)

    paths, labels = [], []
    for _, row in df.iterrows():
        p = synthetic_dir / f"{row['image_id']}.png"
        if not p.exists(): continue
        mh    = torch.zeros(NUM_TYPES, dtype=torch.float32)
        types = _parse(row["player_1_cards"])
        for t in types:
            if t in TYPE_TO_IDX: mh[TYPE_TO_IDX[t]] = 1.0
        paths.append(p)
        labels.append(mh)

    print(f"Synthetic dataset: {len(paths)} samples")
    return paths, labels


# ── Training ──────────────────────────────────────────────────────────────────

def train(hsv_dir, device,
          synthetic_dir=None, synthetic_size=None,
          seed=42, epochs=100, batch_size=128, lr=3e-3,
          patience=25, empty_ratio=0.3,
          save_path="type_net.pt", log_path="type_training_log.json"):
    """
    Train TypeNet with mixed precision, OneCycleLR, train-time augmentation.

    Combines real HSV extracts + synthetic HSV zones.
    Focal BCE loss, multi-label 13 types.
    """
    # build combined dataset
    real_paths, real_labels     = build_dataset(hsv_dir, empty_ratio=empty_ratio)
    synth_paths, synth_labels   = [], []
    if synthetic_dir:
        synth_paths, synth_labels = build_synthetic_dataset(synthetic_dir, size=synthetic_size)

    all_paths  = real_paths + synth_paths
    all_labels = real_labels + synth_labels
    if not all_paths:
        print("[warn] no data"); return

    # shuffle and split
    combined = list(zip(all_paths, all_labels))
    random.Random(seed).shuffle(combined)
    split = int(0.8 * len(combined))
    train_p, train_l = zip(*combined[:split])
    val_p,   val_l   = zip(*combined[split:])

    train_dl = DataLoader(HSVDataset(train_p, train_l, TRAIN_TFMS),
                      batch_size=batch_size, shuffle=True,
                      num_workers=4, pin_memory=True,
                      persistent_workers=True, prefetch_factor=4)
    val_dl   = DataLoader(HSVDataset(val_p, val_l, VAL_TFMS),
                          batch_size=batch_size, shuffle=False,
                          num_workers=4, pin_memory=True, persistent_workers=True)

    print(f"\nTrain: {len(train_p)}   Val: {len(val_p)}   Device: {device}")

    model  = TypeNet().to(device)
    count_parameters(model)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_dl)
    )

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best = float("inf"); pat = 0

    for ep in range(1, epochs + 1):
        # ── train ─────────────────────────────────────────────────────────
        model.train(); tr = n = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            p      = torch.sigmoid(logits)
            bce_   = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            pt     = y * p + (1-y) * (1-p)
            loss   = ((1-pt).pow(2) * bce_).sum() / y.sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr += loss.item() * x.size(0); n += x.size(0)

        # ── val ───────────────────────────────────────────────────────────

        # only validate every 5 epochs:
        if ep % 5 == 0 or ep == epochs:

            model.eval(); vl = vn = tp = fp = fn = 0

            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    logits = model(x)
                    p      = torch.sigmoid(logits)
                    bce_   = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                    pt     = y * p + (1-y) * (1-p)
                    vl    += ((1-pt).pow(2) * bce_).sum().item() / y.sum().clamp(min=1).item()
                    vn    += 1
                    pp     = (p >= 0.5).float()
                    tp    += ((pp==1)&(y==1)).sum().item()
                    fp    += ((pp==1)&(y==0)).sum().item()
                    fn    += ((pp==0)&(y==1)).sum().item()

            val_loss = vl / max(1, vn)
            prec = tp / max(1, tp+fp); rec = tp / max(1, tp+fn)
            f1   = 2*prec*rec / max(1e-9, prec+rec)
            cur_lr = opt.param_groups[0]['lr']

            history["train_loss"].append(tr / max(1, n))
            history["val_loss"].append(val_loss)
            history["val_f1"].append(f1)

            print(f"  ep {ep:03d} | loss {val_loss:.3f} | F1 {f1:.3f} | "
                f"lr {cur_lr:.1e} | pat {pat}/{patience}")

            if val_loss < best:
                best = val_loss; pat = 0
                torch.save({"model": model.state_dict(), "types": CARD_TYPES}, save_path)
            if f1 > best_f1:
                best_f1 = f1; pat = 0
                torch.save({"model": model.state_dict(), "types": CARD_TYPES}, save_path.replace(".pt", "_best_f1.pt"))
            else:
                pat += 1
                if pat >= patience:
                    print(f"  Early stopping at epoch {ep}."); break
                
            
                
        else:
            history["val_loss"].append(history["val_loss"][-1] if history["val_loss"] else 0)
            history["val_f1"].append(history["val_f1"][-1] if history["val_f1"] else 0)


    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best val loss {best:.4f} → {save_path}")


def plot_log(log_path="type_training_log.json"):
    with open(log_path) as f:
        h = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h["val_loss"], label="val loss", linewidth=2)
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(h["val_f1"], label="val F1", linewidth=2, color="green")
    axes[1].set_title("F1"); axes[1].set_ylim(0, 1); axes[1].legend()
    for ax in axes: ax.set_xlabel("epoch")
    plt.tight_layout(); plt.show()


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model(checkpoint, device):
    ckpt  = torch.load(checkpoint, map_location=device)
    model = TypeNet(len(ckpt["types"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["types"]


def classify_zone_mask(model, masked_rgb, device, threshold=0.5):
    """Classify a masked zone image → list of type strings."""
    img_pil = Image.fromarray(masked_rgb)
    with torch.no_grad():
        probs = torch.sigmoid(model(VAL_TFMS(img_pil).unsqueeze(0).to(device))[0])
    return [CARD_TYPES[i] for i in range(NUM_TYPES) if probs[i] >= threshold]


def predict_zone(zone_path, model, device, threshold=0.5):
    """
    Full pipeline: 4 colour masks → classify each → combine → deduplicate.
    Returns list like ['r_5', 'g_reverse'].
    """
    img_bgr = cv2.imread(str(zone_path))
    if img_bgr is None: return []
    hsv     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    cards = []
    for color in COLOR_RANGES:
        mask   = _color_mask(hsv, color)
        masked = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
        types  = classify_zone_mask(model, masked, device, threshold)
        for t in types:
            cards.append(f"{color}_{t}")

    # deduplicate
    seen = set(); unique = []
    for c in cards:
        if c not in seen: seen.add(c); unique.append(c)
    return unique


def predict_preview(image_id, crops_dir, zones, model, device, threshold=0.5):
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"HSV+TypeNet  |  {image_id}")
    for ax, zone in zip(axes, zones):
        crop_path = Path(crops_dir) / zone / f"{image_id}.png"
        if not crop_path.exists():
            ax.set_title(f"{zone}\n[no crop]"); ax.axis("off"); continue
        img = cv2.cvtColor(cv2.imread(str(crop_path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img); ax.axis("off")
        cards = predict_zone(str(crop_path), model, device, threshold)
        ax.set_title(f"{zone}\n{';'.join(cards) if cards else 'EMPTY'}", fontsize=9)
    plt.tight_layout(); plt.show()


# ── GradCAM ───────────────────────────────────────────────────────────────────

def show_heatmap(image_id, zone, color, crops_dir, model, device):
    """GradCAM on a specific colour mask of a zone."""
    crop_path = Path(crops_dir) / zone / f"{image_id}.png"
    if not crop_path.exists():
        print(f"[warn] not found: {crop_path}"); return

    img_bgr = cv2.imread(str(crop_path))
    hsv     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mask    = _color_mask(hsv, color)
    masked  = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
    img_pil = Image.fromarray(masked)

    img_t = VAL_TFMS(img_pil).unsqueeze(0).to(device)

    saved = {}
    def fwd(m, i, o): saved["act"] = o; o.retain_grad()
    # hook last ResBlock's output (layer3[-1])
    handle = model.layer3[-1].register_forward_hook(fwd)

    logits  = model(img_t)
    pred_idx = logits[0].argmax().item()
    model.zero_grad()
    logits[0, pred_idx].backward()
    handle.remove()

    act = saved["act"].squeeze(0)
    grd = saved["act"].grad.squeeze(0)
    w   = grd.mean(dim=(1,2))
    cam = F.relu((w[:,None,None] * act).sum(0)).detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    w_up = np.array(Image.fromarray(cam.astype(np.float32))
                    .resize(img_pil.size, Image.BILINEAR))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"GradCAM | {image_id} | {zone} | {color} mask | pred: {CARD_TYPES[pred_idx]}")
    axes[0].imshow(masked);                                              axes[0].set_title("masked zone")
    axes[1].imshow(w_up, cmap="hot");                                    axes[1].set_title("GradCAM")
    axes[2].imshow(masked); axes[2].imshow(w_up, cmap="hot", alpha=0.5); axes[2].set_title("overlay")
    for ax in axes: ax.axis("off")
    plt.tight_layout(); plt.show()


# ── Submission ────────────────────────────────────────────────────────────────

def generate_submission(test_dir, crops_dir, zones, rotate, device,
                        checkpoint="type_net.pt", threshold=0.5,
                        player_detector=None, output_path="submission.csv"):
    model, _ = load_model(checkpoint, device)
    test_dir  = Path(test_dir)
    crops_dir = Path(crops_dir)
    for zone in zones: (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    rows = []
    for img_path in sorted(p for p in test_dir.iterdir()
                            if p.suffix.lower() in (".jpg",".jpeg",".png")):
        image_id = img_path.stem
        img_cv   = cv2.imread(str(img_path))
        if img_cv is None: continue
        H, W = img_cv.shape[:2]
        for zone, (x, y, w, h) in zones.items():
            crop = img_cv[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop.size == 0: continue
            if zone in rotate: crop = cv2.rotate(crop, rotate[zone])
            cv2.imwrite(str(crops_dir / zone / f"{image_id}.png"), crop)

        active = (player_detector(str(img_path)) or "p1") if player_detector else "p1"

        center_cards = predict_zone(str(crops_dir/"center"/f"{image_id}.png"),
                                     model, device, threshold)
        center_card  = center_cards[0] if center_cards else "EMPTY"

        player_cards = []
        for i in range(1, 5):
            zp = crops_dir / f"player{i}" / f"{image_id}.png"
            if zp.exists():
                cards = predict_zone(str(zp), model, device, threshold)
                player_cards.append(";".join(cards) if cards else "EMPTY")
            else:
                player_cards.append("EMPTY")

        rows.append({"image_id": image_id, "center_card": center_card,
                     "active_player": active,
                     "player_1_cards": player_cards[0], "player_2_cards": player_cards[1],
                     "player_3_cards": player_cards[2], "player_4_cards": player_cards[3]})

    df_out = pd.DataFrame(rows, columns=[
        "image_id","center_card","active_player",
        "player_1_cards","player_2_cards","player_3_cards","player_4_cards"])
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} rows → {output_path}")
    print(df_out.head())
    return df_out