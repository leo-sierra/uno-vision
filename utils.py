from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from V_finale_finale_finale.src.data import COLOR_BGR


COLOR_RANGES = {
    "r": [((0,   160, 230), (5,   255, 255)),
          ((175, 175, 210), (180, 255, 255))],
    "b": [((95,   80,  80), (120, 255, 255))],
    "g": [((45,   80, 140), (70,  255, 255))],
    "y": [((20,  135, 220), (30,  255, 255))],
}

COLORS      = list(COLOR_RANGES.keys())
PLOT_COLORS = {"r": "#e74c3c", "b": "#2980b9", "g": "#27ae60", "y": "#f1c40f"}
COLOR_LABELS = {"r": "Red cards", "b": "Blue cards",
                "g": "Green cards", "y": "Yellow cards"}
COLOR_NAMES = {"r": "Red", "b": "Blue", "g": "Green", "y": "Yellow"}

ZONES = {
    "player1": (1000, 1774, 2000, 888),
    "player2": (3112,  331,  888, 2000),
    "player3": (1000,    0, 2000,  888),
    "player4": (   0,  331,  888, 2000),
    "center":  (1000,  887, 2000,  888),
}
ROTATE = {
    "player2": cv2.ROTATE_90_CLOCKWISE,
    "player4": cv2.ROTATE_90_COUNTERCLOCKWISE,
}

CARD_TYPES  = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
               "draw_2", "reverse", "skip", "wild", "draw_4"]
TYPE_TO_IDX = {t: i for i, t in enumerate(CARD_TYPES)}
NUM_TYPES   = len(CARD_TYPES)
INPUT_SIZE  = 224
SPECIAL     = {"draw_2", "reverse", "skip", "wild", "draw_4"}

VAL_TFMS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def _zone_crop(img, zone):
    x, y, w, h = ZONES[zone]
    H, W = img.shape[:2]
    crop = img[max(0, y):min(H, y+h), max(0, x):min(W, x+w)]
    if zone in ROTATE and crop.size:
        crop = cv2.rotate(crop, ROTATE[zone])
    return crop


def _hsv_mask(bgr, color):
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _raw_threshold(bgr, color):
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    return mask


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


class TypeNetUtils(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(ResBlock(64,  64),      ResBlock(64,  64))
        self.layer2 = nn.Sequential(ResBlock(64,  128, 2),  ResBlock(128, 128))
        self.layer3 = nn.Sequential(ResBlock(128, 256, 2),  ResBlock(256, 256))
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.head   = nn.Linear(256, NUM_TYPES)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.head(self.pool(x).flatten(1))


class MaskDataset(Dataset):
    def __init__(self, df, tfms, img_dir):
        self.df      = df.reset_index(drop=True)
        self.tfms    = tfms
        self.img_dir = Path(img_dir)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.img_dir / row["filename"]).convert("L")
        x   = self.tfms(img)
        y   = torch.zeros(NUM_TYPES, dtype=torch.float32)
        lbl = str(row["m_label"])
        if lbl != "EMPTY":
            for t in lbl.split(";"):
                if t in TYPE_TO_IDX:
                    y[TYPE_TO_IDX[t]] = 1.0
        return x, y


def plot_hsv_justification(img_path, max_pixels_per_class=3000, seed=42):
    rng = np.random.default_rng(seed)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read {img_path}")

    card_pixels   = {c: [] for c in COLOR_RANGES}
    bg_pixels_hsv = []

    for zone in ZONES:
        crop = _zone_crop(img, zone)
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        all_card_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        for color in COLOR_RANGES:
            m = _hsv_mask(crop, color)
            all_card_mask = cv2.bitwise_or(all_card_mask, m)
        flat_mask = all_card_mask.ravel()
        bg_pixels_hsv.append(hsv[flat_mask == 0])
        for color in COLOR_RANGES:
            m = _hsv_mask(crop, color).ravel()
            card_pixels[color].append(hsv[m > 0])

    bg_hsv = np.vstack(bg_pixels_hsv) if bg_pixels_hsv else np.zeros((0, 3))
    if len(bg_hsv) > max_pixels_per_class:
        idx    = rng.choice(len(bg_hsv), max_pixels_per_class, replace=False)
        bg_hsv = bg_hsv[idx]

    card_hsv = {}
    for color in COLOR_RANGES:
        parts = [a for a in card_pixels[color] if len(a) > 0]
        arr   = np.vstack(parts) if parts else np.zeros((0, 3))
        if len(arr) > max_pixels_per_class:
            idx = rng.choice(len(arr), max_pixels_per_class, replace=False)
            arr = arr[idx]
        card_hsv[color] = arr

    fig, (ax_img, ax_hs, ax_hv) = plt.subplots(
        1, 3, figsize=(12, 3.8),
        gridspec_kw={"width_ratios": [1, 1.3, 1.3]}
    )
    fig.suptitle("HSV pixel distribution: card pixels vs background",
                 fontsize=10, fontweight="bold", y=1.01)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax_img.imshow(rgb)
    ax_img.set_title(f"Source image\n{Path(str(img_path)).name}", fontsize=8)
    ax_img.axis("off")

    panel_cfg = [
        dict(ax=ax_hs, xlabel="Hue (0-180)", ylabel="Saturation (0-255)",
             xi=0, yi=1, xlim=(0, 180), ylim=(0, 255), title="Hue vs Saturation"),
        dict(ax=ax_hv, xlabel="Hue (0-180)", ylabel="Value / Brightness (0-255)",
             xi=0, yi=2, xlim=(0, 180), ylim=(0, 255), title="Hue vs Value"),
    ]

    for cfg in panel_cfg:
        ax, xi, yi = cfg["ax"], cfg["xi"], cfg["yi"]
        if len(bg_hsv):
            ax.scatter(bg_hsv[:, xi], bg_hsv[:, yi],
                       c="#aaaaaa", alpha=0.15, s=1.5, label="Background",
                       rasterized=True)
        for color, arr in card_hsv.items():
            if len(arr):
                ax.scatter(arr[:, xi], arr[:, yi],
                           c=PLOT_COLORS[color], alpha=0.35, s=2,
                           label=COLOR_LABELS[color], rasterized=True)
        ax.set_xlim(cfg["xlim"]); ax.set_ylim(cfg["ylim"])
        ax.set_xlabel(cfg["xlabel"], fontsize=8)
        ax.set_ylabel(cfg["ylabel"], fontsize=8)
        ax.set_title(cfg["title"], fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels_leg = ax_hs.get_legend_handles_labels()
    seen, unique_h, unique_l = set(), [], []
    for h, l in zip(handles, labels_leg):
        if l not in seen:
            seen.add(l); unique_h.append(h); unique_l.append(l)
    fig.legend(unique_h, unique_l, loc="lower center", ncol=5, fontsize=8,
               framealpha=0.9, bbox_to_anchor=(0.65, -0.08))
    plt.tight_layout()
    plt.show()


def plot_deduplication_example(card_img_path):
    img = cv2.imread(str(card_img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read {card_img_path}")

    masks = {c: _hsv_mask(img, c) for c in COLORS}

    without_dedup, seen, with_dedup = [], set(), []
    for color in COLORS:
        without_dedup.append(f"'{color}' -> 'wild'")
        if "wild" not in seen:
            seen.add("wild")
            with_dedup.append("'wild'")

    fig = plt.figure(figsize=(9, 6))
    gs  = GridSpec(5, 3, figure=fig,
                   hspace=0.08, wspace=0.3,
                   height_ratios=[1, 1, 1, 1, 0.85],
                   width_ratios=[1.1, 1, 1])
    fig.suptitle("Wild card deduplication across colour channels",
                 fontsize=10, fontweight="bold", y=1.02)

    ax_src = fig.add_subplot(gs[:, 0])
    ax_src.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax_src.set_title(f"{Path(str(card_img_path)).name}", fontsize=8, pad=5)
    ax_src.axis("off")

    col_titles     = ["WITHOUT deduplication", "WITH deduplication  v"]
    col_bg         = ["#f5c6cb", "#c3e6cb"]
    col_note_color = ["#c0392b", "#155724"]

    for col_idx in range(2):
        for row_idx, color in enumerate(COLORS):
            ax = fig.add_subplot(gs[row_idx, col_idx + 1])
            ax.imshow(masks[color], cmap="gray", vmin=0, vmax=255)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx] + f"\n{COLOR_NAMES[color]} mask",
                             fontsize=7.5, fontweight="bold",
                             color=col_note_color[col_idx], pad=3)
            else:
                ax.set_title(f"{COLOR_NAMES[color]} mask",
                             fontsize=7, color=PLOT_COLORS[color], pad=2)
            ax.axis("off")

        ax_res = fig.add_subplot(gs[4, col_idx + 1])
        ax_res.set_facecolor(col_bg[col_idx])
        for sp in ax_res.spines.values():
            sp.set_linewidth(1.2); sp.set_edgecolor("#aaa")

        if col_idx == 0:
            body = "  ".join(without_dedup[:2]) + "\n" + "  ".join(without_dedup[2:])
            note = "4 entries - wild reported x4"
        else:
            body = "'wild'"
            note = "1 entry - wild reported x1"

        ax_res.text(0.5, 0.60, body, ha="center", va="center", fontsize=7.5,
                    transform=ax_res.transAxes, linespacing=1.6, family="monospace")
        ax_res.text(0.5, 0.12, note, ha="center", va="center", fontsize=8,
                    fontweight="bold", style="italic",
                    color=col_note_color[col_idx], transform=ax_res.transAxes)
        ax_res.set_xticks([]); ax_res.set_yticks([])

    plt.tight_layout()
    plt.show()


def plot_morphology(img_path, color="r"):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read {img_path}")

    raw    = _raw_threshold(img, color)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    fig.suptitle(
        f"Morphological closing - {COLOR_NAMES[color]} channel\n"
        f"5x5 MORPH_CLOSE fills holes and removes isolated noise pixels",
        fontsize=10, fontweight="bold", y=1.04
    )

    panels = [
        (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), None,   "Original crop"),
        (raw,                                  "gray", "Raw HSV threshold"),
        (closed,                               "gray", "After MORPH_CLOSE"),
    ]
    title_colors = ["#333", "#c0392b", "#155724"]

    for ax, (data, cmap, title), tc in zip(axes, panels, title_colors):
        ax.imshow(data, cmap=cmap,
                  vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(title, fontsize=9, fontweight="bold", color=tc, pad=5)
        ax.axis("off")
        if cmap == "gray":
            n = int(data.sum()) // 255
            ax.text(0.97, 0.03, f"{n} px", ha="right", va="bottom",
                    fontsize=7, color="white", transform=ax.transAxes,
                    bbox=dict(fc="#00000099", ec="none", pad=2))

    plt.tight_layout()
    plt.show()


def plot_per_class_f1(synth_csv, synth_dir, checkpoint, device, threshold=0.5):
    df       = pd.read_csv(synth_csv)
    train_df = df.sample(frac=0.8, random_state=42)
    val_df   = df.drop(train_df.index)
    print(f"Val samples: {len(val_df)}")

    val_dl = DataLoader(
        MaskDataset(val_df, VAL_TFMS, synth_dir),
        batch_size=128, shuffle=False, num_workers=0
    )

    model = TypeNetUtils().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    tp = np.zeros(NUM_TYPES)
    fp = np.zeros(NUM_TYPES)
    fn = np.zeros(NUM_TYPES)

    with torch.no_grad():
        for x, y in val_dl:
            x, y  = x.to(device), y.to(device)
            preds = (torch.sigmoid(model(x)) >= threshold).float()
            p     = preds.cpu().numpy()
            g     = y.cpu().numpy()
            tp   += ((p == 1) & (g == 1)).sum(axis=0)
            fp   += ((p == 1) & (g == 0)).sum(axis=0)
            fn   += ((p == 0) & (g == 1)).sum(axis=0)

    prec = tp / np.maximum(tp + fp, 1)
    rec  = tp / np.maximum(tp + fn, 1)
    f1   = 2 * prec * rec / np.maximum(prec + rec, 1e-9)

    order      = np.argsort(f1)
    sorted_f1  = f1[order]
    sorted_lbl = [CARD_TYPES[i] for i in order]
    bar_colors = ["#e74c3c" if CARD_TYPES[i] in SPECIAL else "#2980b9"
                  for i in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(sorted_lbl, sorted_f1, color=bar_colors,
                   edgecolor="white", linewidth=0.6)

    for bar, val in zip(bars, sorted_f1):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=8)

    macro = f1.mean()
    ax.axvline(macro, color="#555", linestyle="--", linewidth=1.2)
    ax.text(macro + 0.005, -0.7, f"Macro avg\n{macro:.2f}",
            fontsize=7.5, color="#555", va="top")

    legend_patches = [
        mpatches.Patch(color="#2980b9", label="Digit cards (0-9)"),
        mpatches.Patch(color="#e74c3c", label="Special cards"),
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 Score", fontsize=9)
    ax.set_title("TypeNet - per-class F1 on validation set\n"
                 f"(threshold = {threshold}, val size = {len(val_df)})",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.tick_params(labelsize=8)
    plt.tight_layout()
    plt.show()

def _color_composite(masks_by_color):
    """
    Build a colour BGR image from a dict {color: binary_mask}.
    Each channel is rendered in its own BGR colour on a black background.
    """
    h, w = next(iter(masks_by_color.values())).shape
    out  = np.zeros((h, w, 3), dtype=np.uint8)
    for color, mask in masks_by_color.items():
        out[mask > 0] = COLOR_BGR[color]
    return out

    # ── Preview helpers ───────────────────────────────────────────────────────────


def preview_zones(img_path, train_csv_path=None):
    """
    Top row  : original frame with zone bounding boxes drawn on it.
    Bottom row: the 5 cropped (and rotated) zones, with card labels if a CSV is provided.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[Warning] Cannot read {img_path}")
        return

    iid = Path(img_path).stem

    # Load labels for this image if a CSV is given
    labels = {}
    if train_csv_path is not None:
        df = pd.read_csv(train_csv_path)
        row = df[df["image_id"].astype(str) == iid]
        if not row.empty:
            row = row.iloc[0]
            labels = {
                "player1": str(row.get("player_1_cards", "")),
                "player2": str(row.get("player_2_cards", "")),
                "player3": str(row.get("player_3_cards", "")),
                "player4": str(row.get("player_4_cards", "")),
                "center":  str(row.get("center_card",    "")),
            }

    ZONE_COLORS_BGR = {
        "player1": (0, 200, 0),
        "player2": (200, 0, 0),
        "player3": (0, 200, 200),
        "player4": (200, 0, 200),
        "center":  (0, 140, 255),
    }

    # Draw zone boxes on a copy of the full frame
    annotated = img.copy()
    H, W = img.shape[:2]
    for zone, (x, y, w, h) in ZONES.items():
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        color = ZONE_COLORS_BGR[zone]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 6)
        cv2.putText(annotated, zone, (x1 + 8, y1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    fig = plt.figure(figsize=(18, 10))

    # Top row: full annotated frame (spans all columns)
    ax_full = fig.add_subplot(2, 5, (1, 5))
    ax_full.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    ax_full.set_title(f"Frame {iid} — zone layout", fontsize=11)
    ax_full.axis("off")

    # Bottom row: one cropped zone per column
    for j, zone in enumerate(ZONES.keys()):
        ax = fig.add_subplot(2, 5, 6 + j)
        crop = _zone_crop(img, zone)
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        lbl = labels.get(zone, "")
        ax.set_title(f"{zone}\n{lbl if lbl else '—'}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def preview_masking(img_path, zones=None, show_separate=False):
    """
    For each zone of a single full game frame:
      - Always shows: colour composite (left) | original crop (right)
      - If show_separate=True: also shows the 4 individual binary masks (r, g, b, y)
    """
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[Warning] Cannot read {img_path}")
        return

    if zones is None:
        zones = list(ZONES.keys())

    for zone in zones:
        crop = _zone_crop(img, zone)
        if crop.size == 0:
            continue
        masks     = {c: _hsv_mask(crop, c) for c in COLORS}
        composite = _color_composite(masks)

        if show_separate:
            fig, axes = plt.subplots(1, 6, figsize=(18, 3))
            axes[0].imshow(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB))
            axes[0].set_title("composite")
            axes[0].axis("off")
            axes[1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axes[1].set_title("original")
            axes[1].axis("off")
            for ax, color in zip(axes[2:], COLORS):
                ax.imshow(masks[color], cmap="gray")
                ax.set_title(f"{color} mask")
                ax.axis("off")
        else:
            fig, axes = plt.subplots(1, 2, figsize=(10, 3))
            axes[0].imshow(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB))
            axes[0].set_title("composite")
            axes[0].axis("off")
            axes[1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axes[1].set_title("original")
            axes[1].axis("off")

        plt.suptitle(f"{Path(img_path).name} — {zone}")
        plt.tight_layout()
        plt.show()


def preview_synthetic(img_dir, filenames, labels=None):
    """
    Show synthetic binary masks for a list of filenames (picked externally).
    """
    img_dir = Path(img_dir)
    n = len(filenames)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, fname, lbl in zip(axes, filenames, labels or [""] * n):
        img = cv2.imread(str(img_dir / fname), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{fname}\n{lbl}", fontsize=7)
        ax.axis("off")
    plt.suptitle("Synthetic binary masks")
    plt.tight_layout()
    plt.show()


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