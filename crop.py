"""
Two-stage cropping:
  1. crop_data       — crop 5 fixed zones from each game frame  (same as before)
  2. extract_hsv_cards — per zone: HSV mask per color → contours → individual card crops
                         saves masked crops + hsv_labels.csv
"""

import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ── HSV colour ranges (from range_finder notebook) ────────────────────────────

COLOR_RANGES = {
    "r": [((0, 150, 200), (9, 255, 255)),
          ((175, 150, 186), (180, 255, 255))],      # red hue wraps
    "b": [((82, 35, 162), (103, 255, 255))],
    "g": [((47, 54, 151), (71, 255, 255))],
    "y": [((20, 180, 183), (33, 255, 255))],
}

MIN_CARD_AREA = 25000          # minimum contour area to count as a card
MORPH_SIZE    = 5              # morphological closing kernel size


# ── Zone cropping (unchanged) ─────────────────────────────────────────────────

def crop_data(df, raw_dir, crops_dir, zones, rotate):
    """Crop 5 fixed zones from every game frame."""
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    for image_id in df["image_id"].astype(str):
        for ext in (".jpg", ".png", ".jpeg"):
            p = raw_dir / f"{image_id}{ext}"
            if p.exists(): break
        else:
            continue
        img = cv2.imread(str(p))
        if img is None: continue
        H, W = img.shape[:2]
        for zone, (x, y, w, h) in zones.items():
            crop = img[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            if crop.size == 0: continue
            if zone in rotate:
                crop = cv2.rotate(crop, rotate[zone])
            cv2.imwrite(str(crops_dir / zone / f"{image_id}.png"), crop)
            counts[zone] += 1
    print("Crops per zone:", dict(counts))


def crop_preview(df, raw_dir, crops_dir, zones, rotate, image_id=None):
    if image_id is None:
        image_id = str(random.choice(df["image_id"].tolist()))
    for ext in (".jpg", ".png"):
        p = raw_dir / f"{image_id}{ext}"
        if p.exists(): break
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 6, figsize=(22, 4))
    fig.suptitle(f"Zone preview: {image_id}")
    vis = img.copy()
    colors = dict(player1=(0,255,0), player2=(255,0,0), player3=(0,0,255),
                  player4=(0,255,255), center=(255,0,255))
    for name, (x, y, w, h) in zones.items():
        c = colors[name]
        cv2.rectangle(vis, (x,y), (x+w,y+h), c, 6)
    axes[0].imshow(vis); axes[0].set_title("full"); axes[0].axis("off")
    for ax, zone in zip(axes[1:], zones):
        cp = crops_dir / zone / f"{image_id}.png"
        if cp.exists():
            ax.imshow(cv2.cvtColor(cv2.imread(str(cp)), cv2.COLOR_BGR2RGB))
        ax.set_title(zone); ax.axis("off")
    plt.tight_layout(); plt.show()


# ── HSV helpers ───────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def _color_mask(hsv, color):
    """Create a binary mask for the given color using COLOR_RANGES."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    # morphological close to fill gaps inside cards
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_SIZE, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, MORPH_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, hk)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vk)
    return mask




def hsv_preview(output_dir, n=8):
    """Show n random extracted HSV card crops with their labels."""
    output_dir = Path(output_dir)
    csv_path   = output_dir / "hsv_labels.csv"
    if not csv_path.exists():
        print("[warn] hsv_labels.csv not found"); return
 
    df      = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))))
    fig, axes = plt.subplots(1, len(df), figsize=(3 * len(df), 4))
    if len(df) == 1: axes = [axes]
 
    for ax, (_, row) in zip(axes, df.iterrows()):
        img_p = output_dir / row["filename"]
        if img_p.exists():
            ax.imshow(cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{row['color']}: {row['card_types']}", fontsize=9)
        ax.axis("off")
 
    plt.suptitle("HSV card crops"); plt.tight_layout(); plt.show()

# ── Main extraction ───────────────────────────────────────────────────────────

def extract_hsv_zones(df, crops_dir, output_dir, center_col, player_cols):
    """
    For each zone crop, produce 4 masked images (one per colour).
    Each masked image = full zone with only that colour visible on black bg.
    Labels = which card types of that colour are present (multi-label).

    Saves:
      output_dir/<image_id>_<zone>_<color>.png
      output_dir/hsv_labels.csv

    CSV columns:
      filename, image_id, zone, color, card_types
      (card_types is semicolon-separated, e.g. "5;3" or "EMPTY")
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir  = Path(crops_dir)

    all_zones = ["center"] + [f"player{i}" for i in range(1, 5)]
    col_map   = {"center": center_col}
    for i, col in enumerate(player_cols, 1):
        col_map[f"player{i}"] = col

    records = []

    for _, row in df.iterrows():
        iid = str(row["image_id"])

        for zone in all_zones:
            img_path = crops_dir / zone / f"{iid}.png"
            if not img_path.exists(): continue

            cards = _parse(row[col_map[zone]])

            # group card types by colour prefix
            by_color = {}
            for card in cards:
                if card in ("wild", "draw_4"): continue
                parts = card.split("_", 1)
                if len(parts) != 2: continue
                col_prefix, card_type = parts
                if col_prefix not in COLOR_RANGES: continue
                by_color.setdefault(col_prefix, []).append(card_type)

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None: continue
            hsv     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # produce one masked zone per colour (all 4, even if empty)
            for color in COLOR_RANGES:
                mask   = _color_mask(hsv, color)
                masked = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)

                fname  = f"{iid}_{zone}_{color}.png"
                cv2.imwrite(str(output_dir / fname),
                            cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))

                types = by_color.get(color, [])
                records.append({
                    "filename":   fname,
                    "image_id":   iid,
                    "zone":       zone,
                    "color":      color,
                    "card_types": ";".join(sorted(types)) if types else "EMPTY",
                })

    csv_path = output_dir / "hsv_labels.csv"
    df_out   = pd.DataFrame(records)
    df_out.to_csv(csv_path, index=False)

    n_total  = len(records)
    n_empty  = sum(1 for r in records if r["card_types"] == "EMPTY")
    print(f"Extracted {n_total} masked zones ({n_empty} empty) → {output_dir}")
    print(f"Labels → {csv_path}")
    return df_out