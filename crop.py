import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image, ImageOps
import pandas as pd


# ── Zone cropping ─────────────────────────────────────────────────────────────

def crop_data(df, raw_dir, crops_dir, zones, rotate):
    """
    Crop 5 fixed zones (player1–4 + center) from each game frame.
    Player2 and Player4 are rotated to orient cards upright.
    Saves: crops_dir/<zone>/<image_id>.png
    """
    for zone in zones:
        (crops_dir / zone).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    for image_id in df["image_id"].astype(str):
        for ext in (".jpg", ".png", ".jpeg"):
            p = raw_dir / f"{image_id}{ext}"
            if p.exists(): break
        else:
            print(f"[skip] {image_id}"); continue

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
    return counts


def crop_preview(df, raw_dir, crops_dir, zones, rotate, image_id=None):
    """
    Show zone boxes on a full frame + the 5 resulting crops side by side.
    Picks a random frame if image_id is not provided.
    """
    if image_id is None:
        image_id = str(random.choice(df["image_id"].tolist()))

    for ext in (".jpg", ".png"):
        p = raw_dir / f"{image_id}{ext}"
        if p.exists(): break

    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 6, figsize=(22, 4))
    fig.suptitle(f"Zone preview: {image_id}", fontsize=12)

    vis = img.copy()
    colors = dict(player1=(0,255,0), player2=(255,0,0), player3=(0,0,255),
                  player4=(0,255,255), center=(255,0,255))
    for name, (x, y, w, h) in zones.items():
        c = colors[name]
        cv2.rectangle(vis, (x, y), (x+w, y+h), c, 6)
        cv2.putText(vis, name, (x+10, y+50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, c, 3)
    axes[0].imshow(vis); axes[0].set_title("full frame"); axes[0].axis("off")

    for ax, zone in zip(axes[1:], zones):
        crop_p = crops_dir / zone / f"{image_id}.png"
        if crop_p.exists():
            ax.imshow(cv2.cvtColor(cv2.imread(str(crop_p)), cv2.COLOR_BGR2RGB))
        ax.set_title(zone + (" (rot)" if zone in rotate else ""))
        ax.axis("off")

    plt.tight_layout(); plt.show()


# ── Card cropping from reference images ───────────────────────────────────────

def crop_cards(ref_dir, crops_dir, grids):
    """
    Crop individual cards from reference images using a manual grid layout.
    Saves: crops_dir/cards/<card_name>_original.png

    grids: {
        "image_stem": [("label", x1, y1, x2, y2, ncols, nrows, ["card_name", ...])],
    }
    """
    out = crops_dir / "cards"
    out.mkdir(parents=True, exist_ok=True)
    total = 0

    for img_name, img_grids in grids.items():
        for ext in (".jpg", ".png"):
            p = ref_dir / f"{img_name}{ext}"
            if p.exists(): break
        else:
            print(f"[skip] {img_name} not found"); continue

        img = cv2.imread(str(p))
        if img is None: continue

        for (label, x1, y1, x2, y2, ncols, nrows, names) in img_grids:
            cell_w = (x2 - x1) / ncols
            cell_h = (y2 - y1) / nrows
            for r in range(nrows):
                for c in range(ncols):
                    idx = r * ncols + c
                    if idx >= len(names): continue
                    cx1 = int(x1 + c * cell_w); cy1 = int(y1 + r * cell_h)
                    cx2 = int(cx1 + cell_w);    cy2 = int(cy1 + cell_h)
                    crop = img[cy1:cy2, cx1:cx2]
                    if crop.size == 0: continue
                    cv2.imwrite(str(out / f"{names[idx]}_original.png"), crop)
                    total += 1

    print(f"Saved {total} original card crops → {out}")


# ── Augmentation ──────────────────────────────────────────────────────────────

# Normalised (cx, cy, w, h) of the number corner on a UNO card crop.
# Top-left and bottom-right — where the card number is printed.
# Tweak if cards_preview shows the boxes off-target.
CORNER_TL = (0.13, 0.10, 0.22, 0.18)
CORNER_BR = (0.87, 0.90, 0.22, 0.18)


def augment_cards(crops_dir, class_to_idx, n=100):
    """
    For each <card>_original.png generate n augmented versions.
    Augmentation: horizontal flip + optional greyscale only.
    YOLO label written alongside every image:
      - Two boxes per image: TL corner + BR corner of the card number
      - If horizontally flipped, TL and BR coordinates are swapped
    Saves images to crops_dir/cards/, labels to crops_dir/cards/labels/
    """
    cards_dir  = crops_dir / "cards"
    labels_dir = cards_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    def write_label(path, cls_id, tl, br):
        path.write_text(
            f"{cls_id} {tl[0]:.4f} {tl[1]:.4f} {tl[2]:.4f} {tl[3]:.4f}\n"
            f"{cls_id} {br[0]:.4f} {br[1]:.4f} {br[2]:.4f} {br[3]:.4f}\n"
        )

    originals = sorted(cards_dir.glob("*_original.png"))
    if not originals:
        print("[warn] no originals — run crop_cards first."); return

    rng = random.Random(42)
    for orig_path in originals:
        card_name = orig_path.stem.replace("_original", "")
        if card_name not in class_to_idx:
            print(f"[warn] '{card_name}' not in vocabulary, skipping"); continue

        cls_id = class_to_idx[card_name]
        img    = Image.open(orig_path).convert("RGB")

        # original — no transform
        write_label(labels_dir / f"{card_name}_original.txt",
                    cls_id, CORNER_TL, CORNER_BR)

        for i in range(n):
            aug    = img.copy()
            flip_h = rng.random() > 0.5
            grey   = rng.random() > 0.85

            if flip_h: aug = aug.transpose(Image.FLIP_LEFT_RIGHT)
            if grey:   aug = ImageOps.grayscale(aug).convert("RGB")

            cv2.imwrite(str(cards_dir / f"{card_name}_{i}.png"),
                        cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR))

            # swap TL/BR when horizontally flipped
            tl, br = (CORNER_BR, CORNER_TL) if flip_h else (CORNER_TL, CORNER_BR)
            write_label(labels_dir / f"{card_name}_{i}.txt", cls_id, tl, br)

    n_imgs = len(list(cards_dir.glob("*.png")))
    n_lbls = len(list(labels_dir.glob("*.txt")))
    print(f"Done — {n_imgs} images, {n_lbls} labels in {cards_dir}")


def cards_preview(crops_dir, n_samples=4):
    """
    Show n random augmented card crops with YOLO label boxes overlaid.
    Red = top-left corner box, Blue = bottom-right corner box.
    """
    cards_dir  = crops_dir / "cards"
    labels_dir = cards_dir / "labels"

    candidates = [p for p in cards_dir.glob("*.png") if "_original" not in p.stem]
    if not candidates:
        print("[warn] no augmented cards — run augment_cards first."); return

    chosen = random.sample(candidates, min(n_samples, len(candidates)))
    fig, axes = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 5))
    if len(chosen) == 1: axes = [axes]

    for ax, img_path in zip(axes, chosen):
        img  = Image.open(img_path).convert("RGB")
        W, H = img.size
        ax.imshow(img)

        lbl_path = labels_dir / img_path.with_suffix(".txt").name
        if lbl_path.exists():
            for line_idx, line in enumerate(lbl_path.read_text().strip().splitlines()):
                parts = line.split()
                if len(parts) != 5: continue
                _, cx, cy, bw, bh = [float(v) for v in parts]
                x1 = (cx - bw/2) * W; y1 = (cy - bh/2) * H
                ax.add_patch(mpatches.Rectangle(
                    (x1, y1), bw*W, bh*H, linewidth=2,
                    edgecolor="red" if line_idx == 0 else "blue",
                    facecolor="none"))

        ax.set_title(img_path.stem, fontsize=8); ax.axis("off")

    plt.suptitle("Augmented cards — red=TL corner, blue=BR corner", fontsize=10)
    plt.tight_layout(); plt.show()
