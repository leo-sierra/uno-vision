import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageOps


# ── Zone cropping ─────────────────────────────────────────────────────────────

def crop_data(df, raw_dir, crops_dir, zones, rotate):
    """Crop 5 zones from every game frame. Saves to crops_dir/<zone>/<image_id>.png"""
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
    """Show zone boxes on a full frame + the 5 crops side by side."""
    if image_id is None:
        image_id = str(random.choice(df["image_id"].tolist()))

    for ext in (".jpg", ".png"):
        p = raw_dir / f"{image_id}{ext}"
        if p.exists(): break

    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 6, figsize=(20, 4))
    fig.suptitle(f"Preview: {image_id}", fontsize=12)

    vis = img.copy()
    colors = dict(player1=(0,255,0), player2=(255,0,0), player3=(0,0,255),
                  player4=(0,255,255), center=(255,0,255))
    for name, (x, y, w, h) in zones.items():
        c = colors[name]
        cv2.rectangle(vis, (x,y), (x+w,y+h), c, 6)
        cv2.putText(vis, name, (x+10,y+50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, c, 3)
    axes[0].imshow(vis); axes[0].set_title("full frame"); axes[0].axis("off")

    for ax, zone in zip(axes[1:], zones):
        crop_p = crops_dir / zone / f"{image_id}.png"
        if crop_p.exists():
            ax.imshow(cv2.cvtColor(cv2.imread(str(crop_p)), cv2.COLOR_BGR2RGB))
        ax.set_title(zone + (" (rot)" if zone in rotate else ""))
        ax.axis("off")

    plt.tight_layout(); plt.show()


# ── Card cropping & augmentation ──────────────────────────────────────────────

def crop_cards(ref_dir, crops_dir, grids):
    """
    Crop individual cards using a grid layout from reference images.
    Saves: crops_dir/cards/<card_name>_original.png
    grids: { "image_stem": [("label", x1,y1,x2,y2, ncols,nrows, [names...]), ...] }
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
                    cx1 = int(x1 + c * cell_w);  cy1 = int(y1 + r * cell_h)
                    cx2 = int(cx1 + cell_w);      cy2 = int(cy1 + cell_h)
                    crop = img[cy1:cy2, cx1:cx2]
                    if crop.size == 0: continue
                    cv2.imwrite(str(out / f"{names[idx]}_original.png"), crop)
                    total += 1

    print(f"Saved {total} original card crops to {out}")


def augment_cards(crops_dir, class_to_idx, n=100):
    """
    For each <card>_original.png generate n augmented versions + YOLO label files.
    Label for each image: {class_id} 0.5 0.5 1.0 1.0  (card fills whole crop)
    Saves images to crops_dir/cards/ and labels to crops_dir/cards/labels/
    """
    cards_dir  = crops_dir / "cards"
    labels_dir = cards_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    def _random_aug(img, seed):
        rng = random.Random(seed)
        out = img.copy()
        if rng.random() > 0.3:
            out = out.rotate(rng.uniform(-25, 25), expand=False, fillcolor=(200,200,200))
        if rng.random() > 0.5:
            out = out.transpose(Image.FLIP_LEFT_RIGHT)
        if rng.random() > 0.7:
            out = out.transpose(Image.FLIP_TOP_BOTTOM)
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.5, 1.5))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.7, 1.4))
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.0, 1.8))
        if rng.random() > 0.85:
            out = ImageOps.grayscale(out).convert("RGB")
        return out

    originals = sorted(cards_dir.glob("*_original.png"))
    if not originals:
        print("[warn] no originals — run crop_cards first."); return

    for orig_path in originals:
        card_name = orig_path.stem.replace("_original", "")
        if card_name not in class_to_idx:
            print(f"[warn] '{card_name}' not in vocabulary, skipping"); continue

        cls_id    = class_to_idx[card_name]
        label_str = f"{cls_id} 0.5 0.5 1.0 1.0\n"
        img = Image.open(orig_path).convert("RGB")

        # original label
        (labels_dir / f"{card_name}_original.txt").write_text(label_str)

        # augmented
        for i in range(n):
            aug     = _random_aug(img, seed=i)
            aug_bgr = cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(cards_dir / f"{card_name}_{i}.png"), aug_bgr)
            (labels_dir / f"{card_name}_{i}.txt").write_text(label_str)

    n_imgs = len(list(cards_dir.glob("*.png")))
    n_lbls = len(list(labels_dir.glob("*.txt")))
    print(f"Done — {n_imgs} images, {n_lbls} labels in {cards_dir}")


# ── Zone YOLO labels from CSV ─────────────────────────────────────────────────

def generate_zone_labels(df, crops_dir, class_to_idx, center_col, player_cols):
    """
    Generate YOLO label files for zone crops from the CSV.
    Center: 1 label per image.  Players: 1 label per card (all bbox = full image).
    Saves to crops_dir/labels/<zone>/<image_id>.txt
    """
    labels_root = crops_dir / "labels"

    for zone in ["center", "player1", "player2", "player3", "player4"]:
        (labels_root / zone).mkdir(parents=True, exist_ok=True)

    def parse_cards(cell):
        import pandas as pd
        if pd.isna(cell): return []
        s = str(cell).strip()
        return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]

    counts = Counter()
    for _, row in df.iterrows():
        iid = str(row["image_id"])

        # center — single card
        tok = str(row[center_col]).strip()
        if tok in class_to_idx:
            p = labels_root / "center" / f"{iid}.txt"
            p.write_text(f"{class_to_idx[tok]} 0.5 0.5 1.0 1.0\n")
            counts["center"] += 1

        # players — one line per card present
        for i, col in enumerate(player_cols, 1):
            cards = parse_cards(row[col])
            lines = [f"{class_to_idx[c]} 0.5 0.5 1.0 1.0" for c in cards if c in class_to_idx]
            if lines:
                p = labels_root / f"player{i}" / f"{iid}.txt"
                p.write_text("\n".join(lines) + "\n")
                counts[f"player{i}"] += 1

    print("Labels generated per zone:", dict(counts))
