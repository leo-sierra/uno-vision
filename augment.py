"""
Synthetic zone image generator.

Outputs:
  synthetic_dir/<kind>/<id>.png   — composite zone image
  synthetic_dir/synthetic.csv     — labels in train.csv format

synthetic.csv columns (same as train.csv):
  image_id        — e.g. "SINGLE/00001"  (kind prefix → curriculum tag)
  center_card     — always EMPTY (synthetic images are player-zone crops)
  active_player   — always p1  (placeholder)
  player_1_cards  — semicolon-separated card names, or EMPTY
  player_2_cards  — always EMPTY
  player_3_cards  — always EMPTY
  player_4_cards  — always EMPTY

Overlap constraint: cards placed so that
  intersection / min(area1, area2) ≤ max_overlap_ratio  (default 0.8)
Up to max_tries random positions are attempted per card.
"""

import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageFilter


CARD_W, CARD_H = 350, 540
CSV_COLUMNS = [
    "image_id", "center_card", "active_player",
    "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards",
]


# ── Background pool ───────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def build_background_pools(df, crops_dir, player_cols):
    """
    Collect EMPTY player zone crops as backgrounds, split by background type.
    Returns (clean_paths, noisy_paths).
    Run crop_data first.
    """
    clean_paths, noisy_paths = [], []
    crops_dir = Path(crops_dir)

    for _, row in df.iterrows():
        iid   = str(row["image_id"])
        noisy = iid.startswith("L10009")
        for i, col in enumerate(player_cols, 1):
            if not _parse(row[col]):
                p = crops_dir / f"player{i}" / f"{iid}.png"
                if p.exists():
                    (noisy_paths if noisy else clean_paths).append(p)

    print(f"Background pools — clean: {len(clean_paths)}  noisy: {len(noisy_paths)}")
    return clean_paths, noisy_paths


# ── Overlap helpers ───────────────────────────────────────────────────────────

def _overlap_ratio(box1, box2):
    """
    Fraction of intersection over the smaller box's area.
    Boxes: (x1, y1, x2, y2).
    Returns 0.0 if boxes do not intersect.
    """
    ix1 = max(box1[0], box2[0]); iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2]); iy2 = min(box1[3], box2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1    = (box1[2]-box1[0]) * (box1[3]-box1[1])
    a2    = (box2[2]-box2[0]) * (box2[3]-box2[1])
    return inter / max(1, min(a1, a2))


def _rotated_size(w, h, angle_deg):
    """Bounding box size of a wxh rectangle rotated by angle_deg degrees."""
    a  = abs(math.radians(angle_deg))
    rw = int(w * abs(math.cos(a)) + h * abs(math.sin(a))) + 2
    rh = int(w * abs(math.sin(a)) + h * abs(math.cos(a))) + 2
    return rw, rh


def _find_position(bW, bH, cW, cH, placed_boxes,
                   max_overlap=0.8, max_tries=30, rng=None):
    """
    Find (px, py) for a cWxcH card inside a bWxbH zone.
    Retries up to max_tries times to satisfy the overlap constraint.
    Returns (px, py, bounding_box) — bounding_box may still overlap if
    no valid position was found after max_tries.
    """
    px = py = 0
    for _ in range(max_tries):
        px = rng.randint(0, max(0, bW - cW))
        py = rng.randint(0, max(0, bH - cH))
        new_box = (px, py, px + cW, py + cH)
        if all(_overlap_ratio(new_box, b) <= max_overlap for b in placed_boxes):
            return px, py, new_box
    # fallback: accept the last tried position
    return px, py, (px, py, px + cW, py + cH)


# ── Card compositing ──────────────────────────────────────────────────────────

def _paste_card(bg_pil, card_pil, position, angle=0):
    """Paste one RGBA card onto an RGB background PIL image."""
    card = card_pil.copy()
    if angle != 0:
        card = card.rotate(angle, expand=True, fillcolor=(0, 0, 0, 0))
    mask   = card.split()[3].filter(ImageFilter.GaussianBlur(1))
    bW, bH = bg_pil.size
    cW, cH = card.size
    px = max(-cW * 3 // 10, min(position[0], bW - cW * 7 // 10))
    py = max(-cH * 3 // 10, min(position[1], bH - cH * 7 // 10))
    result = bg_pil.copy()
    result.paste(card.convert("RGB"), (px, py), mask)
    return result


# ── Synthetic dataset generation ──────────────────────────────────────────────

def generate_synthetic(cards_dir, output_dir,
                        class_to_idx, card_classes,
                        clean_bg_paths=None, noisy_bg_paths=None,
                        n_per_kind=None,
                        max_angle=10,
                        max_overlap=0.8,
                        max_tries=30,
                        seed=42):
    """
    Generate synthetic zone images and write synthetic.csv.

    cards_dir      — crops/cards/*.png  (RGBA cards, native size)
    clean_bg_paths — from build_background_pools() or None
    noisy_bg_paths — from build_background_pools() or None
    n_per_kind     — how many images per curriculum kind
    max_overlap    — max allowed overlap ratio between cards (0-1)
    max_tries      — position sampling attempts per card before giving up
    """
    if n_per_kind is None:
        n_per_kind = {
            "SINGLE":       600, "SINGLE_NOISE": 600,
            "DOUBLE":       400, "DOUBLE_NOISE": 400,
            "TRIPLE":       250, "TRIPLE_NOISE": 250,
            "QUAD":         150,
        }

    clean_bg_paths = list(clean_bg_paths or [])
    noisy_bg_paths = list(noisy_bg_paths or [])
    output_dir     = Path(output_dir)
    cards_dir      = Path(cards_dir)

    # load card images once
    card_cache = {}
    for p in sorted(cards_dir.glob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None: continue
        arr = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA if img.shape[2] == 4
                           else cv2.COLOR_BGR2RGBA)
        card_cache[p.stem] = Image.fromarray(arr)

    if not card_cache:
        print("[warn] no card crops — add cards to crops/cards/"); return

    kind_spec = {
        "SINGLE":       (1, False, clean_bg_paths),
        "SINGLE_NOISE": (1, True,  noisy_bg_paths),
        "DOUBLE":       (2, False, clean_bg_paths),
        "DOUBLE_NOISE": (2, True,  noisy_bg_paths),
        "TRIPLE":       (3, False, clean_bg_paths),
        "TRIPLE_NOISE": (3, True,  noisy_bg_paths),
        "QUAD":         (4, False, clean_bg_paths),
    }

    rng  = random.Random(seed)
    rows = []   # accumulate CSV rows

    for kind, (n_cards, noisy, bg_pool) in kind_spec.items():
        n = n_per_kind.get(kind, 0)
        if n == 0: continue
        if not bg_pool:
            print(f"  [skip] {kind} — no backgrounds available"); continue

        (output_dir / kind).mkdir(parents=True, exist_ok=True)

        for i in range(n):
            bg_cv = cv2.imread(str(rng.choice(bg_pool)))
            if bg_cv is None: continue
            bg_pil = Image.fromarray(cv2.cvtColor(bg_cv, cv2.COLOR_BGR2RGB))
            bW, bH = bg_pil.size

            chosen_names  = rng.sample(list(card_cache), min(n_cards, len(card_cache)))
            composite     = bg_pil
            placed_boxes  = []

            for card_name in chosen_names:
                angle  = rng.uniform(-max_angle, max_angle) if max_angle > 0 else 0
                cW, cH = _rotated_size(CARD_W, CARD_H, angle)

                px, py, box = _find_position(
                    bW, bH, cW, cH, placed_boxes,
                    max_overlap=max_overlap, max_tries=max_tries, rng=rng,
                )
                placed_boxes.append(box)
                composite = _paste_card(composite, card_cache[card_name], (px, py), angle)

            img_id = f"{i:05d}"
            composite.save(str(output_dir / kind / f"{img_id}.png"))

            cards_str = ";".join(chosen_names) if chosen_names else "EMPTY"
            rows.append({
                "image_id":       f"{kind}/{img_id}",
                "center_card":    "EMPTY",
                "active_player":  "p1",
                "player_1_cards": cards_str,
                "player_2_cards": "EMPTY",
                "player_3_cards": "EMPTY",
                "player_4_cards": "EMPTY",
            })

        print(f"  {kind}: {n} images  (bg: {bW}×{bH})")

    # write CSV
    csv_path = output_dir / "synthetic.csv"
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    print(f"\nWrote {len(rows)} rows → {csv_path}")


# ── Load synthetic samples ────────────────────────────────────────────────────

def load_synthetic_samples(synthetic_dir, class_to_idx, num_classes, size = None):
    """
    Read synthetic.csv and return (img_path, kind_tag, multi_hot, weight).
    kind_tag is extracted from the image_id prefix (e.g. 'SINGLE/00001' → 'SINGLE').
    """
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"

    if not csv_path.exists():
        print(f"[warn] {csv_path} not found — run generate_synthetic first")
        return []

    df        = pd.read_csv(csv_path)
    card_freq = Counter()

    # first pass: count frequencies for weighting
    raw = []
    for _, row in df.iterrows():
        img_id   = str(row["image_id"])
        kind_tag = img_id.split("/")[0]          # 'SINGLE/00001' → 'SINGLE'
        img_path = synthetic_dir / f"{img_id}.png"
        if not img_path.exists(): continue

        cards = _parse(row["player_1_cards"])    # all synthetic cards live here
        raw.append((img_path, kind_tag, cards))
        for c in cards: card_freq[c] += 1

    # second pass: build tensors + weights
    samples = []
    for img_path, kind_tag, cards in raw:
        mh = torch.zeros(num_classes, dtype=torch.float32)
        for c in cards:
            if c in class_to_idx: mh[class_to_idx[c]] = 1.0
        w = 1.0 / min((card_freq[c] for c in cards if c in class_to_idx), default=1) \
            if cards else 1.0
        samples.append((img_path, kind_tag, mh, w))

    # at the end, before return:
    if size is not None and size < len(samples):
        samples = random.sample(samples, size)

    print(f"Loaded {len(samples)} synthetic samples from {csv_path}")
    return samples


# ── Preview ───────────────────────────────────────────────────────────────────

def synthetic_preview(synthetic_dir, class_to_idx=None, n=6):
    """Show n random synthetic images with their card labels from synthetic.csv."""
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"

    if not csv_path.exists():
        print("[warn] synthetic.csv not found"); return

    df      = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))))
    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    if len(df) == 1: axes = [axes]

    for ax, (_, row) in zip(axes, df.iterrows()):
        img_path = synthetic_dir / f"{row['image_id']}.png"
        if img_path.exists():
            ax.imshow(Image.open(img_path).convert("RGB"))
        cards = row["player_1_cards"]
        kind  = str(row["image_id"]).split("/")[0]
        ax.set_title(f"{kind}\n{cards}", fontsize=8)
        ax.axis("off")

    plt.suptitle("Synthetic zone images", fontsize=11)
    plt.tight_layout(); plt.show()