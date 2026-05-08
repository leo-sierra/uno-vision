"""
Synthetic zone image generator.

Backgrounds = actual EMPTY player zone crops from training frames.
  - clean_bg: EMPTY zones from L10007xx / L10008xx frames (grey table)
  - noisy_bg: EMPTY zones from L10009xx frames (complex background)

Cards are pasted at their native 350×540 size (no scaling).
Random position + optional rotation + overlap allowed.

Pipeline:
  1. build_background_pools  — collect EMPTY zone crops from crops_dir
  2. generate_synthetic      — composite cards onto backgrounds
  3. load_synthetic_samples  — load for model training
  4. synthetic_preview       — sanity check
"""

import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageFilter


CARD_W, CARD_H = 350, 540     # natural card size from crop_cards


# ── Background pool ───────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def build_background_pools(df, crops_dir, player_cols):
    """
    Collect all EMPTY player zone crops and split by background type.

    Returns (clean_paths, noisy_paths):
      clean_paths — EMPTY zones from non-noisy frames (grey table background)
      noisy_paths — EMPTY zones from L10009xx frames (complex background)

    Zones must already exist on disk (run crop_data first).
    """
    clean_paths = []
    noisy_paths = []
    crops_dir   = Path(crops_dir)

    for _, row in df.iterrows():
        iid   = str(row["image_id"])
        noisy = iid.startswith("L10009")

        for i, col in enumerate(player_cols, 1):
            cards = _parse(row[col])
            if len(cards) == 0:              # EMPTY zone
                p = crops_dir / f"player{i}" / f"{iid}.png"
                if p.exists():
                    (noisy_paths if noisy else clean_paths).append(p)

    print(f"Background pools — clean: {len(clean_paths)}  noisy: {len(noisy_paths)}")
    return clean_paths, noisy_paths


# ── Card compositing helpers ──────────────────────────────────────────────────

def _paste_card(bg_pil, card_rgba_pil, position, angle=0):
    """
    Paste one RGBA card onto an RGB background PIL image.
    position — (x, y) top-left of the card
    angle    — rotation in degrees (CCW); card stays at CARD_W×CARD_H when 0
    Returns updated RGB PIL image.
    """
    card = card_rgba_pil.copy()

    if angle != 0:
        card = card.rotate(angle, expand=True, fillcolor=(0, 0, 0, 0))

    # soft edge so composite looks less synthetic
    mask = card.split()[3].filter(ImageFilter.GaussianBlur(1))

    # clamp so card is at least 70% visible in the zone
    bW, bH = bg_pil.size
    cW, cH = card.size
    px = max(-cW * 3 // 10, min(position[0], bW - cW * 7 // 10))
    py = max(-cH * 3 // 10, min(position[1], bH - cH * 7 // 10))

    result = bg_pil.copy()
    result.paste(card.convert("RGB"), (px, py), mask)
    return result


def _multi_hot(card_names, class_to_idx, num_classes):
    v = torch.zeros(num_classes, dtype=torch.float32)
    for c in card_names:
        if c in class_to_idx: v[class_to_idx[c]] = 1.0
    return v


def _kind_tag(n_cards, noisy):
    if n_cards == 0: return "EMPTY"
    if n_cards == 1: return "SINGLE_NOISE" if noisy else "SINGLE"
    if n_cards == 2: return "DOUBLE_NOISE" if noisy else "DOUBLE"
    if n_cards == 3: return "TRIPLE_NOISE" if noisy else "TRIPLE"
    return "QUAD"


# ── Synthetic dataset generation ──────────────────────────────────────────────

def generate_synthetic(cards_dir, clean_bg_paths, noisy_bg_paths, output_dir,
                        class_to_idx, card_classes,
                        n_per_kind=None,
                        max_angle=10,
                        seed=42):
    """
    Generate synthetic zone images by pasting card crops onto EMPTY zone backgrounds.

    cards_dir      — crops/cards/*.png  (RGBA, 350×540)
    clean_bg_paths — list of clean EMPTY zone crop paths
    noisy_bg_paths — list of noisy EMPTY zone crop paths
    n_per_kind     — how many images to generate per kind tag
    max_angle      — maximum rotation in degrees applied to each card (0 = no rotation)

    Saves per kind:
      output_dir/<kind>/<id>.png   — composite image (same size as background)
      output_dir/<kind>/<id>.txt   — space-separated class indices (empty for EMPTY)
    """
    if n_per_kind is None:
        n_per_kind = {
            "SINGLE":        600, "SINGLE_NOISE": 600,
            "DOUBLE":        400, "DOUBLE_NOISE": 400,
            "TRIPLE":        250, "TRIPLE_NOISE": 250,
            "QUAD":          150,
        }

    num_classes = len(card_classes)
    cards_dir   = Path(cards_dir)
    output_dir  = Path(output_dir)

    card_files = {p.stem: p for p in sorted(cards_dir.glob("*.png"))}
    if not card_files:
        print("[warn] no card crops — run crop_cards first."); return
    if not clean_bg_paths:
        print("[warn] no clean backgrounds — run build_background_pools first."); return

    rng = random.Random(seed)

    kind_spec = {
        "SINGLE":       (1, False), "SINGLE_NOISE": (1, True),
        "DOUBLE":       (2, False), "DOUBLE_NOISE": (2, True),
        "TRIPLE":       (3, False), "TRIPLE_NOISE": (3, True),
        "QUAD":         (4, False),
    }

    # load card RGBA images once
    card_pil_cache = {}
    for name, path in card_files.items():
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is not None:
            card_pil_cache[name] = Image.fromarray(
                cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
                if img.shape[2] == 4
                else cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
            )

    total = 0
    for kind, (n_cards, noisy) in kind_spec.items():
        n      = n_per_kind.get(kind, 0)
        if n == 0: continue

        bg_pool = noisy_bg_paths if noisy else clean_bg_paths
        if not bg_pool:
            print(f"[warn] no {'noisy' if noisy else 'clean'} backgrounds for {kind}"); continue

        (output_dir / kind).mkdir(parents=True, exist_ok=True)

        for i in range(n):
            # background
            bg_path = rng.choice(bg_pool)
            bg_cv   = cv2.imread(str(bg_path))
            if bg_cv is None: continue
            bg_pil  = Image.fromarray(cv2.cvtColor(bg_cv, cv2.COLOR_BGR2RGB))
            bW, bH  = bg_pil.size

            # pick n_cards unique cards and paste them
            chosen_names = rng.sample(list(card_pil_cache.keys()),
                                      min(n_cards, len(card_pil_cache)))
            composite = bg_pil

            for card_name in chosen_names:
                card  = card_pil_cache[card_name]
                angle = rng.uniform(-max_angle, max_angle) if max_angle > 0 else 0
                # position: random, keeping card mostly within zone
                cW = CARD_W + int(abs(angle) / 45 * 50)   # rough rotated extent
                cH = CARD_H + int(abs(angle) / 45 * 50)
                px = rng.randint(0, max(0, bW - cW))
                py = rng.randint(0, max(0, bH - cH))
                composite = _paste_card(composite, card, (px, py), angle)

            img_id   = f"{i:05d}"
            composite.save(str(output_dir / kind / f"{img_id}.png"))
            indices  = [str(class_to_idx[c]) for c in chosen_names if c in class_to_idx]
            (output_dir / kind / f"{img_id}.txt").write_text(" ".join(indices))
            total += 1

        print(f"  {kind}: {n} images  (bg size: {bW}×{bH})")

    print(f"\nTotal synthetic images: {total} → {output_dir}")


# ── Load synthetic samples for training ───────────────────────────────────────

def load_synthetic_samples(synthetic_dir, class_to_idx, num_classes):
    """
    Load (img_path, kind_tag, multi_hot, weight) from a synthetic directory.
    Same format as build_real_samples() in model.py.
    """
    synthetic_dir = Path(synthetic_dir)
    idx_to_class  = {v: k for k, v in class_to_idx.items()}
    card_freq     = Counter()

    raw = []
    for lbl_path in sorted(synthetic_dir.rglob("*.txt")):
        img_path = lbl_path.with_suffix(".png")
        if not img_path.exists(): continue
        kind_tag = lbl_path.parent.name
        indices  = [int(x) for x in lbl_path.read_text().split() if x.strip()]
        names    = [idx_to_class[i] for i in indices
                    if i in idx_to_class and i < num_classes]
        raw.append((img_path, kind_tag, names))
        for c in names: card_freq[c] += 1

    samples = []
    for img_path, kind_tag, names in raw:
        mh = torch.zeros(num_classes, dtype=torch.float32)
        for c in names:
            if c in class_to_idx: mh[class_to_idx[c]] = 1.0
        w = 1.0 / min((card_freq[c] for c in names if c in class_to_idx), default=1) \
            if names else 1.0
        samples.append((img_path, kind_tag, mh, w))

    print(f"Loaded {len(samples)} synthetic samples from {synthetic_dir}")
    return samples


# ── Preview ───────────────────────────────────────────────────────────────────

def synthetic_preview(synthetic_dir, class_to_idx, n=6):
    """Show n random synthetic images with their card labels."""
    synthetic_dir = Path(synthetic_dir)
    idx_to_class  = {v: k for k, v in class_to_idx.items()}

    all_imgs = sorted(synthetic_dir.rglob("*.png"))
    if not all_imgs:
        print("[warn] no synthetic images — run generate_synthetic first."); return

    chosen = random.sample(all_imgs, min(n, len(all_imgs)))
    fig, axes = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 4))
    if len(chosen) == 1: axes = [axes]

    for ax, img_path in zip(axes, chosen):
        ax.imshow(Image.open(img_path).convert("RGB"))
        lbl_path = img_path.with_suffix(".txt")
        if lbl_path.exists():
            indices = [int(x) for x in lbl_path.read_text().split() if x.strip()]
            names   = [idx_to_class.get(i, "?") for i in indices]
            label   = "\n".join(names) if names else "EMPTY"
        else:
            label = "?"
        ax.set_title(f"{img_path.parent.name}\n{label}", fontsize=8)
        ax.axis("off")

    plt.suptitle("Synthetic zone images", fontsize=11)
    plt.tight_layout(); plt.show()
