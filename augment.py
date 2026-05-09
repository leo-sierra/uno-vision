"""
Synthetic zone image generator with two improvements over the previous version:

  1. Balanced card sampling — every card class is used roughly equally
     across all generated images. Tracks per-card usage and picks
     least-used cards first.

  2. Real-crop augmentation — instead of always starting from an empty
     zone background, optionally start from a real player zone crop that
     already contains 1, 2 or 3 cards, then paste 1+ extra cards on top
     to reach the target count for the kind. The real cards bring real
     lighting, perspective and wear that pure compositing can't simulate.

The kind spec maps each curriculum kind to (target_n_cards, bg_type).
For each generated image we choose how many cards to "pre-load" from
real crops (0..target_n-1) and how many to add synthetically.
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
from PIL import Image, ImageEnhance, ImageFilter


CARD_W, CARD_H = 350, 540

CSV_COLUMNS = [
    "image_id", "center_card", "active_player",
    "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def build_zone_pools(df, crops_dir, player_cols, max_existing=3):
    """
    Group all real player zone crops by (bg_type, n_existing_cards).

    Returns dict: { (bg_type, n_existing) : [(path, [card_names]), ...] }
      bg_type     — 'clean' (L10007/8xx) or 'noisy' (L10009xx)
      n_existing  — 0 (empty), 1 (single), 2 (double), 3 (triple)

    These are used as "starting backgrounds" — pure-synthetic images use
    n_existing=0 (empty zones), augmented images use n_existing=1..max_existing.
    """
    pools     = {}
    crops_dir = Path(crops_dir)

    for _, row in df.iterrows():
        iid = str(row["image_id"])
        bg  = "noisy" if iid.startswith("L10009") else "clean"
        for i, col in enumerate(player_cols, 1):
            cards = _parse(row[col])
            n     = len(cards)
            if n > max_existing: continue
            p = crops_dir / f"player{i}" / f"{iid}.png"
            if p.exists():
                pools.setdefault((bg, n), []).append((p, cards))

    print("Zone pools (bg_type, n_existing) → count:")
    for k in sorted(pools):
        print(f"  {k}: {len(pools[k])}")
    return pools


# ── Card augmentation ─────────────────────────────────────────────────────────

def _persp_warp(card_pil, strength, rng):
    img    = np.array(card_pil)
    h, w   = img.shape[:2]
    d      = max(1, int(min(w, h) * strength))
    src    = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst    = np.float32([
        [rng.randint(0,d),   rng.randint(0,d)],
        [w-rng.randint(0,d), rng.randint(0,d)],
        [w-rng.randint(0,d), h-rng.randint(0,d)],
        [rng.randint(0,d),   h-rng.randint(0,d)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return Image.fromarray(cv2.warpPerspective(img, M, (w, h)))


def _color_jitter(card_pil, rng,
                  brightness_range=(0.7, 1.3),
                  contrast_range=(0.8, 1.2),
                  saturation_range=(0.7, 1.3)):
    rgb = card_pil.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(*brightness_range))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(*contrast_range))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(*saturation_range))
    out = rgb.convert("RGBA")
    out.putalpha(card_pil.split()[3])
    return out


# ── Overlap & placement ───────────────────────────────────────────────────────

def _overlap(b1, b2):
    ix1 = max(b1[0],b2[0]); iy1 = max(b1[1],b2[1])
    ix2 = min(b1[2],b2[2]); iy2 = min(b1[3],b2[3])
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2-ix1)*(iy2-iy1)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1]); a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter / max(1, min(a1, a2))


def _rotated_size(w, h, deg):
    a = abs(math.radians(deg))
    return int(w*abs(math.cos(a)) + h*abs(math.sin(a))) + 2, \
           int(w*abs(math.sin(a)) + h*abs(math.cos(a))) + 2


def _find_pos(bW, bH, cW, cH, placed, max_overlap, max_tries, rng):
    for _ in range(max_tries):
        px = rng.randint(0, max(0, bW-cW))
        py = rng.randint(0, max(0, bH-cH))
        box = (px, py, px+cW, py+cH)
        if all(_overlap(box, b) <= max_overlap for b in placed):
            return px, py, box
    return px, py, (px, py, px+cW, py+cH)


def _paste(bg_pil, card_pil, px, py, angle):
    card = card_pil.copy()
    if angle != 0:
        card = card.rotate(angle, expand=True, fillcolor=(0,0,0,0))
    mask   = card.split()[3].filter(ImageFilter.GaussianBlur(1))
    bW, bH = bg_pil.size
    cW, cH = card.size
    px = max(-cW//3, min(px, bW - 2*cW//3))
    py = max(-cH//3, min(py, bH - 2*cH//3))
    result = bg_pil.copy()
    result.paste(card.convert("RGB"), (px, py), mask)
    return result


# ── Balanced card picker ──────────────────────────────────────────────────────

class _BalancedPicker:
    """Pick cards weighted inversely to past usage so all classes are used equally."""
    def __init__(self, names, rng):
        self.use   = {n: 0 for n in names}
        self.names = list(names)
        self.rng   = rng

    def pick(self, n, avoid=None):
        avoid    = set(avoid or [])
        chosen   = []
        for _ in range(n):
            available = [name for name in self.names
                         if name not in avoid and name not in chosen]
            if not available: break
            weights = [1.0 / (self.use[name] + 1) for name in available]
            picked  = self.rng.choices(available, weights=weights, k=1)[0]
            self.use[picked] += 1
            chosen.append(picked)
        return chosen


# ── Generate ──────────────────────────────────────────────────────────────────

# kind → (target n cards, bg type)
KIND_SPEC = {
    "SINGLE":       (1, "clean"),
    "SINGLE_NOISE": (1, "noisy"),
    "DOUBLE":       (2, "clean"),
    "DOUBLE_NOISE": (2, "noisy"),
    "TRIPLE":       (3, "clean"),
    "TRIPLE_NOISE": (3, "noisy"),
    "QUAD":         (4, "clean"),
}


def generate_synthetic(cards_dir, output_dir, class_to_idx, card_classes,
                        zone_pools,
                        n_per_kind=None,
                        max_angle=10, max_overlap=0.8, max_tries=30,
                        persp_strength=0.07,
                        brightness_range=(0.7, 1.3),
                        contrast_range=(0.8, 1.2),
                        saturation_range=(0.7, 1.3),
                        seed=42):
    """
    zone_pools — from build_zone_pools(); maps (bg_type, n_existing) → samples.

    For each kind to generate, picks a random (n_existing, to_add) split:
      DOUBLE  → either (0, 2)            empty bg + 2 cards
                or     (1, 1)            real single zone + 1 added card
      TRIPLE  → (0, 3) or (1, 2) or (2, 1)
      QUAD    → (0, 4) or (1, 3) or (2, 2) or (3, 1)

    Cards are picked with balanced sampling — classes used least so far
    are preferred, so all 54 classes appear in roughly equal counts.
    """
    if n_per_kind is None:
        n_per_kind = {
            "SINGLE": 600, "SINGLE_NOISE": 400,
            "DOUBLE": 400, "DOUBLE_NOISE": 300,
            "TRIPLE": 250, "TRIPLE_NOISE": 200,
            "QUAD":   150,
        }

    output_dir = Path(output_dir)
    cards_dir  = Path(cards_dir)

    # load card images
    cache = {}
    card_paths = sorted(cards_dir.glob("*.png")) + sorted(cards_dir.glob("*.jpg")) + sorted(cards_dir.glob("*.jpeg"))
    for p in card_paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None: continue
        if img.ndim == 2 or img.shape[2] == 3:
            # JPG has no alpha — add a fully opaque alpha channel
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        arr = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        cache[p.stem] = Image.fromarray(arr)
    if not cache:
        print("[warn] no card crops"); return

    rng    = random.Random(seed)
    picker = _BalancedPicker(cache.keys(), rng)
    rows   = []

    for kind, (target_n, bg_type) in KIND_SPEC.items():
        n = n_per_kind.get(kind, 0)
        if n == 0: continue

        # find all valid (n_existing, to_add) combinations for this kind
        options = [
            (n_existing, target_n - n_existing)
            for n_existing in range(target_n)         # must add ≥1 card
            if (bg_type, n_existing) in zone_pools
            and len(zone_pools[(bg_type, n_existing)]) > 0
        ]
        if not options:
            print(f"  [skip] {kind} — no compatible zone pools"); continue

        (output_dir / kind).mkdir(parents=True, exist_ok=True)
        used_options = Counter()

        for i in range(n):
            n_existing, to_add = rng.choice(options)
            used_options[(n_existing, to_add)] += 1

            bg_path, existing_cards = rng.choice(zone_pools[(bg_type, n_existing)])
            bg_cv  = cv2.imread(str(bg_path))
            if bg_cv is None: continue
            bg_pil = Image.fromarray(cv2.cvtColor(bg_cv, cv2.COLOR_BGR2RGB))
            bW, bH = bg_pil.size

            added = picker.pick(to_add, avoid=existing_cards)
            if len(added) < to_add: continue

            composite = bg_pil
            placed    = []                  # bounding boxes for added cards only
            for name in added:
                card = _persp_warp(cache[name], persp_strength, rng)
                card = _color_jitter(card, rng,
                                      brightness_range=brightness_range,
                                      contrast_range=contrast_range,
                                      saturation_range=saturation_range)
                angle  = rng.uniform(-max_angle, max_angle) if max_angle else 0
                cW, cH = _rotated_size(CARD_W, CARD_H, angle)
                px, py, box = _find_pos(bW, bH, cW, cH, placed,
                                         max_overlap, max_tries, rng)
                placed.append(box)
                composite = _paste(composite, card, px, py, angle)

            img_id    = f"{i:05d}"
            composite.save(str(output_dir / kind / f"{img_id}.png"))

            all_cards = list(existing_cards) + added
            cards_str = ";".join(all_cards) if all_cards else "EMPTY"
            rows.append({
                "image_id":       f"{kind}/{img_id}",
                "center_card":    "EMPTY",
                "active_player":  "p1",
                "player_1_cards": cards_str,
                "player_2_cards": "EMPTY",
                "player_3_cards": "EMPTY",
                "player_4_cards": "EMPTY",
            })

        breakdown = ", ".join(f"({e}+{a}):{c}" for (e,a), c in sorted(used_options.items()))
        print(f"  {kind}: {n} images  [{breakdown}]")

    csv_path = output_dir / "synthetic.csv"
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(csv_path, index=False)

    print(f"\nWrote {len(rows)} rows → {csv_path}")
    print(f"Card use counts — min: {min(picker.use.values())}  "
          f"max: {max(picker.use.values())}  "
          f"mean: {sum(picker.use.values())/len(picker.use):.1f}")


# ── Load ──────────────────────────────────────────────────────────────────────

def load_synthetic_samples(synthetic_dir, class_to_idx, num_classes, size=None):
    """Read synthetic.csv → (img_path, kind_tag, multi_hot, weight). size = subsample."""
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"
    if not csv_path.exists():
        print(f"[warn] {csv_path} not found"); return []

    df = pd.read_csv(csv_path)
    if size is not None and size < len(df):
        df = df.sample(size, random_state=42).reset_index(drop=True)

    card_freq = Counter()
    raw       = []
    for _, row in df.iterrows():
        img_id   = str(row["image_id"])
        kind_tag = img_id.split("/")[0]
        img_path = synthetic_dir / f"{img_id}.png"
        if not img_path.exists(): continue
        cards = _parse(row["player_1_cards"])
        raw.append((img_path, kind_tag, cards))
        for c in cards: card_freq[c] += 1

    samples = []
    for img_path, kind_tag, cards in raw:
        mh = torch.zeros(num_classes, dtype=torch.float32)
        for c in cards:
            if c in class_to_idx: mh[class_to_idx[c]] = 1.0
        w = 1.0 / min((card_freq[c] for c in cards if c in class_to_idx), default=1) \
            if cards else 1.0
        samples.append((img_path, kind_tag, mh, w))

    print(f"Loaded {len(samples)} synthetic samples")
    return samples


# ── Distributions ─────────────────────────────────────────────────────────────

def plot_distributions(real_samples, synthetic_samples, card_classes):
    """Histograms of zone kinds and card frequencies for real vs synthetic."""
    def kind_counts(samples):
        c = Counter()
        for _, kind, _, _ in samples:
            c[kind.replace("_NOISE", "")] += 1
        return c

    def card_counts(samples):
        c = Counter()
        for _, _, label, _ in samples:
            for i, v in enumerate(label):
                if v > 0: c[card_classes[i]] += 1
        return c

    kinds = ["EMPTY", "SINGLE", "DOUBLE", "TRIPLE", "QUAD"]
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))

    for ax, samples, title in [
        (axes[0,0], real_samples,      "Real — zone kinds"),
        (axes[0,1], synthetic_samples, "Synthetic — zone kinds"),
    ]:
        kc = kind_counts(samples)
        bars = ax.bar(kinds, [kc.get(k, 0) for k in kinds],
                      color=["grey","steelblue","orange","green","red"])
        ax.bar_label(bars); ax.set_title(title); ax.set_ylabel("count")

    for ax, samples, title in [
        (axes[1,0], real_samples,      "Real — card frequency"),
        (axes[1,1], synthetic_samples, "Synthetic — card frequency"),
    ]:
        cc = card_counts(samples)
        vals = [cc.get(c, 0) for c in card_classes]
        ax.bar(range(len(card_classes)), vals)
        ax.set_xticks(range(len(card_classes)))
        ax.set_xticklabels(card_classes, rotation=90, fontsize=6)
        ax.set_title(title); ax.set_ylabel("occurrences")

    plt.tight_layout(); plt.show()


# ── Preview ───────────────────────────────────────────────────────────────────

def synthetic_preview(synthetic_dir, n=6):
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"
    if not csv_path.exists():
        print("[warn] synthetic.csv not found"); return

    df = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))), random_state=0)
    fig, axes = plt.subplots(1, len(df), figsize=(4*len(df), 4))
    if len(df) == 1: axes = [axes]

    for ax, (_, row) in zip(axes, df.iterrows()):
        img_p = synthetic_dir / f"{row['image_id']}.png"
        if img_p.exists(): ax.imshow(Image.open(img_p).convert("RGB"))
        ax.set_title(f"{row['image_id'].split('/')[0]}\n{row['player_1_cards']}", fontsize=8)
        ax.axis("off")

    plt.suptitle("Synthetic samples"); plt.tight_layout(); plt.show()