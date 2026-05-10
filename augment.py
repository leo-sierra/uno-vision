"""
Synthetic HSV-masked zone generator.

Pipeline:
  1. convert_cards_to_hsv  — take card crops → apply each colour mask
                              → save binary/masked versions to hsv/cards/<color>/
  2. build_zone_pools      — collect empty zone crops as backgrounds
  3. generate_synthetic    — paste HSV-masked cards onto HSV-masked empty zone backgrounds
                              → all images are white-on-black (same domain as real HSV extracts)
  4. load / preview helpers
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


# ── HSV colour ranges (must match crop.py) ────────────────────────────────────

COLOR_RANGES = {
    "r": [((0, 150, 200), (9, 255, 255)),
          ((175, 150, 186), (180, 255, 255))],
    "b": [((82, 35, 162), (103, 255, 255))],
    "g": [((47, 54, 151), (71, 255, 255))],
    "y": [((20, 180, 183), (33, 255, 255))],
}

MORPH_SIZE = 5


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse(cell):
    if pd.isna(cell): return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


def _color_mask(hsv, color):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_SIZE, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, MORPH_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, hk)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vk)
    return mask


# ── 1. Convert card crops to HSV-masked versions ─────────────────────────────

def convert_cards_to_hsv(cards_dir, hsv_cards_dir):
    """
    For each card crop in cards_dir, apply every colour mask and save
    the result (card colours on black bg) to hsv_cards_dir/<color>/<card_name>.png

    A red card will only produce a non-empty image under the 'r' mask.
    Wild/draw_4 will produce images under multiple masks — skip those
    (they need separate handling).
    """
    cards_dir     = Path(cards_dir)
    hsv_cards_dir = Path(hsv_cards_dir)

    card_paths = sorted(
        list(cards_dir.glob("*.png")) +
        list(cards_dir.glob("*.jpg")) +
        list(cards_dir.glob("*.jpeg"))
    )
    if not card_paths:
        print(f"[warn] no card crops in {cards_dir}"); return

    total = 0
    for color in COLOR_RANGES:
        (hsv_cards_dir / color).mkdir(parents=True, exist_ok=True)

    for p in card_paths:
        img_bgr = cv2.imread(str(p))
        if img_bgr is None: continue
        hsv     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        for color in COLOR_RANGES:
            mask    = _color_mask(hsv, color)
            # skip if mask is mostly empty (wrong colour for this card)
            if mask.sum() < 5000: continue
            masked  = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
            out_p   = hsv_cards_dir / color / f"{p.stem}.png"
            cv2.imwrite(str(out_p), cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
            total += 1

    print(f"Converted {total} card×colour images → {hsv_cards_dir}")
    for color in COLOR_RANGES:
        n = len(list((hsv_cards_dir / color).glob("*.png")))
        print(f"  {color}: {n} cards")


# ── 2. Background pools ──────────────────────────────────────────────────────

def build_bg_pools(df, crops_dir, player_cols):
    """Collect EMPTY zone crops as backgrounds. Returns (clean, noisy) path lists."""
    clean, noisy = [], []
    crops_dir = Path(crops_dir)
    for _, row in df.iterrows():
        iid = str(row["image_id"])
        for i, col in enumerate(player_cols, 1):
            if not _parse(row[col]):
                p = crops_dir / f"player{i}" / f"{iid}.png"
                if p.exists():
                    (noisy if iid.startswith("L10009") else clean).append(p)
    print(f"Backgrounds — clean: {len(clean)}  noisy: {len(noisy)}")
    return clean, noisy


# ── Card augmentation (perspective, blur, rotation) ───────────────────────────

def _persp_warp(img_bgr, strength, rng):
    h, w = img_bgr.shape[:2]
    d    = max(1, int(min(w, h) * strength))
    src  = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst  = np.float32([
        [rng.randint(0,d),   rng.randint(0,d)],
        [w-rng.randint(0,d), rng.randint(0,d)],
        [w-rng.randint(0,d), h-rng.randint(0,d)],
        [rng.randint(0,d),   h-rng.randint(0,d)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_bgr, M, (w, h))


def _tiny_blur(img_bgr, rng, max_k=3):
    """Occasional light blur."""
    if rng.random() < 0.3:
        k = rng.choice([1, 3])
        img_bgr = cv2.GaussianBlur(img_bgr, (k, k), 0)
    return img_bgr


# ── Overlap check ─────────────────────────────────────────────────────────────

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


def _paste_masked(bg_bgr, card_bgr, px, py, angle, rng):
    """
    Paste an HSV-masked card (colour on black) onto a masked background.
    Uses the card's non-black pixels as the paste mask.
    """
    # augment card
    card_bgr = _persp_warp(card_bgr, 0.05, rng)
    card_bgr = _tiny_blur(card_bgr, rng)

    # rotation
    if angle != 0:
        pil = Image.fromarray(cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB))
        pil = pil.rotate(angle, expand=True, fillcolor=(0, 0, 0))
        card_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    cH, cW = card_bgr.shape[:2]
    bH, bW = bg_bgr.shape[:2]

    # clamp position
    px = max(-cW//3, min(px, bW - 2*cW//3))
    py = max(-cH//3, min(py, bH - 2*cH//3))

    # compute paste region (handle negative px/py)
    sx = max(0, -px); sy = max(0, -py)
    dx = max(0, px);  dy = max(0, py)
    ew = min(cW - sx, bW - dx)
    eh = min(cH - sy, bH - dy)
    if ew <= 0 or eh <= 0: return bg_bgr

    card_region = card_bgr[sy:sy+eh, sx:sx+ew]
    # mask = any non-black pixel in the card
    gray = cv2.cvtColor(card_region, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    result = bg_bgr.copy()
    roi    = result[dy:dy+eh, dx:dx+ew]
    # paste card where mask is non-zero
    roi[mask > 0] = card_region[mask > 0]
    result[dy:dy+eh, dx:dx+ew] = roi
    return result


# ── Balanced card picker ──────────────────────────────────────────────────────

class _BalancedPicker:
    def __init__(self, names, rng):
        self.use   = {n: 0 for n in names}
        self.names = list(names)
        self.rng   = rng

    def pick(self, n, avoid=None):
        avoid  = set(avoid or [])
        chosen = []
        for _ in range(n):
            available = [name for name in self.names
                         if name not in avoid and name not in chosen]
            if not available: break
            weights = [1.0 / (self.use[name] + 1) for name in available]
            picked  = self.rng.choices(available, weights=weights, k=1)[0]
            self.use[picked] += 1
            chosen.append(picked)
        return chosen


# ── 3. Generate synthetic HSV-masked zones ────────────────────────────────────

CSV_COLUMNS = [
    "image_id", "center_card", "active_player",
    "player_1_cards", "player_2_cards", "player_3_cards", "player_4_cards",
]


def generate_synthetic(hsv_cards_dir, output_dir,
                        clean_bg_paths=None, noisy_bg_paths=None,
                        n_per_kind=None,
                        max_angle=8,
                        max_overlap=0.8,
                        max_tries=30,
                        seed=42):
    """
    Generate synthetic HSV-masked zone images.

    For each colour: load HSV-masked card crops → paste onto HSV-masked
    empty zone backgrounds. Everything stays in the masked domain
    (card colours on black) — same distribution as real HSV extracts.

    Generates per colour × per count combination.
    Output:  output_dir/<kind>/<color>/<id>.png  +  output_dir/synthetic.csv
    """
    if n_per_kind is None:
        n_per_kind = {
            "SINGLE": 600, "SINGLE_NOISE": 400,
            "DOUBLE": 300, "DOUBLE_NOISE": 200,
            "TRIPLE": 150, "TRIPLE_NOISE": 100,
        }

    clean_bg_paths = list(clean_bg_paths or [])
    noisy_bg_paths = list(noisy_bg_paths or [])
    hsv_cards_dir  = Path(hsv_cards_dir)
    output_dir     = Path(output_dir)

    KIND_SPEC = {
        "SINGLE":       (1, clean_bg_paths),
        "SINGLE_NOISE": (1, noisy_bg_paths),
        "DOUBLE":       (2, clean_bg_paths),
        "DOUBLE_NOISE": (2, noisy_bg_paths),
        "TRIPLE":       (3, clean_bg_paths),
        "TRIPLE_NOISE": (3, noisy_bg_paths),
    }

    rng  = random.Random(seed)
    rows = []

    for color in COLOR_RANGES:
        color_card_dir = hsv_cards_dir / color
        if not color_card_dir.exists(): continue

        # load all HSV-masked card images for this colour
        cache = {}
        for p in sorted(color_card_dir.glob("*.png")):
            img = cv2.imread(str(p))
            if img is not None:
                cache[p.stem] = img
        if not cache:
            print(f"  [skip] {color} — no HSV card crops"); continue

        picker = _BalancedPicker(cache.keys(), rng)

        for kind, (n_cards, bg_pool) in KIND_SPEC.items():
            n = n_per_kind.get(kind, 0)
            if n == 0: continue
            if not bg_pool:
                print(f"  [skip] {color}/{kind} — no backgrounds"); continue

            out_kind = output_dir / kind / color
            out_kind.mkdir(parents=True, exist_ok=True)

            for i in range(n):
                # background: apply same colour mask to empty zone
                bg_path = rng.choice(bg_pool)
                bg_bgr  = cv2.imread(str(bg_path))
                if bg_bgr is None: continue
                bg_hsv  = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
                bg_mask = _color_mask(bg_hsv, color)
                bg_masked = cv2.bitwise_and(bg_bgr, bg_bgr, mask=bg_mask)

                bH, bW = bg_masked.shape[:2]

                chosen  = picker.pick(n_cards)
                placed  = []
                composite = bg_masked.copy()

                for name in chosen:
                    card_bgr = cache[name]
                    cH, cW   = card_bgr.shape[:2]
                    angle    = rng.uniform(-max_angle, max_angle) if max_angle else 0
                    rcW, rcH = _rotated_size(cW, cH, angle)
                    px, py, box = _find_pos(bW, bH, rcW, rcH, placed,
                                             max_overlap, max_tries, rng)
                    placed.append(box)
                    composite = _paste_masked(composite, card_bgr, px, py, angle, rng)

                img_id = f"{i:05d}"
                cv2.imwrite(str(out_kind / f"{img_id}.png"), composite)

                # extract card types from card names (e.g. "r_5" → "5")
                types = []
                for name in chosen:
                    parts = name.split("_", 1)
                    if len(parts) == 2:
                        types.append(parts[1])
                    else:
                        types.append(name)

                cards_str = ";".join(sorted(types)) if types else "EMPTY"
                rows.append({
                    "image_id":       f"{kind}/{color}/{img_id}",
                    "center_card":    "EMPTY",
                    "active_player":  "p1",
                    "player_1_cards": cards_str,
                    "player_2_cards": "EMPTY",
                    "player_3_cards": "EMPTY",
                    "player_4_cards": "EMPTY",
                })

            print(f"  {color}/{kind}: {n} images")

    csv_path = output_dir / "synthetic.csv"
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(csv_path, index=False)

    print(f"\nWrote {len(rows)} rows → {csv_path}")
    if rows:
        print(f"Card balance — min: {min(picker.use.values())}  "
              f"max: {max(picker.use.values())}  "
              f"mean: {sum(picker.use.values())/len(picker.use):.1f}")


# ── 4. Load synthetic samples ─────────────────────────────────────────────────

CARD_TYPES  = ["0","1","2","3","4","5","6","7","8","9",
               "draw_2","reverse","skip", "wild", "draw_4"]
TYPE_TO_IDX = {t: i for i, t in enumerate(CARD_TYPES)}


def load_synthetic_samples(synthetic_dir, num_types=len(CARD_TYPES), size=None):
    """Read synthetic.csv → (img_path, kind_tag, multi_hot, weight)."""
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
        # kind = first part of path: "SINGLE/r/00001" → "SINGLE"
        kind_tag = img_id.split("/")[0]
        img_path = synthetic_dir / f"{img_id}.png"
        if not img_path.exists(): continue
        types = _parse(row["player_1_cards"])
        raw.append((img_path, kind_tag, types))
        for t in types: card_freq[t] += 1

    samples = []
    for img_path, kind_tag, types in raw:
        mh = torch.zeros(num_types, dtype=torch.float32)
        for t in types:
            if t in TYPE_TO_IDX: mh[TYPE_TO_IDX[t]] = 1.0
        w = 1.0 / min((card_freq[t] for t in types if t in TYPE_TO_IDX), default=1) \
            if types else 1.0
        samples.append((img_path, kind_tag, mh, w))

    print(f"Loaded {len(samples)} synthetic samples")
    return samples


# ── 5. Preview ────────────────────────────────────────────────────────────────

def hsv_cards_preview(hsv_cards_dir, n=8):
    """Show n random HSV-masked card crops across all colours."""
    hsv_cards_dir = Path(hsv_cards_dir)
    all_imgs = []
    for color_dir in sorted(hsv_cards_dir.iterdir()):
        if color_dir.is_dir():
            all_imgs.extend(color_dir.glob("*.png"))
    if not all_imgs:
        print("[warn] no HSV card crops"); return

    chosen = random.sample(all_imgs, min(n, len(all_imgs)))
    fig, axes = plt.subplots(1, len(chosen), figsize=(3*len(chosen), 4))
    if len(chosen) == 1: axes = [axes]
    for ax, p in zip(axes, chosen):
        ax.imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{p.parent.name}/{p.stem}", fontsize=7)
        ax.axis("off")
    plt.suptitle("HSV-masked card crops"); plt.tight_layout(); plt.show()


def synthetic_preview(synthetic_dir, n=8):
    """Show n random synthetic HSV-masked zone images."""
    synthetic_dir = Path(synthetic_dir)
    csv_path      = synthetic_dir / "synthetic.csv"
    if not csv_path.exists():
        print("[warn] synthetic.csv not found"); return

    df = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))), random_state=0)
    fig, axes = plt.subplots(1, len(df), figsize=(4*len(df), 4))
    if len(df) == 1: axes = [axes]
    for ax, (_, row) in zip(axes, df.iterrows()):
        img_p = synthetic_dir / f"{row['image_id']}.png"
        if img_p.exists():
            ax.imshow(cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{row['image_id'].split('/')[0]}\n{row['player_1_cards']}", fontsize=7)
        ax.axis("off")
    plt.suptitle("Synthetic HSV-masked zones"); plt.tight_layout(); plt.show()