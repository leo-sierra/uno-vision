import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────

COLOR_RANGES = {
    "r": [((0, 160, 230), (5, 255, 255)),
          ((175, 175, 210), (180, 255, 255))],
    "b": [((95, 80, 80), (120, 255, 255))],
    "g": [((45, 80, 140), (70, 255, 255))],
    "y": [((20, 135, 220), (30, 255, 255))],
}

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

COLORS = list(COLOR_RANGES.keys())   # ["r", "b", "g", "y"]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _hsv_mask(bgr_crop, color):
    """Return binary mask for one colour on a BGR crop."""
    hsv  = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _combined_mask(bgr_crop):
    """Union of all colour masks – useful for visualisation."""
    out = np.zeros(bgr_crop.shape[:2], dtype=np.uint8)
    for c in COLORS:
        out = cv2.bitwise_or(out, _hsv_mask(bgr_crop, c))
    return out


def _parse_labels(cell):
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    return [] if s in ("", "EMPTY") else [t.strip() for t in s.split(";") if t.strip()]


# ── Core: crop_image ──────────────────────────────────────────────────────────

def crop_image(img_path):
    """
    Crop a single game frame into 5 zones × 4 colour binary masks = 20 masks.

    Returns
    -------
    dict  {"{color}_{zone}": np.ndarray (H, W) uint8 binary mask}
          e.g. "g_player1", "y_center", …
    Returns {} if the image cannot be read.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return {}
    H, W = img.shape[:2]

    masks = {}
    for zone, (x, y, w, h) in ZONES.items():
        crop = img[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
        if crop.size == 0:
            continue
        if zone in ROTATE:
            crop = cv2.rotate(crop, ROTATE[zone])
        for color in COLORS:
            masks[f"{color}_{zone}"] = _hsv_mask(crop, color)

    return masks


# ── generate_data ─────────────────────────────────────────────────────────────

def generate_data(train_folder, out_folder, train_csv_path):
    """
    For every training image: crop_image → save each of the 20 binary masks,
    filter labels to the matching colour, write m_labels.csv.

    CSV columns: filename | image_id | color | zone | m_label
    m_label is the card type(s) visible in that colour channel, e.g. "5;draw_2"
    or "EMPTY".  Wilds / draw_4 appear in every colour channel.
    """
    train_folder = Path(train_folder)
    out_folder   = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_csv_path)

    zone_col = {
        "center":  "center_card",
        "player1": "player_1_cards",
        "player2": "player_2_cards",
        "player3": "player_3_cards",
        "player4": "player_4_cards",
    }

    records = []
    for _, row in df.iterrows():
        iid      = str(row["image_id"])
        img_path = train_folder / f"{iid}.jpg"
        if not img_path.exists():
            continue

        masks = crop_image(img_path)

        for zone, col in zone_col.items():
            cards = _parse_labels(row[col])

            for color in COLORS:
                key = f"{color}_{zone}"
                if key not in masks:
                    continue

                fname = f"{iid}_{key}.png"
                cv2.imwrite(str(out_folder / fname), masks[key])

                # Keep only labels that belong to this colour channel
                # (coloured cards: "r_5" → "5") plus wilds (all channels)
                color_labels = []
                for card in cards:
                    if card.startswith(f"{color}_"):
                        color_labels.append(card.split("_", 1)[1])
                    elif card in ("wild", "draw_4"):
                        color_labels.append(card)

                records.append({
                    "filename": fname,
                    "image_id": iid,
                    "color":    color,
                    "zone":     zone,
                    "m_label":  ";".join(color_labels) if color_labels else "EMPTY",
                })

    pd.DataFrame(records).to_csv(out_folder / "m_labels.csv", index=False)
    print(f"Generated {len(records)} binary masks → {out_folder}")


# ── Card mask extraction ─────────────────────────────────────────────────────

def extract_card_masks(cards_folder, hsv_cards_dir):
    """
    Extract per‑colour binary masks from isolated card images.

    Parameters
    ----------
    cards_folder  : folder of individual card images (e.g., r_5.png, wild.png).
    hsv_cards_dir : where to save the extracted masks.

    Returns
    -------
    dict  mapping card_name → (color, mask_array)
    """
    cards_folder  = Path(cards_folder)
    hsv_cards_dir = Path(hsv_cards_dir)
    hsv_cards_dir.mkdir(parents=True, exist_ok=True)

    card_masks = {}
    for p in sorted(cards_folder.glob("*.*")):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        name = p.stem  # e.g. "r_5", "wild"

        if name in ("wild", "draw_4"):
            # One mask per colour channel
            for color in COLORS:
                mask = _hsv_mask(img, color)
                cv2.imwrite(str(hsv_cards_dir / f"{name}_{color}.png"), mask)
                card_masks[f"{name}_{color}"] = (color, mask)
        else:
            # Coloured card: only its own colour channel
            parts = name.split("_", 1)
            if len(parts) < 2:
                continue
            color = parts[0]
            if color not in COLOR_RANGES:
                continue
            mask = _hsv_mask(img, color)
            cv2.imwrite(str(hsv_cards_dir / f"{name}.png"), mask)
            card_masks[name] = (color, mask)

    print(f"Extracted {len(card_masks)} card masks → {hsv_cards_dir}")
    return card_masks


# ── Synthetic data generation ─────────────────────────────────────────────────

def generate_synthetic(cards_folder, real_masks_folder, real_df, out_folder,
                       n_per_kind, hsv_cards_dir=None, balance=True):
    """
    Build synthetic binary masks by pasting isolated card masks onto real backgrounds.

    Parameters
    ----------
    cards_folder      : folder of isolated card images.
    real_masks_folder : folder containing real binary masks (from generate_data).
    real_df           : DataFrame loaded from m_labels.csv.
    out_folder        : where synthetic masks + synthetic.csv are written.
    n_per_kind        : dict e.g. {"SINGLE": 1500, "DOUBLE": 800, "TRIPLE": 400}
    hsv_cards_dir     : folder for extracted card masks (default: out_folder/hsv_cards).
    balance           : if True, sample card types inversely proportional to real
                        dataset frequency (balance classes). If False, uniform random.
    """
    cards_folder      = Path(cards_folder)
    real_masks_folder = Path(real_masks_folder)
    out_folder        = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)

    TARGET = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}

    # 1. Extract card masks
    if hsv_cards_dir is None:
        hsv_cards_dir = out_folder / "hsv_cards"
    card_masks = extract_card_masks(cards_folder, hsv_cards_dir)

    if not card_masks:
        print("[Warning] No card masks found – aborting.")
        return

    # 2. Build background pools: count → [(path, [existing_type_labels])]
    bg_pools = {0: [], 1: [], 2: []}
    for _, row in real_df.iterrows():
        lbl      = str(row["m_label"])
        existing = [] if lbl == "EMPTY" else lbl.split(";")
        c        = len(existing)
        if c in bg_pools:
            bg_pools[c].append((real_masks_folder / row["filename"], existing))

    for k in bg_pools:
        if not bg_pools[k]:
            print(f"[Warning] Pool for {k}-card backgrounds empty – using black fallback.")
            bg_pools[k].append((None, []))

    # 3. Determine sampling weights for balancing
    if balance:
        # Count occurrences of each type in the real labels
        type_counts = Counter()
        for _, row in real_df.iterrows():
            lbl = str(row["m_label"])
            if lbl != "EMPTY":
                for t in lbl.split(";"):
                    type_counts[t] += 1
        # Inverse frequency: weight = 1/(count + 1) so rare types are preferred
        max_count = max(type_counts.values()) if type_counts else 1
        weights = {t: (max_count / (type_counts[t] + 1)) for t in type_counts}
        total_w = sum(weights.values())
        prob_dist = {t: w/total_w for t, w in weights.items()}
        card_names = list(card_masks.keys())
        # Build list of full card names with probabilities
        # We'll sample based on the base name (without colour suffix for wilds)
        def _base_name(cn):
            return cn.rsplit("_", 1)[0]  # "r_5" → "r", "wild_r" → "wild"
        # But for balancing we need to map type to card mask keys.
        # type: e.g., "5", "reverse", "wild". We'll map from card_masks keys
        type_to_keys = {}
        for cname in card_masks:
            t = cname.split("_", 1)[1] if "_" in cname else cname  # "r_5" → "5"
            type_to_keys.setdefault(t, []).append(cname)
        # Create sampling list with weights
        sample_keys = []
        sample_weights = []
        for t, key_list in type_to_keys.items():
            w = prob_dist.get(t, 1.0 / len(type_to_keys))  # fallback uniform
            sample_keys.extend(key_list)
            sample_weights.extend([w] * len(key_list))
        # Normalise weights
        total = sum(sample_weights)
        sample_weights = [sw/total for sw in sample_weights]
    else:
        sample_keys = list(card_masks.keys())
        sample_weights = None  # uniform

    # 4. Generate samples
    records     = []
    card_counts = Counter()
    kind_counts = Counter()
    card_list   = list(card_masks.items())

    for kind, n in n_per_kind.items():
        target_count = TARGET.get(kind.upper(), 1)
        source_count = target_count - 1  # background must have this many existing cards

        kind_counts[kind] += n

        for i in range(n):
            bg_path, existing = random.choice(bg_pools[source_count])

            if bg_path and Path(bg_path).exists():
                bg = cv2.imread(str(bg_path), cv2.IMREAD_GRAYSCALE)
            else:
                bg = np.zeros((888, 2000), dtype=np.uint8)
            bg = bg.copy()

            chosen = existing.copy()

            # Choose card with balancing
            if balance and sample_weights is not None:
                c_name = random.choices(sample_keys, weights=sample_weights, k=1)[0]
                c_color, c_mask = card_masks[c_name]
            else:
                c_name, (c_color, c_mask) = random.choice(card_list)

            cH, cW = c_mask.shape
            px = random.randint(0, max(0, bg.shape[1] - cW))
            py = random.randint(0, max(0, bg.shape[0] - cH))
            roi = bg[py:py + cH, px:px + cW]
            roi[c_mask > 0] = 255

            # Determine added label
            if c_name.startswith("wild") or c_name.startswith("draw_4"):
                added_label = c_name.rsplit("_", 1)[0]  # "wild" or "draw_4"
            else:
                parts = c_name.split("_", 1)
                added_label = parts[1]  # e.g., "5"

            chosen.append(added_label)
            card_counts[added_label] += 1

            fname = f"synth_{kind}_{i}.png"
            cv2.imwrite(str(out_folder / fname), bg)
            records.append({"filename": fname, "m_label": ";".join(chosen)})

    # 5. Save metadata
    pd.DataFrame(records).to_csv(out_folder / "synthetic.csv", index=False)
    print(f"Generated {sum(n_per_kind.values())} synthetic masks → {out_folder}")

    # 6. Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(card_counts.keys(), card_counts.values())
    axes[0].set_title("Added‑card type distribution")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(kind_counts.keys(), kind_counts.values())
    axes[1].set_title("Layout kind distribution")
    plt.tight_layout()
    plt.show()


# ── Preview helpers ───────────────────────────────────────────────────────────

def preview_data(csv_path, img_dir, n=4):
    """Show n random binary masks from the real dataset with their labels."""
    df      = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))))
    img_dir = Path(img_dir)
    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    if len(df) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, df.iterrows()):
        img = cv2.imread(str(img_dir / row["filename"]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{row.get('color','?')}_{row.get('zone','?')}\n{row['m_label']}", fontsize=8)
        ax.axis("off")
    plt.suptitle("Real binary masks")
    plt.tight_layout()
    plt.show()


def preview_synthetic(csv_path, img_dir, n=4):
    """Show n random synthetic masks with their labels."""
    df      = pd.read_csv(csv_path).sample(min(n, len(pd.read_csv(csv_path))))
    img_dir = Path(img_dir)
    fig, axes = plt.subplots(1, len(df), figsize=(4 * len(df), 4))
    if len(df) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, df.iterrows()):
        img = cv2.imread(str(img_dir / row["filename"]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(row["m_label"], fontsize=8)
        ax.axis("off")
    plt.suptitle("Synthetic binary masks")
    plt.tight_layout()
    plt.show()