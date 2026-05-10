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


def extract_card_masks(cards_folder, hsv_cards_dir):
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
            color = name.split("_")[0]
            if color not in COLOR_RANGES:
                continue
            mask = _hsv_mask(img, color)
            cv2.imwrite(str(hsv_cards_dir / f"{name}.png"), mask)
            card_masks[name] = (color, mask)

    print(f"Extracted {len(card_masks)} card masks → {hsv_cards_dir}")
    return card_masks

# ── generate_synthetic ────────────────────────────────────────────────────────

def generate_synthetic(cards_folder, real_masks_folder, real_df, out_folder, n_per_kind, hsv_cards_dir=None):
    """
    Build synthetic binary masks by pasting isolated card masks onto real backgrounds.

    Kinds map to target card counts:
        SINGLE → 1 card   (background from EMPTY pool)
        DOUBLE → 2 cards  (background from SINGLE pool)
        TRIPLE → 3 cards  (background from DOUBLE pool)

    Parameters
    ----------
    cards_folder      : folder of isolated card images (one card per image,
                        stem = card name, e.g. "r_5.png", "wild.png")
    real_masks_folder : folder produced by generate_data
    real_df           : m_labels.csv loaded as a DataFrame
    out_folder        : where synthetic masks + synthetic.csv are written
    n_per_kind        : dict e.g. {"SINGLE": 1500, "DOUBLE": 800, "TRIPLE": 400}
    """
    cards_folder      = Path(cards_folder)
    real_masks_folder = Path(real_masks_folder)
    out_folder        = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)

    TARGET = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}

    # 1. Build isolated card masks from the cards folder
    #    card_masks: {card_name: (color_str, binary_mask)}
    #    For coloured cards the mask is colour-specific; for wilds it's the union.
    card_masks = {}   # card_name → (color, np.ndarray)
    card_masks = extract_card_masks(cards_folder, hsv_cards_dir/"hsv_cards")

    if not card_masks:
        print("[Warning] No card masks found in cards_folder – aborting synthetic generation.")
        return

    # 2. Build background pools: count → [(path, [existing_type_labels])]
    bg_pools = {0: [], 1: [], 2: []}
    for _, row in real_df.iterrows():
        lbl            = str(row["m_label"])
        existing       = [] if lbl == "EMPTY" else lbl.split(";")
        c              = len(existing)
        if c in bg_pools:
            bg_pools[c].append((real_masks_folder / row["filename"], existing))

    for k in bg_pools:
        if not bg_pools[k]:
            print(f"[Warning] Pool for {k}-card backgrounds is empty – using black fallback.")
            bg_pools[k].append((None, []))

    # 3. Generate
    records     = []
    card_counts = Counter()
    kind_counts = Counter()
    card_list   = list(card_masks.items())

    for kind, n in n_per_kind.items():
        target_count = TARGET.get(kind.upper(), 1)
        source_count = target_count - 1

        kind_counts[kind] += n

        for i in range(n):
            bg_path, existing = random.choice(bg_pools[source_count])

            if bg_path and Path(bg_path).exists():
                bg = cv2.imread(str(bg_path), cv2.IMREAD_GRAYSCALE)
            else:
                bg = np.zeros((888, 2000), dtype=np.uint8)
            bg = bg.copy()

            chosen = existing.copy()

            # Add exactly one card
            c_name, (c_color, c_mask) = random.choice(card_list)
            cH, cW = c_mask.shape
            px = random.randint(0, max(0, bg.shape[1] - cW))
            py = random.randint(0, max(0, bg.shape[0] - cH))
            roi = bg[py:py + cH, px:px + cW]
            roi[c_mask > 0] = 255


            base = c_name.rsplit("_", 1)[0]

            if base in ("wild", "draw_4"):
                added_label = base
            else:
                added_label = c_name.split("_", 1)[1]

            chosen.append(added_label)
            card_counts[added_label] += 1

            fname = f"synth_{kind}_{i}.png"
            cv2.imwrite(str(out_folder / fname), bg)
            records.append({"filename": fname, "m_label": ";".join(chosen)})

    pd.DataFrame(records).to_csv(out_folder / "synthetic.csv", index=False)
    print(f"Generated {sum(n_per_kind.values())} synthetic masks → {out_folder}")

    # 4. Distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(card_counts.keys(), card_counts.values())
    axes[0].set_title("Added-card type distribution")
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
