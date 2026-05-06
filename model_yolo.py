import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ── Transforms ────────────────────────────────────────────────────────────────

TFMS_SMALL = transforms.Compose([       # pretrain on single card crops
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

TFMS_LARGE = transforms.Compose([       # main training & inference on zone crops
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])


# ── IoU & NMS ─────────────────────────────────────────────────────────────────

def compute_iou(box1, box2):
    """Both (cx, cy, w, h) normalized to image. Supports arbitrary batch dims."""
    b1x1 = box1[..., 0] - box1[..., 2] / 2
    b1y1 = box1[..., 1] - box1[..., 3] / 2
    b1x2 = box1[..., 0] + box1[..., 2] / 2
    b1y2 = box1[..., 1] + box1[..., 3] / 2

    b2x1 = box2[..., 0] - box2[..., 2] / 2
    b2y1 = box2[..., 1] - box2[..., 3] / 2
    b2x2 = box2[..., 0] + box2[..., 2] / 2
    b2y2 = box2[..., 1] + box2[..., 3] / 2

    inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * \
            (torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)).clamp(0)
    union = box1[..., 2]*box1[..., 3] + box2[..., 2]*box2[..., 3] - inter + 1e-6
    return inter / union


def nms(boxes, scores, iou_thr=0.5):
    """boxes: (N,4) x1y1x2y2, scores: (N,). Returns kept indices."""
    if boxes.numel() == 0: return []
    idx = scores.argsort(descending=True)
    keep = []
    while idx.numel() > 0:
        i = idx[0]; keep.append(i.item())
        if idx.numel() == 1: break
        rest = boxes[idx[1:]]
        cur  = boxes[i:i+1].expand_as(rest)
        ix1  = torch.max(cur[:, 0], rest[:, 0])
        iy1  = torch.max(cur[:, 1], rest[:, 1])
        ix2  = torch.min(cur[:, 2], rest[:, 2])
        iy2  = torch.min(cur[:, 3], rest[:, 3])
        inter = (ix2-ix1).clamp(0) * (iy2-iy1).clamp(0)
        a1 = (cur[:,2]-cur[:,0])*(cur[:,3]-cur[:,1])
        a2 = (rest[:,2]-rest[:,0])*(rest[:,3]-rest[:,1])
        iou = inter / (a1 + a2 - inter + 1e-6)
        idx = idx[1:][iou < iou_thr]
    return keep


# ── Dataset ───────────────────────────────────────────────────────────────────

class YOLODataset(Dataset):
    """
    Generic YOLO dataset. samples = list of (img_path, label_path).
    Label file format: one line per object: class_id cx cy w h  (normalized 0-1)
    tfms: transform to apply to images
    """
    def __init__(self, samples, S, C, tfms):
        self.samples = samples
        self.S = S; self.C = C; self.tfms = tfms

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        img_path, lbl_path = self.samples[i]
        img    = self.tfms(Image.open(img_path).convert("RGB"))
        target = torch.zeros(self.S, self.S, 5 + self.C)

        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5: continue
                cls_id         = int(parts[0])
                cx, cy, w, h   = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

                col = min(int(cx * self.S), self.S - 1)
                row = min(int(cy * self.S), self.S - 1)

                if target[row, col, 4] == 1: continue   # cell already taken

                target[row, col, 0] = cx * self.S - col  # x offset within cell
                target[row, col, 1] = cy * self.S - row  # y offset within cell
                target[row, col, 2] = w
                target[row, col, 3] = h
                target[row, col, 4] = 1                  # objectness
                if cls_id < self.C:
                    target[row, col, 5 + cls_id] = 1

        return img, target


def build_zone_samples(crops_dir):
    """Collect (img_path, label_path) for all 5 zone crops."""
    labels_root = crops_dir / "labels"
    samples = []
    for zone in ["center", "player1", "player2", "player3", "player4"]:
        img_dir = crops_dir / zone
        lbl_dir = labels_root / zone
        if not img_dir.exists() or not lbl_dir.exists(): continue
        for img_p in sorted(img_dir.glob("*.png")):
            lbl_p = lbl_dir / img_p.with_suffix(".txt").name
            if lbl_p.exists():
                samples.append((img_p, lbl_p))
    return samples


def build_card_samples(crops_dir):
    """Collect (img_path, label_path) for single-card pretrain crops."""
    cards_dir  = crops_dir / "cards"
    labels_dir = cards_dir / "labels"
    return [
        (img_p, labels_dir / img_p.with_suffix(".txt").name)
        for img_p in sorted(cards_dir.glob("*.png"))
        if (labels_dir / img_p.with_suffix(".txt").name).exists()
    ]


# ── Model ─────────────────────────────────────────────────────────────────────

class TinyYOLO(nn.Module):
    """
    YOLOv1-style detector trained from scratch.
    Output: (N, S, S, B*5 + C)
      Each cell predicts B boxes of (x_off, y_off, w, h, conf) + C class probs.
      x_off, y_off: offset relative to cell (0-1).
      w, h: relative to full image (0-1).
    """
    def __init__(self, num_classes, S=7, B=2):
        super().__init__()
        self.S = S; self.B = B; self.C = num_classes

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.1, inplace=True),
            )

        self.backbone = nn.Sequential(
            block(3,   32),  nn.MaxPool2d(2),    # /2
            block(32,  64),  nn.MaxPool2d(2),    # /4
            block(64,  128), nn.MaxPool2d(2),    # /8
            block(128, 256), nn.MaxPool2d(2),    # /16
            block(256, 512), nn.MaxPool2d(2),    # /32
            block(512, 1024),
            nn.AdaptiveAvgPool2d(S),             # → (S, S) regardless of input size
        )

        # TODO: feel free to replace / extend the head
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * S * S, 4096),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, S * S * (B * 5 + num_classes)),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x.reshape(-1, self.S, self.S, self.B * 5 + self.C)


# ── Loss ──────────────────────────────────────────────────────────────────────

class YOLOLoss(nn.Module):
    """YOLOv1 loss: coord + confidence + class, all MSE."""
    def __init__(self, S=7, B=2, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.S = S; self.B = B
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj

    def forward(self, pred, target):
        N, S = pred.shape[0], self.S
        B, C_dim = self.B, pred.shape[-1] - self.B * 5

        # split
        pred_boxes = pred[..., :B*5].reshape(N, S, S, B, 5)  # (N,S,S,B,5)
        pred_cls   = pred[..., B*5:]                          # (N,S,S,C)

        tgt_xywh = target[..., :4]   # (N,S,S,4)
        tgt_obj  = target[..., 4]    # (N,S,S)
        tgt_cls  = target[..., 5:]   # (N,S,S,C)

        obj   = tgt_obj                            # (N,S,S)
        noobj = 1 - obj

        # Cell grids for converting offsets → image coords
        grid_j = torch.arange(S, device=pred.device).float().view(1,1,S).expand(N,S,S)
        grid_i = torch.arange(S, device=pred.device).float().view(1,S,1).expand(N,S,S)

        def cell_to_img(box_xywh):
            """box_xywh: (N,S,S,4) with x_off, y_off, w_img, h_img"""
            return torch.stack([
                (grid_j + box_xywh[..., 0]) / S,
                (grid_i + box_xywh[..., 1]) / S,
                box_xywh[..., 2],
                box_xywh[..., 3],
            ], dim=-1)

        tgt_img = cell_to_img(tgt_xywh)           # (N,S,S,4) image-relative

        # IoU of each predicted box vs target
        ious = []
        for b in range(B):
            pred_img = cell_to_img(pred_boxes[..., b, :4])
            ious.append(compute_iou(pred_img, tgt_img))
        ious = torch.stack(ious, dim=-1)           # (N,S,S,B)

        best_iou, best_b = ious.max(dim=-1)        # (N,S,S)

        # Responsible box mask
        resp = torch.zeros(N, S, S, B, device=pred.device)
        resp.scatter_(-1, best_b.unsqueeze(-1), 1) # (N,S,S,B)

        obj_b   = obj.unsqueeze(-1).expand_as(resp)   # (N,S,S,B)
        noobj_b = noobj.unsqueeze(-1).expand_as(resp)

        # Expand target for B boxes
        tgt_xy_b = tgt_xywh[..., :2].unsqueeze(3).expand(-1,-1,-1,B,-1)
        tgt_wh_b = tgt_xywh[..., 2:].unsqueeze(3).expand(-1,-1,-1,B,-1)

        coord_mask = (resp * obj_b).unsqueeze(-1)     # (N,S,S,B,1)

        # 1. Coordinate loss (x,y + sqrt(w,h)) for responsible box
        loss_xy = (coord_mask * (pred_boxes[..., :2] - tgt_xy_b) ** 2).sum()
        pred_wh = pred_boxes[..., 2:4].clamp(min=1e-6)
        tgt_wh  = tgt_wh_b.clamp(min=1e-6)
        loss_wh = (coord_mask * (pred_wh.sqrt() - tgt_wh.sqrt()) ** 2).sum()
        coord_loss = self.lambda_coord * (loss_xy + loss_wh) / N

        # 2. Confidence loss
        pred_conf = pred_boxes[..., 4]              # (N,S,S,B)
        iou_resp  = (ious * resp).sum(-1, keepdim=True).expand_as(resp)
        conf_obj  = (resp * obj_b * (pred_conf - iou_resp) ** 2).sum() / N
        conf_noobj = self.lambda_noobj * (noobj_b * pred_conf ** 2).sum() / N
        # Non-responsible boxes where obj exists also pushed to 0
        conf_notresp = self.lambda_noobj * ((1-resp) * obj_b * pred_conf ** 2).sum() / N

        # 3. Class loss where object exists
        cls_loss = (obj.unsqueeze(-1) * (pred_cls - tgt_cls) ** 2).sum() / N

        return coord_loss + conf_obj + conf_noobj + conf_notresp + cls_loss


# ── Training ──────────────────────────────────────────────────────────────────

def _run_epoch(model, loader, loss_fn, device, opt=None):
    training = opt is not None
    model.train() if training else model.eval()
    total_loss = n = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            pred = model(imgs)
            loss = loss_fn(pred, targets)
            if training:
                opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)
    return total_loss / max(1, n)


def pretrain(crops_dir, card_classes, device, seed=42,
             epochs=30, batch_size=16, lr=1e-3, S=7, B=2,
             save_path="card_net_pretrained.pt"):
    """Train TinyYOLO on single-card crops (1 object per image, bbox = full image)."""
    samples = build_card_samples(Path(crops_dir))
    if not samples:
        print("[warn] no card samples — run crop_cards + augment_cards first."); return

    random.Random(seed).shuffle(samples)
    split    = int(0.85 * len(samples))
    C        = len(card_classes)
    train_dl = DataLoader(YOLODataset(samples[:split], S, C, TFMS_SMALL),
                          batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(YOLODataset(samples[split:], S, C, TFMS_SMALL),
                          batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"Pretrain — train: {split}  val: {len(samples)-split}")

    model    = TinyYOLO(C, S, B).to(device)
    loss_fn  = YOLOLoss(S, B)
    opt      = torch.optim.Adam(model.parameters(), lr=lr)
    sched    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best     = float("inf")

    for ep in range(1, epochs + 1):
        tr_loss  = _run_epoch(model, train_dl, loss_fn, device, opt)
        val_loss = _run_epoch(model, val_dl,   loss_fn, device)
        sched.step()
        print(f"ep {ep:02d} | train_loss {tr_loss:.4f} | val_loss {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "S": S, "B": B}, save_path)

    print(f"Best val loss {best:.4f} → {save_path}")
    return model


def train_and_save(crops_dir, card_classes, device, seed=42,
                   epochs=50, batch_size=16, lr=1e-4, S=7, B=2,
                   pretrained_path=None,
                   save_path="card_net.pt"):
    """Fine-tune on game zone crops (all 5 zones mixed)."""
    samples = build_zone_samples(Path(crops_dir))
    if not samples:
        print("[warn] no zone samples — run crop_data + generate_zone_labels first."); return

    random.Random(seed).shuffle(samples)
    split    = int(0.6 * len(samples))
    C        = len(card_classes)
    train_dl = DataLoader(YOLODataset(samples[:split], S, C, TFMS_LARGE),
                          batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(YOLODataset(samples[split:], S, C, TFMS_LARGE),
                          batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"Train: {split}  Val: {len(samples)-split}")

    model   = TinyYOLO(C, S, B).to(device)
    if pretrained_path:
        ckpt = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded pretrained weights from {pretrained_path}")

    loss_fn = YOLOLoss(S, B)
    opt     = torch.optim.Adam(model.parameters(), lr=lr)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best    = float("inf")

    for ep in range(1, epochs + 1):
        tr_loss  = _run_epoch(model, train_dl, loss_fn, device, opt)
        val_loss = _run_epoch(model, val_dl,   loss_fn, device)
        sched.step()
        print(f"ep {ep:02d} | train_loss {tr_loss:.4f} | val_loss {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "classes": card_classes,
                        "S": S, "B": B}, save_path)

    print(f"Best val loss {best:.4f} → {save_path}")
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def decode_predictions(pred, classes, S, B, conf_thr=0.4, iou_thr=0.5):
    """
    pred: (S, S, B*5+C) single-image YOLO output.
    Returns list of (class_name, confidence, (x1,y1,x2,y2)) normalized.
    """
    C = len(classes)
    all_boxes, all_scores, all_cls = [], [], []

    for i in range(S):
        for j in range(S):
            for b in range(B):
                box  = pred[i, j, b*5:(b+1)*5]
                x_off, y_off, w, h, conf = box.tolist()
                cx = (j + x_off) / S
                cy = (i + y_off) / S
                cls_probs = pred[i, j, B*5:]
                score, cls_idx = (conf * cls_probs).max(0)
                if score.item() < conf_thr: continue
                all_boxes.append([max(0,cx-w/2), max(0,cy-h/2),
                                   min(1,cx+w/2), min(1,cy+h/2)])
                all_scores.append(score.item())
                all_cls.append(cls_idx.item())

    if not all_boxes: return []

    boxes_t  = torch.tensor(all_boxes)
    scores_t = torch.tensor(all_scores)
    cls_t    = torch.tensor(all_cls)

    results = []
    for cls_id in cls_t.unique():
        mask     = cls_t == cls_id
        keep_idx = nms(boxes_t[mask], scores_t[mask], iou_thr)
        for k in keep_idx:
            m_idx = mask.nonzero(as_tuple=True)[0][k]
            results.append((classes[cls_id.item()],
                             scores_t[m_idx].item(),
                             tuple(boxes_t[m_idx].tolist())))

    return sorted(results, key=lambda x: -x[1])


def predict(image_id, crops_dir, zones, device,
            checkpoint="card_net.pt", conf_thr=0.4, iou_thr=0.5):
    ckpt    = torch.load(checkpoint, map_location=device)
    classes = ckpt["classes"]
    S, B    = ckpt["S"], ckpt["B"]
    model   = TinyYOLO(len(classes), S, B).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"Image: {image_id}", fontsize=12)

    for ax, zone in zip(axes, zones):
        crop_path = Path(crops_dir) / zone / f"{image_id}.png"
        if not crop_path.exists():
            ax.set_title(f"{zone}\n[no crop]"); ax.axis("off"); continue

        img_pil = Image.open(crop_path).convert("RGB")
        img_t   = TFMS_LARGE(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_t)[0]  # (S,S,B*5+C)

        detections = decode_predictions(pred, classes, S, B, conf_thr, iou_thr)

        # draw boxes on original image
        vis = np.array(img_pil)
        H, W = vis.shape[:2]
        for cls_name, conf, (x1,y1,x2,y2) in detections:
            cv2.rectangle(vis,
                          (int(x1*W), int(y1*H)),
                          (int(x2*W), int(y2*H)), (0,255,0), 2)
            cv2.putText(vis, f"{cls_name} {conf:.2f}",
                        (int(x1*W), max(0, int(y1*H)-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        ax.imshow(vis)
        label_txt = "\n".join(f"{c} ({s:.2f})" for c,s,_ in detections) if detections else "EMPTY"
        ax.set_title(f"{zone}\n{label_txt}", fontsize=8)
        ax.axis("off")

    plt.tight_layout(); plt.show()
