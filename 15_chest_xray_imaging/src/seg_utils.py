"""3단계(폐 분할)와 4단계에서 같이 쓰는 함수."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm


# ---------------------------------------------------------------- 데이터 짝 맞추기
def find_pairs(root):
    """폴더 안의 흉부 X선 PNG와 폐 마스크 PNG를 이름으로 짝지어 표로 돌려준다.

    - Montgomery(미국): MCUCXR_xxxx_y.png (영상과 마스크 이름이 같음)
    - Shenzhen(중국):   CHNCXR_xxxx_y.png / CHNCXR_xxxx_y_mask.png
    - 파일 이름 끝 숫자 y: 0 = 정상, 1 = 결핵 소견
    """
    root = Path(root)
    imgs, masks = {}, {}
    for p in root.rglob("*.png"):
        stem = p.stem
        in_mask_dir = any("mask" in part.lower() for part in p.parent.parts[len(root.parts):])
        if stem.endswith("_mask") or in_mask_dir:
            masks[re.sub(r"_mask$", "", stem)] = p
        elif "test" not in [s.lower() for s in p.parent.parts[len(root.parts):]]:
            imgs[stem] = p
    rows = []
    for key, ip in imgs.items():
        if key in masks:
            src = "Montgomery" if key.startswith("MCUCXR") else "Shenzhen" if key.startswith("CHNCXR") else "기타"
            tb = int(key.split("_")[-1]) if key.split("_")[-1].isdigit() else -1
            rows.append(dict(id=key, source=src, tb=tb, image=str(ip), mask=str(masks[key])))
    return pd.DataFrame(rows).sort_values("id").reset_index(drop=True)


def build_seg_cache(df, img_path, mask_path, size=256):
    """영상과 마스크를 size×size로 줄여 두 개의 배열 파일로 저장한다 (한 번만)."""
    img_path, mask_path = Path(img_path), Path(mask_path)
    if img_path.exists() and mask_path.exists() and np.load(img_path, mmap_mode="r").shape[0] == len(df):
        return
    X = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.uint8, shape=(len(df), size, size))
    M = np.lib.format.open_memmap(mask_path, mode="w+", dtype=np.uint8, shape=(len(df), size, size))
    for i, r in enumerate(tqdm(df.itertuples(), total=len(df), desc="캐시 만들기")):
        X[i] = np.array(Image.open(r.image).convert("L").resize((size, size), Image.BILINEAR))
        m = np.array(Image.open(r.mask).convert("L").resize((size, size), Image.NEAREST))
        M[i] = (m > 127).astype(np.uint8)
    X.flush(); M.flush()


class SegDataset(Dataset):
    def __init__(self, idx, img_cache, mask_cache=None, train=False):
        self.idx = np.asarray(idx)
        self.img_cache, self.mask_cache = str(img_cache), (str(mask_cache) if mask_cache else None)
        self.X = self.M = None
        self.train = train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.X is None:
            self.X = np.load(self.img_cache, mmap_mode="r")
            self.M = np.load(self.mask_cache, mmap_mode="r") if self.mask_cache else None
        j = self.idx[i]
        x = torch.from_numpy(np.array(self.X[j], dtype=np.float32) / 255.0)[None]
        m = torch.from_numpy(np.array(self.M[j], dtype=np.float32))[None] if self.M is not None else torch.zeros_like(x)
        if self.train:
            # 영상과 마스크에 '같은' 변형을 적용해야 위치가 어긋나지 않음
            a = np.radians(np.random.uniform(-10, 10)); s = np.random.uniform(0.9, 1.1)
            tx, ty = np.random.uniform(-0.06, 0.06, 2)
            theta = torch.tensor([[np.cos(a) / s, -np.sin(a) / s, tx], [np.sin(a) / s, np.cos(a) / s, ty]], dtype=torch.float32)
            grid = F.affine_grid(theta[None], (1, 1, *x.shape[-2:]), align_corners=False)
            x = F.grid_sample(x[None], grid, padding_mode="border", align_corners=False)[0]
            m = (F.grid_sample(m[None], grid, mode="nearest", align_corners=False)[0] > 0.5).float()
            x = x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.08, 0.08)   # 병원마다 다른 밝기·대비 흉내
        x = (x - 0.5) / 0.25
        return x, m


# ---------------------------------------------------------------- U-Net
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """기본 U-Net: 내려가며(인코더) 특징을 뽑고, 올라오며(디코더) 원래 크기로 되돌린다.
    같은 높이의 인코더 특징을 디코더에 이어 붙여(skip connection) 경계 정보를 살린다."""

    def __init__(self, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.downs = nn.ModuleList([DoubleConv(1, ch[0])] + [DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.up_convs = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for k, d in enumerate(self.downs):
            x = d(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, conv, skip in zip(self.ups, self.up_convs, reversed(skips[:-1])):
            x = conv(torch.cat([up(x), skip], 1))
        return self.head(x)


# ---------------------------------------------------------------- 손실·지표
def dice_loss(logit, target, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def seg_loss(logit, target):
    """BCE(화소 하나하나 맞히기) + Dice(영역 전체 겹침) 함께 사용."""
    return F.binary_cross_entropy_with_logits(logit, target) + dice_loss(logit, target)


def dice_iou(pred, target):
    """영상 한 장씩 Dice와 IoU (pred, target: 0/1 배열, shape N×H×W)."""
    pred, target = pred.astype(bool), target.astype(bool)
    inter = (pred & target).sum((1, 2)); union = (pred | target).sum((1, 2))
    s = pred.sum((1, 2)) + target.sum((1, 2))
    dice = np.where(s > 0, 2 * inter / np.maximum(s, 1), 1.0)
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return dice, iou


def keep_two_largest(mask):
    """후처리: 연결된 덩어리 중 큰 것 두 개(좌·우 폐)만 남기고 작은 잡음은 지운다."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n <= 2:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.argsort(sizes)[-2:] + 1
    return np.isin(lab, keep).astype(mask.dtype)


@torch.no_grad()
def predict_masks(model, loader, device, threshold=0.5):
    model.eval()
    probs = []
    for x, _ in tqdm(loader, leave=False, desc="예측"):
        probs.append(torch.sigmoid(model(x.to(device))).cpu().numpy()[:, 0])
    p = np.concatenate(probs)
    return p, (p >= threshold).astype(np.uint8)
