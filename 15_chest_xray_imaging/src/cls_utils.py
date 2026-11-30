"""2단계(분류)와 4단계에서 같이 쓰는 함수."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset
from tqdm.auto import tqdm

IMAGENET_MEAN = 0.449   # 흑백이라 RGB 평균의 평균 하나만 씀
IMAGENET_STD = 0.226


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")      # Apple Silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------- 데이터
def build_cache(df, png_dir, cache_path, size=256):
    """PNG 수만 장을 하나의 큰 배열 파일(.npy)로 묶는다.

    매 epoch마다 PNG를 다시 여는 대신 이 파일을 메모리처럼 읽어 학습이 훨씬 빨라진다.
    df 순서와 배열 순서가 같다 (df에 cache_idx 열을 붙여 돌려줌).
    """
    cache_path = Path(cache_path)
    df = df.reset_index(drop=True).copy()
    df["cache_idx"] = np.arange(len(df))
    if cache_path.exists():
        arr = np.load(cache_path, mmap_mode="r")
        if arr.shape[0] == len(df):
            return df
    arr = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8, shape=(len(df), size, size))
    for i, pid in enumerate(tqdm(df.patientId, desc="캐시 만들기")):
        arr[i] = np.array(Image.open(Path(png_dir) / f"{pid}.png").convert("L").resize((size, size)))
    arr.flush()
    return df


class CXRDataset(Dataset):
    """캐시 배열에서 영상을 꺼내 모델 입력(3채널, 정규화)으로 만든다."""

    def __init__(self, df, cache_path, out_size=224, train=False):
        self.idx = df["cache_idx"].to_numpy()
        self.y = df["Target"].to_numpy().astype(np.float32)
        self.cache_path = str(cache_path)
        self.arr = None
        self.out_size = out_size
        self.train = train

    def __len__(self):
        return len(self.idx)

    def _augment(self, x):
        # 약한 증강: 좌우 반전은 하지 않음 (심장이 왼쪽에 있는 해부학 구조가 바뀌므로)
        angle = float(np.random.uniform(-7, 7))
        scale = float(np.random.uniform(0.9, 1.1))
        tx, ty = np.random.uniform(-0.05, 0.05, 2)
        theta = torch.tensor([[np.cos(np.radians(angle)) / scale, -np.sin(np.radians(angle)) / scale, tx],
                              [np.sin(np.radians(angle)) / scale, np.cos(np.radians(angle)) / scale, ty]],
                             dtype=torch.float32)
        grid = F.affine_grid(theta[None], x[None].shape, align_corners=False)
        x = F.grid_sample(x[None], grid, padding_mode="border", align_corners=False)[0]
        x = x * float(np.random.uniform(0.9, 1.1)) + float(np.random.uniform(-0.05, 0.05))  # 밝기·대비
        return x

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.cache_path, mmap_mode="r")
        x = torch.from_numpy(np.array(self.arr[self.idx[i]], dtype=np.float32) / 255.0)[None]
        if self.train:
            x = self._augment(x)
        x = F.interpolate(x[None], size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)[0]
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x.repeat(3, 1, 1), torch.tensor(self.y[i])


# ---------------------------------------------------------------- 모델
def make_model(pretrained=True):
    import torchvision
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, 1)      # 출력 1개: 폐렴 음영일 점수(logit)
    return m


def run_epoch(model, loader, device, optimizer=None):
    """optimizer가 있으면 학습, 없으면 평가. (평균 손실, 확률, 정답)을 돌려준다."""
    train = optimizer is not None
    model.train(train)
    losses, probs, ys = [], [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="학습" if train else "평가"):
            x, y = x.to(device), y.to(device)
            logit = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.item() * len(y))
            probs.append(torch.sigmoid(logit).detach().cpu().numpy())
            ys.append(y.cpu().numpy())
    p, y = np.concatenate(probs), np.concatenate(ys)
    return float(np.sum(losses) / len(y)), p, y


# ---------------------------------------------------------------- 평가
def auc_ci(y, p, n_boot=1000, seed=0):
    """AUC와 부트스트랩 95% 신뢰구간."""
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y, p)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def calibration_table(y, p, n_bins=10):
    """예측 확률을 구간으로 나눠, 구간마다 '평균 예측 확률'과 '실제 양성 비율'을 비교한다."""
    bins = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    t = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(n=("y", "size"), 평균예측=("p", "mean"), 실제비율=("y", "mean"))
    ece = float(np.sum(t["n"] / len(y) * (t["평균예측"] - t["실제비율"]).abs()))
    brier = float(np.mean((p - y) ** 2))
    return t, ece, brier


# ---------------------------------------------------------------- Grad-CAM
class GradCAM:
    """마지막 합성곱 층(layer4)의 활성값과 기울기로 '모델이 본 곳' 지도를 만든다."""

    def __init__(self, model):
        self.model = model
        self.act = self.grad = None
        layer = model.layer4
        layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logit = self.model(x).squeeze()
        self.model.zero_grad()
        logit.backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), torch.sigmoid(logit).item()
