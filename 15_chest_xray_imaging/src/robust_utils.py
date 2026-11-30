"""4단계: 폐 마스크를 이용한 입력 변형, 지름길 지표, 온도 조정."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from cls_utils import CXRDataset

SIZE = 256


def unpack_mask(packed_row):
    return np.unpackbits(packed_row, axis=-1)[:, :SIZE]


def lung_bbox(mask, margin=0.08):
    """폐 마스크를 감싸는 사각형 (위·아래·왼·오른쪽에 여유 margin을 둠)."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return 0, SIZE, 0, SIZE
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    return max(0, y0 - my), min(SIZE, y1 + my), max(0, x0 - mx), min(SIZE, x1 + mx)


class VariantDataset(CXRDataset):
    """2단계와 같은 입력을 만들되, 영상을 먼저 세 가지 방식 중 하나로 바꾼다.

    mode = "original": 그대로
           "mask"    : 폐 모양(조금 넓힘) 바깥을 검게 가림
           "crop"    : 폐를 감싸는 사각형만 잘라 다시 256×256으로 키움
    분할 실패 의심 영상(fail=True)은 가리거나 자르지 않고 원본을 씀.
    """

    def __init__(self, df, cache_path, packed_path, mode="original", out_size=224, train=False):
        super().__init__(df, cache_path, out_size, train)
        self.packed_path, self.packed = str(packed_path), None
        self.mode = mode
        self.fail = df["fail"].to_numpy() if "fail" in df else np.zeros(len(df), bool)

    def _variant(self, img, j, fail):
        if self.mode == "original" or fail:
            return img
        if self.packed is None:
            self.packed = np.load(self.packed_path, mmap_mode="r")
        m = unpack_mask(self.packed[j])
        if self.mode == "mask":
            m = ndimage.binary_dilation(m, iterations=6)
            return img * m
        y0, y1, x0, x1 = lung_bbox(m)
        crop = torch.from_numpy(np.ascontiguousarray(img[y0:y1, x0:x1], dtype=np.float32))[None, None]
        return F.interpolate(crop, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.cache_path, mmap_mode="r")
        j = self.idx[i]
        img = np.array(self.arr[j], dtype=np.float32) / 255.0
        img = self._variant(img, j, bool(self.fail[i]))
        x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None]
        if self.train:
            x = self._augment(x)
        x = F.interpolate(x[None], size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)[0]
        x = (x - 0.449) / 0.226
        return x.repeat(3, 1, 1), torch.tensor(self.y[i])


def shortcut_metrics(df, prob_col="prob"):
    """지름길 지표.

    - view_auc_neg: 음성 환자만 놓고, 모델 점수로 AP/PA를 얼마나 구분할 수 있나 (0.5면 촬영 방향 정보가 점수에 없음)
    - neg_ratio:    음성 환자의 예측 확률 중앙값 AP/PA 비율 (1이면 차이 없음)
    """
    neg = df[df.Target == 0]
    view_auc = roc_auc_score((neg.view == "AP").astype(int), neg[prob_col])
    med = neg.groupby("view")[prob_col].median()
    return dict(view_auc_neg=view_auc, neg_ratio=med.get("AP", np.nan) / max(med.get("PA", np.nan), 1e-6))


def fit_temperature(logits, y, iters=300):
    """온도 조정: 확률 = sigmoid(logit / T). T 하나만 검증 데이터로 맞춰 과신/소심을 바로잡는다 (순위·AUC는 그대로)."""
    lt = torch.tensor(logits, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lt / logT.exp(), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.detach().exp())


def to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
