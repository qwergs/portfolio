"""여러 단계에서 같이 쓰는 DICOM 처리 함수."""
from pathlib import Path

import warnings

import numpy as np
import pydicom
from PIL import Image

warnings.filterwarnings("ignore", message="Invalid value for VR AS")


# 메타데이터 표로 뽑을 태그 (이름: DICOM 키워드)
HEADER_TAGS = {
    "sex": "PatientSex",
    "age": "PatientAge",
    "view": "ViewPosition",          # PA(뒤→앞) / AP(앞→뒤)
    "modality": "Modality",
    "rows": "Rows",
    "cols": "Columns",
    "bits_stored": "BitsStored",
    "photometric": "PhotometricInterpretation",
    "pixel_spacing": "PixelSpacing",
}


def read_header(path):
    """화소 데이터를 빼고 헤더만 빠르게 읽어 dict로 돌려준다."""
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    row = {"patientId": Path(path).stem}
    for name, key in HEADER_TAGS.items():
        val = ds.get(key, None)
        if key == "PixelSpacing" and val is not None:
            val = float(val[0])
        row[name] = val
    try:
        row["age"] = int(str(row["age"]).rstrip("Y"))
    except (TypeError, ValueError):
        row["age"] = np.nan
    return row


def to_float_image(ds):
    """DICOM 화소값을 실제 의미가 있는 값으로 바꾼다.

    1) Rescale Slope/Intercept 적용 (X선은 보통 1, 0이지만 CT에서는 HU 변환에 꼭 필요)
    2) MONOCHROME1이면 밝기를 뒤집어 '뼈가 희게' 보이도록 통일
    """
    img = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    img = img * slope + intercept
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        img = img.max() - img
    return img


def apply_window(img, center=None, width=None):
    """창(window) 설정: 보고 싶은 밝기 범위만 0–1로 늘려 대비를 높인다.

    center/width가 없으면 1–99 백분위수 범위를 쓴다 (극단값 영향 줄이기).
    """
    if center is None or width is None:
        lo, hi = np.percentile(img, [1, 99])
    else:
        lo, hi = center - width / 2, center + width / 2
    out = (img - lo) / max(hi - lo, 1e-6)
    return np.clip(out, 0, 1)


def load_dicom_as_uint8(path, size=None):
    """DICOM 한 장을 0–255 흑백 배열로 읽는다. size를 주면 정사각형으로 줄인다."""
    ds = pydicom.dcmread(path)
    img = apply_window(to_float_image(ds))
    img = (img * 255).astype(np.uint8)
    if size is not None:
        img = np.array(Image.fromarray(img).resize((size, size), Image.BILINEAR))
    return img
