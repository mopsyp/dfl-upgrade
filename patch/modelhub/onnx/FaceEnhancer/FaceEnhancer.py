"""
[dfl_upgrade] Face restoration after the swap (GPEN-BFR / GFPGAN, ONNX).

Model files are downloaded by dfl_upgrade (install) into this folder.
"""
from pathlib import Path
from typing import List

import cv2
import numpy as np
from xlib.onnxruntime import (InferenceSession_with_device, ORTDeviceInfo,
                              get_available_devices_info)

from ..InsightFaceSwap.InsightFaceSwap import similarity_transform

# FFHQ 5-point template (fraction of the crop size) used by GFPGAN / GPEN
FFHQ_TEMPLATE = np.array([[0.37691676, 0.46864664],
                          [0.62285697, 0.46912813],
                          [0.50123859, 0.61331904],
                          [0.39308822, 0.72541100],
                          [0.61150205, 0.72490465]], dtype=np.float32)

# display name : (file name, input size)
MODELS = {'GPEN-BFR 256' : ('gpen_bfr_256.onnx', 256),
          'GFPGAN 1.4'   : ('gfpgan_1.4.onnx',   512)}


def _make_mask(size : int) -> np.ndarray:
    m = np.zeros((size,size), np.float32)
    pad = size // 16
    m[pad:size-pad, pad:size-pad] = 1.0
    k = (size // 6) | 1
    m = cv2.GaussianBlur(m, (k,k), 0)
    return np.clip((m - 0.5) * 2.0, 0, 1)


class FaceEnhancer:
    @staticmethod
    def get_available_devices() -> List[ORTDeviceInfo]:
        return get_available_devices_info()

    @staticmethod
    def get_available_models() -> List[str]:
        """names of models whose file is present"""
        return [name for name, (fn, _) in MODELS.items() if (Path(__file__).parent / fn).exists()]

    def __init__(self, device_info : ORTDeviceInfo, model_name : str):
        if model_name not in MODELS:
            raise ValueError(f'unknown enhancer {model_name}')
        fn, self._size = MODELS[model_name]
        path = Path(__file__).parent / fn
        if not path.exists():
            raise FileNotFoundError(f'{path} not found, run dfl_upgrade install')
        self._sess = InferenceSession_with_device(str(path), device_info)
        self._input_name = self._sess.get_inputs()[0].name
        self._mask = _make_mask(self._size)
        self._dst = FFHQ_TEMPLATE * self._size

    def get_input_size(self) -> int:
        return self._size

    def enhance(self, img : np.ndarray, lmk5 : np.ndarray, blend : float = 1.0) -> np.ndarray:
        """
         img     HxWx3 uint8 BGR image containing the face
         lmk5    5 face points in pixels of img (eyes, nose, mouth corners)
         blend   0..1 strength

        returns HxWx3 uint8 BGR
        """
        if blend <= 0:
            return img
        H, W = img.shape[:2]
        sz = self._size
        M = similarity_transform(lmk5, self._dst)
        crop = cv2.warpAffine(img, M, (sz,sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        x = crop[..., ::-1].astype(np.float32) * (2.0/255.0) - 1.0
        x = x.transpose(2,0,1)[None,...]
        out = self._sess.run(None, {self._input_name: x})[0][0].astype(np.float32)
        out = np.clip((out.transpose(1,2,0)[..., ::-1] + 1.0) * 127.5, 0, 255)

        IM = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(out, IM, (W,H), flags=cv2.INTER_AREA if sz > W else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        m = cv2.warpAffine(self._mask, IM, (W,H), flags=cv2.INTER_LINEAR, borderValue=0)[..., None] * float(np.clip(blend, 0, 1))
        res = img.astype(np.float32) * (1 - m) + back * m
        return np.clip(res + 0.5, 0, 255).astype(np.uint8)
