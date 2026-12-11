import os
from pathlib import Path
from typing import List

import numpy as np
from xlib.file import SplittedFile
from xlib.image import ImageProcessor
from xlib.onnxruntime import (InferenceSession_with_device, ORTDeviceInfo,
                              get_available_devices_info)

import cv2
import onnx
from onnx import numpy_helper

# [dfl_upgrade]
# Reference 5-point template used by InsightFace (ArcFace / inswapper) for 112x112 crops:
# image-left eye, image-right eye, nose tip, image-left mouth corner, image-right mouth corner
ARCFACE_DST = np.array([[38.2946, 51.6963],
                        [73.5318, 51.5014],
                        [56.0252, 71.7366],
                        [41.5493, 92.3655],
                        [70.7299, 92.2041]], dtype=np.float32)

def estimate_norm(lmk5 : np.ndarray, image_size : int) -> np.ndarray:
    """
    Similarity transform (2x3) that maps 5 face points (pixels) to the InsightFace template
    of the given size. Same math as insightface.utils.face_align.estimate_norm.
    """
    if image_size % 112 == 0:
        ratio = image_size / 112.0
        diff_x = 0.0
    else:
        ratio = image_size / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    return similarity_transform(lmk5, dst)


def similarity_transform(src : np.ndarray, dst : np.ndarray) -> np.ndarray:
    """
    least-squares similarity (Umeyama) 2x3 matrix mapping src points to dst points,
    no outlier rejection: all points are trusted
    """
    src = np.asarray(src, np.float32).reshape(-1,2)
    dst = np.asarray(dst, np.float32).reshape(-1,2)
    n = src.shape[0]
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2, np.float32)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[1] = -1
    R = U @ np.diag(d) @ Vt
    var_src = (src_c ** 2).sum() / n
    scale = (S * d).sum() / var_src if var_src > 0 else 1.0
    t = dst_mean - scale * (R @ src_mean)
    M = np.zeros((2,3), np.float32)
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


class InsightFaceSwap:
    """

    arguments

     device_info    ORTDeviceInfo

        use LIA.get_available_devices()
        to determine a list of avaliable devices accepted by model

    raises
     Exception
    """

    @staticmethod
    def get_available_devices() -> List[ORTDeviceInfo]:
        return get_available_devices_info()

    def __init__(self, device_info : ORTDeviceInfo):
        if device_info not in InsightFaceSwap.get_available_devices():
            raise Exception(f'device_info {device_info} is not in available devices for InsightFaceSwap')

        inswapper_path = Path(__file__).parent / 'inswapper_128.onnx'
        SplittedFile.merge(inswapper_path, delete_parts=False)
        if not inswapper_path.exists():
            raise FileNotFoundError(f'{inswapper_path} not found')

        w600k_path = Path(__file__).parent / 'w600k_r50.onnx'
        SplittedFile.merge(w600k_path, delete_parts=False)
        if not w600k_path.exists():
            raise FileNotFoundError(f'{w600k_path} not found')

        swap_model_path = inswapper_path
        if device_info.get_execution_provider() == 'CUDAExecutionProvider' and os.environ.get('DFL_INSWAPPER_FP32', '0') != '1':
            # [dfl_upgrade] FP16 inswapper (~1.5x faster on RTX tensor cores). Normalization ops stay FP32,
            # otherwise the model produces NaN. Converted once and cached next to the original.
            fp16_path = inswapper_path.parent / 'inswapper_128_fp16.onnx'
            try:
                if not fp16_path.exists():
                    from onnxconverter_common import float16
                    print('Converting inswapper_128 to FP16 (one time) ...')
                    m16 = float16.convert_float_to_float16(onnx.load(str(inswapper_path)), keep_io_types=True,
                                op_block_list=['ReduceMean','Sub','Pow','Sqrt','Div','Add','Mul','Gemm','Resize'])
                    tmp = fp16_path.with_suffix('.tmp')
                    onnx.save(m16, str(tmp))
                    tmp.replace(fp16_path)
                swap_model_path = fp16_path
            except Exception as e:
                print(f'FP16 inswapper unavailable, using FP32: {e}')

        self._sess_swap = InferenceSession_with_device(str(swap_model_path), device_info)
        self._sess_rec =  InferenceSession_with_device(str(w600k_path), device_info)

        swap_onnx_model = onnx.load(str(inswapper_path))
        self._emap = numpy_helper.to_array(swap_onnx_model.graph.initializer[-1])

    def get_input_size(self):
        """
        returns optimal Width/Height for input images, thus you can resize source image to avoid extra load
        """
        return 128

    def get_face_vector_input_size(self):
        return 112

    def _rec_embedding(self, img112_bgr_u8 : np.ndarray) -> np.ndarray:
        # [dfl_upgrade] ArcFace w600k_r50 expects RGB normalized to [-1..1] ((x-127.5)/127.5).
        # The original code fed BGR in [0..1], which weakens the identity vector.
        img = img112_bgr_u8[..., ::-1].astype(np.float32)
        img = (img - 127.5) / 127.5
        img = img.transpose(2,0,1)[None,...]
        emb = self._sess_rec.run([self._sess_rec.get_outputs()[0].name], {self._sess_rec.get_inputs()[0].name: img,})[0]
        return emb.reshape(-1)

    def get_face_embedding_from_lmk5(self, img : np.ndarray, lmk5 : np.ndarray) -> np.ndarray:
        """
        raw ArcFace embedding (L2 normalized) from a full image and 5 face points in pixels
        """
        img = ImageProcessor(img).ch(3).to_uint8().get_image('HWC')
        M = estimate_norm(lmk5, 112)
        crop = cv2.warpAffine(img, M, (112,112), flags=cv2.INTER_LINEAR, borderValue=0)
        emb = self._rec_embedding(crop)
        return emb / np.linalg.norm(emb)

    def embedding_to_face_vector(self, emb : np.ndarray) -> np.ndarray:
        latent = np.dot(emb.reshape(1, -1,), self._emap)
        latent /= np.linalg.norm(latent)
        return latent.astype(np.float32)

    def get_face_vector_from_lmk5(self, img : np.ndarray, lmk5 : np.ndarray) -> np.ndarray:
        return self.embedding_to_face_vector(self.get_face_embedding_from_lmk5(img, lmk5))

    def get_face_vector(self, img : np.ndarray) -> np.ndarray:
        """
        legacy: img is an already aligned face
        """
        ip = ImageProcessor(img)
        ip.fit_in(TW=112, TH=112, pad_to_target=True, allow_upscale=True)
        img = ip.ch(3).to_uint8().get_image('HWC')
        return self.embedding_to_face_vector(self._rec_embedding(img))

    def swap_aligned(self, img128_bgr_u8 : np.ndarray, face_vector : np.ndarray) -> np.ndarray:
        """
        img128_bgr_u8   128x128x3 uint8 BGR crop aligned with estimate_norm(lmk5, 128)

        returns 128x128x3 uint8 BGR
        """
        # [dfl_upgrade] inswapper is trained on RGB [0..1] input and outputs RGB [0..1]
        target = img128_bgr_u8[..., ::-1].astype(np.float32) / 255.0
        target = target.transpose(2,0,1)[None,...]
        out = self._sess_swap.run(['output'], {'target' : target, 'source' : face_vector})[0]
        out = out[0].astype(np.float32).transpose(1,2,0)[..., ::-1]
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def generate(self, img : np.ndarray, face_vector : np.ndarray):
        """
        legacy path (no 5-point alignment)

         img                  np.ndarray      HW HWC 1HWC   uint8/float32

         face_vector          np.ndarray
        """
        ip_target = ImageProcessor(img)

        dtype = ip_target.get_dtype()
        _,H,W,_ = ip_target.get_dims()

        img128 = ip_target.resize( (128, 128) ).ch(3).to_uint8().get_image('HWC')
        out = self.swap_aligned(img128, face_vector)
        out = ImageProcessor(out).to_dtype(dtype).resize((W,H)).get_image('HWC')
        return out
