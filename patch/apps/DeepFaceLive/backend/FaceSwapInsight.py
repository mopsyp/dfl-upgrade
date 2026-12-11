import time
from pathlib import Path
import cv2
import numpy as np
from modelhub.onnx import InsightFace2D106, InsightFaceSwap, YoloV5Face
from modelhub.onnx.InsightFaceSwap.InsightFaceSwap import estimate_norm
from modelhub.onnx.FaceEnhancer.FaceEnhancer import FaceEnhancer
from xlib import cv as lib_cv2
from xlib import os as lib_os
from xlib import path as lib_path
from xlib.face import ELandmarks2D, FLandmarks2D, FRect
from xlib.face.FLandmarks2D import lmrks_106_to_68_mean_pairs


# [dfl_upgrade] 5 face points (image-left eye, image-right eye, nose, mouth left, mouth right)
# from any landmark type DeepFaceLive produces. Returns pixels in an image of size w,h.
def lmk5_from_flmrks(flmrks : FLandmarks2D, w : int, h : int) -> np.ndarray:
    t = flmrks.get_type()
    l = flmrks.as_numpy(w_h=(w,h)).astype(np.float32)
    if t == ELandmarks2D.L5:
        return l
    if t == ELandmarks2D.L106:
        l = l[lmrks_106_to_68_mean_pairs].reshape((68,2,2)).mean(1)
        t = ELandmarks2D.L68
    if t == ELandmarks2D.L68:
        return np.stack([ l[36:42].mean(0), l[42:48].mean(0), l[30], l[48], l[54] ]).astype(np.float32)
    if t == ELandmarks2D.L468:
        return np.stack([ l[[33,133]].mean(0), l[[362,263]].mean(0), l[1], l[61], l[291] ]).astype(np.float32)
    raise NotImplementedError(f'unsupported landmarks type {t}')


_SWAP_SIZE = 128
def _make_swap_mask(size : int) -> np.ndarray:
    # soft-edged square in the 128 swap space, avoids visible box edges after paste-back
    m = np.zeros((size,size), np.float32)
    pad = max(1, size // 32)
    m[pad:size-pad, pad:size-pad] = 1.0
    k = (size // 8) | 1
    m = cv2.GaussianBlur(m, (k,k), 0)
    m = np.clip( (m - 0.5) * 2.0, 0, 1)   # keep the center fully opaque
    return m
_SWAP_MASK = _make_swap_mask(_SWAP_SIZE)
from xlib.image.ImageProcessor import ImageProcessor
from xlib.mp import csw as lib_csw

from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState)


class FaceSwapInsight(BackendHost):
    def __init__(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out : BackendConnection, faces_path : Path, backend_db : BackendDB = None,
                  id : int = 0):
        self._id = id
        super().__init__(backend_db=backend_db,
                         sheet_cls=Sheet,
                         worker_cls=FaceSwapInsightWorker,
                         worker_state_cls=WorkerState,
                         worker_start_args=[weak_heap, reemit_frame_signal, bc_in, bc_out, faces_path])

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()

    def _get_name(self):
        return super()._get_name()

class FaceSwapInsightWorker(BackendWorker):
    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out : BackendConnection, faces_path : Path):
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.faces_path = faces_path

        self.pending_bcd = None

        self.swap_model : InsightFaceSwap = None
        self.enhancer : FaceEnhancer = None

        self.target_face_img = None
        self.face_vector = None

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()

        cs.device.call_on_selected(self.on_cs_device)
        cs.face.call_on_selected(self.on_cs_face)
        cs.adjust_c.call_on_number(self.on_cs_adjust_c)
        cs.adjust_x.call_on_number(self.on_cs_adjust_x)
        cs.adjust_y.call_on_number(self.on_cs_adjust_y)

        cs.animator_face_id.call_on_number(self.on_cs_animator_face_id)
        cs.update_faces.call_on_signal(self.update_faces)
        cs.enhancer.call_on_selected(self.on_cs_enhancer)
        cs.enhancer_blend.call_on_number(self.on_cs_enhancer_blend)

        cs.device.enable()
        cs.device.set_choices( InsightFaceSwap.get_available_devices(), none_choice_name='@misc.menu_select')
        cs.device.select(state.device)

    def update_faces(self):
        state, cs = self.get_state(), self.get_control_sheet()
        cs.face.set_choices([face_path.name for face_path in lib_path.get_files_paths(self.faces_path, extensions=['.jpg','.jpeg','.png'])], none_choice_name='@misc.menu_select')


    def on_cs_device(self, idx, device):
        state, cs = self.get_state(), self.get_control_sheet()
        if device is not None and state.device == device:
            self.swap_model = InsightFaceSwap(device)

            self.face_detector = YoloV5Face(device)
            self.face_marker = InsightFace2D106(device)

            cs.face.enable()
            self.update_faces()
            cs.face.select(state.face)

            # [dfl_upgrade] not used with 5-point alignment
            # cs.adjust_c.enable()
            cs.adjust_c.set_config(lib_csw.Number.Config(min=1.0, max=2.0, step=0.01, decimals=2, allow_instant_update=True))
            adjust_c = state.adjust_c
            if adjust_c is None:
                adjust_c = 1.55
            cs.adjust_c.set_number(adjust_c)

            # [dfl_upgrade] not used with 5-point alignment
            # cs.adjust_x.enable()
            cs.adjust_x.set_config(lib_csw.Number.Config(min=-0.5, max=0.5, step=0.01, decimals=2, allow_instant_update=True))
            adjust_x = state.adjust_x
            if adjust_x is None:
                adjust_x = 0.0
            cs.adjust_x.set_number(adjust_x)

            # [dfl_upgrade] not used with 5-point alignment
            # cs.adjust_y.enable()
            cs.adjust_y.set_config(lib_csw.Number.Config(min=-0.5, max=0.5, step=0.01, decimals=2, allow_instant_update=True))
            adjust_y = state.adjust_y
            if adjust_y is None:
                adjust_y = -0.15
            cs.adjust_y.set_number(adjust_y)

            cs.animator_face_id.enable()
            cs.animator_face_id.set_config(lib_csw.Number.Config(min=0, max=16, step=1, decimals=0, allow_instant_update=True))
            cs.animator_face_id.set_number(state.animator_face_id if state.animator_face_id is not None else 0)

            cs.update_faces.enable()

            # [dfl_upgrade] face enhancer
            cs.enhancer.enable()
            cs.enhancer.set_choices(FaceEnhancer.get_available_models(), none_choice_name='@misc.menu_select')
            enhancer = state.enhancer if state.enhancer is not None else ('GPEN-BFR 256' if 'GPEN-BFR 256' in FaceEnhancer.get_available_models() else None)
            cs.enhancer.select(enhancer)

            cs.enhancer_blend.enable()
            cs.enhancer_blend.set_config(lib_csw.Number.Config(min=0, max=100, step=1, decimals=0, allow_instant_update=True))
            cs.enhancer_blend.set_number(state.enhancer_blend if state.enhancer_blend is not None else 80)
        else:
            state.device = device
            self.save_state()
            self.restart()

    def on_cs_face(self, idx, face):
        state, cs = self.get_state(), self.get_control_sheet()

        state.face = face
        self.face_vector = None
        self.target_face_img = None

        if face is not None:
            try:
                self.target_face_img = lib_cv2.imread(self.faces_path / face)

            except Exception as e:
                cs.face.unselect()

        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_adjust_c(self, adjust_c):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.adjust_c.get_config()
        adjust_c = state.adjust_c = np.clip(adjust_c, cfg.min, cfg.max)
        cs.adjust_c.set_number(adjust_c)

        self.face_vector = None
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_adjust_x(self, adjust_x):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.adjust_x.get_config()
        adjust_x = state.adjust_x = np.clip(adjust_x, cfg.min, cfg.max)
        cs.adjust_x.set_number(adjust_x)

        self.face_vector = None
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_adjust_y(self, adjust_y):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.adjust_y.get_config()
        adjust_y = state.adjust_y = np.clip(adjust_y, cfg.min, cfg.max)
        cs.adjust_y.set_number(adjust_y)

        self.face_vector = None
        self.save_state()
        self.reemit_frame_signal.send()


    def on_cs_enhancer(self, idx, enhancer):
        state, cs = self.get_state(), self.get_control_sheet()
        state.enhancer = enhancer
        self.enhancer = None
        if enhancer is not None:
            try:
                self.enhancer = FaceEnhancer(state.device, enhancer)
            except Exception as e:
                print(f'FaceEnhancer error: {e}')
                cs.enhancer.unselect()
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_enhancer_blend(self, enhancer_blend):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.enhancer_blend.get_config()
        enhancer_blend = state.enhancer_blend = int(np.clip(enhancer_blend, cfg.min, cfg.max))
        cs.enhancer_blend.set_number(enhancer_blend)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_animator_face_id(self, animator_face_id):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.animator_face_id.get_config()
        animator_face_id = state.animator_face_id = int(np.clip(animator_face_id, cfg.min, cfg.max))
        cs.animator_face_id.set_number(animator_face_id)
        self.save_state()
        self.reemit_frame_signal.send()


    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self.pending_bcd is None:
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)

                if self.face_vector is None and self.target_face_img is not None:
                    rects = self.face_detector.extract (self.target_face_img, threshold=0.5)[0]
                    if len(rects) > 0:
                        _,H,W,_ = ImageProcessor(self.target_face_img).get_dims()

                        u_rects = [ FRect.from_ltrb( (l/W, t/H, r/W, b/H) ) for l,t,r,b in rects ]
                        face_urect = FRect.sort_by_area_size(u_rects)[0] # sorted by largest

                        face_image, face_uni_mat = face_urect.cut(self.target_face_img, 1.6, 192)
                        lmrks = self.face_marker.extract(face_image)[0]
                        lmrks = lmrks[...,0:2] / (192,192)

                        face_ulmrks = FLandmarks2D.create (ELandmarks2D.L106, lmrks).transform(face_uni_mat, invert=True)

                        # [dfl_upgrade] standard InsightFace 5-point alignment for the identity vector
                        lmk5 = lmk5_from_flmrks(face_ulmrks, W, H)
                        self.face_vector = self.swap_model.get_face_vector_from_lmk5(self.target_face_img, lmk5)


                swap_model = self.swap_model
                if swap_model is not None and self.face_vector is not None:

                    for i, fsi in enumerate(bcd.get_face_swap_info_list()):
                        if state.animator_face_id == i:
                            face_align_image = bcd.get_image(fsi.face_align_image_name)
                            if face_align_image is not None:

                                _,H,W,_ = ImageProcessor(face_align_image).get_dims()
                                face_align_u8 = ImageProcessor(face_align_image).ch(3).to_uint8().get_image('HWC')

                                if fsi.face_align_ulmrks is not None:
                                    # [dfl_upgrade] align exactly like inswapper was trained, swap, then warp back.
                                    # Result no longer depends on Face Aligner 'coverage'.
                                    lmk5 = lmk5_from_flmrks(fsi.face_align_ulmrks, W, H)
                                    M = estimate_norm(lmk5, _SWAP_SIZE)
                                    crop = cv2.warpAffine(face_align_u8, M, (_SWAP_SIZE,_SWAP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                                    out = swap_model.swap_aligned(crop, self.face_vector)
                                    IM = cv2.invertAffineTransform(M)
                                    swapped = cv2.warpAffine(out, IM, (W,H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                                    mask = cv2.warpAffine(_SWAP_MASK, IM, (W,H), flags=cv2.INTER_LINEAR, borderValue=0)
                                    # pre-blend so the swap image is also clean outside the mask
                                    m3 = mask[...,None]
                                    anim_image = (swapped.astype(np.float32)*m3 + face_align_u8.astype(np.float32)*(1-m3)).astype(np.uint8)
                                    enhancer = self.enhancer
                                    if enhancer is not None and state.enhancer_blend:
                                        anim_image = enhancer.enhance(anim_image, lmk5, state.enhancer_blend / 100.0)
                                    swap_mask = np.clip(mask*255.0, 0, 255).astype(np.uint8)
                                else:
                                    anim_image = swap_model.generate(face_align_u8, self.face_vector)
                                    anim_image = ImageProcessor(anim_image).resize((W,H)).get_image('HWC')
                                    swap_mask = np.full((H,W), 255, dtype=np.uint8)

                                fsi.face_align_mask_name = f'{fsi.face_align_image_name}_mask'
                                fsi.face_swap_image_name = f'{fsi.face_align_image_name}_swapped'
                                fsi.face_swap_mask_name  = f'{fsi.face_swap_image_name}_mask'
                                bcd.set_image(fsi.face_swap_image_name, anim_image)

                                white_mask = np.full((H,W), 255, dtype=np.uint8)
                                bcd.set_image(fsi.face_align_mask_name, white_mask)
                                bcd.set_image(fsi.face_swap_mask_name, swap_mask)

                            break

                self.stop_profile_timing()
                self.pending_bcd = bcd

        if self.pending_bcd is not None:
            if self.bc_out.is_full_read(1):
                self.bc_out.write(self.pending_bcd)
                self.pending_bcd = None
            else:
                time.sleep(0.001)

class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.device = lib_csw.DynamicSingleSwitch.Client()
            self.face = lib_csw.DynamicSingleSwitch.Client()
            self.animator_face_id = lib_csw.Number.Client()
            self.update_faces = lib_csw.Signal.Client()
            self.adjust_c = lib_csw.Number.Client()
            self.adjust_x = lib_csw.Number.Client()
            self.adjust_y = lib_csw.Number.Client()
            self.enhancer = lib_csw.DynamicSingleSwitch.Client()
            self.enhancer_blend = lib_csw.Number.Client()


    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.device = lib_csw.DynamicSingleSwitch.Host()
            self.face = lib_csw.DynamicSingleSwitch.Host()
            self.animator_face_id = lib_csw.Number.Host()
            self.update_faces = lib_csw.Signal.Host()
            self.adjust_c = lib_csw.Number.Host()
            self.adjust_x = lib_csw.Number.Host()
            self.adjust_y = lib_csw.Number.Host()
            self.enhancer = lib_csw.DynamicSingleSwitch.Host()
            self.enhancer_blend = lib_csw.Number.Host()


class WorkerState(BackendWorkerState):
    device = None
    face : str = None
    animator_face_id : int = None
    adjust_c : float = None
    adjust_x : float = None
    adjust_y : float = None
    enhancer : str = None
    enhancer_blend : int = None
