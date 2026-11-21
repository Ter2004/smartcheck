"""What part of a face the camera can see: face parsing for the enrollment occlusion check.

Model: BiSeNet (ResNet-18) trained on CelebAMask-HQ, ONNX export from
github.com/yakhyo/face-parsing (MIT), file models/face_parsing_resnet18.onnx
(see models/README.md for the source URL and SHA-256). It labels every pixel
of a 512x512 face crop with one of 19 classes; this module only counts the
classes the enrollment rule needs.

Used at enrollment only (3 frontal frames, ~90 ms each on the laptop CPU),
never at check-in, so check-in speed is unchanged.
"""
import os
import threading

import cv2
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_parsing_resnet18.onnx")
INPUT = 512
CROP_SCALE = 1.6            # crop side = 1.6 x the SCRFD box, so the face fills it like a CelebA-HQ face
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
# CelebAMask-HQ classes counted as "the face" (skin, brows, eyes, glasses, nose, mouth, lips).
_FACE = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
_GLASSES, _MOUTH, _UPPER_LIP, _LOWER_LIP, _NOSE = 6, 11, 12, 13, 10

_session = None
_lock = threading.Lock()


class OcclusionUnavailable(RuntimeError):
    """The model file is missing or cannot be loaded."""


def _get_session():
    global _session
    if _session is None:
        with _lock:
            if _session is None:
                if not os.path.exists(MODEL_PATH):
                    raise OcclusionUnavailable(f"face parsing model not found at {MODEL_PATH}")
                import onnxruntime as ort
                from app.services.face_engine import ort_session_options
                _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"],
                                                sess_options=ort_session_options())
    return _session


def _crop(img, bbox):
    """Square crop centred on the face box, padded with black where it leaves the frame."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    side = max(x2 - x1, y2 - y1) * CROP_SCALE
    left, top, s = int(round((x1 + x2 - side) / 2)), int(round((y1 + y2 - side) / 2)), int(round(side))
    pad = max(0, -left, -top, left + s - img.shape[1], top + s - img.shape[0])
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    return img[top + pad:top + pad + s, left + pad:left + pad + s]


def visible(img, bbox):
    """Fractions of the face area labelled lips (+mouth), nose and glasses, for one BGR frame."""
    from app.services.face_engine import _inference
    x = cv2.resize(cv2.cvtColor(_crop(img, bbox), cv2.COLOR_BGR2RGB), (INPUT, INPUT)).astype(np.float32) / 255
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
    session = _get_session()
    with _inference():          # shares the face-model CPU budget with check-ins
        labels = session.run(None, {session.get_inputs()[0].name: x})[0][0].argmax(0)
    face = int(np.isin(labels, _FACE).sum()) or 1
    frac = lambda *classes: round(float(np.isin(labels, classes).sum()) / face, 4)
    return {"lips": frac(_UPPER_LIP, _LOWER_LIP, _MOUTH), "nose": frac(_NOSE), "glasses": frac(_GLASSES)}
