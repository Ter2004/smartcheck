"""Face detection, alignment and embedding (InsightFace buffalo_l).

FACE_ENGINE=arcface is the only engine since face stack v2 Phase 5: the
DeepFace/FaceNet512 path and TensorFlow were removed ("facenet512" remains only
as the model_version label of legacy rows). buffalo_l runs on ONNX Runtime CPU: SCRFD det_10g finds the face and its 5 keypoints, the face is
aligned to the ArcFace template, w600k_r50 returns a 512-D embedding, and
1k3d68 gives the head pose (pitch, yaw, roll in degrees).

Input images are BGR uint8, as cv2.imdecode returns them. Callers holding RGB
must say so (channel_order="RGB"); ensure_bgr converts at this boundary so a
channel mix-up cannot reach the models silently.

License: the InsightFace pretrained models (buffalo_l) are for non-commercial
research only. Fine for this capstone; a commercial deployment needs other
weights or a licence from InsightFace.
"""
import logging
import os
import threading
import time

import cv2
import numpy as np

MODEL_VERSIONS = {"facenet512": "facenet512", "arcface": "buffalo_l/w600k_r50"}
ENGINES = tuple(MODEL_VERSIONS)
ARCFACE_THRESHOLD_KEYS = ("ARCFACE_MATCH_THRESHOLD", "ARCFACE_DUP_THRESHOLD", "ENROLL_SELF_SIM_MIN")
DET_SIZE = (640, 640)
# A second face at least this fraction of the main face's area fails the frame;
# smaller ones (people far behind) are ignored. Same rule and value as the
# head-turn check (liveness_challenge.SECOND_FACE_AREA_RATIO).
SECOND_FACE_AREA_RATIO = 0.5
# SCRFD misses faces that fill the frame (close-up selfies, tight crops): on
# 104 frames (CelebA-Spoof crops + test_images) it found 19 as is and 101 with a
# black border of 0.5 x the longer side (95 at 0.25, 98 at 1.0). Detection runs
# on the frame first and retries padded only when nothing is found, so normal
# frames keep their full resolution.
PAD_RETRY = 0.5

_log = logging.getLogger("smartcheck.face_engine")
_app = None
_app_lock = threading.Lock()
_infer_gate = None          # BoundedSemaphore, sized by FACE_INFER_CONCURRENCY
_gate_lock = threading.Lock()
_wait = threading.local()   # this thread's time spent waiting for the gate
_model_ms = threading.local()  # this thread's compute time per model (timing log only)
_channel_order_logged = False


class FaceEngineError(ValueError):
    """The frame cannot be evaluated. Messages match DeepFace's so existing handlers apply."""


class NoFaceError(FaceEngineError):
    def __init__(self):
        super().__init__("Face could not be detected in numpy array.")


class MultipleFacesError(FaceEngineError):
    def __init__(self):
        super().__init__("Face could not be detected in numpy array: more than one face.")


# ─── Configuration ───────────────────────────────────────────────────────────

def _config():
    try:
        from flask import current_app, has_app_context
        if has_app_context():
            return current_app.config
    except ImportError:
        pass
    return os.environ


def active_engine(config=None):
    return str((config or _config()).get("FACE_ENGINE") or "arcface").strip().lower()


def model_version(engine=None):
    return MODEL_VERSIONS[engine or active_engine()]


def _parse_switch(value):
    text = str(value).strip().lower()
    if text in ("on", "1", "true", "yes"):
        return True
    if text in ("off", "0", "false", "no"):
        return False
    raise ValueError(value)


def validate_config(config):
    """Fail fast: an unknown engine, or arcface without its CLAHE switch and thresholds.

    Returns the parsed arcface settings ({} for facenet512).
    """
    engine = active_engine(config)
    if engine == "facenet512":
        raise RuntimeError("[SmartCheck] FACE_ENGINE=facenet512 was removed with DeepFace/TensorFlow "
                           "(face stack v2 Phase 5). Use arcface, or run commit f666cd3 for the old stack.")
    if engine != "arcface":
        raise RuntimeError(f"[SmartCheck] FACE_ENGINE={engine!r} is invalid (expected 'arcface').")
    missing = [k for k in ("FACE_CLAHE",) + ARCFACE_THRESHOLD_KEYS if config.get(k) in (None, "")]
    if missing:
        raise RuntimeError(
            "[SmartCheck] FACE_ENGINE=arcface needs " + ", ".join(missing)
            + " (values from scripts/compare_models.py; there are no defaults).")
    settings = {}
    try:
        settings["FACE_CLAHE"] = _parse_switch(config.get("FACE_CLAHE"))
    except ValueError:
        raise RuntimeError(f"[SmartCheck] FACE_CLAHE={config.get('FACE_CLAHE')!r} must be on or off.") from None
    for key in ARCFACE_THRESHOLD_KEYS:
        try:
            value = float(config.get(key))
        except (TypeError, ValueError):
            raise RuntimeError(f"[SmartCheck] {key}={config.get(key)!r} is not a number.") from None
        if not -1.0 <= value <= 1.0:
            raise RuntimeError(f"[SmartCheck] {key}={value} is outside the cosine range [-1, 1].")
        settings[key] = value
    return settings


def threshold(key):
    """An arcface threshold from the active config (validated at startup)."""
    return validate_config(_config())[key]


def clahe_enabled():
    return validate_config(_config())["FACE_CLAHE"]


# ─── CPU budget ──────────────────────────────────────────────────────────────
# How many SCRFD / 3D-68 / ArcFace calls may run at once in this process, and
# how many CPU threads each ONNX session uses. ORT's default is one thread per
# physical core, so N parallel calls on default sessions would ask for N x cores
# threads. Measured choice: scripts/bench_face_concurrency.py --sweep.
# Process-level settings (read from the environment, not the Flask config):
# the sessions are built once and shared by every request.

def _env_int(name, default, minimum):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"[SmartCheck] {name}={raw!r} is not a whole number.") from None
    if value < minimum:
        raise RuntimeError(f"[SmartCheck] {name}={value} must be at least {minimum}.")
    return value


def infer_concurrency():
    return _env_int("FACE_INFER_CONCURRENCY", 4, 1)


def ort_threads():
    """intra-op threads per ONNX session; 0 = onnxruntime's default."""
    return _env_int("FACE_ORT_THREADS", 4, 0)


def ort_device():
    """FACE_ORT_DEVICE: "cpu" (default) or "cuda" (NVIDIA GPU, onnxruntime-gpu installed).

    cuda puts SCRFD, ArcFace, Fasnet and the ONNX anti-spoof on the GPU; 3D-68
    always stays on CPU (its pose differs up to 2.4 degrees on CUDA and enrollment
    uses that pose). Measured 2026-11-20: docs/perf-loadtest-20261120.md.
    """
    value = os.environ.get("FACE_ORT_DEVICE", "cpu").strip().lower() or "cpu"
    if value not in ("cpu", "cuda"):
        raise RuntimeError(f"[SmartCheck] FACE_ORT_DEVICE={value!r} must be cpu or cuda.")
    return value


# Models that may run on CUDA. Anything else (3D-68) is CPU only.
GPU_MODELS = ("detection", "recognition", "fasnet", "antispoof")
_cuda_ready = False


def _prepare_cuda():
    """Make the pip CUDA/cuDNN DLLs loadable, once.

    cuDNN 9 loads its engine DLLs (cudnn_engines_*64_9.dll) by name when the first
    convolution runs, so every site-packages/nvidia/*/bin folder must be on PATH;
    otherwise onnxruntime silently falls back to CPU.
    """
    global _cuda_ready
    if _cuda_ready:
        return
    import glob
    import sys
    folders = [f for root in {sys.prefix, sys.base_prefix}
               for f in glob.glob(os.path.join(root, "Lib", "site-packages", "nvidia", "*", "bin"))]
    if folders:
        os.environ["PATH"] = os.pathsep.join(folders + [os.environ.get("PATH", "")])
        for folder in folders:
            try:
                os.add_dll_directory(folder)
            except (AttributeError, OSError):
                pass
    import onnxruntime as ort
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("[SmartCheck] FACE_ORT_DEVICE=cuda but this onnxruntime has no CUDA provider "
                           "(install onnxruntime-gpu, see requirements-gpu.txt) — or set FACE_ORT_DEVICE=cpu.")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    _cuda_ready = True


def ort_providers(model):
    """Execution providers for one model (see GPU_MODELS)."""
    if ort_device() == "cuda" and model in GPU_MODELS:
        _prepare_cuda()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def check_providers(name, session):
    """Fail loudly if a session meant for the GPU is not on it (no silent CPU fallback)."""
    expected = "CUDAExecutionProvider" if ort_device() == "cuda" and name in GPU_MODELS else "CPUExecutionProvider"
    actual = session.get_providers()[0]
    if actual != expected:
        raise RuntimeError(f"[SmartCheck] {name} runs on {actual}, expected {expected} "
                           f"(FACE_ORT_DEVICE={ort_device()}); set FACE_ORT_DEVICE=cpu to start on CPU.")


def ort_session_options():
    """SessionOptions for every face/antispoof ONNX session (one source of truth)."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    threads = ort_threads()
    if threads:
        opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1      # these graphs are sequential; extra pools only add threads
    return opts


def _gate():
    global _infer_gate
    if _infer_gate is None:
        with _gate_lock:
            if _infer_gate is None:
                _infer_gate = threading.BoundedSemaphore(infer_concurrency())
    return _infer_gate


class _inference:
    """Context manager: hold one of the FACE_INFER_CONCURRENCY slots."""

    def __enter__(self):
        t0 = time.perf_counter()
        _gate().acquire()
        _wait.ms = getattr(_wait, "ms", 0.0) + (time.perf_counter() - t0) * 1000

    def __exit__(self, *exc):
        _gate().release()


def take_wait_ms():
    """Time this thread waited for an inference slot since the last call (then reset)."""
    ms = getattr(_wait, "ms", 0.0)
    _wait.ms = 0.0
    return ms


# Model names used in the timing log; buffalo_l task names map to short labels.
_MODEL_LABELS = {"detection": "scrfd", "recognition": "arcface", "landmark_3d_68": "3d68"}


def record_model_ms(name, ms):
    """Add compute time for one model to this thread's tally (timing log only)."""
    tally = getattr(_model_ms, "tally", None)
    if tally is None:
        tally = _model_ms.tally = {}
    tally[name] = tally.get(name, 0.0) + ms


def take_model_ms():
    """{model: ms} this thread spent in each model since the last call (then reset)."""
    tally = getattr(_model_ms, "tally", None) or {}
    _model_ms.tally = {}
    return tally


# ─── Model ───────────────────────────────────────────────────────────────────

def get_app():
    """The buffalo_l FaceAnalysis singleton (loaded once per process)."""
    global _app
    if _app is None:
        with _app_lock:
            if _app is None:
                from insightface.app import FaceAnalysis
                cuda = ort_device() == "cuda"
                app = FaceAnalysis(name="buffalo_l",
                                   allowed_modules=["detection", "recognition", "landmark_3d_68"],
                                   providers=ort_providers("detection"),
                                   sess_options=ort_session_options())
                # ctx_id=-1 makes insightface switch every model back to CPU
                # (session.set_providers(['CPUExecutionProvider'])), undoing CUDA.
                app.prepare(ctx_id=0 if cuda else -1, det_size=DET_SIZE)
                missing = {"detection", "recognition", "landmark_3d_68"} - set(app.models)
                if missing:
                    raise RuntimeError(f"buffalo_l is missing models: {sorted(missing)}")
                if cuda:
                    app.models["landmark_3d_68"].session.set_providers(["CPUExecutionProvider"])
                _app = app
    return _app


def warm_up():
    """Load the models and run one dummy inference through each. Returns seconds taken."""
    global _channel_order_logged
    t0 = time.perf_counter()
    app = get_app()
    with _inference():
        app.get(np.zeros((480, 640, 3), dtype=np.uint8))          # detector
        app.models["recognition"].get_feat(np.zeros((112, 112, 3), dtype=np.uint8))
    # After a real run: a CUDA failure shows up only when the first layer executes.
    det = app.det_model
    for session in [det.session, *dict(getattr(det, "resolution_sessions", None) or {}).values()]:
        check_providers("detection", session)
    check_providers("recognition", app.models["recognition"].session)
    check_providers("landmark_3d_68", app.models["landmark_3d_68"].session)
    seconds = time.perf_counter() - t0
    _log.info("[FACE_ENGINE] arcface %s warm-up %.2fs input=BGR uint8 (cv2.imdecode order) "
              "FACE_INFER_CONCURRENCY=%d FACE_ORT_THREADS=%d FACE_ORT_DEVICE=%s",
              model_version("arcface"), seconds, infer_concurrency(), ort_threads(), ort_device())
    _channel_order_logged = True
    return seconds


def ensure_bgr(img, channel_order="BGR"):
    """Return a contiguous BGR uint8 HxWx3 image; convert RGB, reject anything else."""
    global _channel_order_logged
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise TypeError("expected a uint8 HxWx3 image")
    order = str(channel_order).upper()
    if order == "RGB":
        img = img[:, :, ::-1]
    elif order != "BGR":
        raise ValueError(f"unknown channel order {channel_order!r}")
    if not _channel_order_logged:
        _log.info("[FACE_ENGINE] input channel order: BGR uint8 (callers convert at the boundary)")
        _channel_order_logged = True
    return np.ascontiguousarray(img)


def _area(bbox):
    return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))


def yaw_ratio_from_kps(kps):
    """Nose offset from the eye midpoint along the eye line, in eye distances.

    Same formula as liveness_challenge.yaw_ratio on the same 5-point layout
    (eyes, nose, mouth corners). Positive = nose toward the image's right.
    """
    a, b = np.asarray(kps[0], float), np.asarray(kps[1], float)
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    axis = right - left
    denom = float(np.dot(axis, axis))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(np.asarray(kps[2], float) - (left + right) / 2, axis) / denom)


def roll_deg_from_kps(kps):
    """Eye-line angle in degrees; positive = the image-right eye is lower."""
    a, b = np.asarray(kps[0], float), np.asarray(kps[1], float)
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    return float(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])))


def _padded(img):
    b = int(round(PAD_RETRY * max(img.shape[:2])))
    return cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0)), b


def detect(img, channel_order="BGR"):
    """SCRFD on the frame, retried on a padded copy when nothing is found.

    Returns the raw detection for analyze()/detect_main(): boxes and keypoints in
    the coordinates of "work" (the frame, or its padded copy), the padding, and the
    frame itself so a detection is only reused for the same image object.
    One detection serves both Fasnet and ArcFace in a check-in.
    """
    img = ensure_bgr(img, channel_order)
    app = get_app()
    with _inference():
        t0 = time.perf_counter()
        work, pad = img, 0
        bboxes, kpss = app.det_model.detect(img, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            work, pad = _padded(img)
            bboxes, kpss = app.det_model.detect(work, max_num=0, metric="default")
        record_model_ms("scrfd", (time.perf_counter() - t0) * 1000)
    if bboxes is None:
        bboxes = np.zeros((0, 5), dtype=np.float32)
    return {"image": img, "work": work, "pad": pad, "bboxes": bboxes, "kpss": kpss}


def _ranked(detection):
    """Indices of the detected faces, largest box first (stable, as before)."""
    bboxes = detection["bboxes"]
    return sorted(range(len(bboxes)), key=lambda i: _area(bboxes[i][:4]), reverse=True)


def _second_large(detection, order):
    bboxes = detection["bboxes"]
    return len(order) > 1 and _area(bboxes[order[1]][:4]) >= SECOND_FACE_AREA_RATIO * _area(bboxes[order[0]][:4])


def analyze(img, channel_order="BGR", clahe=None, reject_multiple=True, detection=None, pose=True):
    """The single main face of a frame: embedding, detection score, size and pose.

    Raises NoFaceError, or MultipleFacesError when a second face is at least
    SECOND_FACE_AREA_RATIO of the main one (exactly one significant face).
    reject_multiple=False takes the largest face instead (offline comparisons
    only, to match the facenet512 path's largest-face selection).
    pose=False skips 3D-68 (yaw/pitch/roll come back as None): for check-in,
    which uses the embedding only. ArcFace aligns on SCRFD's 5 keypoints, so
    the embedding is the same either way (regression 2026-11-20: 133 images,
    0 decision changes, identical similarities).
    """
    from app.services.face_service import normalize_illumination
    from insightface.app.common import Face

    img = ensure_bgr(img, channel_order)
    if clahe is None:
        clahe = clahe_enabled()
    if clahe:
        img = normalize_illumination(img)
    # Reuse the caller's detection only for this very frame without CLAHE
    # (a detection on the raw frame does not describe the CLAHE image).
    if detection is None or clahe or detection.get("image") is not img:
        detection = detect(img)
    order = _ranked(detection)
    if not order:
        raise NoFaceError()
    second_large = _second_large(detection, order)
    if second_large and reject_multiple:
        raise MultipleFacesError()
    # Pose and embedding for the main face only: FaceAnalysis.get ran every model
    # on every detected face, but only the main face's results are used; other
    # faces count through their box size (the second-face rule) alone.
    i = order[0]
    bboxes, kpss, work, pad = detection["bboxes"], detection["kpss"], detection["work"], detection["pad"]
    main = Face(bbox=bboxes[i, 0:4], kps=None if kpss is None else kpss[i], det_score=bboxes[i, 4])
    app = get_app()
    with _inference():
        for taskname, model in app.models.items():
            if taskname == "detection" or (taskname == "landmark_3d_68" and not pose):
                continue
            t0 = time.perf_counter()
            model.get(work, main)
            record_model_ms(_MODEL_LABELS.get(taskname, taskname), (time.perf_counter() - t0) * 1000)
    bbox = main.bbox - pad
    kps = np.asarray(main.kps, dtype=float) - pad
    x1, y1, x2, y2 = (float(v) for v in bbox)
    pitch, yaw, roll = (float(v) for v in main.pose) if pose else (None, None, None)
    embedding = np.asarray(main.normed_embedding, dtype=np.float32)
    return {
        "embedding": embedding,
        "det_score": float(main.det_score),
        "face_px": int(round(y2 - y1)),          # detection box height
        "bbox": (x1, y1, x2, y2),
        "kps": kps,
        "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll,
        "yaw_ratio": yaw_ratio_from_kps(kps),
        "eye_roll_deg": roll_deg_from_kps(kps),
        "faces": len(order), "second_large_face": bool(second_large),
    }


def detect_main(img, channel_order="BGR", detection=None):
    """SCRFD only (no embedding, no pose): bbox, 5 keypoints and score of the largest face.

    For callers that only need the face box, such as anti-spoof. Raises
    NoFaceError or MultipleFacesError under the same rules as analyze().
    The result's "detection" can be passed to analyze() for the same frame so
    SCRFD runs once.
    """
    img = ensure_bgr(img, channel_order)
    if detection is None or detection.get("image") is not img:
        detection = detect(img)
    order = _ranked(detection)
    if not order:
        raise NoFaceError()
    if _second_large(detection, order):
        raise MultipleFacesError()
    main = detection["bboxes"][order[0]]
    kpss, pad = detection["kpss"], detection["pad"]
    return {"bbox": tuple(float(v) - pad for v in main[:4]), "det_score": float(main[4]),
            "kps": None if kpss is None else np.asarray(kpss[order[0]], dtype=float) - pad,
            "detection": detection}


# A face partly outside the photo (only the eyes, or half the face) still matched at
# 0.62-0.89 in a test on cropped LFW faces (2026-12-01), so check-in needs the whole
# face in the frame. Whole close-up faces had at most 1% of the box outside; the top
# may lose a little forehead, which carries little identity.
FACE_CUT_TOP_MAX = 0.10      # share of box height allowed above the photo
FACE_CUT_SIDE_MAX = 0.03     # share allowed below (chin) or past either side


def face_cut_off(bbox, img_shape):
    """The side where the face box leaves the photo ('top', 'bottom', 'left', 'right'), or None."""
    h, w = img_shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cuts = {"bottom": (y2 - h) / bh - FACE_CUT_SIDE_MAX, "top": -y1 / bh - FACE_CUT_TOP_MAX,
            "left": -x1 / bw - FACE_CUT_SIDE_MAX, "right": (x2 - w) / bw - FACE_CUT_SIDE_MAX}
    side, over = max(cuts.items(), key=lambda kv: kv[1])
    return side if over > 0 else None


def box_xywh(face, img_shape):
    """The detection box as clipped integer (x, y, w, h), the layout Fasnet expects."""
    h, w = img_shape[:2]
    x1, y1, x2, y2 = face["bbox"]
    x, y = max(0, int(x1)), max(0, int(y1))
    return x, y, max(1, min(w - x - 1, int(x2 - x1))), max(1, min(h - y - 1, int(y2 - y1)))


# ─── Route-facing API (same signature as face_service.extract_embedding) ─────

def extract_embedding(base64_image, include_metadata=False):
    """Decode → (CLAHE if configured) → embedding of the main face as a list of floats."""
    from app.services import face_service

    img = face_service._decode_image(base64_image)
    face = analyze(img)
    embedding = [float(v) for v in face["embedding"]]
    if not include_metadata:
        return embedding
    x, y, w, h = box_xywh(face, img.shape)
    return embedding, {
        "detector_crop": {"x": x, "y": y, "w": w, "h": h},
        "det_score": round(face["det_score"], 4), "face_px": face["face_px"],
        "yaw_deg": round(face["yaw_deg"], 1), "model_version": model_version("arcface"),
    }
