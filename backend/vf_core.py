"""
vf_core.py - shared helpers used by the Colab notebook, vf_v2.py and app.py:
video reading, face detection, dataset split and timeline merging.
"""
import os, random
import numpy as np
import cv2
import torch

LABELS = {"REAL": 0, "FAKE": 1}
COMPS = {"c0": 0, "c23": 1, "c40": 2}
ID2LABEL = {v: k for k, v in LABELS.items()}
ID2COMP = {v: k for k, v in COMPS.items()}
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def make_splits(df, seed=42, train=0.70, val=0.15):
    """Group split by source_id: every compressed copy of a source stays together."""
    from sklearn.model_selection import GroupShuffleSplit
    df = df.copy()
    g = df["source_id"].values
    gss = GroupShuffleSplit(1, train_size=train, random_state=seed)
    tr_idx, rest_idx = next(gss.split(df, groups=g))
    rest = df.iloc[rest_idx]
    gss2 = GroupShuffleSplit(1, train_size=val / (1 - train), random_state=seed)
    va_i, te_i = next(gss2.split(rest, groups=rest["source_id"].values))
    df["split"] = ""
    df.iloc[tr_idx, df.columns.get_loc("split")] = "train"
    df.iloc[rest_idx[va_i], df.columns.get_loc("split")] = "val"
    df.iloc[rest_idx[te_i], df.columns.get_loc("split")] = "test"
    return df

def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Cannot open video (corrupt or unsupported).")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 0
    info = dict(frames=n, fps=round(fps, 2), width=int(cap.get(3)), height=int(cap.get(4)),
                duration=round(n / fps, 2) if fps else 0.0)
    cap.release()
    return info

def sample_frames(path, n, start=0, end=None):
    """n frames at uniform intervals inside the frame range [start, end) (RGB uint8)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total <= 0:
        raise ValueError("Cannot read video frames.")
    end = total if end is None else min(int(end), total)
    start = max(0, min(int(start), end - 1))
    idx = np.linspace(start, end - 1, n + 2)[1:-1].astype(int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError("No decodable frames.")
    while len(frames) < n:
        frames.append(frames[-1])
    return frames


_mtcnn = None
def detect_face_box(frame):
    """Returns [x1,y1,x2,y2] or None. Uses facenet-pytorch MTCNN if installed."""
    global _mtcnn
    try:
        if _mtcnn is None:
            from facenet_pytorch import MTCNN
            original_load = torch.load
            torch.load = lambda *a, **k: original_load(*a, **{**k, "weights_only": False})
            try:
                _mtcnn = MTCNN(keep_all=False, device="cuda" if torch.cuda.is_available() else "cpu")
            finally:
                torch.load = original_load
        boxes, _ = _mtcnn.detect(frame)
        if boxes is not None and len(boxes):
            return boxes[0]
    except Exception as e:
        print("Face detection failed:", e)
    return None

def merge_segments(points, threshold=0.4):
    """Merge consecutive windows whose P(FAKE) >= threshold into suspicious segments."""
    segs, cur = [], None
    for p in points:
        if p["p_fake"] >= threshold:
            if cur is None:
                cur = dict(start=p["start"], end=p["end"], peak=p["p_fake"])
            else:
                cur["end"] = p["end"]; cur["peak"] = max(cur["peak"], p["p_fake"])
        elif cur is not None:
            segs.append(cur); cur = None
    if cur is not None:
        segs.append(cur)
    return segs
