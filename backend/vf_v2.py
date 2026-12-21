"""
vf_v2.py - helpers for the v2 pipeline (fine-tuned CNN on face frames + native-resolution DCT).
Needs vf_core.py in the same folder (reuses video reading + face detection).
"""
import os
import cv2
import numpy as np
from scipy.fft import dctn

N_FRAMES, CROP, JPG_Q, MARGIN = 16, 224, 90, 0.30


def _frame_dct(rgb, block=8):
    """Block DCT on the NATIVE-resolution frame (no resizing: resizing destroys codec block patterns).
    Returns 128 values: mean log|coef| (64) + fraction of ~zero coefs (64) per 8x8 frequency position."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) - 128.0
    h, w = g.shape
    g = g[:h // block * block, :w // block * block]
    b = g.reshape(h // block, block, w // block, block).transpose(0, 2, 1, 3)
    a = np.abs(dctn(b, axes=(2, 3), norm="ortho"))
    return np.concatenate([np.log1p(a).mean((0, 1)).ravel(), (a < 0.5).mean((0, 1)).ravel()])


def native_dct_stats(frames):
    return np.mean([_frame_dct(f) for f in frames], axis=0).astype(np.float32)      # (128,)


def face_crops(frames, box, size=CROP, margin=MARGIN):
    h, w = frames[0].shape[:2]
    if box is not None:
        x1, y1, x2, y2 = box
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * (1 + margin) / 2
    else:
        cx, cy, s = w / 2, h / 2, min(h, w) / 2
    x1, x2, y1, y2 = int(max(cx - s, 0)), int(min(cx + s, w)), int(max(cy - s, 0)), int(min(cy + s, h))
    return [cv2.resize(f[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA) for f in frames]


def extract_video(path, out_path, n=N_FRAMES):
    """One pass over a video -> one small .npz: JPEG face crops + native DCT stats + bits-per-pixel."""
    import vf_core as vf
    frames = vf.sample_frames(path, n)                  # native resolution RGB
    info = vf.video_info(path)
    box = None
    for f in frames:
        box = vf.detect_face_box(f)
        if box is not None:
            break
    bufs = [cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPG_Q])[1].tobytes()
            for c in face_crops(frames, box)]
    off = np.cumsum([0] + [len(b) for b in bufs])
    bpp = os.path.getsize(path) * 8 / max(1, info["frames"] * info["width"] * info["height"])
    np.savez(out_path, jpg=np.frombuffer(b"".join(bufs), np.uint8), off=off,
             dct=native_dct_stats(frames), bpp=np.float32(bpp), face=box is not None)


def load_jpgs(z):
    jpg, off = z["jpg"], z["off"]
    return [cv2.cvtColor(cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for i in range(len(off) - 1)]


# ===================================================== inference (used by app.py)
class V2Predictor:
    """Task 1: fine-tuned EfficientNet-B0 on 16 face crops (mean frame probability).
       Task 2: classifier on native-resolution DCT stats (DCT-only: does not depend on file size).
       Task 3: same network on overlapping windows."""
    version = "vf-v2.0"

    def __init__(self, forgery_pt, clf_path, metrics_json=None, device=None):
        import json, joblib, torch, torchvision, sys
        try:
            import sklearn._loss._loss
            if '_loss' not in sys.modules:
                sys.modules['_loss'] = sklearn._loss._loss
        except Exception:
            pass
        self.torch, self.dev = torch, (device or ("cuda" if torch.cuda.is_available() else "cpu"))
        net = torchvision.models.efficientnet_b0(weights=None)
        net.classifier[1] = torch.nn.Linear(1280, 2)
        net.load_state_dict(torch.load(forgery_pt, map_location=self.dev))
        self.net = net.to(self.dev).eval()
        self.clf, self.cols = joblib.load(clf_path)
        self.thr = 0.4
        if os.getenv("FORGERY_THRESHOLD"):                   # manual override, e.g. 0.4
            self.thr = float(os.getenv("FORGERY_THRESHOLD"))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def _frame_probs(self, crops):
        torch = self.torch
        rt = []                                     # same JPEG round-trip as the training cache
        for c in crops:
            b = cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPG_Q])[1]
            rt.append(cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        x = torch.from_numpy(np.stack(rt)).permute(0, 3, 1, 2).float().div(255).to(self.dev)
        with torch.no_grad():
            return self.net((x - self.mean) / self.std).softmax(1)[:, 1].cpu().numpy()

    @staticmethod
    def _box(frames):
        import vf_core as vf
        for f in frames:
            b = vf.detect_face_box(f)
            if b is not None:
                return b
        return None

    def predict(self, path):
        import vf_core as vf
        frames = vf.sample_frames(path, N_FRAMES)
        box = self._box(frames)
        p = float(self._frame_probs(face_crops(frames, box)).mean())
        pc = self.clf.predict_proba(native_dct_stats(frames)[self.cols][None])[0]
        fl = "FAKE" if p >= self.thr else "REAL"
        ci = int(np.argmax(pc))
        return dict(
            forgery=dict(label=fl, score=p if fl == "FAKE" else 1 - p, probs={"REAL": 1 - p, "FAKE": p}),
            compression=dict(label=vf.ID2COMP[int(self.clf.classes_[ci])], score=float(pc[ci]),
                             probs={vf.ID2COMP[int(c)]: float(q) for c, q in zip(self.clf.classes_, pc)}),
            face_found=box is not None, model_version=self.version)

    def timeline(self, path, n_windows=10, overlap=0.5, threshold=None):
        import vf_core as vf
        thr = self.thr if threshold is None else threshold
        info = vf.video_info(path)
        total, fps, n = info["frames"], (info["fps"] or 25.0), N_FRAMES
        K = max(1, min(n_windows, total // n))
        L = total / (1 + (K - 1) * (1 - overlap)); stride = L * (1 - overlap)
        pts = []
        for k in range(K):
            s, e = int(k * stride), int(min(total, k * stride + L))
            frames = vf.sample_frames(path, n, s, e)
            box = self._box(frames)
            pts.append(dict(start=round(s / fps, 2), end=round(e / fps, 2),
                            p_fake=float(self._frame_probs(face_crops(frames, box)).mean()), face_found=box is not None))
        pf = [q["p_fake"] for q in pts]
        return dict(points=pts, segments=vf.merge_segments(pts, thr), threshold=thr,
                    peak=max(pf), mean=sum(pf) / len(pf), n_windows=K, overlap=overlap)


# ===================================================== explainability (reasons for the verdict)
def _prep_tensor(pred, crops):
    rt = []
    for c in crops:
        b = cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPG_Q])[1]
        rt.append(cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    x = pred.torch.from_numpy(np.stack(rt)).permute(0, 3, 1, 2).float().div(255).to(pred.dev)
    return (x - pred.mean) / pred.std


def explain(pred, path, out_dir=".", top_k=3):
    """Grad-CAM on the FAKE logit for the top_k most suspicious of the 16 sampled frames.
    Shows WHERE the network looked. It is attention, not proof of a specific manipulation."""
    import vf_core as vf
    torch = pred.torch
    info = vf.video_info(path); fps = info["fps"] or 25.0
    frames = vf.sample_frames(path, N_FRAMES)
    idx = np.linspace(0, max(info["frames"] - 1, 0), N_FRAMES + 2)[1:-1].astype(int)
    box = pred._box(frames); crops = face_crops(frames, box)
    probs = pred._frame_probs(crops)
    layer, items = pred.net.features[-1], []
    os.makedirs(out_dir, exist_ok=True)
    for rank, i in enumerate(np.argsort(-probs)[:top_k]):
        acts, grads = {}, {}
        def fh(m, inp, out):
            acts["a"] = out
            out.register_hook(lambda g: grads.__setitem__("g", g))
        h = layer.register_forward_hook(fh)
        try:
            with torch.enable_grad():
                pred.net.zero_grad()
                pred.net(_prep_tensor(pred, crops[i:i + 1]))[0, 1].backward()
        finally:
            h.remove()
        w = grads["g"].mean((2, 3), keepdim=True)
        cam = torch.relu((w * acts["a"]).sum(1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (CROP, CROP)); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        over = (0.55 * crops[i] + 0.45 * heat).astype(np.uint8)
        png = os.path.join(out_dir, f"cam_{rank}.png")
        cv2.imwrite(png, cv2.cvtColor(np.hstack([crops[i], over]), cv2.COLOR_RGB2BGR))
        tot = cam.sum() + 1e-8
        items.append(dict(rank=rank, frame_index=int(i), time=round(float(idx[i] / fps), 2), p_fake=float(probs[i]), png=png,
                          upper=float(cam[:75].sum() / tot), middle=float(cam[75:150].sum() / tot),
                          lower=float(cam[150:].sum() / tot), outer=float(1 - cam[45:179, 45:179].sum() / tot),
                          crop=crops[i], cam=cam))
    return dict(frames=items, frame_probs=[float(p) for p in probs], face_found=box is not None)


_REGION = {"upper": "eyes/forehead area", "middle": "nose/cheek area", "lower": "mouth/chin area"}


def build_reasons(out, tl, ex, thr, metrics=None):
    """Evidence statements built ONLY from measured values (no invented artifacts)."""
    probs = np.array(ex["frame_probs"]); n = len(probs); k = int((probs >= thr).sum())
    pf = out["forgery"]["probs"]["FAKE"]; lab = out["forgery"]["label"]
    R = [f"Overall P(FAKE) is {pf*100:.1f}% against a decision threshold of {thr:.2f}, so the video is labelled {lab}.",
         f"{k} of {n} sampled frames scored at or above the threshold; frame scores range from "
         f"{probs.min()*100:.0f}% to {probs.max()*100:.0f}%."]
    if tl:
        if tl["segments"]:
            R.append("Timeline: " + "; ".join(f"{s['start']:.1f}s to {s['end']:.1f}s (peak {s['peak']*100:.0f}%)"
                                              for s in tl["segments"]) + " scored above the threshold.")
        else:
            R.append(f"Timeline: no window reached the threshold (highest window score {tl['peak']*100:.0f}%).")
    fr = ex["frames"]
    if fr:
        avg = {r: float(np.mean([f[r] for f in fr])) for r in ("upper", "middle", "lower")}
        top = max(avg, key=avg.get)
        where = (f"concentrated in the {_REGION[top]} ({avg[top]*100:.0f}% of attention; an even spread would be 33%)"
                 if avg[top] >= 0.45 else "spread across the face without one dominant region")
        R.append(f"Attention maps (Grad-CAM) of the {len(fr)} highest-scoring frames show the model's FAKE score {where}. "
                 f"{np.mean([f['outer'] for f in fr])*100:.0f}% of attention lies in the outer band of the face crop "
                 f"(that band covers 64% of its area). Regions are approximate because crops are not landmark-aligned.")
    comp = out["compression"]["label"]
    acc = ((metrics or {}).get("forgery_by_compression", {}).get(comp, {}) or {}).get("accuracy")
    if acc is not None:
        R.append(f"Reliability: the predicted compression level is {comp}; on the held-out test set the forgery "
                 f"accuracy at this level was {acc*100:.1f}%" + (", so treat this result with extra caution." if acc < 0.9 else "."))
    if not out.get("face_found", True):
        R.append("No face was detected, so a centre crop was used and the result is less reliable.")
    R.append("These items show where the score came from. They are not proof of a specific manipulation technique.")
    return R
