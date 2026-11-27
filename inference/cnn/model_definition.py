"""From-scratch NumPy implementation of the submitted "Modern-LeNet".
File layout:
    preprocessing   polarity_fix / bilinear_sample / deskew / Preprocessor / read_png
    layer kernels   im2col_indices / conv / maxpool / batchnorm / fc / relu / dropout
    the network     init_params / count_params / build_indices / forward / backward
    training bits   softmax_cross_entropy / init_opt_state / optimizer_step / step_lr
"""

from __future__ import annotations

import numpy as np

# Public API (imported by train.py and submission.py).
__all__ = [
    "BN_EPS", "BN_MOMENTUM", "PRESETS",
    "im2col_indices", "conv_forward", "conv_backward",
    "maxpool_forward", "maxpool_backward",
    "bn2d_forward", "bn2d_backward",
    "fc_forward", "fc_backward", "relu_backward",
    "dropout_forward", "dropout_backward",
    "init_params", "count_params", "learnable_keys", "build_indices",
    "forward", "backward", "predict_logits", "softmax_cross_entropy",
    "Preprocessor", "polarity_fix", "deskew", "bilinear_sample", "warp_affine", "read_png",
    "init_opt_state", "optimizer_step", "step_lr",
]



# --- Batch normalisation ---
BN_EPS = 1e-5        # added inside the square root, as in the standard formulation
BN_MOMENTUM = 0.99   # decay for the running mean/variance (higher = slower update)

# --- Geometry / preprocessing defaults ---
H = W = 28           # MNIST image side length
CENTER = (H - 1) / 2.0                 # pixel-space image centre used by the warps
DESKEW_MIN_DEG = 0.5                  # slants below this are treated as upright
DESKEW_MIN_RAD = np.deg2rad(DESKEW_MIN_DEG)
DESKEW_MODE = "horizontal"             # estimate the slant from mu11 / mu20
DESKEW_DELTA = "preserve"              # keep the centroid where it is (vs "center")

# Cached (row, column) coordinate grids, broadcast as [1, H, W] later.
_RC = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")


# Network presets: conv channels, optional hidden FC width, dropout keep probability.
PRESETS = {
    "M": dict(c1=32, c2=64, hidden=128, keep_p=0.7),   # submitted model
    "S": dict(c1=16, c2=32, hidden=0, keep_p=0.7),     # smaller / faster variant
}



def polarity_fix(a):
    a = np.asarray(a)
    n = a.shape[0]
    border = np.concatenate(          # the 2-pixel frame, i.e. background
        [a[:, :2, :].reshape(n, -1), a[:, -2:, :].reshape(n, -1),
         a[:, :, :2].reshape(n, -1), a[:, :, -2:].reshape(n, -1)], axis=1)
    border_mean = border.mean(axis=1)
    center_mean = a[:, 4:24, 4:24].reshape(n, -1).mean(axis=1)   # inner region, i.e. ink
    flip = border_mean > center_mean
    if not flip.any():
        return a
    out = a.copy()
    out[flip] = (255 - out[flip].astype(np.int16)).astype(np.uint8)
    return out


def bilinear_sample(X, rs, cs):
    n, Hi, Wi = X.shape
    assert rs.shape == (n, Hi, Wi) and cs.shape == (n, Hi, Wi)
    r0 = np.floor(rs).astype(np.int64)
    c0 = np.floor(cs).astype(np.int64)
    dr = (rs - r0).astype(np.float32)
    dc = (cs - c0).astype(np.float32)
    Xf = X.reshape(n, -1)

    def _corner(ri, ci, w):          # one neighbour, zeroed if out of range
        rim = np.clip(ri, 0, Hi - 1)
        cim = np.clip(ci, 0, Wi - 1)
        flat = (rim * Wi + cim).reshape(n, -1)
        v = np.take_along_axis(Xf, flat, axis=1).reshape(n, Hi, Wi)
        valid = (ri >= 0) & (ri <= Hi - 1) & (ci >= 0) & (ci <= Wi - 1)
        return v * (w * valid)

    # Weighted sum of the four neighbouring pixels.
    out = (_corner(r0, c0, (1.0 - dr) * (1.0 - dc))
           + _corner(r0, c0 + 1, (1.0 - dr) * dc)
           + _corner(r0 + 1, c0, dr * (1.0 - dc))
           + _corner(r0 + 1, c0 + 1, dr * dc))
    return out.astype(np.float32, copy=False)


def warp_affine(X, A_inv, t):
    n = X.shape[0]
    A_inv = np.asarray(A_inv, dtype=np.float64).reshape(n, 2, 2)
    t = np.asarray(t, dtype=np.float64).reshape(n, 2)
    R, C = _RC[0][None, :, :], _RC[1][None, :, :]
    ur = R - t[:, 0, None, None]
    uc = C - t[:, 1, None, None]
    a00 = A_inv[:, 0, 0][:, None, None]
    a01 = A_inv[:, 0, 1][:, None, None]
    a10 = A_inv[:, 1, 0][:, None, None]
    a11 = A_inv[:, 1, 1][:, None, None]
    return bilinear_sample(X, a00 * ur + a01 * uc, a10 * ur + a11 * uc)


def moments_2nd(x01):
    w = np.maximum(x01, 0.0).astype(np.float64)
    mass = w.sum(axis=(1, 2))
    safe = np.where(mass > 0, mass, 1.0)
    R, C = _RC[0][None, :, :], _RC[1][None, :, :]
    rbar = (w * R).sum(axis=(1, 2)) / safe
    cbar = (w * C).sum(axis=(1, 2)) / safe
    dr = R - rbar[:, None, None]
    dc = C - cbar[:, None, None]
    return dict(mu20=(dr * dr * w).sum(axis=(1, 2)) / safe,
                mu02=(dc * dc * w).sum(axis=(1, 2)) / safe,
                mu11=(dr * dc * w).sum(axis=(1, 2)) / safe,
                rbar=rbar, cbar=cbar, mass=mass)


def deskew(x01, mode=DESKEW_MODE, delta_mode=DESKEW_DELTA, clip=None,
           min_rad=DESKEW_MIN_RAD, stats=None):
    n = x01.shape[0]
    m = moments_2nd(x01)

    if mode == "horizontal":
        # Regression of column on row: tan(theta) = cov(r,c) / var(r).
        tan_a = m["mu11"] / np.maximum(m["mu20"], 1e-9)
        alpha = np.arctan(tan_a)
    elif mode == "vertical":
        tan_a = m["mu11"] / np.maximum(m["mu02"], 1e-9)
        alpha = np.arctan(tan_a)
    elif mode == "doc":
        # Principal axis of the covariance matrix.
        denom = m["mu20"] - m["mu02"]
        tiny = np.abs(denom) < 1e-9
        alpha = np.where(tiny, np.sign(m["mu11"]) * (np.pi / 4.0),
                         0.5 * np.arctan(2.0 * m["mu11"] / np.where(tiny, 1.0, denom)))
        tan_a = np.where(np.abs(alpha) < min_rad, 0.0, np.tan(alpha))
    else:
        raise ValueError(f"unknown deskew mode: {mode}")

    if clip is not None:
        tan_a = np.clip(tan_a, -float(clip), float(clip))
        alpha = np.arctan(tan_a)
    # Nearly upright digits are left exactly as they are (avoids resampling noise).
    skip = np.abs(alpha) < min_rad
    tan_a = np.where(skip, 0.0, tan_a)

    # Translation part. "preserve" shears about the centroid (no recentring);
    # "center" additionally moves the centroid to the image centre.
    if mode == "horizontal":
        d_r = np.zeros(n, dtype=np.float64) if delta_mode == "preserve" else CENTER - m["rbar"]
        d_c = tan_a * m["rbar"] + (CENTER - m["cbar"] if delta_mode == "center" else 0.0)
    else:
        d_r = tan_a * m["cbar"] + (CENTER - m["rbar"] if delta_mode == "center" else 0.0)
        d_c = np.zeros(n, dtype=np.float64) if delta_mode == "preserve" else CENTER - m["cbar"]

    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0
    A_inv[:, 1, 1] = 1.0
    if mode == "horizontal":
        A_inv[:, 1, 0] = tan_a
    else:
        A_inv[:, 0, 1] = tan_a
    out = warp_affine(x01, A_inv, np.stack([d_r, d_c], axis=1))

    dead = m["mass"] <= 0          # all-black images: no slant, no shift
    if dead.any():
        out[dead] = x01[dead]

    st = dict(n=int(n), skipped=int(skip.sum()), skip_ratio=float(skip.mean()),
              alpha_deg_abs_mean=float(np.mean(np.abs(np.rad2deg(alpha)))),
              alpha_deg_abs_p95=float(np.percentile(np.abs(np.rad2deg(alpha)), 95)))
    if stats is not None:
        stats["deskew"] = st
    return out, st


def center_by_centroid(x01):
    n = x01.shape[0]
    m = moments_2nd(x01)
    # Integer shifts avoid another bilinear resampling of the digit.
    shift_r = np.round(CENTER - m["rbar"]).astype(np.float64)
    shift_c = np.round(CENTER - m["cbar"]).astype(np.float64)
    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0
    A_inv[:, 1, 1] = 1.0
    out = warp_affine(x01, A_inv, np.stack([shift_r, shift_c], axis=1))
    dead = m["mass"] <= 0
    if dead.any():
        out[dead] = x01[dead]
    return out


class Preprocessor:
    def __init__(self, deskew=True, centering=False, deskew_mode=DESKEW_MODE,
                 delta_mode=DESKEW_DELTA, clip=None, std_mode="global",
                 sigma_floor=1e-6, chunk=8000):
        self.deskew_on = bool(deskew)
        self.centering_on = bool(centering)
        self.deskew_mode = deskew_mode
        self.delta_mode = delta_mode
        self.clip = None if clip is None else float(clip)
        self.std_mode = std_mode
        self.sigma_floor = float(sigma_floor)
        self.chunk = int(chunk)          # images processed per pass (memory bound)
        self.mu = None
        self.sigma = None
        self.stats = {}
        self.fitted = False

    @staticmethod
    def _to01(imgs_u8):
        """uint8 [n,28,28] -> float32 in [0,1], after fixing the polarity."""
        imgs_u8 = np.asarray(imgs_u8)
        assert imgs_u8.ndim == 3 and imgs_u8.shape[1:] == (28, 28), \
            f"expected (n,28,28), got {imgs_u8.shape}"
        return polarity_fix(imgs_u8).astype(np.float32) / 255.0

    def _geometry(self, x01):
        """Geometric stage, shared by fit and transform."""
        if self.deskew_on:
            x01, st = deskew(x01, mode=self.deskew_mode, delta_mode=self.delta_mode,
                             clip=self.clip, stats=self.stats)
        if self.centering_on:
            x01 = center_by_centroid(x01)
        return x01

    def transform(self, imgs_u8):
        """Raw uint8 [n,28,28] -> standardised float32 [n,1,28,28]."""
        n = len(imgs_u8)
        out = np.empty((n, 1, 28, 28), dtype=np.float32)
        for s in range(0, n, self.chunk):
            x01 = self._geometry(self._to01(imgs_u8[s:s + self.chunk]))
            # 1e-8 guards against a degenerate sigma; [:, None] adds the NCHW channel axis.
            out[s:s + self.chunk] = ((x01 - self.mu) / (self.sigma + 1e-8)).astype(np.float32)[:, None]
        return out

    def transform_stage(self, x01):
        """Transform images already in [0,1] (used after augmentation)."""
        x01 = np.asarray(x01, dtype=np.float32)
        assert x01.ndim == 3 and x01.shape[1:] == (28, 28)
        x01 = self._geometry(x01)
        return ((x01 - self.mu) / (self.sigma + 1e-8)).astype(np.float32)[:, None]

    def fit(self, train_u8):
        s = sq = 0.0
        cnt = 0
        for i in range(0, len(train_u8), self.chunk):
            x01 = self._geometry(self._to01(train_u8[i:i + self.chunk])).astype(np.float64)
            s += float(x01.sum())
            sq += float((x01 * x01).sum())
            cnt += int(x01.size)
        n = max(cnt, 1)
        mu = s / n
        var = max(sq / n - mu * mu, 0.0)   # clamp: E[x^2] - E[x]^2 can go slightly negative
        if self.std_mode == "none":        # keep data in [0,1], no standardisation
            self.mu, self.sigma = np.float32(0.0), np.float32(1.0)
        else:
            self.mu = np.float32(mu)
            self.sigma = np.float32(max(np.sqrt(var), self.sigma_floor))   # floor avoids /0
        self.fitted = True
        self.stats["mu"] = float(self.mu)
        self.stats["sigma"] = float(self.sigma)
        self.stats["fit_n"] = int(len(train_u8))
        return float(self.mu), float(self.sigma)

    def save(self, path):
        """Persist the fitted statistics and the preprocessing configuration."""
        np.savez(path, mu=self.mu, sigma=self.sigma, mode=np.array(self.std_mode),
                 sigma_floor=np.float64(self.sigma_floor),
                 deskew=np.array(self.deskew_on), centering=np.array(self.centering_on),
                 deskew_mode=np.array(self.deskew_mode), delta_mode=np.array(self.delta_mode),
                 clip=np.array(-1.0 if self.clip is None else self.clip))   # -1 encodes "no clip"

    @classmethod
    def load(cls, path):
        """Rebuild a fitted Preprocessor from the arrays written by `save`."""
        with np.load(path, allow_pickle=False) as archive:
            clip = float(archive["clip"])
            pre = cls(deskew=bool(archive["deskew"]), centering=bool(archive["centering"]),
                      deskew_mode=str(archive["deskew_mode"]), delta_mode=str(archive["delta_mode"]),
                      clip=(None if clip < 0 else clip), std_mode=str(archive["mode"]),
                      sigma_floor=float(archive["sigma_floor"]))
            pre.mu = archive["mu"]
            pre.sigma = archive["sigma"]
        pre.fitted = True
        return pre

    def config(self):
        """Human-readable description of the pipeline (stored in run summaries)."""
        return dict(
            order="uint8(28,28) > polarity > /255 > [aug] > deskew > [centering] > standardise > NCHW",
            deskew=self.deskew_on, deskew_mode=self.deskew_mode,
            deskew_delta_mode=self.delta_mode, deskew_clip=("none" if self.clip is None else self.clip),
            deskew_min_deg=DESKEW_MIN_DEG, centering=self.centering_on,
            standardize=self.std_mode, mu=float(self.mu), sigma=float(self.sigma),
            pca=False, whitening=False)


def read_png(path):
    from PIL import Image
    with Image.open(path) as source:
        if source.mode in ("RGBA", "LA", "P"):     # flatten transparency onto white
            image = source.convert("RGBA")
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, image).convert("L")
        else:
            image = source.convert("L")
        if image.size != (28, 28):
            image = image.resize((28, 28), Image.Resampling.BILINEAR)
        return np.array(image, dtype=np.uint8, copy=True)




def im2col_indices(C, Hh, Ww, kh, kw, stride=1, pad=0):
    Hp, Wp = Hh + 2 * pad, Ww + 2 * pad
    if (Hh + 2 * pad - kh) < 0 or (Ww + 2 * pad - kw) < 0:
        raise ValueError(f"kernel {kh}x{kw} larger than padded input {Hp}x{Wp}")
    Ho = 1 + (Hh + 2 * pad - kh) // stride
    Wo = 1 + (Ww + 2 * pad - kw) // stride
    # Axis indices for channel, kernel row/col and output row/col; broadcasting
    # builds every (channel, kernel position, output position) combination.
    c = np.arange(C).reshape(C, 1, 1, 1, 1)
    a = np.arange(kh).reshape(1, kh, 1, 1, 1)
    b = np.arange(kw).reshape(1, 1, kw, 1, 1)
    i = np.arange(Ho).reshape(1, 1, 1, Ho, 1)
    j = np.arange(Wo).reshape(1, 1, 1, 1, Wo)
    idx = ((c * Hp + (i * stride + a)) * Wp + (j * stride + b))
    return np.ascontiguousarray(idx.reshape(C * kh * kw, Ho * Wo)), Ho, Wo


def conv_forward(X, W, b, stride=1, pad=0, indices=None):
    N, C, Hh, Ww = X.shape
    F, Ck, kh, kw = W.shape
    assert Ck == C, f"kernel channels {Ck} != input channels {C}"
    idx, Ho, Wo = indices if indices is not None else im2col_indices(C, Hh, Ww, kh, kw, stride, pad)
    Xp = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant") if pad else X
    cols = Xp.reshape(N, C * (Hh + 2 * pad) * (Ww + 2 * pad))[:, idx]   # gather patches
    cols = cols.transpose(0, 2, 1).reshape(N * Ho * Wo, C * kh * kw)     # rows = patches
    Wr = W.reshape(F, C * kh * kw)                                       # one filter per row
    out = cols @ Wr.T + b.reshape(1, F)                                  # (N*Ho*Wo, F)
    Y = out.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)     # back to NCHW
    return Y, (cols, Wr, X.shape, W.shape, (Ho, Wo), idx, pad, stride)


def conv_backward(dY, cache):
    cols, Wr, xshape, wshape, (Ho, Wo), idx, pad, stride = cache
    N, C, Hh, Ww = xshape
    F, Ck, kh, kw = wshape
    dYf = dY.transpose(0, 2, 3, 1).reshape(N * Ho * Wo, F)      # rows = patches
    dW = (dYf.T @ cols).reshape(F, Ck, kh, kw)
    db = dYf.sum(axis=0)
    dcols = (dYf @ Wr).reshape(N, Ho * Wo, C * kh * kw).transpose(0, 2, 1)
    Hp, Wp = Hh + 2 * pad, Ww + 2 * pad
    dXp_flat = np.zeros((N, C * Hp * Wp), dtype=dcols.dtype)
    # A pixel appears in several windows, so its gradients must accumulate.
    for n in range(N):
        np.add.at(dXp_flat[n], idx, dcols[n])          # accumulate, never assign
    dXp = dXp_flat.reshape(N, C, Hp, Wp)
    dX = dXp[:, :, pad:pad + Hh, pad:pad + Ww] if pad else dXp
    return np.ascontiguousarray(dX), dW, db


def _windows(X, kh, kw, stride):
    """Zero-copy view of every pooling window, shape [N,C,Ho,Wo,kh,kw]."""
    N, C, Hh, Ww = X.shape
    Ho = 1 + (Hh - kh) // stride
    Wo = 1 + (Ww - kw) // stride
    if Ho <= 0 or Wo <= 0:
        raise ValueError(f"pool window {kh}x{kw} larger than input {Hh}x{Ww}")
    s = X.strides
    return np.lib.stride_tricks.as_strided(
        X, shape=(N, C, Ho, Wo, kh, kw),
        strides=(s[0], s[1], s[2] * stride, s[3] * stride, s[2], s[3]), writeable=False)


def maxpool_forward(X, kh=2, kw=2, stride=2):
    """Max over each window; the cache keeps the argmax for the backward pass."""
    N, C, Hh, Ww = X.shape
    win = _windows(X, kh, kw, stride)
    Ho, Wo = win.shape[2], win.shape[3]
    flat = win.reshape(N, C, Ho, Wo, kh * kw)
    return flat.max(axis=-1), (flat.argmax(axis=-1), (N, C, Hh, Ww), (Ho, Wo), (kh, kw), stride)


def maxpool_backward(dY, cache):
    """Route each output gradient to the position that won the max."""
    arg, (N, C, Hh, Ww), (Ho, Wo), (kh, kw), stride = cache
    dwin = np.zeros((N, C, Ho * Wo * kh * kw), dtype=dY.dtype).reshape(N, C, Ho, Wo, kh * kw)
    np.put_along_axis(dwin, arg[..., None], dY[..., None], axis=-1)
    dwin = dwin.reshape(N, C, Ho, Wo, kh, kw)
    dX = np.zeros((N, C, Hh, Ww), dtype=dY.dtype)
    # Scatter the window gradients back to their (strided) positions.
    for a in range(kh):
        for b in range(kw):
            dX[:, :, a:a + Ho * stride:stride, b:b + Wo * stride:stride] += dwin[:, :, :, :, a, b]
    return dX


def bn2d_forward(X, gamma, beta, running_mean, running_var,
                 training=True, update_running=None, eps=BN_EPS, momentum=BN_MOMENTUM):
    if update_running is None:
        update_running = training
    if training:
        mu = X.mean(axis=(0, 2, 3))          # per-channel statistics
        var = X.var(axis=(0, 2, 3))
        if update_running:                   # exponential moving average, in place
            running_mean *= momentum
            running_mean += (1.0 - momentum) * mu
            running_var *= momentum
            running_var += (1.0 - momentum) * var
    else:
        mu, var = running_mean, running_var
    # Broadcast the per-channel vectors over (N, H, W).
    shape = (1, -1, 1, 1)
    inv = 1.0 / np.sqrt(var + eps)
    Xhat = (X - mu.reshape(shape)) * inv.reshape(shape)
    Y = gamma.reshape(shape) * Xhat + beta.reshape(shape)
    return Y, (Xhat, inv.reshape(shape), mu.reshape(shape), var.reshape(shape), gamma.reshape(shape))


def bn2d_backward(dY, cache):
    """Closed-form batch-norm gradients (gamma, beta and the input)."""
    Xhat, inv, mu, var, gamma = cache
    m_b = dY.size / gamma.size          # number of elements per channel
    dbeta = dY.sum(axis=(0, 2, 3))
    dgamma = (dY * Xhat).sum(axis=(0, 2, 3))
    # Standard three-term form; the sums run over the whole batch and space.
    Q = dY * gamma
    sum_Q = Q.sum(axis=(0, 2, 3)).reshape(1, -1, 1, 1)
    sum_QU = (Q * Xhat).sum(axis=(0, 2, 3)).reshape(1, -1, 1, 1)
    return (inv / m_b) * (m_b * Q - sum_Q - Xhat * sum_QU), dgamma, dbeta


def fc_forward(X, W, b):
    return X @ W + b, (X, W)


def fc_backward(dY, cache):
    X, W = cache
    return dY @ W.T, X.T @ dY, dY.sum(axis=0)


def relu_backward(dY, X):
    return dY * (X > 0)


def dropout_forward(X, keep_p, training=True, rng=None, mask=None):
    if (not training) or keep_p >= 1.0:
        return X, None
    if mask is None:
        mask = (rng.random(X.shape) < keep_p).astype(X.dtype) / keep_p
    return X * mask, mask


def dropout_backward(dY, mask, keep_p):
    return dY * mask if mask is not None else dY



def init_params(variant="M", rng=None, dtype=np.float32, n_channels=1):
    cfg = PRESETS[variant]
    c1, c2 = cfg["c1"], cfg["c2"]
    params = {}
    for i, (c_in, out_ch) in enumerate(((n_channels, c1), (c1, c2)), start=1):
        # He scaling: sqrt(2 / fan_in), suitable for ReLU networks.
        params[f"conv{i}_W"] = (rng.standard_normal((out_ch, c_in, 3, 3))
                                * np.sqrt(2.0 / (c_in * 3 * 3))).astype(dtype)
        params[f"conv{i}_b"] = np.zeros(out_ch, dtype=dtype)
        params[f"gamma{i}"] = np.ones(out_ch, dtype=dtype)
        params[f"beta{i}"] = np.zeros(out_ch, dtype=dtype)
        params[f"running_mean{i}"] = np.zeros(out_ch, dtype=dtype)
        params[f"running_var{i}"] = np.ones(out_ch, dtype=dtype)
    flat_dim = c2 * 7 * 7          # 28 -> 14 -> 7 after two 2x2 pools
    if cfg["hidden"]:              # preset "S" goes straight from features to logits
        params["fc1_W"] = (rng.standard_normal((flat_dim, cfg["hidden"]))
                           * np.sqrt(2.0 / flat_dim)).astype(dtype)
        params["fc1_b"] = np.zeros(cfg["hidden"], dtype=dtype)
        in_dim = cfg["hidden"]
    else:
        in_dim = flat_dim
    params["fc2_W"] = (rng.standard_normal((in_dim, 10)) * np.sqrt(2.0 / in_dim)).astype(dtype)
    params["fc2_b"] = np.zeros(10, dtype=dtype)
    return params


def learnable_keys(params):
    """Parameter names updated by the optimiser (BN running stats are excluded)."""
    return [k for k in params if not k.startswith("running_")]


def count_params(params):
    """(learnable parameters, BN running statistics) as element counts."""
    return (int(sum(params[k].size for k in learnable_keys(params))),
            int(sum(params[k].size for k in params if k.startswith("running_"))))


def build_indices(variant="M", Hh=28, Ww=28, n_channels=1):
    """Precompute im2col indices for both conv layers (28x28 and 14x14 inputs)."""
    c1 = PRESETS[variant]["c1"]
    return (im2col_indices(n_channels, Hh, Ww, 3, 3, stride=1, pad=1),
            im2col_indices(c1, Hh // 2, Ww // 2, 3, 3, stride=1, pad=1))


def forward(X, params, training=True, rng=None, keep_p=0.7, masks=None,
            update_running=None, indices=None, variant="M", eps=BN_EPS, momentum=BN_MOMENTUM):
    if update_running is None:
        update_running = training
    cfg = PRESETS[variant]
    idx1, idx2 = indices if indices is not None else (None, None)
    cache = {"training": training, "keep_p": keep_p, "variant": variant}

    # --- Block 1: conv -> BN -> ReLU -> max-pool ---
    Z1, c_conv1 = conv_forward(X, params["conv1_W"], params["conv1_b"], 1, 1, idx1)
    V1, c_bn1 = bn2d_forward(Z1, params["gamma1"], params["beta1"],
                             params["running_mean1"], params["running_var1"],
                             training, update_running, eps, momentum)
    P1, c_pool1 = maxpool_forward(np.maximum(V1, 0.0), 2, 2, 2)

    # --- Block 2: conv -> BN -> ReLU -> max-pool ---
    Z2, c_conv2 = conv_forward(P1, params["conv2_W"], params["conv2_b"], 1, 1, idx2)
    V2, c_bn2 = bn2d_forward(Z2, params["gamma2"], params["beta2"],
                             params["running_mean2"], params["running_var2"],
                             training, update_running, eps, momentum)
    P2, c_pool2 = maxpool_forward(np.maximum(V2, 0.0), 2, 2, 2)

    # --- Classifier head: flatten, optional hidden layer, logits ---
    F0 = P2.reshape(P2.shape[0], -1)
    H1 = M = fc1_cache = None
    if cfg["hidden"]:
        H1, fc1_cache = fc_forward(F0, params["fc1_W"], params["fc1_b"])
        H1r = np.maximum(H1, 0.0)
        if training and keep_p < 1.0:
            # Reuse an injected mask if provided, otherwise draw a fresh one.
            M = masks["dropout"] if (masks is not None and "dropout" in masks) else \
                (rng.random(H1r.shape) < keep_p).astype(H1r.dtype) / keep_p
            D1 = H1r * M
        else:
            D1 = H1r
    else:
        D1 = F0
    logits, fc2_cache = fc_forward(D1, params["fc2_W"], params["fc2_b"])

    cache.update(conv1=c_conv1, bn1=c_bn1, V1=V1, pool1=c_pool1, conv2=c_conv2, bn2=c_bn2,
                 V2=V2, pool2=c_pool2, P2_shape=P2.shape, F0=F0, H1=H1, mask=M,
                 fc1=fc1_cache, fc2=fc2_cache)
    return logits, cache


def backward(dlogits, cache, params):
    grads = {}
    # Classifier head, in reverse order.
    G, grads["fc2_W"], grads["fc2_b"] = fc_backward(dlogits, cache["fc2"])
    if cache["H1"] is not None:
        G = dropout_backward(G, cache["mask"], cache["keep_p"])
        G = relu_backward(G, cache["H1"])
        G, grads["fc1_W"], grads["fc1_b"] = fc_backward(G, cache["fc1"])
    # Block 2, in reverse: unflatten -> pool -> ReLU -> BN -> conv.
    G = G.reshape(cache["P2_shape"])
    G = maxpool_backward(G, cache["pool2"])
    G = relu_backward(G, cache["V2"])
    G, grads["gamma2"], grads["beta2"] = bn2d_backward(G, cache["bn2"])
    G, grads["conv2_W"], grads["conv2_b"] = conv_backward(G, cache["conv2"])
    # Block 1, in reverse.
    G = maxpool_backward(G, cache["pool1"])
    G = relu_backward(G, cache["V1"])
    G, grads["gamma1"], grads["beta1"] = bn2d_backward(G, cache["bn1"])
    G, grads["conv1_W"], grads["conv1_b"] = conv_backward(G, cache["conv1"])
    grads["dX"] = G
    return grads


def predict_logits(params, X, batch_size=256, variant="M", indices=None):
    out = np.empty((len(X), 10), dtype=np.float32)
    for s in range(0, len(X), batch_size):
        logits, _ = forward(X[s:s + batch_size], params, training=False,
                            indices=indices, variant=variant)
        out[s:s + batch_size] = logits
    return out


def softmax_cross_entropy(logits, y):
    n = logits.shape[0]
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    sums = e.sum(axis=1, keepdims=True)
    lse = m + np.log(sums)                                  # log-sum-exp, stable
    correct = logits[np.arange(n), y].reshape(-1, 1)        # logit of the true class
    loss = float(np.mean(lse - correct))

    dz = e / sums                                           # softmax probabilities
    dz[np.arange(n), y] -= 1.0                              # dL/dlogits (before /n)
    dz /= n
    return loss, dz.astype(logits.dtype, copy=False)



def init_opt_state(params):
    st = {}
    for k in learnable_keys(params):
        st["m_" + k] = np.zeros_like(params[k])
        st["v_" + k] = np.zeros_like(params[k])
    st["t"] = 0
    return st


def optimizer_step(params, grads, opt, lr, weight_decay=0.0, kind="adam",
                   beta1=0.9, beta2=0.999, eps=1e-8):
    opt["t"] += 1
    t = opt["t"]
    bias1 = 1.0 - beta1 ** t            # bias-correction denominators
    bias2 = 1.0 - beta2 ** t
    for k in learnable_keys(params):
        g = grads[k]
        if kind == "sgd_momentum":
            opt["m_" + k] = beta1 * opt["m_" + k] + g          # running sum of gradients
            params[k] -= lr * opt["m_" + k]
        else:                                                  # Adam
            opt["m_" + k] = beta1 * opt["m_" + k] + (1.0 - beta1) * g
            opt["v_" + k] = beta2 * opt["v_" + k] + (1.0 - beta2) * (g * g)
            mhat = opt["m_" + k] / bias1
            vhat = opt["v_" + k] / bias2
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)
        if weight_decay and k.endswith("W"):                   # weights only
            params[k] -= lr * weight_decay * params[k]


def step_lr(epoch, lr0):
    if epoch >= 15:
        return lr0 * 0.25
    if epoch >= 10:
        return lr0 * 0.5
    return lr0
