"""路线 05 / 方案 A「HOG + 几何特征 → PCA → 自实现多类线性 SVM」预处理流水线 P0。

对应文档 `refs/expert_reports/05_feature_aug_solutions.md`：
  §4.1 执行顺序（本文件逐条对应，序号即代码注释编号）
  §4.3 去斜、§4.4 质心居中、§7.3 方案 A 专用参数

    ① 读图      uint8 (N,28,28)                    # 训练侧从 npy 读；推理侧走 read_png()
    ② 转 float32  x = np.asarray(a, dtype=float32) # 值域 [0,255]
    ③ 极性校正   if x.mean() > 127: x = 255 - x     # 文档 §4.2（阈值 127 有巨大安全边界）
    ④ 裁剪包围盒 bbox = x > 0.5 * x.max()           # 全黑图跳过
    ⑤ 尺寸归一化 等比缩放使最长边 = 20 px，居中放回 28×28 画布
    ⑥ 质心居中   亮度质心 → (14,14)，**整数平移**（切片语义的平移，不用 np.roll）
    ⑦ 去斜       二阶矩剪切，|α| 限幅 ±20°（文档 §4.3）
    ⑧ 归一化     x /= 255.0
    ⑨ reshape    (N, 28, 28)（进入特征层前按需 reshape）

与路线 03 的三点差异（都是文档要求，不是私改）：
  1. **多了 ④⑤ 两步**（裁剪 + 缩放到 20 px）。路线 03 的 CNN 保留原始尺度；
     本路线的 HOG 是**对像素定义的固定表示**，必须先做尺寸归一化（文档 §4.2 第 3 条）。
  2. **质心居中默认开**（文档 §4.1 ⑥ / §7.3）。路线 03 默认关。
  3. **去斜限幅 ±20°**（文档 §4.3 / §7.3）。路线 03 默认不限幅。

⚠ 项目级文档修正 #3（沿用路线 03 已端到端验证的结论，非本路线新引入的私改）：
文档 §4.3 写的 α = ½·arctan(2μ11/(μ20−μ02)) 是**协方差矩阵对角化的主轴旋转角**，
被当成剪切角用了。正确使 μ11 归零的水平剪切是 **tanα = μ11/μ20**，
证据见 `tmp/_03_deskew_probe_out.txt`（μ11 残留 7.21 → 0.0009）。
本文件 `mode="doc"` 保留文档原样，仅供报告对照；**默认用 "horizontal"**。

代码来源说明（学术诚信）：双线性采样器 `bilinear_sample` / 仿射采样 `warp_affine` /
二阶矩 `moments_2nd` 复用同项目 `experiments/03_cnn/方案A_Modern-LeNet/preprocess.py`
的同名实现（组内已有实现，非外部代码），本路线按 §4.1 的顺序重新编排。
依赖：numpy 1.26.4。仅 numpy + 标准库（PIL 只在 read_png 内延迟导入）。
"""

import numpy as np

H = W = 28
N_PIX = H * W
# 文档 §4.1 ⑥ / §7.3 写的是 (14,14)（不是 13.5）。两者差 0.5 px；按文档取 14.0，
# 口径差异记在实验记录「遗留问题」里（项目其余路线用 13.5）。
CENTER_DOC = 14.0
TARGET_SIDE = 20          # 文档 §7.3：最长边 → 20 px
DESKEW_CLIP_RAD = 0.35    # 文档 §4.3：alpha 限幅 ±0.35 rad（±20°）
DESKEW_MIN_RAD = np.deg2rad(0.5)   # 与路线 03 同：|α| < 0.5° 直接跳过

_RC = np.meshgrid(np.arange(H, dtype=np.float64),
                  np.arange(W, dtype=np.float64), indexing="ij")


# --------------------------------------------------------------------------
# ③ 极性校正（文档 §4.2 / §7.3）
# --------------------------------------------------------------------------
def polarity_fix(x255):
    """x255: (N,28,28) float32 [0,255] → 同形状。

    判据（文档原样）：mean(x) > 127 ⇒ 白底黑字 ⇒ 反相为黑底白字。
    MNIST 背景占比 ~80%，黑底图 mean ≈ 30、白底图 mean ≈ 225，阈值 127 有巨大安全边界。
    """
    flip = x255.reshape(x255.shape[0], -1).mean(axis=1) > 127.0
    if not flip.any():
        return x255
    out = x255.copy()
    out[flip] = 255.0 - out[flip]
    return out


# --------------------------------------------------------------------------
# 双线性采样器 / 仿射采样（复用路线 03 的同名实现）
# --------------------------------------------------------------------------
def bilinear_sample(X, rs, cs):
    """X: (N,H,W) float32；rs/cs: (N,H,W) 源坐标（可越界）→ (N,H,W) float32。

    越界点权重置 0（**填 0 而不是 clip 取值** —— clip 会在边界复制出一圈拖影）。
    """
    n, Hi, Wi = X.shape
    assert rs.shape == (n, Hi, Wi) and cs.shape == (n, Hi, Wi)
    r0 = np.floor(rs).astype(np.int64)
    c0 = np.floor(cs).astype(np.int64)
    dr = (rs - r0).astype(np.float32)
    dc = (cs - c0).astype(np.float32)
    Xf = X.reshape(n, -1)

    def _corner(ri, ci, w):
        rim = np.clip(ri, 0, Hi - 1)
        cim = np.clip(ci, 0, Wi - 1)
        flat = (rim * Wi + cim).reshape(n, -1)
        v = np.take_along_axis(Xf, flat, axis=1).reshape(n, Hi, Wi)
        valid = (ri >= 0) & (ri <= Hi - 1) & (ci >= 0) & (ci <= Wi - 1)
        return v * (w * valid)

    out = (_corner(r0, c0, (1.0 - dr) * (1.0 - dc))
           + _corner(r0, c0 + 1, (1.0 - dr) * dc)
           + _corner(r0 + 1, c0, dr * (1.0 - dc))
           + _corner(r0 + 1, c0 + 1, dr * dc))
    return out.astype(np.float32, copy=False)


def warp_affine(X, A_inv, t):
    """反向仿射采样：out[r',c'] = X( A_inv @ ([r';c'] − t) )。

    X: (N,28,28) float32；A_inv: (N,2,2)；t: (N,2)。
    裁剪缩放 / 居中 / 去斜 / 仿射增强共用同一个采样器 ⇒ 整条链路**只采样一次**，
    不累积插值模糊（文档 §6.3 的同款理由）。
    """
    n = X.shape[0]
    A_inv = np.asarray(A_inv, dtype=np.float64).reshape(n, 2, 2)
    t = np.asarray(t, dtype=np.float64).reshape(n, 2)
    R = _RC[0][None, :, :]
    C = _RC[1][None, :, :]
    ur = R - t[:, 0, None, None]
    uc = C - t[:, 1, None, None]
    a00 = A_inv[:, 0, 0][:, None, None]
    a01 = A_inv[:, 0, 1][:, None, None]
    a10 = A_inv[:, 1, 0][:, None, None]
    a11 = A_inv[:, 1, 1][:, None, None]
    rs = a00 * ur + a01 * uc
    cs = a10 * ur + a11 * uc
    return bilinear_sample(X, rs, cs)


def moments_2nd(x):
    """x: (N,28,28) float（任意正比例）→ 前景加权二阶中心矩与质心。

    前景权重 w = max(x, 0)（路线 03 同款）。
    """
    n = x.shape[0]
    w = np.maximum(x, 0.0).astype(np.float64)
    mass = w.sum(axis=(1, 2))
    safe = np.where(mass > 0, mass, 1.0)
    R = _RC[0][None, :, :]
    C = _RC[1][None, :, :]
    rbar = (w * R).sum(axis=(1, 2)) / safe
    cbar = (w * C).sum(axis=(1, 2)) / safe
    dr = R - rbar[:, None, None]
    dc = C - cbar[:, None, None]
    mu20 = (dr * dr * w).sum(axis=(1, 2)) / safe
    mu02 = (dc * dc * w).sum(axis=(1, 2)) / safe
    mu11 = (dr * dc * w).sum(axis=(1, 2)) / safe
    return dict(mu20=mu20, mu02=mu02, mu11=mu11, rbar=rbar, cbar=cbar, mass=mass)


# --------------------------------------------------------------------------
# ④⑤ 裁剪包围盒 + 尺寸归一化（文档 §4.1 ④⑤ / §7.3）
# --------------------------------------------------------------------------
def crop_resize(x, target=TARGET_SIDE, thr_ratio=0.5):
    """x: (N,28,28) float32 → (out, stats)。

    逐图：`mask = x > 0.5 * x.max()` → bbox → 等比缩放使 **最长边 = target(20) px**
    → 居中放回 28×28 零画布（保持长宽比）。bbox 为空（全黑图）⇒ 跳过，原图直出。

    实现：整步是一次**逐图轴对齐仿射**（src = A·dst + b），交给 warp_affine 一次采样完成，
    不做逐图 Python 循环 —— 240k 张图的成本与路线 03 的一次去斜同量级。
    """
    n = x.shape[0]
    xf = x.reshape(n, -1)
    mx = xf.max(axis=1)
    thr = (thr_ratio * mx)[:, None]
    mask = xf > thr

    mu = mask.reshape(n, H, W).any(axis=2)          # (N,28) 行是否有前景
    mv = mask.reshape(n, H, W).any(axis=1)          # (N,28) 列是否有前景
    dead = ~mu.any(axis=1)                          # 全黑图

    u0 = mu.argmax(axis=1)
    u1 = H - 1 - mu[:, ::-1].argmax(axis=1)
    v0 = mv.argmax(axis=1)
    v1 = W - 1 - mv[:, ::-1].argmax(axis=1)
    h = (u1 - u0 + 1).astype(np.float64)
    wd = (v1 - v0 + 1).astype(np.float64)

    s = target / np.maximum(np.maximum(h, wd), 1.0)     # 等比缩放系数（src/dst）
    ch = h * s
    cw = wd * s
    # 内容居中放在 28×28 画布：内容左上角 = (28 − 内容尺寸)/2
    off_u = (H - ch) / 2.0
    off_v = (W - cw) / 2.0
    # 目标像素 p 对应源坐标：src = (p − off)/s + u0
    # warp_affine 语义 src = A_inv·(dst − t) ⇒ A_inv = diag(1/s)，t = off − u0·s
    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0 / s
    A_inv[:, 1, 1] = 1.0 / s
    t = np.stack([off_u - u0 * s, off_v - v0 * s], axis=1)

    out = warp_affine(x, A_inv, t)
    if dead.any():
        out[dead] = x[dead]              # 全黑图不做变换（A/t 对它们无意义）
    stats = dict(dead=int(dead.sum()),
                 scale_mean=float(s.mean()),
                 scale_p05=float(np.percentile(s, 5)),
                 scale_p95=float(np.percentile(s, 95)))
    return out, stats


# --------------------------------------------------------------------------
# ⑥ 质心居中（文档 §4.4 / §7.3）
# --------------------------------------------------------------------------
def center_by_centroid(x, center=CENTER_DOC):
    """亮度质心 → 画布中心，**整数平移**（文档 §7.3 明令：不能用 np.roll 环绕）。"""
    n = x.shape[0]
    m = moments_2nd(x)
    shift_r = np.round(center - m["rbar"]).astype(np.float64)
    shift_c = np.round(center - m["cbar"]).astype(np.float64)
    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0
    A_inv[:, 1, 1] = 1.0
    # warp_affine: out[dst] = X(dst − t) ⇒ t 就是"内容要移动的位移"
    t = np.stack([shift_r, shift_c], axis=1)
    out = warp_affine(x, A_inv, t)
    dead = m["mass"] <= 0
    if dead.any():
        out[dead] = x[dead]
    return out


# --------------------------------------------------------------------------
# ⑦ 去斜（文档 §4.3，公式取项目级「文档修正 #3」）
# --------------------------------------------------------------------------
def deskew(x, mode="horizontal", clip=DESKEW_CLIP_RAD, min_rad=DESKEW_MIN_RAD,
           delta_mode="preserve"):
    """x: (N,28,28) float32 → (out, stats)。

    - mode="horizontal"（**默认**）：tanα = μ11/μ20 ⇒ 变换后 μ11 精确归零。
      这是项目级文档修正 #3，路线 03 已端到端验证（val_acc 0.995333 在此口径上取得）。
    - mode="doc"：文档原样 α = ½·arctan(2μ11/(μ20−μ02))，**仅供报告对照，不用于定档**。
    - clip：|α| 限幅（rad）。文档 §4.3 给 ±0.35（±20°）；None = 不限幅（路线 03 的口径）。
    - delta_mode="preserve"：剪切只补偿质心漂移，质心保持不动（与 ⑥ 已居中一致）。
    """
    n = x.shape[0]
    m = moments_2nd(x)

    if mode == "horizontal":
        tan_a = m["mu11"] / np.maximum(m["mu20"], 1e-9)
        alpha = np.arctan(tan_a)
    elif mode == "doc":
        denom = m["mu20"] - m["mu02"]
        tiny = np.abs(denom) < 1e-9
        alpha = np.where(tiny,
                         np.sign(m["mu11"]) * (np.pi / 4.0),
                         0.5 * np.arctan(2.0 * m["mu11"] / np.where(tiny, 1.0, denom)))
        tan_a = np.tan(alpha)
    elif mode == "vertical":
        tan_a = m["mu11"] / np.maximum(m["mu02"], 1e-9)
        alpha = np.arctan(tan_a)
    else:
        raise ValueError(f"未知 mode: {mode}")

    if clip is not None:
        alpha = np.clip(alpha, -float(clip), float(clip))
        tan_a = np.tan(alpha)
    skip = np.abs(alpha) < min_rad
    tan_a = np.where(skip, 0.0, tan_a)

    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0
    A_inv[:, 1, 1] = 1.0
    if mode == "horizontal":
        A_inv[:, 1, 0] = tan_a                     # 反向 [[1,0],[tan,1]]
        d_r = np.zeros(n, dtype=np.float64)
        d_c = tan_a * m["rbar"]
    else:                                          # doc / vertical 是 vertical 方向
        A_inv[:, 0, 1] = tan_a                     # 反向 [[1,tan],[0,1]]
        d_r = tan_a * m["cbar"]
        d_c = np.zeros(n, dtype=np.float64)
    if delta_mode == "center":                     # 文档 §4.3 的 center 口径（默认不用）
        d_r = d_r + (CENTER_DOC - m["rbar"])
        d_c = d_c + (CENTER_DOC - m["cbar"])
    t = np.stack([d_r, d_c], axis=1)

    out = warp_affine(x, A_inv, t)
    dead = m["mass"] <= 0
    if dead.any():
        out[dead] = x[dead]
    st = dict(n=int(n), mode=mode, clip=("none" if clip is None else float(clip)),
              skipped=int(skip.sum()), skip_ratio=float(skip.mean()),
              dead_img=int(dead.sum()),
              alpha_deg_abs_mean=float(np.mean(np.abs(np.rad2deg(alpha)))),
              alpha_deg_abs_p95=float(np.percentile(np.abs(np.rad2deg(alpha)), 95)),
              alpha_deg_abs_max=float(np.max(np.abs(np.rad2deg(alpha)))))
    return out, st


# --------------------------------------------------------------------------
# P0 主入口（训练与 predict 必须调用同一个函数）
# --------------------------------------------------------------------------
def p0(a_u8, deskew_on=True, center_on=True, crop_on=True,
       deskew_mode="horizontal", deskew_clip=DESKEW_CLIP_RAD, stats=None):
    """a_u8: (N,28,28) uint8 → (N,28,28) float32，值域 [0,1]。

    步骤严格按文档 §4.1 ①→⑧。`deskew_on / center_on / crop_on` 三个开关只服务
    §10.1 的特征消融阶梯（L1），定档配置三者全开。
    """
    x = np.asarray(a_u8, dtype=np.float32)          # ① ②
    x = polarity_fix(x)                             # ③
    st = {}
    if crop_on:                                     # ④ ⑤
        x, st_cr = crop_resize(x)
        st["crop_resize"] = st_cr
    if center_on:                                   # ⑥
        x = center_by_centroid(x)
    if deskew_on:                                   # ⑦
        x, st_dk = deskew(x, mode=deskew_mode, clip=deskew_clip)
        st["deskew"] = st_dk
    x = x / 255.0                                   # ⑧
    x = np.clip(x, 0.0, 1.0)
    if stats is not None:
        stats.update(st)
    return x


def read_png(path):
    """推理侧：读单张 PNG → (28,28) uint8。PIL 延迟导入（训练路径不依赖）。"""
    from PIL import Image
    im = Image.open(path).convert("L")
    a = np.asarray(im, dtype=np.uint8)
    assert a.shape == (28, 28), f"期望 (28,28)，实得 {a.shape} @ {path}"
    return a
