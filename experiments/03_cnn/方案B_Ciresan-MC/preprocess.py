"""路线 03 / 方案 B「Ciresan-MC」预处理流水线 —— 03 文档 §4.4（顺序写死，训练与预测逐字节一致）。

以方案 A 的同名文件为底本改造（双线性采样器 / 极性校正 / 二阶矩 / Standardizer 逐字复用），
差异只有三处（文档 §4.4 原话：「无去斜、无质心居中、多一步 pad 到 32」）：

    ① 读图      Image.open(p).convert('L')            # 训练侧从 npy 读 uint8，推理侧走 read_png()
    ② 数组化    np.asarray(img, dtype=float32)        # (28,28)，断言 shape
    ③ 极性校正  if border_mean > center_mean: x = 255 - x
    ④ 归一化    x /= 255.0                            # → [0,1]
    ⑤【增强】   弹性形变 + 仿射（合成一个网格只采样一次）  # 仅 train split，见 elastic.py
    ⑥ 填充      x = np.pad(x, 2, mode='constant')     # 28×28 → **32×32**（★ 本方案独有）
    ⑦ 标准化    x = (x - mu_train) / sigma_train      # 全局标量，**在 pad 之后**的 32×32 上拟合
    ⑧ 组批      x[:, None, :, :] → (N,1,32,32) NCHW

★ **顺序坑（文档 §4.4 明写）**：必须 **pad → 标准化**，绝不能 标准化 → pad 0。
    标准化域里背景的值是 (0 − μ)/σ ≈ −0.4（不是 0）；若先标准化再 pad 0，
    边框会变成 0 而背景是 −0.4 ⇒ 出现一圈"恒定偏置环"，训练时从未见过这种分布。
    先 pad 0 再标准化，边框与背景同值 ⇒ 无跳变。

明确不做（文档 §4.3）：**去斜**（弹性形变已包含剪切，再叠加是"双重校正"）、质心居中、PCA / ZCA / 手造特征。

代码来源说明（学术诚信）：`polarity_fix` / `bilinear_sample` / `moments_2nd` / `Standardizer`
复用同项目 `experiments/03_cnn/方案A_Modern-LeNet/preprocess.py` 的同名实现（本组内已有，非外部代码）；
pad 与「去斜默认关闭」为本方案新写。
依赖：numpy。仅 numpy + 标准库（PIL 只在 `read_png` 内延迟导入，训练路径不依赖）。
"""

import numpy as np

# 图像尺寸（作业 §5.2 硬要求 x.shape == (28,28)）
H = W = 28
CENTER = (H - 1) / 2.0  # 13.5
# 文档 §3.4 ⑥：|α| < 0.5° 直接跳过（文档自称约 40% 的图几乎不倾斜；实测远低于此）
DESKEW_MIN_DEG = 0.5
DESKEW_MIN_RAD = np.deg2rad(DESKEW_MIN_DEG)
# 文档修正 #3：默认用 horizontal 精确剪切（tanα=μ11/μ20），δ 保持质心不动
# 详见 deskew() 的文档字符串与 `tmp/_03_deskew_probe_out.txt`
DESKEW_MODE = "horizontal"
DESKEW_DELTA = "preserve"

_RC = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")


# --------------------------------------------------------------------------
# ③ 极性校正：border_mean > center_mean 说明是白底黑字 → 反相
#    （与路线 01/02 逐字一致的同项目实现）
# --------------------------------------------------------------------------
def polarity_fix(a):
    """a: (n,28,28) uint8 → (n,28,28) uint8。

    判据：边框 2px 均值 > 中心 20×20 均值 ⇒ 背景是亮的（白底黑字）⇒ 反相为黑底白字。
    这是私有测试最大的单点风险（文档 §3.4 表：不校正会掉到 10% 级别）。
    """
    a = np.asarray(a)
    n = a.shape[0]
    border = np.concatenate(
        [a[:, :2, :].reshape(n, -1), a[:, -2:, :].reshape(n, -1),
         a[:, :, :2].reshape(n, -1), a[:, :, -2:].reshape(n, -1)],
        axis=1,
    )
    border_mean = border.mean(axis=1)
    center_mean = a[:, 4:24, 4:24].reshape(n, -1).mean(axis=1)
    flip = border_mean > center_mean
    if not flip.any():
        return a
    out = a.copy()
    out[flip] = (255 - out[flip].astype(np.int16)).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# 双线性采样器（自实现，文档 §3.4 末尾）
# --------------------------------------------------------------------------
def bilinear_sample(X, rs, cs):
    """X: (n,H,W) float32；rs/cs: (n,H,W) 源坐标（可为负 / 越界）→ (n,H,W) float32。

    out[r,c] = Σ 四个邻点的双线性权重；越界点在四个角上分别判 valid 后权重置 0
    （文档：越界索引 clip 到边界，边界外填 0 —— 注意**填 0 不是 clip 取值**，
      直接 clip 会在边界复制出一圈拖影）。
    """
    n, Hi, Wi = X.shape
    assert rs.shape == (n, Hi, Wi) and cs.shape == (n, Hi, Wi)
    r0 = np.floor(rs).astype(np.int64)
    c0 = np.floor(cs).astype(np.int64)
    dr = (rs - r0).astype(np.float32)
    dc = (cs - c0).astype(np.float32)

    Xf = X.reshape(n, -1)

    def _corner(ri, ci, w):
        # take_along_axis 按行各自取值 ⇒ 索引是**行内**偏移（0..Hi*Wi-1），不要再加 batch 基址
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
    """反向仿射采样：out[r',c'] = X(A_inv @ ([r';c'] - t))。

    X: (n,28,28) float32；A_inv: (n,2,2) 反向矩阵；t: (n,2) 平移 → (n,28,28) float32。
    去斜与仿射增强共用：正向变换写进 A_inv 的逆即可，**整条链路只采样一次**
    （文档 §3.5：4 个变换合成一个矩阵后只采样一次，比连续 4 次采样快 4 倍且不累积插值模糊）。
    """
    n = X.shape[0]
    A_inv = np.asarray(A_inv, dtype=np.float64).reshape(n, 2, 2)
    t = np.asarray(t, dtype=np.float64).reshape(n, 2)
    R = _RC[0][None, :, :]                      # (1,28,28) 目标行坐标
    C = _RC[1][None, :, :]
    ur = R - t[:, 0, None, None]                # 目标坐标减平移
    uc = C - t[:, 1, None, None]
    a00 = A_inv[:, 0, 0][:, None, None]
    a01 = A_inv[:, 0, 1][:, None, None]
    a10 = A_inv[:, 1, 0][:, None, None]
    a11 = A_inv[:, 1, 1][:, None, None]
    rs = a00 * ur + a01 * uc
    cs = a10 * ur + a11 * uc
    return bilinear_sample(X, rs, cs)


# --------------------------------------------------------------------------
# ⑥ 去斜：二阶矩剪切（文档 §3.4 公式）
# --------------------------------------------------------------------------
def moments_2nd(x01):
    """x01: (n,28,28) float32，[0,1] → 前景加权二阶中心矩与质心。

    前景权重 w = max(x, 0)（文档给的两个选项之一；另一个是 x>0.1 二值 mask）。
    返回 dict：mu20 / mu02 / mu11 / rbar / cbar / mass。
    """
    n = x01.shape[0]
    w = np.maximum(x01, 0.0).astype(np.float64)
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


def deskew(x01, mode=DESKEW_MODE, delta_mode=DESKEW_DELTA, clip=None,
           min_rad=DESKEW_MIN_RAD, stats=None):
    """x01: (n,28,28) float32 [0,1] → (去斜后 (n,28,28) float32, stats)。

    ## ⚠ 文档修正 #3（用户 2026-10-06 拍板，证据 `tmp/_03_deskew_probe_out.txt`）

    文档 §3.4 ⑥ 给的是
        α = ½·arctan( 2μ11 / (μ20 − μ02) )
    这是**协方差矩阵的主轴旋转角**（用于把协方差对角化的**旋转**），被文档当成了**剪切角**用。
    实测（4096 张 train 图，同一个采样器）：

    | 写法 | \|μ11\| 残留（原 7.21） | 前景质量保留 | 类内离散度（已对齐质心，原 41.27） |
    |---|---|---|---|
    | 文档 arctan + center | 5.99（0.83×） | 0.997 | 35.85（几乎全来自居中副作用） |
    | 文档 arctan + preserve | 6.00（0.83×） | 0.997 | 40.14（**几乎没去斜**） |
    | vertical tan=μ11/μ02 | 0.006 | 1.000 | 36.99 |
    | **horizontal tan=μ11/μ20** | **0.0009（归零）** | **1.000** | **30.71（−25.6%）** |

    文档公式的 α 均值 20.6°、p95 42°（文档自称"约 40% 的图几乎不倾斜、|α|<0.5°"——
    实测跳过率只有 1.3%），且 vertical 方向劣于 horizontal —— 与路线 01 方案 A
    EXP-01-A-02 的实测结论同源（那里改 horizontal 后 val_acc +0.54 点）。

    ⇒ **默认改为 `mode="horizontal"`（tanα = μ11/μ20，精确归零）**；
      文档原样保留为 `mode="doc"`，供报告"文档 vs 实测"对照与后续消融。

    ## 参数
    - `mode`：
      - "horizontal"（**默认**）：c' = c − tanα·r ⇒ μ'11 = μ11 − tanα·μ20 = 0
      - "vertical"：r' = r − tanα·c ⇒ μ'11 = μ11 − tanα·μ02 = 0
      - "doc"：文档原样 α=½arctan(2μ11/(μ20−μ02))，vertical 方向
    - `delta_mode`：
      - "preserve"（**默认**）：δ 只补偿剪切造成的质心漂移，质心保持不动。
        文档 §3.4 ⑥ 写的是 "center"（δ 把质心拉回 13.5），但这与 ⑦「质心居中默认关闭」
        直接冲突 —— 按 center 实现会让做了去斜的图（≈99%）被居中、跳过去斜的不居中，
        两类图状态不一致。故默认取 preserve，把"居中"完全交给 ⑦ 这个独立开关。
      - "center"：文档原样。
    - `clip`：|tanα| 限幅（None=不限幅）。horizontal 有 11% 的图 |tanα|>0.5；
      实测限幅 0.5 的类内离散度 31.05 略差于不限幅 30.71，故默认不限幅。

    `stats` 非空时累加载剪角与跳过比例（供记录与报告）。
    """
    n = x01.shape[0]
    m = moments_2nd(x01)

    if mode == "horizontal":
        den = np.maximum(m["mu20"], 1e-9)
        tan_a = m["mu11"] / den
        alpha = np.arctan(tan_a)
    elif mode == "vertical":
        den = np.maximum(m["mu02"], 1e-9)
        tan_a = m["mu11"] / den
        alpha = np.arctan(tan_a)
    elif mode == "doc":
        denom = m["mu20"] - m["mu02"]
        tiny = np.abs(denom) < 1e-9
        alpha = np.where(tiny,
                         np.sign(m["mu11"]) * (np.pi / 4.0),
                         0.5 * np.arctan(2.0 * m["mu11"] / np.where(tiny, 1.0, denom)))
        tan_a = np.where(np.abs(alpha) < min_rad, 0.0, np.tan(alpha))
    else:
        raise ValueError(f"未知 mode: {mode}")

    if clip is not None:
        tan_a = np.clip(tan_a, -float(clip), float(clip))
        alpha = np.arctan(tan_a)
    skip = np.abs(alpha) < min_rad
    tan_a = np.where(skip, 0.0, tan_a)

    if mode == "horizontal":
        if delta_mode == "center":
            d_r = CENTER - m["rbar"]
            d_c = CENTER - m["cbar"] + tan_a * m["rbar"]
        else:  # preserve
            d_r = np.zeros(n, dtype=np.float64)
            d_c = tan_a * m["rbar"]
    else:  # vertical / doc（文档的方向是 vertical）
        if delta_mode == "center":
            d_r = CENTER - m["rbar"] + tan_a * m["cbar"]
            d_c = CENTER - m["cbar"]
        else:  # preserve
            d_r = tan_a * m["cbar"]
            d_c = np.zeros(n, dtype=np.float64)

    # 正向：horizontal [[1,0],[−tan,1]] / vertical [[1,−tan],[0,1]] ⇒ 反向取上三角或下三角
    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0
    A_inv[:, 1, 1] = 1.0
    if mode == "horizontal":
        A_inv[:, 1, 0] = tan_a       # 反向 [[1,0],[tan,1]]
    else:
        A_inv[:, 0, 1] = tan_a       # 反向 [[1,tan],[0,1]]
    t = np.stack([d_r, d_c], axis=1)

    out = warp_affine(x01, A_inv, t)
    # 全黑图（mass=0）不做变换：α=0 ⇒ skip=True，tan=0，但 δ 仍会平移 —— 显式还原
    dead = m["mass"] <= 0
    if dead.any():
        out[dead] = x01[dead]

    st = dict(n=int(n),
              skipped=int(skip.sum()),
              skip_ratio=float(skip.mean()),
              dead_img=int(dead.sum()),
              alpha_deg_abs_mean=float(np.mean(np.abs(np.rad2deg(alpha)))),
              alpha_deg_abs_p50=float(np.percentile(np.abs(np.rad2deg(alpha)), 50)),
              alpha_deg_abs_p95=float(np.percentile(np.abs(np.rad2deg(alpha)), 95)),
              alpha_deg_abs_max=float(np.max(np.abs(np.rad2deg(alpha)))),
              denom_neg=int(((m["mu20"] - m["mu02"]) < 0).sum()))
    if stats is not None:
        stats["deskew"] = st
    return out, st


# --------------------------------------------------------------------------
# ⑦ 质心居中（文档 §3.4：默认关闭）
# --------------------------------------------------------------------------
def center_by_centroid(x01):
    """亮度质心 → 画面中心 (13.5,13.5)，平移量取整（文档：平移量取整）。"""
    n = x01.shape[0]
    m = moments_2nd(x01)
    shift_r = np.round(CENTER - m["rbar"]).astype(np.float64)
    shift_c = np.round(CENTER - m["cbar"]).astype(np.float64)
    A_inv = np.zeros((n, 2, 2), dtype=np.float64)
    A_inv[:, 0, 0] = 1.0
    A_inv[:, 1, 1] = 1.0
    # warp_affine 的语义是 out[r'] = X(r' − t)：**t 即「内容要移动的位移」**，
    # 想把质心从 rbar 挪到 13.5，内容要移动 (13.5 − rbar)，故 t = +shift（不是 −shift）。
    t = np.stack([shift_r, shift_c], axis=1)
    dead = m["mass"] <= 0
    out = warp_affine(x01, A_inv, t)
    if dead.any():
        out[dead] = x01[dead]
    return out


# --------------------------------------------------------------------------
# ⑧ 标准化（全局标量，只由 train 拟合）
# --------------------------------------------------------------------------
class Standardizer:
    """mode: 'global'（文档 §3.4 默认）/ 'none'（关闭，供消融）。

    μ/σ 是**两个标量**，必须随模型一起序列化（文档 §3.8：推理期漏了等于换了输入分布）。
    """

    def __init__(self, mode="global", sigma_floor=1e-6):
        self.mode = mode
        self.sigma_floor = float(sigma_floor)
        self.mu = None
        self.sigma = None

    def _accum(self, x01):
        xd = x01.astype(np.float64)
        return float(xd.sum()), float((xd * xd).sum()), int(xd.size)

    def fit_stream(self):
        """返回一个累加器：feed(x01) 可分块喂，close() 时定稿 μ/σ。"""
        acc = dict(s=0.0, sq=0.0, cnt=0)

        def feed(x01):
            a, b, c = self._accum(x01)
            acc["s"] += a
            acc["sq"] += b
            acc["cnt"] += c

        def close():
            n = max(acc["cnt"], 1)
            mu = acc["s"] / n
            var = max(acc["sq"] / n - mu * mu, 0.0)
            if self.mode == "none":
                self.mu, self.sigma = np.float32(0.0), np.float32(1.0)
            else:
                self.mu = np.float32(mu)
                self.sigma = np.float32(max(np.sqrt(var), self.sigma_floor))
            return float(self.mu), float(self.sigma)

        return feed, close

    def transform(self, x01):
        assert self.mu is not None, "Standardizer 尚未 fit"
        return ((x01 - self.mu) / (self.sigma + 1e-8)).astype(np.float32)

    def save(self, path):
        np.savez(path, mu=self.mu, sigma=self.sigma, mode=np.array(self.mode),
                 sigma_floor=np.float64(self.sigma_floor))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        st = Standardizer(mode=str(z["mode"]), sigma_floor=float(z["sigma_floor"]))
        st.mu = z["mu"]
        st.sigma = z["sigma"]
        return st


# --------------------------------------------------------------------------
# ①②③④⑥⑦⑧⑨ 总装：Preprocessor（训练与推理唯一入口）
# --------------------------------------------------------------------------
class Preprocessor:
    """uint8 (n,28,28) → 标准化后的 (n,1,28+2*pad,28+2*pad) float32（NCHW）。

    用法（train-only 拟合纪律）：
        pre = Preprocessor(pad=2, deskew=False, centering=False)   # 文档 §4.4 方案 B 口径
        pre.fit(train_u8)                # 只在 48k train 上调一次
        Xtr = pre.transform(train_u8)    # val / test 用同一个 pre，绝不 refit
    """

    def __init__(self, deskew=False, centering=False, deskew_mode=DESKEW_MODE,
                 delta_mode=DESKEW_DELTA, clip=None,
                 std_mode="global", sigma_floor=1e-6, chunk=8000, pad=2):
        self.deskew_on = bool(deskew)          # 文档 §4.3：方案 B 默认**关**
        self.centering_on = bool(centering)    # 文档 §4.4：方案 B 默认**关**
        self.pad = int(pad)                    # 文档 §4.4 ⑥：方案 B = 2（28→32）
        self.out_h = H + 2 * self.pad
        self.out_w = W + 2 * self.pad
        self.deskew_mode = deskew_mode
        self.delta_mode = delta_mode
        self.clip = None if clip is None else float(clip)
        self.std = Standardizer(mode=std_mode, sigma_floor=sigma_floor)
        self.chunk = int(chunk)
        self.stats = {}          # 最近一次 fit / transform 的几何统计
        self.fitted = False

    # ---- ①②③④ → [0,1] ----
    @staticmethod
    def _to01(imgs_u8):
        imgs_u8 = np.asarray(imgs_u8)
        assert imgs_u8.ndim == 3 and imgs_u8.shape[1:] == (28, 28), \
            f"期望 (n,28,28)，实际 {imgs_u8.shape}"
        a = polarity_fix(imgs_u8)                     # ③
        return a.astype(np.float32) / 255.0           # ②④

    # ---- ⑥⑦⑧ ----
    def _geometry(self, x01, collect=False):
        st = {}
        if self.deskew_on:
            x01, st = deskew(x01, mode=self.deskew_mode, delta_mode=self.delta_mode,
                             clip=self.clip, stats=st)   # ⑥
        if self.centering_on:
            x01 = center_by_centroid(x01)                                 # ⑦
        if collect:
            self.stats.update(st)
        return x01

    # ---- ⑥ pad（方案 B 独有；必须在标准化**之前**，见文件头「顺序坑」） ----
    def _pad(self, x01):
        if self.pad:
            return np.pad(x01, ((0, 0), (self.pad, self.pad), (self.pad, self.pad)),
                          mode="constant")
        return x01

    # ---- ⑦⑧ ----
    def _standardize(self, x01):
        return self.std.transform(x01)

    # ---- 对外：从 uint8 走完整条 ----
    def transform(self, imgs_u8, collect_stats=False):
        n = len(imgs_u8)
        out = np.empty((n, 1, self.out_h, self.out_w), dtype=np.float32)
        st_acc = []
        for s in range(0, n, self.chunk):
            x01 = self._to01(imgs_u8[s:s + self.chunk])
            x01 = self._geometry(x01, collect=True)
            x01 = self._pad(x01)                                              # ⑥
            if collect_stats:
                st_acc.append(dict(self.stats.get("deskew", {})))
            out[s:s + self.chunk] = self._standardize(x01)[:, None, :, :]     # ⑦⑧
        if collect_stats and st_acc:
            self.stats["deskew_chunks"] = st_acc
        return out

    # ---- 对外：从已 [0,1] 的图走 ⑥⑦⑧（增强产物的入口，见 §4.5 顺序） ----
    def transform_stage(self, x01):
        x01 = np.asarray(x01, dtype=np.float32)
        assert x01.ndim == 3 and x01.shape[1:] == (28, 28)
        x01 = self._geometry(x01, collect=True)
        x01 = self._pad(x01)
        return self._standardize(x01)[:, None, :, :]

    # ---- ⑦⑧ 拟合（只由 train 调；μ/σ 在 **pad 之后** 的 32×32 上算） ----
    def fit(self, train_u8):
        feed, close = self.std.fit_stream()
        n = len(train_u8)
        for s in range(0, n, self.chunk):
            x01 = self._to01(train_u8[s:s + self.chunk])
            x01 = self._geometry(x01, collect=True)
            feed(self._pad(x01))
        mu, sigma = close()
        self.fitted = True
        self.stats["mu"] = mu
        self.stats["sigma"] = sigma
        self.stats["fit_n"] = int(n)
        return mu, sigma

    # ---- 落盘 / 回读（必须与权重一起存，推理期口径才有保障） ----
    def save(self, path):
        np.savez(path,
                 mu=self.std.mu, sigma=self.std.sigma,
                 mode=np.array(self.std.mode),
                 sigma_floor=np.float64(self.std.sigma_floor),
                 deskew=np.array(self.deskew_on),
                 centering=np.array(self.centering_on),
                 deskew_mode=np.array(self.deskew_mode),
                 delta_mode=np.array(self.delta_mode),
                 clip=np.array(-1.0 if self.clip is None else self.clip),
                 pad=np.int64(self.pad))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        _clip = float(z["clip"])
        pre = Preprocessor(deskew=bool(z["deskew"]), centering=bool(z["centering"]),
                           deskew_mode=str(z["deskew_mode"]),
                           delta_mode=str(z["delta_mode"]),
                           clip=(None if _clip < 0 else _clip),
                           std_mode=str(z["mode"]), sigma_floor=float(z["sigma_floor"]),
                           pad=int(z["pad"]) if "pad" in z.files else 0)
        pre.std.mu = z["mu"]
        pre.std.sigma = z["sigma"]
        pre.fitted = True
        return pre

    def config(self):
        return dict(
            preprocessing_order=("read(uint8,28,28)>polarity>/255>[aug:elastic+affine]>"
                                 "pad2>standardize(global)>NCHW"),
            pad=self.pad,
            deskew=self.deskew_on,
            deskew_mode=self.deskew_mode if self.deskew_on else "n/a",
            deskew_delta_mode=self.delta_mode if self.deskew_on else "n/a",
            deskew_clip=("none" if self.clip is None else self.clip),
            deskew_min_deg=DESKEW_MIN_DEG if self.deskew_on else 0.0,
            centering=self.centering_on,
            standardize_mode=self.std.mode,
            standardize_fit_on="padded 32x32 train（pad 之后再拟合，避免边框偏置环）",
            sigma_floor=self.std.sigma_floor,
            augmentation=False, pca=False, whitening=False,
            output_shape=f"(N,1,{self.out_h},{self.out_w}) NCHW float32",
        )


# --------------------------------------------------------------------------
# ① 读图（推理侧 / PNG 校验用；训练侧直接从 npy 读 uint8）
# --------------------------------------------------------------------------
def read_png(path):
    """Pillow 读单张图 → uint8 (28,28) 灰度（作业白名单允许 Pillow）。

    文档 §3.4 表的防御要求：RGBA / LA / P 必须先合成到白底再转 L，
    否则透明通道被丢弃后出现黑边（私有测试的单点风险之一）。
    """
    from PIL import Image  # 延迟导入：训练路径不依赖 PIL
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("L")
    else:
        img = img.convert("L")
    a = np.asarray(img, dtype=np.uint8)
    assert a.shape == (28, 28), f"期望 (28,28)，实际 {a.shape}：{path}"
    return a
