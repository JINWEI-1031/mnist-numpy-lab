"""路线 05 / 方案 A 的**训练前**单元测试（项目规范 §2 第 3 步门禁的第 4 项：采集点齐全 + 无低级错误）。

文档 §7.8 风险表把两条列为"中概率 / 高影响"，本文件就是它们的缓解措施：
  ① "HOG 手写实现与预期不符（方向定义反了 / 边界处理错）" → T1/T2/T3
  ② "训练 / 预测预处理不一致"                              → T5/T6
另外补三条实现级自检：仿射采样恒等性（T4）、PCA 与 SVD 等价（T7）、SVM 能学会线性可分（T8）。

跑法：`python selftest.py`（退出码 0 = 全过）。
依赖：numpy 1.26.4。仅 numpy + 标准库。
"""

import os
import sys

import numpy as np

import features as F
import pipeline as P
import preprocess as PP
from svm import PegasosSVM

FAILS = []


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f"  —— {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- T1 HOG 方向
def t1_hog_direction():
    uu, vv = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    cases = [
        ("沿 u（行）递增的斜坡 → 90° → bin 2", uu.astype(np.float32), 2),
        ("沿 v（列）递增的斜坡 → 0°  → bin 0", vv.astype(np.float32), 0),
        ("45° 斜坡（u+v）      → 45° → bin 1", (uu + vv).astype(np.float32), 1),
    ]
    for name, img, want in cases:
        img = img / max(img.max(), 1.0)
        h = F.hog_block(img[None])[0].reshape(3, 3, 4, 9).sum(axis=(0, 1, 2))
        got = int(np.argmax(h))
        check(f"T1 HOG 方向 {name}", got == want, f"argmax bin = {got}（期望 {want}）")


# ---------------------------------------------------------------- T2 纯黑图
def t2_hog_black():
    z = np.zeros((4, 28, 28), np.float32)
    h = F.hog_block(z)
    check("T2 纯黑图 HOG 全 0", float(np.abs(h).max()) == 0.0, f"max|h| = {np.abs(h).max()}")


# ---------------------------------------------------------------- T3 各部件维度
def t3_dims():
    x = np.random.default_rng(0).random((8, 28, 28)).astype(np.float32)
    got = {p: F._BLOCK_FUNCS[p](x).shape[1] for p in F.PARTS}
    ok = all(got[p] == F.DIMS[p] for p in F.PARTS) and sum(got.values()) == 515
    check("T3 维度 hog/proj/zoning/moment = 324/112/69/10，合计 515", ok, str(got))
    # 投影矩阵每列非空（55→28 压缩后每个 bin 至少一条对角线）
    colsum = F._PROJ_MAT.sum(axis=0)
    check("T3b 投影矩阵 112 列均非空", float(colsum.min()) > 0, f"min 列和 = {colsum.min()}")


# ---------------------------------------------------------------- T4 仿射恒等
def t4_affine_identity():
    x = np.random.default_rng(1).random((4, 28, 28)).astype(np.float32)
    A = np.zeros((4, 2, 2))
    A[:, 0, 0] = 1.0
    A[:, 1, 1] = 1.0
    t = np.zeros((4, 2))
    out = PP.warp_affine(x, A, t)
    check("T4 warp_affine(A=I, t=0) 恒等", float(np.abs(out - x).max()) < 1e-6,
          f"max 差 {np.abs(out - x).max():.2e}")
    # 越界填 0 而不是 clip：out[r] = X(r − t)，t_r = −10 ⇒ 内容整体上移 10 px，
    # **下** 10 行取到源坐标 28..37（越界）⇒ 必须为 0（若实现成 clip 会复制出拖影）
    t2 = np.zeros((4, 2))
    t2[:, 0] = -10.0
    out2 = PP.warp_affine(x, A, t2)
    check("T4b 越界填 0（不是拖影）", float(out2[0, -5:, :].max()) == 0.0,
          f"下 5 行 max = {out2[0, -5:, :].max()}")


# ---------------------------------------------------------------- T5 逐图独立
def t5_per_image_independence():
    a = np.random.default_rng(2).integers(0, 255, size=(16, 28, 28)).astype(np.uint8)
    batch = PP.p0(a)
    one = np.concatenate([PP.p0(a[i:i + 1]) for i in range(16)], axis=0)
    d = float(np.abs(batch - one).max())
    check("T5 P0 逐图独立（批量 == 逐张）", d == 0.0, f"max 差 {d:.2e}")


# ---------------------------------------------------------------- T6 train/predict 同链
def t6_pipeline_consistency():
    """predict 侧只能调用同一个 p0 / extract / pipeline.transform —— 这里断言三者串起来可复现。"""
    a = np.random.default_rng(3).integers(0, 255, size=(64, 28, 28)).astype(np.uint8)
    x = PP.p0(a)
    feat = F.extract(x)
    pipe = P.FeaturePipeline(k=32).fit(feat)
    Z1 = pipe.transform(feat)
    # 模拟 predict：**逐张**走一遍完整链（predict 接口一次收一张图）
    Z2 = np.concatenate([pipe.transform(F.extract(PP.p0(a[i:i + 1]))) for i in range(64)], axis=0)
    d = float(np.abs(Z1 - Z2).max())
    check("T6 训练链 == 推理链（端到端逐位一致）", d < 1e-5, f"max 差 {d:.2e}")
    nrm = np.linalg.norm(Z1, axis=1)
    check("T6b 逐样本 L2 归一化后范数 = 1", float(np.abs(nrm - 1.0).max()) < 1e-5,
          f"max|‖z‖−1| = {np.abs(nrm - 1.0).max():.2e}")


# ---------------------------------------------------------------- T7 PCA ≡ SVD
def t7_pca_equals_svd():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(500, 40)).astype(np.float32)
    sc = P.Standardizer().fit(X)
    Xs = sc.transform(X)
    p = P.PCA(k=6).fit(Xs)
    U, S, Vt = np.linalg.svd(Xs - Xs.mean(axis=0), full_matrices=False)
    # 逐主成分比对（允许符号相反）
    ok = True
    detail = []
    for i in range(6):
        a = p.components[i]
        b = Vt[i]
        dot = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        ok = ok and dot > 0.999
        detail.append(f"{dot:.6f}")
    check("T7 协方差 PCA 主成分 ≡ SVD 右奇异向量（允许 ±）", ok, "cos = " + ",".join(detail))
    evr = p.evr
    check("T7b 累计解释方差单调且末值 = 1", bool(np.all(np.diff(evr) >= -1e-9)) and abs(evr[-1] - 1) < 1e-6,
          f"evr[-1] = {evr[-1]:.8f}")


# ---------------------------------------------------------------- T8 SVM 学会线性可分
def t8_svm_separable():
    """10 个类簇（中心在半径 3 的球上、簇内噪声 0.3）→ 逐样本 L2 归一化 → 应当 100% 可分。

    ⚠ 不要用"随机 W_true 打标签"来构造合成数据：那种数据的**最小间隔可能远小于 Δ=1**，
    在 ‖W‖ ≤ 1/√λ 的球约束下根本达不到 100%（实测卡在 93–97%），会让这条门禁假报警。
    """
    rng = np.random.default_rng(5)
    k, n_per = 20, 60
    C = rng.normal(size=(10, k))
    C = C / np.linalg.norm(C, axis=1, keepdims=True) * 3.0
    X = np.concatenate([C[c] + 0.3 * rng.normal(size=(n_per, k)) for c in range(10)])
    y = np.repeat(np.arange(10), n_per).astype(np.int64)
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    m = PegasosSVM(lam=1e-3, epochs=30, batch=64, seed=7)
    m.fit(X, y)
    acc = float(np.mean(m.predict(X) == y))
    check("T8 Pegasos 在合成线性可分数据上 = 100%", acc >= 0.999, f"train acc = {acc:.4f}")
    cap = 1.0 / np.sqrt(1e-3)
    check("T8b Pegasos 球投影生效 ‖W‖ ≤ 1/√λ", float(np.linalg.norm(m.W)) <= cap * 1.0001,
          f"‖W‖ = {np.linalg.norm(m.W):.3f}，cap = {cap:.3f}")


# ---------------------------------------------------------------- T9 hinge 次梯度有限差分
def t9_gradcheck():
    """与路线 03 的梯度校验同款纪律：解析次梯度 vs 中心差分，相对误差应 < 1e-6。

    只取**非活跃点**（viol 不接近 0）的位置做差分，避开 hinge 在 viol=0 处的不可微点。
    """
    rng = np.random.default_rng(6)
    k, n = 20, 50
    X = rng.normal(size=(n, k))
    y = rng.integers(0, 10, n).astype(np.int64)
    lam = 1e-3
    m = PegasosSVM(lam=lam)
    m.W = rng.normal(size=(10, k)) * 0.1

    def f(W):
        old = m.W
        m.W = W
        v = m.loss(X, y)
        m.W = old
        return v

    _, viol, js = m._margins(X, y)
    act = viol > 0
    A = np.zeros_like(m.W)
    np.add.at(A, js[act], X[act])
    np.add.at(A, y[act], -X[act])
    A /= float(n)
    A += lam * m.W
    eps, worst, scale = 1e-6, 0.0, 0.0
    for i in range(0, 10, 2):
        for j in range(0, k, 3):
            Wp = m.W.copy()
            Wp[i, j] += eps
            Wm = m.W.copy()
            Wm[i, j] -= eps
            g = (f(Wp) - f(Wm)) / (2 * eps)
            worst = max(worst, abs(g - A[i, j]))
            scale = max(scale, abs(g))
    rel = worst / max(scale, 1e-12)
    check("T9 hinge 次梯度 vs 有限差分（rel < 1e-6）", rel < 1e-6,
          f"rel = {rel:.3e}（活跃样本 {int(act.sum())}/{n}）")


# ---------------------------------------------------------------- T10 特征行布局 ↔ 标签
def t10_layout_alignment():
    """**本项目第 4 次栽在"分块写入顺序"上，这条门禁就是为它设的。**

    特征行布局 `[全部原图 | 全部 aug0 | ... ]` 必须与 `y_aug = np.tile(y, 1+mult)` 严格对应。
    早先的错误布局「每块 [原图, aug0..aug3] 交错」在冒烟（只有 1 块）时与 tile 恰好一致，
    全量 12 块时标签整体错位 ⇒ val_acc 0.146（低于随机）却没有任何报错。
    ⇒     判据：**增强行在全部原图里的最近邻，其标签必须等于 `y_aug[r]`**（1-NN 类别一致率）。
    用"最近邻必须命中自己的原图"太严 —— 同一数字的另一个样本常常更近（实测假报警 13/128）；
    而"最近邻的**类别**"很稳（HOG 特征的 1-NN 分类准确率 ≥ 97%）。
    一旦布局与 `np.tile` 错位，这个一致率会直接掉到随机水平（~10%），信号极其明显。
    """
    import augment as A
    import common as C
    tr_x, tr_y = C.load_mnist()[0], C.load_mnist()[1]
    n, blk, mult = 256, 64, 2
    x01 = PP.p0(tr_x[:n])
    y = tr_y[:n].astype(np.int64)
    D = sum(F.DIMS[p] for p in F.PARTS)
    mm = np.empty((n * (1 + mult), D), np.float32)
    r2 = np.random.default_rng(20241005)
    F.extract(x01, out=mm[0:n])
    for s in range(0, n, blk):
        e = min(s + blk, n)
        b = e - s
        aug, _ = A.augment_chunk(x01[s:e], r2, mult=mult)
        for m in range(mult):
            F.extract(aug[m * b:(m + 1) * b], out=mm[n * (m + 1) + s: n * (m + 1) + e])
    y_aug = np.tile(y, 1 + mult)
    orig, olab = mm[:n], y
    agree = 0
    tot = 0
    for m in range(mult):
        Ar = mm[n * (m + 1): n * (m + 2)]
        d = ((Ar * Ar).sum(axis=1, keepdims=True)
             + (orig * orig).sum(axis=1)[None, :] - 2.0 * (Ar @ orig.T))
        nn = np.argmin(d, axis=1)
        agree += int(np.sum(olab[nn] == y_aug[n * (m + 1): n * (m + 2)]))
        tot += n
    rate = agree / tot
    check("T10 增强行布局 ↔ np.tile 标签一致（1-NN 类别一致率 ≥ 0.90）", rate >= 0.90,
          f"一致率 = {rate:.4f}（{agree}/{tot}；错位时应 ≈ 0.10）")


def main():
    print("=" * 72)
    print("路线 05 / 方案 A 训练前单元测试")
    print("=" * 72)
    t1_hog_direction()
    t2_hog_black()
    t3_dims()
    t4_affine_identity()
    t5_per_image_independence()
    t6_pipeline_consistency()
    t7_pca_equals_svd()
    t8_svm_separable()
    t9_gradcheck()
    t10_layout_alignment()
    print("=" * 72)
    if FAILS:
        print(f"❌ {len(FAILS)} 项未通过：{FAILS}")
        return 1
    print("✅ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
