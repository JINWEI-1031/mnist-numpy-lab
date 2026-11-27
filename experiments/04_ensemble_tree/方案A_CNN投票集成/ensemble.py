"""路线 04 / 方案 A —— 同族 CNN 等权硬投票集成（主成员带 TTA）。

## 这是什么

把 5 个**已经训练完**的 CNN 成员（路线 03 的产物）合成一个预测器：

    TTA-A（主成员，9 视平均）+ B + C + D + E  →  等权硬投票（平票 → 主成员）

**不训练任何新模型**；只做推理侧的组合。成员权重与投票规则**零超参**，不拟合、不需要 OOF。

## 为什么是"等权硬投票"（实测依据，见 `路线04_集成与树_方案设计分析.md` §三）

| 对比项 | 实测（12k VAL） |
|---|---|
| 等权硬投票 | **42 错**（净 +14，p=0.00131）|
| 软投票（概率平均） | 43 错 |
| 软投票（几何平均） | 46 错 |
| 加权软投票 A×2 / A×3 | 44 / 46 错 |
| 等权硬投票 + 主成员 TTA | **40 错**（净 +16，p=0.001544）|

机理：这批 CNN 的概率**严重饱和**（正确样本 margin 中位数 = 1.0000），概率平均退化成
"谁最自信谁说了算"，而置信度与正确率不同阶 ⇒ 一人一票反而更抗"自信地错"。
且 98.58% 的样本五人全票一致、平票仅 2 张 ⇒ 等权规则几乎没有自由度可调。

## ★ 两个必须知道的实现坑

1. 方案 B 的 `cnn.PRESETS` 键是 **`"B"`**，A/C/D/E 才是 `"M"`。
2. 跨方案目录切 `sys.path` 时必须连带 `sys.modules.pop("layers")` 等，
   否则会串到别的方案的 `layers.py`（方案 C 需要 `conv1x1_backward`，方案 A 的 `layers` 没有）。
   ⇒ 本文件用 `_load_member_code()` 统一处理，并返回**闭包**（闭包持有各自模块的 globals，互不干扰）。

## 合规

仅 numpy + 标准库。不引入 sklearn / scipy / torch / cv2 / autograd。
不产生训练样本、不引入外部数据。全部成员均为本项目自实现（手写 conv/BN/pool/Adam/反向传播）。
集成（bagging / stacking）已获教学团队 2026-10-07 书面许可（`项目规范.md` §6.1 Q3）。

依赖：numpy 1.26.4（本机 `python`）。
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # <project-root>

# --------------------------------------------------------------------------
# 成员清单：谁、从哪加载、用什么 variant、评估批大小
# --------------------------------------------------------------------------
# tag   : 代号
# role  : "primary"（参与 TTA 并在平票时胜出）或 "member"
MEMBERS = [
    dict(tag="A", role="primary",
         code_dir="experiments/03_cnn/方案A_Modern-LeNet",
         run_dir="runs/EXP-03-A-04", variant="M", bs=1024, expect_err=56),
    dict(tag="B", role="member",
         code_dir="experiments/03_cnn/方案B_Ciresan-MC",
         run_dir="runs/EXP-03-B-03", variant="B", bs=512, expect_err=66),
    dict(tag="C", role="member",
         code_dir="experiments/03_cnn/方案A_Modern-LeNet",
         run_dir="runs/EXP-03-A-06", variant="M", bs=1024, expect_err=58),
    dict(tag="D", role="member",
         code_dir="experiments/03_cnn/方案A_Modern-LeNet",
         run_dir="runs/EXP-03-A-03", variant="M", bs=1024, expect_err=82),
    dict(tag="E", role="member",
         code_dir="experiments/03_cnn/方案C_NIN-Micro",
         run_dir="runs/EXP-03-C-01", variant="M", bs=256, expect_err=95),
]

# 主成员 TTA 的 9 个视：恒等 + 8 个 ±1 px 平移（与 EXP-03-A-05 的 shift8 配置逐字一致）
_TTA_VIEWS = [(0.0, 0.0)] + [(float(dr), float(dc))
                             for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                             if (dr, dc) != (0, 0)]

_STALE_MODULES = ("common", "cnn", "preprocess", "layers", "augment", "elastic",
                  "optim", "loss", "tta_eval")


def _softmax(L):
    z = L - L.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _load_member_code(code_dir):
    """把 code_dir 顶到 sys.path 最前并清掉同名的残留模块，然后 import。

    返回 (cnn_mod, preprocess_mod, tta_eval_mod_or_None)。
    ★ 调用方必须**立即**把需要的函数取成局部引用 —— 之后再切别的目录也不会失效，
      因为函数对象自带 __globals__，指向各自模块的命名空间。
    """
    code_abs = os.path.join(ROOT, code_dir)
    sys.path = [p for p in sys.path
                if not (p.endswith("方案A_Modern-LeNet")
                        or p.endswith("方案B_Ciresan-MC")
                        or p.endswith("方案C_NIN-Micro"))]
    sys.path.insert(0, code_abs)
    for m in _STALE_MODULES:
        sys.modules.pop(m, None)
    import importlib
    cnn = importlib.import_module("cnn")
    preprocess = importlib.import_module("preprocess")
    tta = None
    if os.path.exists(os.path.join(code_abs, "tta_eval.py")):
        tta = importlib.import_module("tta_eval")
    return cnn, preprocess, tta


class Member:
    """一个已训练 CNN 成员的推理闭包。"""

    def __init__(self, spec):
        self.tag = spec["tag"]
        self.role = spec["role"]
        self.variant = spec["variant"]
        self.bs = spec["bs"]
        self.expect_err = spec["expect_err"]
        code_abs = os.path.join(ROOT, spec["code_dir"])
        run_abs = os.path.join(code_abs, spec["run_dir"])

        cnn, preprocess, tta = _load_member_code(spec["code_dir"])
        # 立即固化引用，避免后续 sys.path 切换造成串模块
        self._forward = cnn.forward
        self._build_indices = cnn.build_indices
        self._Preprocessor = preprocess.Preprocessor
        self._to01 = preprocess.Preprocessor._to01
        self._warp_views = tta.warp_views if tta is not None else None

        z = np.load(os.path.join(run_abs, "model", "params.npz"))
        self.params = {k: z[k] for k in z.files}
        self.pre = self._Preprocessor.load(os.path.join(run_abs, "model", "preproc.npz"))
        self.indices = self._build_indices(self.variant)

    # ---- 单次前向（不含 TTA）----
    def _forward_batch(self, X, bs=None):
        bs = self.bs if bs is None else bs
        n = X.shape[0]
        out = np.empty((n, 10), dtype=np.float64)
        for s in range(0, n, bs):
            lg, _ = self._forward(X[s:s + bs], self.params, training=False,
                                  indices=self.indices, variant=self.variant)
            out[s:s + bs] = lg
        return out

    def predict(self, X_u8, chunk=2000):
        """(N,28,28) uint8 → (N,) int64 标签。无 TTA。"""
        n = len(X_u8)
        pred = np.empty(n, dtype=np.int64)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            X = self.pre.transform(X_u8[s:e])
            pred[s:e] = _softmax(self._forward_batch(X)).argmax(axis=1)
        return pred

    def predict_tta(self, X_u8, views=None, chunk=2000):
        """(N,28,28) uint8 → (N,) int64 标签。K 视 softmax 平均后取 argmax。

        ★ 视必须插在流水线第 ⑤ 位（/255 之后、去斜之前），与训练增强同位：
          每个视 → warp → pre.transform_stage() 走完 ⑥⑦⑧⑨。
          若在标准化域做仿射，平移出的空白会被填成"均值灰"而非黑色（训练时从未见过的分布）。
        """
        views = _TTA_VIEWS if views is None else views
        n = len(X_u8)
        K = len(views)
        sum_prob = np.zeros((n, 10), dtype=np.float64)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            x01 = self._to01(X_u8[s:e])
            for (dr, dc) in views:
                X = self.pre.transform_stage(self._warp_views(x01, dr, dc, 0.0, 1.0, 0.0))
                sum_prob[s:e] += _softmax(self._forward_batch(X))
        return (sum_prob / K).argmax(axis=1).astype(np.int64)


class CnnVotingEnsemble:
    """等权硬投票集成。规则：一人一票，平票 → 主成员（primary）。"""

    def __init__(self, members, use_tta=True):
        self.members = members
        self.use_tta = use_tta
        self.primary = next(m for m in members if m.role == "primary")

    @classmethod
    def load(cls, use_tta=True, specs=None):
        return cls([Member(s) for s in (specs or MEMBERS)], use_tta=use_tta)

    def member_preds(self, X_u8):
        """返回 dict: tag → (N,) 标签。主成员按 use_tta 决定是否走 TTA。"""
        out = {}
        for m in self.members:
            if m.role == "primary" and self.use_tta:
                out[m.tag] = m.predict_tta(X_u8)
            else:
                out[m.tag] = m.predict(X_u8)
        return out

    def predict(self, X_u8):
        """(N,28,28) uint8 → (N,) int64 集成标签。"""
        preds = self.member_preds(X_u8)
        n = len(X_u8)
        S = np.zeros((n, 10), dtype=np.float64)
        for tag, p in preds.items():
            S[np.arange(n), p] += 1.0
        mx = S.max(axis=1)
        ties = (S == mx[:, None]).sum(axis=1)
        out = S.argmax(axis=1)
        # 平票 → 主成员（实测只有 2 张，判给谁极差 1 张，见分析文档 §三.6）
        return np.where(ties > 1, preds[self.primary.tag], out).astype(np.int64)
