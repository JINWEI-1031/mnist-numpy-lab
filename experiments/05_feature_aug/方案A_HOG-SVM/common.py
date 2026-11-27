"""路线 05 / 方案 A「HOG + 几何特征 → PCA → 自实现多类线性 SVM」公共工具：
数据加载、分层划分、跨路线一致性断言、计时、峰值内存、评估、曲线/汇总日志、McNemar 配对检验。

本文件以 `experiments/03_cnn/方案A_Modern-LeNet/common.py` 为底本复制（数据加载 / 分层划分 /
计时 / 内存 / 评估 / 曲线日志部分逐字一致），目的是让每个方案目录自包含（不跨方案 import），
并让跨路线的数值口径保持一致。

**本路线相对底本的新增（两处）：**
  1. `CROSS_ROUTE_SPLITS` 追加路线 03 已落盘的划分 —— 路线 05 是第四条开工的路线，
     必须与 01 / 02 / 03 三份 `split_idx.npz` 同时逐位一致，否则速查表数字不能横向相减。
  2. `mcnemar()` —— 精确二项 McNemar 配对检验（记录纪律 5：任何"X 优于 Y"必须同时给净差张数与 p 值）。
     本路线跑消融阶梯（§10.1）会做大量两两比较，且**不重跑推理**（两份预测向量直接比对）。

依赖：numpy 1.26.4（本机 python）。仅用 numpy + 标准库。
本模块不引入 sklearn / scipy / torch / cv2（作业合规硬要求）。
"""

import csv
import ctypes
import json
import os
import time
from ctypes import wintypes

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
NPY_DIR = os.path.join(ROOT, "data", "mnist", "npy")
SEED = 20241005
VAL_FRAC = 0.2  # 48k / 12k，与路线 01 / 02 同口径

# 路线 01 / 02 / 03 已落盘的划分索引，用于跨路线一致性断言
CROSS_ROUTE_SPLITS = [
    os.path.join(ROOT, "experiments", "01_classical_ml", "方案A_增强kNN", "split_idx.npz"),
    os.path.join(ROOT, "experiments", "02_mlp", "方案A_BN-Deep-MLP", "split_idx.npz"),
    os.path.join(ROOT, "experiments", "03_cnn", "方案A_Modern-LeNet", "split_idx.npz"),
]


# --------------------------------------------------------------------------
# 数据加载（只读，绝不回写 data/）
# --------------------------------------------------------------------------
def load_mnist():
    tr_x = np.load(os.path.join(NPY_DIR, "train_images.npy"))  # (60000,28,28) uint8
    tr_y = np.load(os.path.join(NPY_DIR, "train_labels.npy"))  # (60000,) uint8
    te_x = np.load(os.path.join(NPY_DIR, "test_images.npy"))   # (10000,28,28) uint8
    te_y = np.load(os.path.join(NPY_DIR, "test_labels.npy"))   # (10000,) uint8
    assert tr_x.shape == (60000, 28, 28) and te_x.shape == (10000, 28, 28)
    return tr_x, tr_y.astype(np.int64), te_x, te_y.astype(np.int64)


def stratified_split(labels, val_frac=VAL_FRAC, seed=SEED):
    """分层随机划分（自实现，不引 sklearn.model_selection）。

    与路线 01 / 02 的 common.py 逐字一致 —— 这是跨路线复用划分的前提。
    返回的两个索引数组均按原始索引升序排列 —— 保证确定性。
    """
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        idx = rng.permutation(idx)
        n_val = int(round(len(idx) * val_frac))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    tr = np.sort(np.concatenate(train_parts))
    va = np.sort(np.concatenate(val_parts))
    return tr, va


def assert_cross_route_split(tr_idx, va_idx, extra_paths=None, verbose=True, sink=print):
    """断言本路线的划分与路线 01 / 02 已落盘的划分逐位一致。

    不通过就直接抛 AssertionError —— 宁可开工前炸，也不要跑完几小时才发现数字不可比。
    `sink` 可传入自定义的收集函数（如写日志的 p），否则直接 print。
    """
    say = sink if sink is not None else (lambda *a: None)
    paths = list(CROSS_ROUTE_SPLITS) + list(extra_paths or [])
    checked = 0
    for p in paths:
        if not os.path.exists(p):
            if verbose:
                say(f"  [skip] 不存在，跳过：{p}")
            continue
        z = np.load(p)
        same_tr = np.array_equal(z["train_idx"], tr_idx)
        same_va = np.array_equal(z["val_idx"], va_idx)
        if not (same_tr and same_va):
            raise AssertionError(
                f"划分与 {p} 不一致：train 一致={same_tr}, val 一致={same_va}\n"
                f"  本路线 train={len(tr_idx)} val={len(va_idx)}；"
                f"对方 train={len(z['train_idx'])} val={len(z['val_idx'])}"
            )
        checked += 1
        if verbose:
            say(f"  [ok] 逐位一致：{os.path.relpath(p, ROOT)} "
                f"(train {len(z['train_idx'])} / val {len(z['val_idx'])})")
    if verbose:
        say(f"  跨路线一致性断言通过（比对 {checked} 份）")
    return checked


def subsample_stratified(idx, labels, n, seed=SEED):
    """从已划分好的索引里再按类等比抽 n 个（冒烟测试用，避免直接截断导致的类别偏斜）。"""
    if n <= 0 or n >= len(idx):
        return idx
    rng = np.random.default_rng(seed)
    lab = labels[idx]
    parts = []
    for c in np.unique(lab):
        sub = idx[lab == c]
        m = int(round(n * len(sub) / len(idx)))
        m = min(max(m, 1), len(sub))
        parts.append(rng.choice(sub, size=m, replace=False))
    return np.sort(np.concatenate(parts))


def save_split(split_path, tr_idx, va_idx, seed=SEED):
    np.savez(split_path, train_idx=tr_idx, val_idx=va_idx, seed=np.int64(seed))


def load_split(split_path):
    z = np.load(split_path)
    return z["train_idx"], z["val_idx"]


# --------------------------------------------------------------------------
# 计时与峰值内存
# --------------------------------------------------------------------------
class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks = []

    def lap(self, name):
        t = time.perf_counter()
        self.marks.append((name, t - self.t0))
        self.t0 = t
        return self.marks[-1][1]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


if os.name == "nt":
    _kernel32 = ctypes.windll.kernel32
    _psapi = ctypes.windll.psapi
    _kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    _kernel32.GetCurrentProcess.argtypes = []
    _psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.c_ulong
    ]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
else:
    _kernel32 = _psapi = None


def _pmc():
    """读取进程内存计数器；失败返回 None。

    注意：GetCurrentProcess() 返回伪句柄 -1，必须显式声明 restype=c_void_p，
    否则 ctypes 按 32 位 int 传递会让高位变垃圾，GetProcessMemoryInfo 报 ERROR_INVALID_HANDLE。
    """
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ok = _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if ok:
            return pmc
    except Exception:
        pass
    return None


def peak_mem_mb():
    pmc = _pmc()
    return pmc.PeakWorkingSetSize / (1024.0 * 1024.0) if pmc else -1.0


def mem_mb():
    pmc = _pmc()
    return pmc.WorkingSetSize / (1024.0 * 1024.0) if pmc else -1.0


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def accuracy(pred, y):
    return float(np.mean(pred == y))


def confusion_matrix(pred, y, n_cls=10):
    """cm[true, pred]"""
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y.astype(np.int64), pred.astype(np.int64)), 1)
    return cm


def top_confusions(cm, top=10):
    """返回 ((true, pred), count) 列表，按错误数降序，排除对角线。"""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append(((i, j), int(cm[i, j])))
    pairs.sort(key=lambda t: -t[1])
    return pairs[:top]


def per_class_acc(cm):
    return np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan for i in range(cm.shape[0])])


# --------------------------------------------------------------------------
# 每 epoch 曲线日志（训练成本高的路线必须一次跑全，不能事后补埋点）
# --------------------------------------------------------------------------
CURVE_FIELDS = [
    "epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_err",
    "val_viol_rate", "n_train_seen", "epoch_sec", "cum_sec", "peak_mem_mb", "note",
]


class CurveLogger:
    def __init__(self, path, append=False):
        """append=True：续写已有曲线（断点续训用），不重复写表头。"""
        self.path = path
        self.f = open(path, "a" if append else "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=CURVE_FIELDS)
        if not append:
            self.w.writeheader()
        self.f.flush()

    def log(self, **kw):
        self.w.writerow({k: kw.get(k, "") for k in CURVE_FIELDS})
        self.f.flush()

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------
# run 级汇总（与速查表口径对齐：一次实验一行）
# --------------------------------------------------------------------------
SUMMARY_FIELDS = [
    "exp_id", "route", "scheme", "variant", "level", "change_point",
    "seed", "split", "n_train", "n_val",
    "val_acc", "val_err_n", "val_loss", "best_epoch", "test_acc",
    "epochs", "batch", "lr", "wd", "dropout", "aug",
    "params", "train_sec", "epoch_sec_med", "peak_mem_mb", "model_mb", "note",
]


def append_summary(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} | {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# McNemar 配对检验（自实现；不引 scipy.stats）
# --------------------------------------------------------------------------
def _binom_sf_two_sided(b, c):
    """双侧精确二项 p 值：n = b + c 次"不一致"试验中，成功数偏离 n/2 至少 |b - n/2| 的概率。

    P(X <= k) 用对数阶乘算（k 可达数千，用 math.lgamma 避免溢出）。
    """
    import math
    n = b + c
    if n == 0:
        return 1.0

    def log_choose(n_, k_):
        return math.lgamma(n_ + 1) - math.lgamma(k_ + 1) - math.lgamma(n_ - k_ + 1)

    def cdf(k):
        # P(X <= k)，X ~ Binom(n, 0.5)
        s = 0.0
        for i in range(0, k + 1):
            s += math.exp(log_choose(n, i) - n * math.log(2.0))
        return min(s, 1.0)

    k = min(b, c)
    p = 2.0 * cdf(k)
    return min(p, 1.0)


def mcnemar(pred_a, pred_b, y):
    """配对比较两次在同一批样本上的预测。返回 dict。

    b = A 对 B 错（A 救回），c = A 错 B 对（A 弄坏）。
    双侧精确二项 p；同时给带连续性修正的 McNemar chi2（与路线 03 记录口径一致）。
    """
    ca = (pred_a == y)
    cb = (pred_b == y)
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    both_wrong = int(np.sum(~ca & ~cb))
    chi2 = 0.0 if (b + c) == 0 else (abs(b - c) - 1) ** 2 / float(b + c)
    return {
        "n": int(len(y)),
        "err_a": int(np.sum(~ca)), "err_b": int(np.sum(~cb)),
        # b = A 对 B 错（A 救回）；c = A 错 B 对（A 弄坏）
        # ⇒ net = b − c = err_B − err_A，正 = **A（第一个参数）更少错**
        "net": int(np.sum(ca & ~cb)) - int(np.sum(~ca & cb)),
        "b": b, "c": c, "both_wrong": both_wrong,
        "chi2_cc": chi2,
        "p_exact_two_sided": _binom_sf_two_sided(b, c),
    }
