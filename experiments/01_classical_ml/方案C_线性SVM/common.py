"""路线 01 / 方案 C 公共工具：数据加载、分层划分、计时、峰值内存、评估、CSV 日志。

本文件从 `experiments/01_classical_ml/方案B_Softmax/common.py` **原样复制**
（其内容又与方案 A 逐字一致），目的是让每个方案目录自包含（不跨方案 import）。
★ 划分与评估口径与方案 A / B 逐位一致，是"三方案同 12k VAL 可比"的前提。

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


def stratified_split(labels, val_frac=0.2, seed=SEED):
    """分层随机划分（自实现，不引 sklearn.model_selection）。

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
# CSV 日志（01 文档 §2.2 的口径）
# --------------------------------------------------------------------------
CSV_FIELDS = [
    "algo", "variant", "key_hparams", "val_acc", "val_err", "n_val",
    "fit_sec", "predict_val_sec", "predict_10k_sec", "peak_mem_mb", "n_proto", "note",
]


def append_result(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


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
