"""方案 A 的数据增强：纯整数平移（无需插值）。

01 文档 §4.6(b)：平移是主力，×5 / ×9 / ×13(±2)。
- 整数像素搬移，纯 memcpy 级，不走插值（np.roll 会环绕，禁用）；
- 增强发生在去斜 / 质心居中之后、reshape 与 PCA 之前（§4.6(d)）；
- 只作用于 TRAIN，VAL / 测试零增强。
"""

import numpy as np

from preprocess import _shift_uniform

# (Δrow, Δcol)
SHIFTS = {
    1: [(0, 0)],
    5: [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)],
    9: [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1)],
    13: [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
         (1, 1), (1, -1), (-1, 1), (-1, -1),
         (2, 0), (-2, 0), (0, 2), (0, -2)],
}


def get_shifts(aug_factor):
    if aug_factor not in SHIFTS:
        raise ValueError(f"aug_factor 只实现 {sorted(SHIFTS)}，收到 {aug_factor}")
    return SHIFTS[aug_factor]


def augment_count(n_base, aug_factor):
    return n_base * len(get_shifts(aug_factor))


def shift_view(x, dr, dc):
    """x: (n,28,28) float32 → 平移后的副本 (n,28,28) float32"""
    return _shift_uniform(x, dr, dc)
