"""Softmax + 多类交叉熵（合并层），文档 §1.3 / §3.2(a)。

不要单独实现 softmax 层：与 CE 联立后 Jacobian 10×10 坍缩成一行
    ∂L/∂z_{n,k} = (1/m)·(p_{n,k} − 1[k=y_n])
（推导见 §3.2(a)）。loss 用 log-sum-exp 稳定化：log p = z − log Σ e^z，先减 max。

**特别注意**：损失里**不含正则项**。本路线的 weight decay 是 decoupled（AdamW 形式），
写在优化器里而不写进 L 的梯度（§1.3 正则项条目 / §1.4 Adam 更新式），
这一点与路线 02 方案 A「L2 写在损失里」不同，跨路线比较时不能直接比 λ。
"""

import numpy as np


def softmax_cross_entropy(logits, y):
    """返回 (loss, dlogits)。logits: (N,10)，y: (N,) int。"""
    n = logits.shape[0]
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    sums = e.sum(axis=1, keepdims=True)
    lse = m + np.log(sums)
    correct = logits[np.arange(n), y].reshape(-1, 1)
    loss = float(np.mean(lse - correct))

    P = e / sums
    dlogits = P
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


def softmax_probs(logits):
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)
