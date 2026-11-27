"""画方案 A（BN-Deep-MLP）的训练曲线：data loss 双线 + accuracy 双线（纵轴放大）。

数据来自 `curves.npz`（train.py 真实运行输出），仅绘图，不参与核心学习（合规）。
Matplotlib 版本标签用英文，避免中文字体缺失导致方块。
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "curves.npz"))
tr_l, va_l = z["train_loss"], z["val_loss"]
tr_a, va_a = z["train_acc"], z["val_acc"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].plot(tr_l, label="train (data loss)")
ax[0].plot(va_l, label="val (data loss)")
best = int(np.argmin(va_l))
ax[0].axvline(best, color="grey", ls="--", lw=1)
ax[0].scatter([best], [va_l[best]], color="red", zorder=5,
              label=f"best val_loss @ep{best}")
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("cross-entropy data loss (no L2)")
ax[0].set_title("Loss curve - 02/A BN-Deep-MLP")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].plot(tr_a * 100, label="train acc")
ax[1].plot(va_a * 100, label="val acc")
ax[1].axvline(best, color="grey", ls="--", lw=1)
ax[1].set_ylim(94, 100)
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("accuracy (%)")
ax[1].set_title(f"Accuracy - best val {va_a[best]*100:.2f}% @ep{best}")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, "loss_curve.png")
plt.savefig(out, dpi=130)
print(f"saved {out}")
