"""加载 `model/` 中的最佳 checkpoint，在 12k VAL 上重新推理：
① 验证保存—加载一致性（交付前最后一道防线，§2.9 sanity 3）
② 实测 VAL 推理耗时（速查表需要，禁止估算）

运行：python eval_model.py
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from mlp import predict_batch  # noqa: E402
from preprocess import Preprocessor, Standardizer  # noqa: E402

SEED = 20241005


def main():
    d = os.path.join(HERE, "model")
    z = np.load(os.path.join(d, "params.npz"), allow_pickle=False)
    params = {k: z[k] for k in z.files}
    std = Standardizer.load(os.path.join(d, "standardizer.npz"))
    with open(os.path.join(d, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)

    tr_x, tr_y, _, _ = common.load_mnist()
    tr_idx, va_idx = common.load_split(os.path.join(HERE, "split_idx.npz"))
    X_va_u8, y_va = tr_x[va_idx], tr_y[va_idx]

    pre = Preprocessor(std)
    t0 = time.perf_counter()
    X_va = pre.transform(X_va_u8)          # 预处理（含极性+/255+标准化+展平）
    t_pre = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = predict_batch(params, X_va)
    t_infer = time.perf_counter() - t0

    acc = float(np.mean(pred == y_va))
    err = int(np.sum(pred != y_va))
    print(f"[load]  layer_dims={meta['layer_dims']}  epoch={meta['best']['epoch']}  "
          f"mu={meta['mu_train']:.6f} sigma={meta['std_train']:.6f}")
    print(f"[eval]  12k VAL 预处理 {t_pre:.3f} s ｜ 推理 {t_infer:.3f} s ｜ "
          f"acc={acc:.4f} 错误数={err}")
    print(f"[check] 训练时记录的 val_acc={meta['best']['val_acc']:.4f} → "
          f"{'一致 ✅' if abs(acc - meta['best']['val_acc']) < 1e-9 else '不一致 ❌'}")
    common.dump_json(os.path.join(HERE, "eval_summary.json"),
                     dict(val_acc=acc, val_err=err, preprocess_sec=t_pre, infer_sec=t_infer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
