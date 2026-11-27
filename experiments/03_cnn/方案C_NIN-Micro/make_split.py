"""路线 03 / 方案 A：生成并固化数据划分索引（48k train / 12k val，分层，seed 20241005）。

为什么单独一个脚本：划分是本路线第一个、也是唯一不可回退的决策点 —— 它决定
后续所有 val_acc 能不能和路线 01/02 放在同一张速查表上相减。因此让它成为一个
可单独重跑、自带跨路线断言的入口，而不是藏在 train.py 里。

产物：
  experiments/03_cnn/方案A_Modern-LeNet/split_idx.npz   （train_idx / val_idx / seed）
  tmp/_03_makesplit_out.txt                              （本次运行的证据，PowerShell 不回显 stdout）

只读 data/mnist/npy/，绝不回写。
"""

import os

import numpy as np

import common as C


def main():
    out_lines = []

    def p(s):
        print(s)
        out_lines.append(s)

    p("=" * 72)
    p("路线 03 / 方案 A —— 数据划分生成")
    p("=" * 72)
    p(f"  seed = {C.SEED}    val_frac = {C.VAL_FRAC}")

    tr_x, tr_y, te_x, te_y = C.load_mnist()
    p(f"  载入 train {tr_x.shape} / test {te_x.shape}")

    tr_idx, va_idx = C.stratified_split(tr_y, C.VAL_FRAC, C.SEED)
    p(f"  分层划分：train = {len(tr_idx)}，val = {len(va_idx)}，合计 {len(tr_idx) + len(va_idx)}")

    # 基本健康检查
    assert len(tr_idx) + len(va_idx) == 60000, "train+val 必须等于 60k"
    assert len(np.intersect1d(tr_idx, va_idx)) == 0, "train 与 val 不得有交集"
    p("  [ok] 无交集，且合计 60000")

    # 分层性
    p("\n  分层性（每类 val 占比）：")
    worst = 0.0
    for c in range(10):
        n_all = int((tr_y == c).sum())
        n_val = int((tr_y[va_idx] == c).sum())
        frac = n_val / n_all * 100
        worst = max(worst, abs(frac - C.VAL_FRAC * 100))
        p(f"    类 {c}: 总 {n_all:5d}  val {n_val:5d}  ({frac:.2f}%)")
    assert worst < 0.1, f"分层偏差过大：{worst:.3f}%"
    p(f"  [ok] 最大分层偏差 {worst:.3f} 个百分点")

    # 跨路线一致性（本路线的关键新增）
    p("\n  跨路线一致性断言：")
    extra = [
        os.path.join(C.ROOT, "experiments", "01_classical_ml", "方案B_Softmax", "split_idx.npz"),
        os.path.join(C.ROOT, "experiments", "01_classical_ml", "方案C_线性SVM", "split_idx.npz"),
        os.path.join(C.ROOT, "experiments", "02_mlp", "方案B_Shallow-Plain", "split_idx.npz"),
    ]
    n_checked = C.assert_cross_route_split(tr_idx, va_idx, extra_paths=extra, sink=p)

    # 落盘
    here = os.path.dirname(os.path.abspath(__file__))
    split_path = os.path.join(here, "split_idx.npz")
    C.save_split(split_path, tr_idx, va_idx, C.SEED)
    p(f"\n  已落盘：{split_path}")

    # 回读校验：确保存进去的和算出来的逐位一致
    z = np.load(split_path)
    assert np.array_equal(z["train_idx"], tr_idx) and np.array_equal(z["val_idx"], va_idx)
    assert int(z["seed"]) == C.SEED
    p("  [ok] 回读与内存中的索引逐位一致")

    p(f"\n  跨路线比对份数：{n_checked}")
    p("  公开测试集 10k：本路线全程不参与训练/调参，仅最终定稿后跑 1 次。")

    out = os.path.join(C.ROOT, "tmp", "_03_makesplit_out.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines))
    p(f"\n  证据已写入 {out}")


if __name__ == "__main__":
    main()
