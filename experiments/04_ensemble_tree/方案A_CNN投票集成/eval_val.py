"""路线 04 / 方案 A —— 在 12k VAL 上端到端跑集成推理，并做门禁校验。

不训练。逐个成员真实前向（不是从错误集反推），再做等权硬投票。

## 门禁（任一不过即整体作废）

1. 每个成员**无 TTA** 的错数必须等于该实验的实测值：A 56 / B 66 / C 58 / D 82 / E 95
2. 主成员 **TTA(shift8, K=9)** 的错数必须等于 EXP-03-A-05 的实测值 **51**
3. 集成（无 TTA）必须 = **42 错**
4. 集成（主成员 TTA）必须 = **40 错**

前两条保证"成员的推理被正确复现"，后两条保证"投票组合与离线推算一致"。

用法：
    python eval_val.py --exp-id EXP-04-A-01
    python eval_val.py --exp-id EXP-04-A-01 --limit 600   # 冒烟
"""

import argparse
import csv
import json
import os
import time
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

import ensemble as E                                     # noqa: E402

SPLIT = os.path.join(ROOT, "experiments/03_cnn/方案A_Modern-LeNet", "split_idx.npz")
EXPECT = dict(member_no_tta=dict(A=56, B=66, C=58, D=82, E=95),
              primary_tta=51, ens_no_tta=42, ens_tta=40)


def mcnemar(p1, p2, y):
    b = int(((p1 != y) & (p2 == y)).sum())
    c = int(((p1 == y) & (p2 != y)).sum())
    n = b + c
    chi2 = (abs(b - c) - 1) ** 2 / n if n else 0.0
    p_two = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)) if n else 1.0
    return dict(b=b, c=c, chi2=chi2, p_two=p_two)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="EXP-04-A-01")
    ap.add_argument("--limit", type=int, default=0, help=">0：只取前 N 张 val（冒烟）")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--skip-tta", action="store_true", help="跳过主成员 TTA 与含 TTA 的门禁")
    args = ap.parse_args()

    run_dir = os.path.join(HERE, "runs", args.exp_id)
    os.makedirs(run_dir, exist_ok=True)

    tr_x = np.load(os.path.join(ROOT, "data", "mnist", "npy", "train_images.npy"))
    tr_y = np.load(os.path.join(ROOT, "data", "mnist", "npy", "train_labels.npy"))
    va_idx = np.load(SPLIT)["val_idx"].astype(int)
    if args.limit:
        va_idx = va_idx[:args.limit]
    X, y = tr_x[va_idx], tr_y[va_idx].astype(int)
    N = len(y)
    print(f"val: {X.shape}  |VAL| = {N}")

    # ---------------- 1. 加载成员并逐个复现 ----------------
    t0 = time.perf_counter()
    members = [E.Member(s) for s in E.MEMBERS]
    print(f"加载 5 个成员：{time.perf_counter() - t0:.1f} s")

    print("\n=== 门禁 1：各成员（无 TTA）错数复现 ===")
    member_err, member_pred = {}, {}
    for m in members:
        t = time.perf_counter()
        p = m.predict(X, chunk=args.chunk)
        e = int((p != y).sum())
        member_err[m.tag] = e
        member_pred[m.tag] = p
        ok = (not args.limit) and (e == m.expect_err)
        flag = "✅" if ok else ("⚠️冒烟跳过" if args.limit else "❌ 作废")
        print(f"  {m.tag}: 错 {e:4d}（期望 {m.expect_err:4d}）{flag}  {time.perf_counter()-t:6.1f} s")
        if not args.limit:
            assert e == m.expect_err, f"成员 {m.tag} 门禁未过"

    baseA = member_pred["A"]

    # ---------------- 2. 主成员 TTA ----------------
    ens_tta_pred = None
    tta_pred = None
    if not args.skip_tta:
        print("\n=== 门禁 2：主成员 TTA(shift8, K=9) 错数复现 ===")
        t = time.perf_counter()
        tta_pred = members[0].predict_tta(X, chunk=args.chunk)
        e = int((tta_pred != y).sum())
        ok = (not args.limit) and (e == EXPECT["primary_tta"])
        print(f"  TTA-A: 错 {e:4d}（期望 {EXPECT['primary_tta']}）"
              f"{'✅' if ok else ('⚠️冒烟跳过' if args.limit else '❌ 作废')}  {time.perf_counter()-t:6.1f} s")
        if not args.limit:
            assert e == EXPECT["primary_tta"], "主成员 TTA 门禁未过"

    # ---------------- 3. 集成 ----------------
    print("\n=== 门禁 3/4：等权硬投票 ===")
    S = np.zeros((N, 10), dtype=np.float64)
    for tag, p in member_pred.items():
        S[np.arange(N), p] += 1.0
    mx = S.max(axis=1); ties = (S == mx[:, None]).sum(axis=1)
    ens_no_tta = np.where(ties > 1, baseA, S.argmax(axis=1)).astype(np.int64)
    e_nt = int((ens_no_tta != y).sum())
    print(f"  集成（无 TTA）: 错 {e_nt:4d}（期望 {EXPECT['ens_no_tta']}）"
          f"{'✅' if (not args.limit and e_nt == EXPECT['ens_no_tta']) else ('⚠️' if args.limit else '❌ 作废')}"
          f"  平票 {int((ties > 1).sum())} 张")
    if not args.limit:
        assert e_nt == EXPECT["ens_no_tta"], "集成（无 TTA）门禁未过"

    if not args.skip_tta:
        S2 = np.zeros((N, 10), dtype=np.float64)
        S2[np.arange(N), tta_pred] += 1.0
        for tag in ("B", "C", "D", "E"):
            S2[np.arange(N), member_pred[tag]] += 1.0
        mx2 = S2.max(axis=1); ties2 = (S2 == mx2[:, None]).sum(axis=1)
        ens_tta_pred = np.where(ties2 > 1, tta_pred, S2.argmax(axis=1)).astype(np.int64)
        e_t = int((ens_tta_pred != y).sum())
        print(f"  集成（主成员 TTA）: 错 {e_t:4d}（期望 {EXPECT['ens_tta']}）"
              f"{'✅' if (not args.limit and e_t == EXPECT['ens_tta']) else ('⚠️' if args.limit else '❌ 作废')}"
              f"  平票 {int((ties2 > 1).sum())} 张")
        if not args.limit:
            assert e_t == EXPECT["ens_tta"], "集成（含 TTA）门禁未过"

    if args.limit:
        print("\n[冒烟模式] 已跳过全部门禁断言，仅验证可跑通。")
        return

    # ---------------- 4. 落盘 ----------------
    final = ens_tta_pred if ens_tta_pred is not None else ens_no_tta
    err_idx = np.where(final != y)[0]
    np.savez(os.path.join(run_dir, "val_errors.npz"),
             val_idx=err_idx, pred=final[err_idx], true=y[err_idx])
    np.savez(os.path.join(run_dir, "member_preds.npz"),
             y_true=y, **{f"p_{k}": v for k, v in member_pred.items()},
             **({"p_A_tta": tta_pred} if tta_pred is not None else {}),
             ens_no_tta=ens_no_tta, **({"ens_tta": ens_tta_pred} if ens_tta_pred is not None else {}))
    cm = np.zeros((10, 10), dtype=np.int64)
    for t_, p_ in zip(y, final):
        cm[t_, p_] += 1
    np.savez(os.path.join(run_dir, "cm.npz"), cm=cm)

    mc_nt = mcnemar(baseA, ens_no_tta, y)
    mc_t = mcnemar(baseA, final, y)
    summary = dict(
        exp_id=args.exp_id, route="04", scheme="A", level="L0",
        change_point="整体切换自 路线04 文档方案 A（Extra-Trees）→ 同族 CNN 等权硬投票集成",
        split="48k/12k", split_seed=20241005, n_val=N,
        base_from="03-A-04（56 错 / 0.995333）作为对照基线",
        member_err_no_tta=member_err,
        primary_tta_err=int((tta_pred != y).sum()) if tta_pred is not None else None,
        ens_no_tta_err=e_nt,
        ens_tta_err=int((final != y).sum()),
        val_acc=float(1 - int((final != y).sum()) / N),
        tie_count=int((ties2 > 1).sum()) if ens_tta_pred is not None else int((ties > 1).sum()),
        mcnemar_vs_A_no_tta=mc_nt,
        mcnemar_vs_A_final=mc_t,
        members=[dict(tag=m.tag, role=m.role, variant=m.variant,
                      run=m.__dict__.get("tag"), expect_err=m.expect_err) for m in members],
        tta_views=len(E._TTA_VIEWS),
    )
    with open(os.path.join(run_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print("\n=== 结论 ===")
    print(f"  基线 03-A 单模      : 错 {int((baseA != y).sum())}  val_acc {1-(baseA!=y).sum()/N:.6f}")
    if tta_pred is not None:
        print(f"  主成员 + TTA        : 错 {int((tta_pred != y).sum())}  val_acc {1-(tta_pred!=y).sum()/N:.6f}")
    print(f"  集成（无 TTA）      : 错 {e_nt}  val_acc {1-e_nt/N:.6f}  "
          f"b={mc_nt['b']} c={mc_nt['c']} χ²={mc_nt['chi2']:.3f} p={mc_nt['p_two']:.6f}")
    print(f"  集成（主成员 TTA）★ : 错 {int((final != y).sum())}  val_acc {1-int((final!=y).sum())/N:.6f}  "
          f"b={mc_t['b']} c={mc_t['c']} χ²={mc_t['chi2']:.3f} p={mc_t['p_two']:.6f}")
    print(f"\n已写：{run_dir}")


if __name__ == "__main__":
    main()
