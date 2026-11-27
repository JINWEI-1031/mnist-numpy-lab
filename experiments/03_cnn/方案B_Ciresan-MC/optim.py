"""自实现优化器：Adam（默认）+ SGD/Nesterov Momentum（对照用），文档 §1.4。

关键三条：
  1. **bias correction 必须做**（t 从 1 计数），否则前几百步步长偏小（§1.4 明写）。
  2. **weight decay 用 decoupled（AdamW 形式）**：θ ← θ − α·m̂/(√v̂+ε) − α·λ·θ，
     不写进 L 的梯度（§1.3 / §1.4），避免与 Adam 的自适应步长打架。
  3. **decay 只作用于卷积/全连接的权重 W**，bias 与 BN 的 γ/β 不做 decay（§0 表格 + §1.3）。

`running_mean` / `running_var` 是 EMA 累积的统计量，**不是可学习参数**，绝不进优化器
（这是文档 §3.8 风险①的相关条目：把它们当参数更新会让推理期统计失效）。
"""

import numpy as np


def learnable_keys(params):
    return [k for k in params
            if not (k.startswith("running_mean") or k.startswith("running_var"))]


def decay_keys(params):
    """只 decay 名字以 `W` 结尾的权重张量（conv/fc 的权重）。"""
    return [k for k in learnable_keys(params) if k.endswith("W")]


def init_opt_state(params):
    state = {"t": 0}
    for k in learnable_keys(params):
        state[f"m_{k}"] = np.zeros_like(params[k])
        state[f"v_{k}"] = np.zeros_like(params[k])
    return state


def optimizer_step(params, grads, state, lr, weight_decay=0.0, kind="adam",
                   beta1=0.9, beta2=0.999, eps=1e-8, mu=0.9):
    """原地更新 params / state。t 从 1 开始计数。"""
    state["t"] += 1
    t = state["t"]
    dk = set(decay_keys(params))
    for k in learnable_keys(params):
        g = grads[k]
        assert g.shape == params[k].shape, f"{k} 梯度形状 {g.shape} != {params[k].shape}"
        if kind == "adam":
            m = state[f"m_{k}"]
            v = state[f"v_{k}"]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * (g * g)
            mhat = m / (1.0 - beta1 ** t)
            vhat = v / (1.0 - beta2 ** t)
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)
        elif kind == "momentum":                       # SGD + Momentum
            v = state[f"v_{k}"]
            v *= mu
            v -= lr * g
            params[k] += v
        else:
            raise ValueError(kind)
        if weight_decay and k in dk:
            params[k] -= lr * weight_decay * params[k]  # decoupled：与 α·λ·θ 等价的一步衰减


def step_lr(epoch, lr0, decay_epochs=(10, 15), factor=0.5):
    """文档 §3.6 的分段阶跃 StepLR：epoch 10 后 ×0.5，epoch 15 后再 ×0.5。

    epoch 从 0 计起，`decay_epochs=(10,15)` 表示「跑完第 10 个 epoch（即 epoch>=10）降一次」。
    """
    lr = lr0
    for e in decay_epochs:
        if epoch >= e:
            lr *= factor
    return lr


def exp_lr(epoch, lr0, decay=0.995):
    """方案 B 的指数衰减（文档 §4.6）：α_t = α_0 · decay^t，t = epoch。

    Cireşan 2011/2012 用的正是 "simple exponential decay rate"；文档默认 decay=0.995。
    注意：40 epoch 后累计衰减 0.995^39 ≈ 0.822（很温和），不是主要的学习率手段。
    """
    return float(lr0) * (float(decay) ** int(epoch))


def grad_global_norm(grads):
    return float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
