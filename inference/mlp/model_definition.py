import numpy as np


def pixels(images):
    return images.reshape(-1, 784).astype(np.float32) / 255.0


def initialize(rng):
    params = {}
    for layer, (inputs, outputs) in enumerate([(784, 512), (512, 256), (256, 10)], 1):
        weights = rng.standard_normal((inputs, outputs), dtype=np.float32)
        params[f"W{layer}"] = weights * np.sqrt(2.0 / inputs).astype(np.float32)
        params[f"b{layer}"] = np.zeros(outputs, dtype=np.float32)
    return params


def forward(x, params, rng=None):
    z1 = x @ params["W1"] + params["b1"]
    h1 = np.maximum(z1, 0)
    keep = 0.9
    mask1 = mask2 = 1.0
    if rng is not None:
        mask1 = (rng.random(h1.shape, dtype=np.float32) < keep).astype(np.float32) / keep
        h1 *= mask1

    z2 = h1 @ params["W2"] + params["b2"]
    h2 = np.maximum(z2, 0)
    if rng is not None:
        mask2 = (rng.random(h2.shape, dtype=np.float32) < keep).astype(np.float32) / keep
        h2 *= mask2

    scores = h2 @ params["W3"] + params["b3"]
    return scores, (x, z1, h1, z2, h2, mask1, mask2)


def cross_entropy(scores, labels):
    rows = np.arange(len(labels))
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    totals = exp_scores.sum(axis=1, keepdims=True)
    loss = np.mean(np.log(totals[:, 0]) - shifted[rows, labels])

    gradient = exp_scores / totals
    gradient[rows, labels] -= 1
    gradient /= len(labels)
    return loss, gradient


def backward(gradient, cache, params, l2):
    x, z1, h1, z2, h2, mask1, mask2 = cache
    d3 = gradient
    d2 = (d3 @ params["W3"].T) * mask2 * (z2 > 0)
    d1 = (d2 @ params["W2"].T) * mask1 * (z1 > 0)
    return {
        "W3": h2.T @ d3 + l2 * params["W3"],
        "b3": d3.sum(axis=0),
        "W2": h1.T @ d2 + l2 * params["W2"],
        "b2": d2.sum(axis=0),
        "W1": x.T @ d1 + l2 * params["W1"],
        "b1": d1.sum(axis=0),
    }


def adam_step(params, grads, first, second, step, learning_rate):
    beta1, beta2 = 0.9, 0.999
    for name in params:
        grad = grads[name]
        first[name] = beta1 * first[name] + (1 - beta1) * grad
        second[name] = beta2 * second[name] + (1 - beta2) * grad**2
        mean = first[name] / (1 - beta1**step)
        variance = second[name] / (1 - beta2**step)
        params[name] -= learning_rate * mean / (np.sqrt(variance) + 1e-8)
