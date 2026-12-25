"""AdamW(*, lr, wd, no_decay=(), clip=None, ...): Adam, then p <- p - lr * wd * p

model.update(opt(grads, model)), decay needs p
1-d tensors don't decay. no_decay=(model.tok,) adds more.
TODO: betas, eps
"""
