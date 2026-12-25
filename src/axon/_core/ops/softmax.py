"""Softmax: exp(x - m) / sum(exp(x - m)) along K, no own backward

m = x.max(K).detach(), against overflow
"""
