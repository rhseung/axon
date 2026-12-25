# y(x) = x.softmax(K) = exp(x - m) / sum(exp(x - m)), no own backward
# m = x.max(K).detach(), against overflow
