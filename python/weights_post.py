"""Posterior mean of the block-modulated weight matrix W(z) for West Kalimantan, K=2."""
import json, numpy as np
d = np.load("../data/kalbar_prepared.npz", allow_pickle=True)
A = d["A"]; names = list(d["names"])
s = np.load("../output/kalbar_final_K2_samples.npz")
z, th = s["z"], s["theta"]                      # (S,14), (S,2) = (theta12, theta21)
S = len(z); Wbar = np.zeros_like(A, float); W2 = np.zeros_like(A, float)
Th = np.zeros((S, 2, 2)); Th[:, 0, 1] = th[:, 0]; Th[:, 1, 0] = th[:, 1]
for k in range(S):
    E = A * np.exp(Th[k][z[k]][:, z[k]])
    W = E / E.sum(1, keepdims=True); Wbar += W; W2 += W**2
Wbar /= S; sd = np.sqrt(np.maximum(W2 / S - Wbar**2, 0))
W0 = A / A.sum(1, keepdims=True)
np.savez("../output/W_post.npz", Wbar=Wbar, sd=sd, W0=W0, A=A, names=names)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print(Wbar); print("rows", Wbar.sum(1)); print("max sd", sd.max()); print("edges", int(A.sum() / 2))
print("max |Wbar-W0|", np.abs(Wbar - W0).max())
