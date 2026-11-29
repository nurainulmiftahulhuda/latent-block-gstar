import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import jax.numpy as jnp
from glb import simulate, weights, offdiag
from truth2 import scenario, Z_TRUE
t, T = scenario("S1"); D = simulate(t, T, np.random.default_rng(7), z=Z_TRUE)
cols = ["#4C78A8", "#F58518", "#54A24B"]
fig = plt.figure(figsize=(11, 3.6))
ax1 = fig.add_axes([0.03, 0.12, 0.17, 0.78]); ax2 = fig.add_axes([0.25, 0.12, 0.22, 0.78]); ax3 = fig.add_axes([0.56, 0.14, 0.42, 0.74])
for r in range(5):
    for c in range(3):
        i = r * 3 + c
        ax1.add_patch(plt.Rectangle((c, 4 - r), 1, 1, color=cols[Z_TRUE[i]], ec="white", lw=2))
        ax1.text(c + .5, 4 - r + .5, str(i + 1), ha="center", va="center", color="white", fontsize=9, weight="bold")
ax1.set_xlim(0, 3); ax1.set_ylim(0, 5); ax1.set_aspect("equal"); ax1.axis("off")
ax1.set_title("(a) true membership", fontsize=10)
W = np.asarray(weights(jnp.asarray(Z_TRUE), offdiag(jnp.asarray(t["theta"]), 3), jnp.asarray(D["A"])))
im = ax2.imshow(W, cmap="Greys", vmin=0, vmax=1)
ax2.set_xticks(range(0, 15, 2)); ax2.set_xticklabels(range(1, 16, 2), fontsize=7)
ax2.set_yticks(range(0, 15, 2)); ax2.set_yticklabels(range(1, 16, 2), fontsize=7)
ax2.set_xlabel("neighbour j", fontsize=8); ax2.set_ylabel("district i", fontsize=8)
ax2.set_title(r"(b) weights $w_{ij}(\mathbf{z})$", fontsize=10)
fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
wk = np.arange(T)
on = D["Iprov"] > 0
for s in np.where(on & ~np.r_[False, on[:-1]])[0]:
    e = s
    while e + 1 < T and on[e + 1]: e += 1
    ax3.axvspan(s, e + 1, color="grey", alpha=0.15, lw=0)
for k in range(3):
    ax3.plot(wk, D["yt"][:, Z_TRUE == k].mean(1), color=cols[k], lw=1.2, label=f"block {k+1}")
ax3.set_xlabel("week", fontsize=8); ax3.set_ylabel(r"block mean of $\log(1+Y_{i,t})$", fontsize=8)
ax3.tick_params(labelsize=7); ax3.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
ax3.set_title("(c) simulated series by block (shaded: intervention)", fontsize=10)
plt.savefig("../output/figures/fig_sim_design.png", dpi=200)
