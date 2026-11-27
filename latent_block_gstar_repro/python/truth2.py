"""True values for the latent-block GSTAR simulation (K = 3, labels ordered by alpha)."""
import numpy as np

Z_TRUE = np.array([0, 0, 2,
                   1, 2, 2,
                   1, 0, 1,
                   2, 1, 0,
                   0, 1, 2])

# theta off-diagonal entries, row-major: (1,2),(1,3),(2,1),(2,3),(3,1),(3,2)
# theta[k,l] = log weight a block-k district gives a block-l neighbour, relative to a same-block neighbour
BASE = dict(
    alpha=np.array([0.0, 0.7, 1.4]), phi=np.array([0.10, 0.25, 0.40]), rho=np.array([0.10, 0.20, 0.30]),
    delta=np.array([0.0, -0.4, -0.8]), beta=np.array([0.3]), eta=np.array([0.6, 0.2]),
    alpha0=np.array([-1.0, 0.0, 1.0]), phi0=0.4, rho0=0.3, delta0=np.array([0.0, -0.4, -0.8]),
    beta0=np.array([0.5]), eta0=np.array([1.0, 0.3]), kappa=2.0,
    theta=np.array([-1.0, 0.5, -0.5, 1.0, -1.0, -0.5]),
)


def scenario(name):
    t = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in BASE.items()}
    T = 156
    if name == "S2":
        for k in ["alpha", "phi", "rho", "delta", "alpha0", "delta0"]:
            t[k] = 0.5 * (t[k] + t[k].mean())
        t["theta"] = 0.5 * t["theta"]
    elif name == "S3":
        t["rho"] = np.array([0.15, 0.30, 0.45]); t["phi"] = np.array([0.10, 0.20, 0.30])
        t["theta"] = 1.5 * t["theta"]
    elif name == "S4":
        T = 104
    return t, T
