"""K sweep: accuracy vs complexity of the NU-FFT beamformer as the window half-width K varies."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_all as R
from rdbfn import RDBFN, W_exact
from complexity import table3

KS = range(1, 8)
rows, res = [], {}
for name, c in R.CFG.items():
    Wex = W_exact(c["x"], c["s"], R.Nx); direct = 4 * R.N * R.M
    for K in KS:
        K1 = K if c["K1"] else 0; K2 = K if c["K2"] else 0
        r = RDBFN(c["x"], c["s"], R.Nx, K1, K2, c["c1"], c["c2"], "one")
        W = r.W_tilde()
        err = np.linalg.norm(W - Wex) / np.linalg.norm(Wex)
        z, _ = R.per_beam_zeta(Wex, W, c["x"], c["s"])
        m, a, F = table3(name, R.N, R.M, K1, K2, c["c1"], c["c2"], R.Nx)
        rows.append([name, K, F, m, a, round(100 * (1 - m / direct), 1), err, np.abs(z).max()])
        res.setdefault(name, []).append(rows[-1])
R.write_csv("k_sweep.csv", ["case", "K", "F", "mult", "add", "saving_pct_vs_4NM", "rel_error", "max_abs_zeta_dB"], rows)
for r in rows: print(r[0], r[1], r[2], r[3], r[4], r[5], f"{r[6]:.2e}", f"{r[7]:.3g}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for name, d in res.items():
    d = np.array([[x[1], x[3], x[5], x[6], x[7]] for x in d], float)
    ax[0].semilogy(d[:, 0], d[:, 3], "o-", label=name)
    ax[1].plot(d[:, 0], d[:, 1], "o-", label=name)
    ax[2].loglog(d[:, 3], d[:, 1], "o-", label=name)
ax[0].set(xlabel="K", ylabel="relative error ||W~-W||/||W||", title="Accuracy improves ~ exponentially with K")
ax[1].axhline(2048, color="k", ls="--", label="direct (2048)")
ax[1].set(xlabel="K", ylabel="real multiplications", title="Cost grows ~ linearly with K")
ax[2].set(xlabel="relative error", ylabel="multiplications", title="Trade-off (left = more accurate, down = cheaper)")
ax[2].invert_xaxis(); ax[2].axhline(2048, color="k", ls="--")
for a in ax: a.grid(alpha=.3); a.legend()
R.save(fig, "k_sweep.png")

# effect of grid oversampling c at fixed K (NE-NB)
c = R.CFG["NE-NB"]; Wex = W_exact(c["x"], c["s"], R.Nx); crow = []
for cc in (1.25, 1.5, 2, 3, 4):
    for K in (2, 3, 4):
        try:
            r = RDBFN(c["x"], c["s"], R.Nx, K, K, cc, cc, "one"); W = r.W_tilde()
            m, a, F = table3("NE-NB", R.N, R.M, K, K, cc, cc, R.Nx)
            crow.append([cc, K, F, m, np.linalg.norm(W - Wex) / np.linalg.norm(Wex)])
        except Exception as e: crow.append([cc, K, "fail", str(e)[:40], ""])
R.write_csv("c_sweep_nenb.csv", ["c1=c2", "K", "F", "mult", "rel_error"], crow)
for r in crow: print(r)
