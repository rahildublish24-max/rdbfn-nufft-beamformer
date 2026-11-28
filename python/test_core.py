import numpy as np, sys
sys.path.insert(0, '/home/claude/rdbfn/python')
from rdbfn import *
rng = np.random.default_rng(1)
Nx = 32; N = 32
x = np.sort(rng.uniform(-Nx/2, Nx/2, N))
xu = np.arange(-Nx//2, Nx//2).astype(float)
Mb = 16
s_ub = Nx*(np.arange(Mb)-Mb//2)/Mb
s_nb = np.sort(rng.uniform(-Nx/2, Nx/2, Mb))
def err(r, x, s):
    Wt = r.W_tilde(); We = W_exact(x, s, Nx)
    return np.linalg.norm(Wt-We)/np.linalg.norm(We), np.abs(Wt-We).max()
for name, args in [("NE-UB", (x, s_ub, Nx, 3, 0, 2, 1)),
                   ("UE-NB", (xu, s_nb, Nx, 0, 3, 1, 2)),
                   ("NE-NB", (x, s_nb, Nx, 3, 3, 2, 2))]:
    for am in ("one", "literal"):
        r = RDBFN(*args, a_mode=am)
        e = err(r, args[0], args[1])
        # fast path == matrix path ?
        v = rng.standard_normal((r.N, 3)) + 1j*rng.standard_normal((r.N, 3))
        fast = r.receive(v); mat = r.W_tilde() @ v
        tx = r.transmit(fast[:, :1]); txm = r.W_tilde().conj().T @ fast[:, :1]
        print(f"{name} a={am:7s} F={r.F:4d} relErr={e[0]:.2e} maxErr={e[1]:.2e} "
              f"fast-vs-matrix={np.abs(fast-mat).max():.1e} adj={np.abs(tx-txm).max():.1e} "
              f"ones S1={r.S1().sum():.0f}/{(2*r.K1+1 if r.nb>1 else 1)*r.N} S2={r.S2().sum():.0f}")
