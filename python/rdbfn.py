"""
rdbfn.py - Reconfigurable Digital Beamforming Network (R-DBFN) based on a
non-uniform FFT (NU-FFT).  Reproduction of Angeletti, Coskun, Kale,
"Real-Time Non-Uniform Fast Fourier Transform for Multibeam Digital Beamforming".

Notation (paper):  W_tilde = (S2 D)^T  F  (S1 B)            (eq. 6)
  x_n : element positions in units of lambda/2, x_n in [-Nx/2, Nx/2)
  s_m : beam coordinates, psi_m = 2*pi*s_m/Nx, s_m in [-Nx/2, Nx/2]
  W[m,n] = exp(-j x_n psi_m) = exp(-2*pi*j*x_n*s_m/Nx)
"""
import numpy as np
from scipy.special import i0, j0

# ----------------------------------------------------------------- windows
def alpha(c):
    """Backward Kaiser-Bessel shape parameter, Appendix A."""
    return np.pi * (2.0 - 1.0 / c) - 0.1

def phi(rho, K, c):
    """Convolution/interpolation window phi(rho), |rho|<=K (eq. in App. A / eq. 16)."""
    rho = np.asarray(rho, dtype=float)
    al = alpha(c)
    out = np.zeros_like(rho)
    m = np.abs(rho) < K
    r = np.sqrt(K * K - rho[m] ** 2)
    out[m] = np.sinh(al * r) / (np.pi * r) / i0(K * al)
    out[np.isclose(np.abs(rho), K)] = al / np.pi / i0(K * al)   # limit r->0
    return out

def phi_ft(t, K, c):
    """Fourier transform of phi: I0(K sqrt(al^2-xi^2))/I0(K al), xi = 2 pi t."""
    al = alpha(c)
    xi = 2 * np.pi * np.asarray(t, dtype=float)
    arg = al ** 2 - xi ** 2
    num = np.where(arg >= 0, i0(K * np.sqrt(np.abs(arg))), j0(K * np.sqrt(np.abs(arg))))
    return num / i0(K * al)

def deapod(t, K, c):
    """Inverse of the window FT (eq. 15): I0(K al)/I0(K sqrt(al^2-(2 pi t)^2))."""
    return 1.0 / phi_ft(t, K, c)

# ----------------------------------------------------------- configuration
class RDBFN:
    """Builds B, D, S1, S2 following Table 2 and applies the NU-FFT beamformer."""

    def __init__(self, x, s, Nx, K1, K2, c1, c2, a_mode="one"):
        self.x = np.asarray(x, float); self.s = np.asarray(s, float)
        self.N = len(self.x); self.M = len(self.s); self.Nx = Nx
        self.K1, self.K2, self.c1, self.c2 = K1, K2, c1, c2
        self.a = 1.0 if a_mode == "one" else 1.0 + 2.0 * K1 / (c1 * Nx)
        F = int(round(c1 * c2 * self.a * Nx))
        self.F = F + (F % 2)                         # FFT length (even)
        self._configure()

    # -- Table 2, steps 0-4 -------------------------------------------------
    def _configure(self):
        N, M, F, K1, K2 = self.N, self.M, self.F, self.K1, self.K2
        c1, c2, a, Nx = self.c1, self.c2, self.a, self.Nx
        trivial_pre = (K1 == 0 and c1 == 1)          # Example 1: uniform inputs
        trivial_pos = (K2 == 0 and c2 == 1)          # Example 2: uniform outputs
        # step 0 : p(x), p(s)
        u = c1 * self.x                              # input coordinate on oversampled grid
        v = a * c2 * self.s                          # output coordinate on oversampled grid
        self.mu = np.round(u).astype(int); self.eta = np.round(v).astype(int)
        self.p_x = F // 2 + self.mu; self.p_s = F // 2 + self.eta
        kk = np.arange(-K1, K1 + 1); ll = np.arange(-K2, K2 + 1)
        gin = self.mu[:, None] + kk[None, :]         # grid index of each pre-processor tap
        gout = self.eta[:, None] + ll[None, :]
        phi_pre = np.ones((N, 1)) if trivial_pre else phi(gin - u[:, None], K1, c1)
        phi_pos = np.ones((M, 1)) if trivial_pos else phi(gout - v[:, None], K2, c2)
        # inverse window FTs (these are folded into the coefficients -> no extra multipliers)
        dpos_in = np.ones_like(phi_pre) if trivial_pos else deapod(gin / F, K2, c2)   # phi_hat_F(mu_n+k)
        dpre_out = np.ones(M) if trivial_pre else deapod(self.s / (c1 * Nx), K1, c1)  # phi_hat_{c1Nx}(s_m)
        # step 1 : b_n ,  step 2 : d_m   (eqs. 11, 12)
        self.b = phi_pre * dpos_in                   # N x (2K1+1)  (or N x 1)
        self.d = phi_pos * dpre_out[:, None]         # M x (2K2+1)  (or M x 1)
        self.gin, self.gout = gin, gout
        self.phi_pre, self.phi_pos = phi_pre, phi_pos
        self.dpos_in, self.dpre_out = dpos_in, dpre_out
        self.nb, self.nd = self.b.shape[1], self.d.shape[1]
        # steps 3 and 4 : switch matrices (eqs. 13, 14) kept as index tables + matrices
        self.rows1 = np.mod(gin + F // 2, F)         # = mod(p(x_n)+k, F)
        self.rows2 = np.mod(gout + F // 2, F)

    # -- explicit matrices (for display / verification) ----------------------
    def S1(self):
        S = np.zeros((self.F, self.nb * self.N))
        for n in range(self.N):
            for k in range(self.nb):
                S[self.rows1[n, k], self.nb * n + k] = 1
        return S
    def S2(self):
        S = np.zeros((self.F, self.nd * self.M))
        for m in range(self.M):
            for k in range(self.nd):
                S[self.rows2[m, k], self.nd * m + k] = 1
        return S
    def Bmat(self, b=None):
        b = self.b if b is None else b
        B = np.zeros((self.nb * self.N, self.N))
        for n in range(self.N): B[self.nb * n:self.nb * (n + 1), n] = b[n]
        return B
    def Dmat(self, d=None):
        d = self.d if d is None else d
        D = np.zeros((self.nd * self.M, self.M))
        for m in range(self.M): D[self.nd * m:self.nd * (m + 1), m] = d[m]
        return D
    def Fmat(self):
        q = np.arange(self.F) - self.F // 2          # centred index, eq. (8)
        return np.exp(-2j * np.pi * np.outer(q, q) / self.F)
    def W_tilde(self, b=None, d=None):
        """Eq. (6): (S2 D)^T F (S1 B)  -> M x N"""
        return (self.S2() @ self.Dmat(d)).T @ self.Fmat() @ (self.S1() @ self.Bmat(b))

    # -- fast streaming implementation ---------------------------------------
    def receive(self, v, b=None, d=None):
        """v: N x L snapshots -> M x L beam outputs (pre-proc, FFT, post-proc)."""
        b = self.b if b is None else b; d = self.d if d is None else d
        v = np.atleast_2d(v.T).T if v.ndim == 1 else v
        L = v.shape[1]
        grid = np.zeros((self.F, L), complex)
        for k in range(self.nb):                     # pre-processor + S1 (adders)
            np.add.at(grid, self.rows1[:, k], b[:, [k]] * v)
        Y = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(grid, axes=0), axis=0), axes=0)  # F
        out = np.zeros((self.M, L), complex)
        for k in range(self.nd):                     # S2 + post-processor
            out += d[:, [k]] * Y[self.rows2[:, k], :]
        return out

    def transmit(self, sig, b=None, d=None):
        """Adjoint chain W_tilde^H : sig (M x L beam symbols) -> N x L element excitations."""
        b = self.b if b is None else b; d = self.d if d is None else d
        sig = np.atleast_2d(sig.T).T if sig.ndim == 1 else sig
        L = sig.shape[1]
        grid = np.zeros((self.F, L), complex)
        for k in range(self.nd):                     # post-proc^T + S2^T
            np.add.at(grid, self.rows2[:, k], d[:, [k]] * sig)
        # F^H : inverse kernel exp(+2 pi j ...) (un-normalised)
        Y = self.F * np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(grid, axes=0), axis=0), axes=0)
        out = np.zeros((self.N, L), complex)
        for k in range(self.nb):                     # S1^T + pre-proc^T
            out += b[:, [k]] * Y[self.rows1[:, k], :]
        return out

    # -- complexity (Table 3) --------------------------------------------------
    def n_ones_S1(self): return self.nb * self.N
    def n_ones_S2(self): return self.nd * self.M

# --------------------------------------------------------------- references
def W_exact(x, s, Nx):
    return np.exp(-2j * np.pi * np.outer(s, x) / Nx)          # M x N

def array_factor(W, x, psi):
    """a_m(psi) = sum_n W[m,n] exp(j x_n psi)   (eqs. 2,3).  returns M x len(psi)"""
    V = np.exp(1j * np.outer(x, psi))
    return W @ V

def quantize(c, bits, ref=None, mode="unsigned_mag"):
    """Uniform coefficient quantiser (round to nearest level).
    'bits' = number of magnitude bits (sign kept separately); full scale = max|c| (or ref)."""
    ref = np.max(np.abs(c)) if ref is None else ref
    L = 2 ** bits - 1 if mode == "unsigned_mag" else 2 ** (bits - 1)
    return np.round(c / ref * L) / L * ref

# ----------------------------------------------------------------- metrics
def sidelobe_level_db(pat_db, psi, psi0):
    """Strongest sidelobe (dB re. peak) = max outside the main lobe (first nulls around peak)."""
    i0_ = np.argmin(np.abs(psi - psi0))
    ipk = i0_ + np.argmax(pat_db[max(i0_ - 20, 0):i0_ + 21]) - min(20, i0_)
    L = ipk
    while L > 0 and pat_db[L - 1] < pat_db[L]: L -= 1
    R = ipk
    while R < len(psi) - 1 and pat_db[R + 1] < pat_db[R]: R += 1
    mask = np.ones(len(psi), bool); mask[L:R + 1] = False
    return pat_db[mask].max(), (L, R)
