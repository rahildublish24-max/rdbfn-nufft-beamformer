"""Reproduces every result of the paper (Figs 2,6,7,8,9, Table 5) + pre/post-processor views,
stage errors, reconfiguration demo and the six receive/transmit cases.  Usage: python3 run_all.py"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdbfn import *
from arrays import *
from complexity import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
BITS_CONVENTION = "sign + n magnitude bits, full scale = max|coefficient|"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130,
                     "axes.spines.top": False, "axes.spines.right": False})
RED, BLK, BLU, ORG, GRN = "#d62728", "#111111", "#0072B2", "#E69F00", "#009E73"
Nx, N, M = 32, 32, 16
psi = np.linspace(-np.pi, np.pi, 6001)
xN = aperiodic_array(N, Nx); xU = uniform_array(N)
sU = uniform_beams(M, Nx); sN, thN = arbitrary_beams(M, Nx)
CFG = {"NE-UB": dict(x=xN, s=sU, K1=3, K2=0, c1=2, c2=1, bits=3),
       "UE-NB": dict(x=xU, s=sN, K1=0, K2=3, c1=1, c2=2, bits=4),
       "NE-NB": dict(x=xN, s=sN, K1=3, K2=3, c1=2, c2=2, bits=5)}
def build(name, a_mode="one"):
    c = CFG[name]; return RDBFN(c["x"], c["s"], Nx, c["K1"], c["K2"], c["c1"], c["c2"], a_mode)
def db(a): return 20 * np.log10(np.abs(a) + 1e-12)
def save(fig, name): fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig)
def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
def quant_coeffs(r, name, bits):
    """NE-UB: only b_n quantised (D is a per-beam scaling).  UE-NB/NE-NB: both B and D."""
    bq = quantize(r.b, bits)
    dq = r.d if name == "NE-UB" else quantize(r.d, bits)
    return bq, dq
def per_beam_zeta(Wref, Wapp, x, s):
    Ar, Aa = db(array_factor(Wref, x, psi)), db(array_factor(Wapp, x, psi))
    z, curves = [], []
    for m in range(len(s)):
        p0 = 2 * np.pi * s[m] / Nx
        a, b = Ar[m] - Ar[m].max(), Aa[m] - Aa[m].max()
        z.append(sidelobe_level_db(a, psi, p0)[0] - sidelobe_level_db(b, psi, p0)[0])
        curves.append((a, b))
    return np.array(z), curves

# ============================================================ Fig 2 : reference
def fig2():
    W = W_exact(xN, sU, Nx); A = 20 * np.log10(np.abs(array_factor(W, xN, psi)) + 1e-9)
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_axes([.1, .90, .8, .06])
    ax.plot(xN / Nx, 0 * xN, "o", mfc="none", color=RED); ax.set_yticks([]); ax.set_xlim(-.5, .5)
    ax.set_xlabel("$x_n/N_x$"); ax.set_title("(a) synthetic aperiodic array, N=32 (stand-in for refs [35][36])", fontsize=9)
    for m in range(M):
        a = fig.add_axes([.07 + (m % 4) * .235, .66 - (m // 4) * .2, .19, .12])
        a.plot(psi, A[m], color=BLK, lw=.7); a.set_ylim(-45, 40); a.set_xlim(-np.pi, np.pi)
        a.set_title(f"Beam {m+1}", fontsize=8, pad=1); a.tick_params(labelsize=6)
        if m // 4 == 3: a.set_xlabel("$\\psi$", fontsize=7, labelpad=0)
    fig.text(.5, -.01, "(b) array factors $|a_m(\\psi)|^2$ [dB] of M=16 uniform beams, NU-DFT beamformer   (x-axis: $\\psi$)", ha="center", fontsize=9)
    save(fig, "fig2_reference_beams.png")

# ============================================================ Fig 6 / 7 / Table 5
def fig6_7():
    Ns = np.array([8, 16, 32, 64, 128, 256, 512, 1024])
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    R = np.array([rdbfn_fig6(n)[:2] for n in Ns]); D = np.array([dft_ops(n) for n in Ns]); FB = np.array([fbbfn_ops(n) for n in Ns])
    D4 = np.array([dft_ops_4mult(n) for n in Ns])
    for dat, mk, lab in ((R, "*", "R-DBFN"), (D, "o", "DFT"), (FB, "v", "FB-BFN")):
        ax.semilogy(Ns, dat[:, 0], "-" + mk, color=BLK, mfc="none", label=f"$n_{{mult}}$ ({lab})")
        ax.semilogy(Ns, dat[:, 1], "--" + mk, color=BLK, mfc="none", label=f"$n_{{add}}$ ({lab})")
    ax.semilogy(Ns, D4[:, 0], ":", color="gray", label="$n_{mult}$ DFT, 4-mult CMUL (not used in paper's plot)")
    ax.set_xlabel("N (=M=$N_x$)"); ax.set_ylabel("Number of operations"); ax.legend(fontsize=6.5, loc="lower right"); ax.set_ylim(1e3, 1e7)
    save(fig, "fig6_complexity.png")
    for i, n in enumerate(Ns):
        rows.append([n, *R[i], *D[i], *FB[i], rdbfn_fig6(n)[2]])
    write_csv("fig6_complexity.csv", ["N", "RDBFN_mult", "RDBFN_add", "DFT_mult", "DFT_add", "FBBFN_mult", "FBBFN_add", "F"], rows)
    # Fig 7
    Nn = [16, 32, 64, 128]; pp, ff = [], []
    for n in Nn:
        F = 4 * n; pp.append(2 * 7 * n + 2 * 7 * n); ff.append(fft_mult(F))
    fig, ax = plt.subplots(figsize=(5, 3.4)); w = .38; i = np.arange(4)
    ax.bar(i - w / 2, pp, w, color=BLU, label="Pre-Processor + Post-Processor"); ax.bar(i + w / 2, ff, w, color="#d95f02", label="FFT")
    ax.set_xticks(i, Nn); ax.set_xlabel("N"); ax.set_ylabel("$n_{mult}$"); ax.legend(fontsize=7)
    for k in range(4): ax.text(i[k] - w / 2, pp[k], f"{pp[k]:.0f}", ha="center", va="bottom", fontsize=6); ax.text(i[k] + w / 2, ff[k], f"{ff[k]:.0f}", ha="center", va="bottom", fontsize=6)
    save(fig, "fig7_distribution.png")
    write_csv("fig7_distribution.csv", ["N", "pre+post_mult", "FFT_mult"], list(zip(Nn, pp, ff)))
    # >90 % crossover vs DFT (3N^2 model of Fig 6 and 4-mult model)
    allN = np.arange(8, 4097)
    sav3 = 1 - np.array([rdbfn_fig6(n)[0] / dft_ops(n)[0] for n in allN]); sav4 = 1 - np.array([rdbfn_fig6(n)[0] / dft_ops_4mult(n)[0] for n in allN])
    return dict(n90_3=int(allN[np.argmax(sav3 > .9)]), n90_4=int(allN[np.argmax(sav4 > .9)]),
                sav_1024=float(sav3[allN == 1024][0]), sav32_3=float(sav3[allN == 32][0]), sav32_4=float(sav4[allN == 32][0]))

def table5():
    paper = {(1.2, 10): (90.9, -231.7, 47.6), (1.2, 5): (95.5, -65.9, 69.4), (1.2, 2): (98.2, 33.7, 82.4),
             (2.0, 10): (96.2, -31.3, 79.2), (2.0, 5): (98.1, 34.3, 88.0), (2.0, 2): (99.2, 73.7, 93.3),
             (3.0, 10): (98.2, 37.4, 90.1), (3.0, 5): (99.1, 68.7, 94.3), (3.0, 2): (99.6, 87.5, 96.9)}
    lams = np.linspace(.02, .4, 3801)
    err = [sum((table5_row((D / (l / 2)) ** 2, r)[0] - v[0]) ** 2 for (D, r), v in paper.items()) for l in lams]
    lam = lams[int(np.argmin(err))]
    rows = []
    for (D, r), v in paper.items():
        n = (D / (lam / 2)) ** 2
        a = table5_row(n, r, factor=1); b = table5_row(n, r, factor=2)
        rows.append([D, r, round(n), *v, *[round(t, 1) for t in a], *[round(t, 1) for t in b]])
    write_csv("table5_reproduction.csv", ["D_A[m]", "N/M", "N_fitted", "paper_minFFT", "paper_FB-BFN", "paper_RDBFN",
              "ours_minFFT", "ours_FBBFN", "ours_RDBFN(printed formula)", "ours_minFFT", "ours_FBBFN", "ours_RDBFN(2(2K+1)^2 M)"], rows)
    return lam, rows

# ============================================================ Fig 8
def fig8():
    name = "NE-UB"; r = build(name); We = W_exact(r.x, r.s, Nx)
    out = {}
    fig = plt.figure(figsize=(7.5, 8)); gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1, 1], hspace=.45)
    for k, bits in enumerate((3, 4)):
        bq, dq = quant_coeffs(r, name, bits); Wq = r.W_tilde(bq, dq)
        z, curves = per_beam_zeta(We, Wq, r.x, r.s); out[bits] = z
        Ar, Aq = db(array_factor(We, r.x, psi)), db(array_factor(Wq, r.x, psi))
        if bits == 3:
            ax = fig.add_subplot(gs[0]); m0 = M // 2
            ax.plot(psi, Ar[m0] - Ar[m0].max(), color=RED, label="DFT Beamformer")
            ax.plot(psi[::25], (Aq[m0] - Aq[m0].max())[::25], "d", color=BLK, ms=3, mfc="none", label="R-DBFN (fixed point, 3-bit)")
            ax.set_xlim(-.6, .5); ax.set_ylim(-50, 3); ax.set_xlabel("$\\psi$"); ax.set_ylabel("$|a_0(\\psi)|^2$ [dB]"); ax.legend(fontsize=7); ax.set_title("(a) broadside beam, NE-UB")
        ax = fig.add_subplot(gs[1 + k])
        for m in range(M):
            p0 = 2 * np.pi * r.s[m] / Nx; a, b = curves[m]
            ax.plot(psi - p0, a - b, ".", color=BLK, ms=1)
        ax.set_xlim(-.6, .5); ax.set_ylim(-5, 5); ax.set_xlabel("$\\psi-\\psi_m$"); ax.set_ylabel("$\\zeta(\\psi)$ [dB]")
        ax.set_title(f"({'bc'[k]}) difference DFT - R-DBFN, all 16 beams, {bits}-bit $b_n$")
    save(fig, "fig8_ne_ub.png"); return out

# ============================================================ Fig 9
def fig9(name, fname, bits):
    r = build(name); We = W_exact(r.x, r.s, Nx); bq, dq = quant_coeffs(r, name, bits)
    Wq = r.W_tilde(bq, dq); z, curves = per_beam_zeta(We, Wq, r.x, r.s)
    fig = plt.figure(figsize=(11, 6.6)); ax = fig.add_axes([.25, .93, .5, .05])
    ax.plot(r.x / Nx, 0 * r.x, "o", mfc="none", color=RED, ms=4); ax.set_yticks([]); ax.set_xlim(-.5, .5)
    for m in range(M):
        a = fig.add_axes([.06 + (m % 8) * .118, .56 - (m // 8) * .33, .098, .26]); A, B = curves[m]
        a.plot(psi, A, color=RED, lw=1.2); a.plot(psi, B, color=BLK, lw=.6); a.set_ylim(-35, 1); a.set_xlim(-np.pi, np.pi)
        a.set_title(f"Beam {m+1}\n$\\zeta$={z[m]:.3f}", fontsize=7, pad=2); a.tick_params(labelsize=6)
        if m % 8: a.set_yticklabels([])
    fig.text(.5, .13, f"{name}: DFT beamformer (red) vs R-DBFN (black), coefficients quantised to {bits} bits ({BITS_CONVENTION})", ha="center", fontsize=8)
    save(fig, fname); return z

# ============================================================ pre/post-processor views
def prepost():
    r = build("NE-NB"); res = {}
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    ax = axs[0, 0]
    for n in (0, 8, 16, 31):
        ax.stem(r.gin[n] - r.c1 * r.x[n], r.b[n], linefmt=f"C{n%10}-", markerfmt=f"C{n%10}o", basefmt=" ", label=f"n={n}, $x_n$={r.x[n]:.2f}")
    ax.set_title("Pre-processor vector $\\mathbf{b}_n$ (2K$_1$+1=7 taps) vs tap offset from $c_1x_n$"); ax.set_xlabel("$\\mu_n+k-c_1x_n$"); ax.legend(fontsize=6)
    ax = axs[0, 1]; im = ax.imshow(r.b, aspect="auto", cmap="viridis"); ax.set_title("$\\mathbf{B}$: coefficient magnitude (rows=elements, cols=taps)")
    ax.set_xlabel("tap k+K$_1$"); ax.set_ylabel("n"); plt.colorbar(im, ax=ax)
    ax = axs[1, 0]
    for m in (0, 5, 10, 15):
        ax.stem(r.gout[m] - r.c2 * r.s[m], r.d[m], linefmt=f"C{m%10}-", markerfmt=f"C{m%10}o", basefmt=" ", label=f"m={m}, $s_m$={r.s[m]:.2f}")
    ax.set_title("Post-processor vector $\\mathbf{d}_m$ (2K$_2$+1=7 taps)"); ax.set_xlabel("$\\eta_m+k-ac_2s_m$"); ax.legend(fontsize=6)
    ax = axs[1, 1]; k = np.arange(-3, 4)
    t = np.linspace(-.5 / r.c1, .5 / r.c1, 200)
    ax.plot(t * r.c1 * r.Nx, deapod(t, 3, r.c1), color=BLU, label="inverse window FT $\\hat\\varphi_{c_1N_x}(s)$ (folded in $\\mathbf{d}_m$)")
    tt = np.linspace(-.5 / r.c2, .5 / r.c2, 200)
    ax.plot(tt * r.c2 * r.Nx, deapod(tt, 3, r.c2), color=ORG, label="inverse window FT $\\hat\\varphi_F$ (folded in $\\mathbf{b}_n$)  [vs $c_2N_x$ axis]")
    ax.set_title("Deapodisation factors (cost no extra multipliers)"); ax.legend(fontsize=6)
    fig.tight_layout(); save(fig, "prepost_coefficients.png")
    # switch matrices
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6)); S1, S2 = r.S1(), r.S2()
    axs[0].spy(S1, markersize=1.2, aspect="auto"); axs[0].set_title(f"$S_1$ ({S1.shape[0]}×{S1.shape[1]}): {int(S1.sum())} ones = (2K$_1$+1)N = {7*N}")
    axs[1].spy(S2, markersize=1.2, aspect="auto"); axs[1].set_title(f"$S_2$ ({S2.shape[0]}×{S2.shape[1]}): {int(S2.sum())} ones = (2K$_2$+1)M = {7*M}")
    for a in axs: a.set_xlabel("multiplier port"); a.set_ylabel("FFT port"); a.grid(False)
    fig.tight_layout(); save(fig, "switch_matrices.png")
    res.update(S1_ones=int(S1.sum()), S2_ones=int(S2.sum()), S1_colsum_ok=bool((S1.sum(0) == 1).all()), S2_colsum_ok=bool((S2.sum(0) == 1).all()),
               S1_max_inputs_per_fft_port=int(S1.sum(1).max()), S1_min_inputs_per_fft_port=int(S1.sum(1).min()))
    return res

# ============================================================ stage-by-stage error
def stage_errors():
    rng = np.random.default_rng(3); res = []
    Ks = [1, 2, 3, 4, 5, 6]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, c in zip(axs, (2, 1.5)):
        e_pre, e_pos, e_tot = [], [], []
        for K in Ks:
            c1 = c2 = c; F = int(round(c1 * c2 * Nx)); F += F % 2
            r = RDBFN(xN, sN, Nx, K, K, c1, c2, "one"); We = W_exact(xN, sN, Nx)
            u = c1 * xN; v = c2 * sN
            # stage 1-2 only: spread inputs, exact (continuous) output kernel
            W1 = np.zeros_like(We)
            for m in range(M):
                W1[m] = r.dpre_out[m] * np.sum(r.phi_pre * np.exp(-2j * np.pi * r.gin * v[m] / r.F), axis=1)
            # stage 4-5 only: interpolate outputs, exact (continuous) input kernel
            W2 = np.zeros_like(We)
            for n in range(N):
                dp = deapod(u[n] / r.F, K, c2)
                W2[:, n] = dp * np.sum(r.phi_pos * np.exp(-2j * np.pi * u[n] * r.gout / r.F), axis=1)
            Wt = r.W_tilde(); nr = np.linalg.norm(We)
            e_pre.append(np.linalg.norm(W1 - We) / nr); e_pos.append(np.linalg.norm(W2 - We) / nr); e_tot.append(np.linalg.norm(Wt - We) / nr)
            res.append([c, K, e_pre[-1], e_pos[-1], e_tot[-1]])
        ax.semilogy(Ks, e_pre, "o-", color=BLU, label="steps 1-2 only (input spreading + deapod.)")
        ax.semilogy(Ks, e_pos, "s-", color=ORG, label="steps 4-5 only (output interpolation)")
        ax.semilogy(Ks, e_tot, "k^-", label="complete R-DBFN (all five steps)")
        ax.set_title(f"NUFFT error vs window half-width K\n(c$_1$=c$_2$={c}, floating point)", fontsize=9); ax.set_xlabel("K"); ax.set_ylabel("$\\|\\tilde W-W\\|_F/\\|W\\|_F$"); ax.legend(fontsize=6.5)
    save(fig, "stage_errors.png"); write_csv("stage_errors.csv", ["c", "K", "err_pre_only", "err_post_only", "err_total"], res)
    return res

# ============================================================ reconfiguration demo
def reconfig():
    rA = RDBFN(xN, sN, Nx, 3, 3, 2, 2); Fa = rA.Fmat()
    xB = aperiodic_array(N, Nx, min_sp=.6, taper=.9)[::-1] * -1; xB = np.sort(xB + .37 * np.sin(np.arange(N)))   # a different geometry
    xB = np.clip(xB, -Nx / 2, Nx / 2 - 1e-3); sB, thB = arbitrary_beams(M, Nx, seed=21, theta_max=50)
    rB = RDBFN(xB, sB, Nx, 3, 3, 2, 2); Fb = rB.Fmat()
    changed = dict(b=not np.allclose(rA.b, rB.b), d=not np.allclose(rA.d, rB.d), S1=not np.array_equal(rA.rows1, rB.rows1), S2=not np.array_equal(rA.rows2, rB.rows2))
    same_fft = bool(np.array_equal(Fa, Fb)) and rA.F == rB.F
    fig, axs = plt.subplots(2, 2, figsize=(10, 5.5))
    for j, (r, xx, ss, lab) in enumerate(((rA, xN, sN, "configuration A"), (rB, xB, sB, "configuration B (new geometry + new beams)"))):
        We = W_exact(xx, ss, Nx); Wt = r.W_tilde(); A, At = db(array_factor(We, xx, psi)), db(array_factor(Wt, xx, psi))
        axs[0, j].plot(xx / Nx, 0 * xx, "o", mfc="none", color=RED, ms=4); axs[0, j].set_title(lab + f"  (rel. error {np.linalg.norm(Wt-We)/np.linalg.norm(We):.1e})", fontsize=8); axs[0, j].set_yticks([])
        for m in range(M):
            axs[1, j].plot(psi, At[m] - At[m].max(), color=BLK, lw=.5)
        axs[1, j].set_ylim(-40, 1); axs[1, j].set_xlabel("$\\psi$"); axs[1, j].set_title("16 R-DBFN beams (same FFT core)", fontsize=8)
    fig.tight_layout(); save(fig, "reconfiguration.png")
    words = (2 * 3 + 1) * N + (2 * 3 + 1) * M
    return dict(changed=changed, fft_unchanged=same_fft, F=rA.F, coeff_words=words, switch_ones=int(rA.S1().sum() + rA.S2().sum()))

# ============================================================ six cases
SIX = [("NE-UB", "RX", "NE-UB"), ("UE-NB", "RX", "UE-NB"), ("NE-NB", "RX", "NE-NB"),
       ("NB-UE", "TX", "UE-NB"), ("UB-NE", "TX", "NE-UB"), ("NB-NE", "TX", "NE-NB")]
def six_cases():
    rows = []; fig, axs = plt.subplots(2, 3, figsize=(12, 6)); rng = np.random.default_rng(5)
    for idx, (nm, mode, cfg) in enumerate(SIX):
        c = CFG[cfg]; bits = c["bits"]; out = [nm, mode]
        for am in ("one", "literal"):
            r = build(cfg, am); We = W_exact(c["x"], c["s"], Nx); Wt = r.W_tilde()
            if mode == "RX":
                v = rng.standard_normal((N, 4)) + 1j * rng.standard_normal((N, 4)); y = r.receive(v); ref = We @ v
            else:
                v = rng.standard_normal((M, 4)) + 1j * rng.standard_normal((M, 4)); y = r.transmit(v); ref = We.conj().T @ v
            out += [r.F, f"{np.linalg.norm(y-ref)/np.linalg.norm(ref):.2e}"]
        r = build(cfg, "one"); We = W_exact(c["x"], c["s"], Nx)
        bq, dq = quant_coeffs(r, cfg, bits); Wq = r.W_tilde(bq, dq); z, curves = per_beam_zeta(We, Wq, c["x"], c["s"])
        if mode == "TX":   # transmit far-field pattern generated by the adjoint chain, quantised coefficients
            m = 5; e = r.transmit(np.eye(M, dtype=complex)[:, [m]], bq, dq)[:, 0]; e_ref = We.conj().T[:, m]
            V = np.exp(-1j * np.outer(psi, c["x"])); pt, pr = db(V @ e), db(V @ e_ref)
            axs.flat[idx].plot(psi, pr - pr.max(), color=RED, lw=1.2, label="NU-DFT (exact)"); axs.flat[idx].plot(psi, pt - pt.max(), color=BLK, lw=.6, label=f"R-DBFN TX, {bits}-bit")
        else:
            m = 5; A, B = curves[m]; axs.flat[idx].plot(psi, A, color=RED, lw=1.2, label="NU-DFT (exact)"); axs.flat[idx].plot(psi, B, color=BLK, lw=.6, label=f"R-DBFN RX, {bits}-bit")
        axs.flat[idx].set_ylim(-40, 1); axs.flat[idx].set_title(f"{nm} ({mode}) beam 6", fontsize=9); axs.flat[idx].legend(fontsize=6); axs.flat[idx].set_xlabel("$\\psi$")
        mult, add, F = table3(cfg, N, M, c["K1"], c["K2"], c["c1"], c["c2"], Nx)
        out += [bits, f"{z.min():.2f}", f"{z.max():.2f}", f"{np.abs(z).max():.2f}", int(round(mult)), int(round(add)), int(round(4 * N * M)), f"{100*(1-mult/(4*N*M)):.1f}"]
        rows.append(out)
    fig.tight_layout(); save(fig, "six_cases_patterns.png")
    write_csv("six_cases_summary.csv", ["case", "mode", "F(a=1)", "rel_err_vs_NUDFT(a=1)", "F(a=literal)", "rel_err_vs_NUDFT(a=literal)", "coef_bits",
              "zeta_min_dB", "zeta_max_dB", "max|zeta|_dB", "R-DBFN_mult", "R-DBFN_add", "DFT_mult(4NM)", "mult_saving_%"], rows)
    return rows

if __name__ == "__main__":
    R = {}
    fig2(); R["fig6_7"] = fig6_7(); R["table5"] = table5()
    R["fig8"] = fig8()
    R["fig9a"] = fig9("UE-NB", "fig9a_ue_nb.png", 4); R["fig9b"] = fig9("NE-NB", "fig9b_ne_nb.png", 5)
    R["prepost"] = prepost(); R["stage"] = stage_errors(); R["reconfig"] = reconfig(); R["six"] = six_cases()
    import json
    def js(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        return str(o)
    json.dump(R, open(os.path.join(OUT, "summary.json"), "w"), default=js, indent=1)
    print("done")
