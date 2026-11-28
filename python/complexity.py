"""Operation counts (Table 3 of the paper) and the comparison architectures of Fig. 6 / Table 5."""
import numpy as np

def fft_mult(F): return 2 * F * np.log2(F) - 6 * F + 8          # real mults, radix-2, 4-mult complex multiplier
def fft_add(F):  return 3 * F * np.log2(F) - 3 * F + 4

def table3(config, N, M, K1, K2, c1, c2, Nx=None):
    """Closed-form rows of Table 3 (a = 1)."""
    if config == "NE-UB":      # K2=0, c2=a=1, F=c1*Nx  (= c1*M in the paper's Table 3 because there M = Nx)
        F = c1 * (Nx if Nx else M)
        mult = 2 * (2 * K1 + 1) * N + 2 * M + fft_mult(F)
        add = 2 * ((2 * K1 + 1) * N - (c1 * N + 2 * K1)) + fft_add(F)
    elif config == "UE-NB":    # K1=0, c1=a=1, F=c2*N
        F = c2 * N
        mult = 2 * N + 2 * (2 * K2 + 1) * M + fft_mult(F)
        add = 4 * M * K2 + fft_add(F)
    else:                      # NE-NB
        F = c1 * c2 * Nx
        mult = 2 * (2 * K1 + 1) * N + 2 * (2 * K2 + 1) * M + fft_mult(F)
        add = 2 * ((2 * K1 + 1) * N - (c1 * N + 2 * K1)) + 4 * M * K2 + fft_add(F)
    return mult, add, F

# --- Fig. 6 models (calibrated against the plotted curves, see report) -------------
def dft_ops(N, M=None):
    M = N if M is None else M
    return 3 * N * M, 5 * N * M          # 3-mult/5-add complex multiplier (matches Fig. 6 DFT curve)
def dft_ops_4mult(N, M=None):
    M = N if M is None else M
    return 4 * N * M, 2 * N * M + 2 * M * (N - 1)
def fbbfn_ops(N, over=10, c=4):
    F = over * c * N                     # FFT length that reproduces the plotted FB-BFN curve
    return fft_mult(F), fft_add(F)
def rdbfn_fig6(N, K=3, c1=2, ac2=2):
    F = c1 * ac2 * N
    mult = 2 * (2 * K + 1) * N + 2 * (2 * K + 1) * N + fft_mult(F)
    add = 2 * ((2 * K + 1) * N - (c1 * N + 2 * K)) + 4 * N * K + fft_add(F)
    return mult, add, F

# --- Table 5 (2-D arrays) -----------------------------------------------------------
def table5_row(N, ratio, pq=25, c=2, K=3, factor=1.0):
    M = N / ratio
    nudft = M * N
    minfft = N * np.log2(N)
    fb = pq * N * np.log2(pq * N)
    rd = c ** 2 * N * np.log2(c ** 2 * N) + factor * (2 * K + 1) ** 2 * M
    return [100 * (1 - v / nudft) for v in (minfft, fb, rd)]
