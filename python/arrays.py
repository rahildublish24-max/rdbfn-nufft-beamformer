"""Synthetic aperiodic array and beam sets (the paper's positions, refs [35][36], are not published)."""
import numpy as np

def aperiodic_array(N=32, Nx=32, min_sp=0.6, taper=0.55):
    """Density-tapered aperiodic array on [-Nx/2, Nx/2): inverse-CDF of a cosine-pedestal density,
    then pushed apart so that spacing >= min_sp (lambda/2 units)."""
    t = (np.arange(N) + 0.5) / N
    g = np.linspace(-1, 1, 4001)
    dens = taper + (1 - taper) * np.cos(np.pi * g / 2) ** 2
    cdf = np.cumsum(dens); cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    x = np.interp(t, cdf, g); x = x / np.abs(x).max() * (Nx / 2 - 0.5)   # end elements at the aperture edge
    for _ in range(200):                                   # enforce minimum spacing
        d = np.diff(x); bad = d < min_sp
        if not bad.any(): break
        for i in np.where(bad)[0]:
            push = (min_sp - d[i]) / 2; x[i] -= push; x[i + 1] += push
        x = np.clip(x, -Nx / 2, Nx / 2 - 1e-3)
    return np.sort(x)

def uniform_array(N=32):
    return np.arange(-N // 2, N // 2).astype(float)

def uniform_beams(M=16, Nx=32):
    return Nx * (np.arange(M) - M // 2) / M

def arbitrary_beams(M=16, Nx=32, seed=7, theta_max=60.0):
    """Arbitrary (non-uniform) beam directions within +-theta_max deg from broadside."""
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        th = np.sort(rng.uniform(-theta_max, theta_max, M))
        if np.min(np.diff(th)) > 2.5: break
    psi = np.pi * np.sin(np.deg2rad(th))
    return psi * Nx / (2 * np.pi), th
