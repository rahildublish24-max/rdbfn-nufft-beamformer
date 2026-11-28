# Real-Time Non-Uniform FFT for Multibeam Digital Beamforming (R-DBFN)

Python implementation and parameter study of the R-DBFN beamformer of Angeletti, Coskun and Kale.
The beamformer replaces the direct non-uniform DFT with a Kaiser-Bessel-windowed FFT:
W = (S2·D)^T · F · (S1·B).

## Contents
- `python/rdbfn.py` core model: Kaiser-Bessel window, pre/post-processors B and D, switch matrices S1 and S2, FFT, receive and transmit
- `python/arrays.py` array geometries and beam sets (synthetic aperiodic array, because the paper's positions are not available)
- `python/complexity.py` real-multiplication cost model
- `python/run_all.py` reproduces the figures and tables for the six cases (NE-UB, UE-NB, NE-NB, receive and transmit)
- `python/k_sweep.py` study of the window half-width K and oversampling c
- `python/test_core.py` sanity tests
- `results/` generated figures and CSV tables

## Run
```
pip install -r requirements.txt
python python/run_all.py
python python/k_sweep.py
```

## Main results (N = 32 elements, M = 16 beams, K = 3)
- NE-UB: 872 real multiplications vs 2048 for the direct method (57% saving)
- UE-NB: 680 (67% saving); NE-NB: 1704 (17% saving)
- Error falls about 100x for every two extra window taps; K = 3, c = 2 is the best trade-off
- Deviations from the paper are listed in the project report.

Author: Rahil Dublish (2310110571), Shiv Nadar University.
