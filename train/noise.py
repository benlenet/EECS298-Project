"""Artificial noise, after CASCADE (Rupprecht et al. 2021; cascade2p/utils.py,
calibrated_ground_truth_artificial_noise).

CASCADE's ground truth is mostly cleaner than typical population imaging (median noise
level 0.84 over all 35 datasets and 0.86 in gcamp-cortex, with about 90% of neurons below 2),
so CASCADE trains on copies brought up to a target noise level. The noise level nu is CASCADE's: median |dF/F[t+1] - dF/F[t]| /
sqrt(frame rate) * 100. As in CASCADE:
  - the added noise is Gaussian, scaled by sqrt(|dF/F + 1|) / its median, like shot noise
    (brighter frames are noisier);
  - a trace already at or above the target keeps its own noise.
Unlike CASCADE, the added standard deviation comes from white-noise algebra (noise levels add
in quadrature) instead of an empirical search, and noise is drawn fresh for every training
window instead of from a fixed set of replicas.
"""

import numpy as np

from data.pipeline import FS_TARGET

# Frame std of white Gaussian noise per unit of noise level at FS_TARGET:
# nu = median|diff| / sqrt(fs) * 100 and median|N(0, 2 s^2)| = 0.67449 * sqrt(2) * s.
SIGMA_PER_NU = np.sqrt(FS_TARGET) / 100.0 / (0.67449 * np.sqrt(2.0))


def added_std(nu_now, nu_target):
    """Std of the white noise that takes a trace from noise level nu_now to nu_target (0 if already there)."""
    return SIGMA_PER_NU * np.sqrt(np.maximum(nu_target ** 2 - nu_now ** 2, 0.0))


def add_noise(dff, nu_now, nu_target, rng):
    """dF/F with CASCADE-style noise added to reach nu_target. Works on one trace (T,) or a batch
    (B, T) with nu_now and nu_target of shape (B,); the shot-noise scale is normalized per trace."""
    dff = np.asarray(dff, dtype=np.float32)
    batch = dff.reshape(-1, dff.shape[-1])
    s = np.broadcast_to(added_std(np.asarray(nu_now, dtype=np.float64), np.asarray(nu_target, dtype=np.float64)),
                        (batch.shape[0],)).astype(np.float32)
    level = np.sqrt(np.abs(batch + 1.0))
    level /= np.median(level, axis=1, keepdims=True)
    noisy = batch + rng.standard_normal(batch.shape).astype(np.float32) * s[:, None] * level
    return noisy.reshape(dff.shape)


def noisy_copy(recs, nu_target, seed=0):
    """Recordings with noise added to reach nu_target (0: unchanged). Deterministic per
    (recording position, nu_target, seed), so every model is scored on the same noisy traces."""
    if nu_target <= 0:
        return recs
    out = []
    for i, r in enumerate(recs):
        rng = np.random.default_rng([seed, int(round(nu_target * 1000)), i])
        out.append(dict(r, dff=add_noise(r["dff"], r["noise_level"], nu_target, rng)))
    return out
