"""Denoising wavelet dan fitur per segmen 10 detik."""
import numpy as np
import pywt
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

FS = 128
SEG_LEN = FS * 10
WAVELET = "sym5"


def denoise(x):
    c = pywt.wavedec(x, WAVELET, level=2)
    limit = np.median(np.abs(c[-1])) / 0.6745 * np.sqrt(2 * np.log(len(x)))
    c[1:] = [pywt.threshold(v, limit, mode="soft") for v in c[1:]]
    return pywt.waverec(c, WAVELET)[:len(x)]


def extract(seg):
    """10 fitur untuk tiap sub-band DWT level 5 (60 fitur), ditambah 4 fitur irama."""
    coeffs = pywt.wavedec(seg, WAVELET, level=5)
    total = sum(np.sum(c ** 2) for c in coeffs) + 1e-10
    out = {}
    for name, c in zip(["A5", "D5", "D4", "D3", "D2", "D1"], coeffs):
        p = c ** 2 / (np.sum(c ** 2) + 1e-10)
        values = [c.mean(), c.std(), c.max(), c.min(), np.sqrt(np.mean(c ** 2)),
                  np.nan_to_num(skew(c)), np.nan_to_num(kurtosis(c)),
                  -np.sum(p * np.log2(p + 1e-10)), np.sum(c ** 2) / total,
                  np.mean(c[:-1] * c[1:] < 0)]
        for stat, v in zip(["mean", "std", "max", "min", "rms", "skew", "kurt",
                            "entropy", "energy", "zcr"], values):
            out[f"{name}_{stat}"] = v
    # Jarak antar puncak R (perkiraan sederhana)
    x = seg - np.median(seg)
    if abs(x.min()) > x.max():
        x = -x
    peaks, _ = find_peaks(x, height=0.5 * np.percentile(x, 99), distance=int(0.3 * FS))
    rr = np.diff(peaks) / FS
    ok = len(rr) > 1
    out["HR_bpm"] = 60 / rr.mean() if ok else 0.0
    out["RR_std"] = rr.std() if ok else 0.0
    out["RR_rmssd"] = np.sqrt(np.mean(np.diff(rr) ** 2)) if ok else 0.0
    out["RR_cv"] = rr.std() / rr.mean() if ok else 0.0
    return out
