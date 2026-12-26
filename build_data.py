"""Buat features.csv dan contoh sinyal dari data.zip: python build_data.py <data.zip>"""
import sys
import zipfile

import numpy as np
import pandas as pd

from features import SEG_LEN, denoise, extract


def read(z, name):
    member = next(m for m in z.namelist() if m.endswith(name))
    with z.open(member) as f:
        return pd.read_csv(f, header=None).values


def patient_id(row, label):
    """Tiap pasien punya 2 rekaman: baris ke-i pada paruh pertama dan kedua tiap kelas."""
    start, n = {"ARR": (0, 48), "CHF": (96, 15), "NSR": (126, 18)}[label]
    return f"{label}{(row - start) % n + 1:02d}"


with zipfile.ZipFile(sys.argv[1] if len(sys.argv) > 1 else "data.zip") as z:
    X, y = read(z, "ECGData.csv"), read(z, "ECGDataLabel.csv").ravel()
expected = ["ARR"] * 96 + ["CHF"] * 30 + ["NSR"] * 36
assert list(y) == expected, "Urutan label berbeda, nomor pasien tidak bisa ditentukan."

rows, signals = [], {}
for i, (x, label) in enumerate(zip(X, y)):
    clean = denoise(x)
    pid = patient_id(i, label)
    for j in range(len(clean) // SEG_LEN):
        rows.append({"record": i, "patient": pid, "label": label, "segment": j,
                     **extract(clean[j * SEG_LEN:(j + 1) * SEG_LEN])})
    signals[f"{i}"] = x[:SEG_LEN * 6].astype("float32")  # 60 detik untuk dashboard
pd.DataFrame(rows).to_csv("features.csv", index=False, float_format="%.6g")
np.savez_compressed("signals.npz", **signals)
print(f"Selesai: {len(X)} rekaman, {len(rows)} segmen.")
