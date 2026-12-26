# Klasifikasi Sinyal ECG (ARR, CHF, NSR)

## Masalah
Membaca rekaman ECG yang panjang satu per satu memakan waktu.

## Tujuan
Mengelompokkan sinyal ECG ke aritmia (ARR), gagal jantung kongestif (CHF), atau irama sinus
normal (NSR).

## Data
162 rekaman (128 Hz, 65.536 sampel) dari tiga database PhysioNet: 96 ARR, 30 CHF, 36 NSR.
Tiap pasien punya 2 rekaman (baris ke-i pada paruh pertama dan kedua tiap kelas), sehingga ada
81 pasien: 48 ARR, 15 CHF, 18 NSR.

## Cara
1. Denoising wavelet `sym5` (soft threshold, level 2).
2. Memotong jadi segmen 10 detik (8.262 segmen).
3. 60 fitur DWT level 5 dan 4 fitur irama (denyut per menit dan variasi jarak antar denyut).
4. XGBoost dengan bobot kelas seimbang.
5. Menguji 5-fold **per pasien**: pasien yang diuji tidak ada di data latih.
6. Prediksi rekaman = rata-rata skor semua segmennya.

## Hasil
| Tingkat | Akurasi |
|---|---|
| Per segmen 10 detik | 89,8% (7.420 dari 8.262) |
| Per rekaman | 94,4% (153 dari 162) |

| Kelas (per segmen) | Precision | Recall |
|---|---|---|
| ARR | 92,9% | 91,1% |
| CHF | 81,1% | 81,3% |
| NSR | 89,0% | 93,6% |

## Analisis
- **CHF paling sulit.** Kelas ini paling sedikit (15 pasien), dan 3 rekaman CHF terbaca ARR.
- **Pembagian per pasien.** Dengan membagi per rekaman, pasien yang sama bisa ada
  di data latih dan uji. Pada percobaan ini, dampaknya pada XGBoost ternyata kecil
  (89,7% per rekaman dan 89,8% per pasien, di tingkat segmen).
- **Fitur irama membantu.** Pada Random Forest, akurasi segmen naik dari 84,2% menjadi 88,8%.

### Alasan memilih XGBoost
| Model (64 fitur, per pasien) | Akurasi segmen |
|---|---|
| XGBoost | 89,8% |
| Random Forest | 88,8% |
| Logistic Regression | 81,8% |

XGBoost tertinggi, walau selisih dengan Random Forest kecil.

## Keterbatasan
- **Tiap kelas berasal dari database yang berbeda**, sehingga model bisa mengenali ciri alat atau
  cara rekam, bukan penyakitnya. Ini keterbatasan terbesar.
- Jumlah pasien sedikit, terutama CHF dan NSR.
- Puncak denyut dideteksi dengan cara sederhana dan tidak divalidasi terhadap anotasi.
- Model dan fitur dipilih dengan hasil uji 5-fold yang sama, jadi angkanya bisa sedikit optimistis.
- Model selalu memilih salah satu dari 3 kelas.

## Menjalankan
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Evaluasi di terminal: `python train.py`. Untuk membuat ulang fitur dari data asli:
`python build_data.py <lokasi data.zip>`.

## Sumber data
PhysioNet: MIT-BIH Arrhythmia, MIT-BIH Normal Sinus Rhythm, dan BIDMC Congestive Heart Failure.
