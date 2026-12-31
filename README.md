# Capstone Data Mining — Bank Marketing Prediction

Proyek Capstone Data Mining end-to-end untuk memprediksi apakah nasabah akan berlangganan deposito berjangka (`yes`/`no`) berdasarkan dataset Bank Marketing dari UCI Machine Learning Repository.

## Ringkasan

- **Masalah bisnis:** membantu tim pemasaran menyusun prioritas calon nasabah untuk penawaran deposito berjangka.
- **Jenis masalah:** klasifikasi biner pada data tabular.
- **Dataset:** Bank Marketing (`bank-full.csv`), 45.211 baris dan 17 kolom.
- **Target:** `y` (`no` = 0, `yes` = 1).
- **Reduksi/seleksi dimensi:** Recursive Feature Elimination (RFE).
- **Model:** Random Forest dan Multi-Layer Perceptron (MLP).
- **Penanganan ketidakseimbangan:** Random Oversampling pada data training saja.
- **Siklus proses:** CRISP-DM.

## Struktur repositori

```text

capstone-bank-marketing/
│
├── dataset/
│   └── README.md
│
├── notebooks/
│   └── capstone_bank_marketing.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── models.py
│   ├── evaluation.py
│   ├── prediction.py
│   └── train.py
│
├── models/
│   ├── README.md
│   └── bank_marketing_rf_bundle.joblib
│
├── results/
│   ├── rfe_feature_selection.csv
│   ├── model_evaluation.csv
│   ├── confusion_matrix.csv
│   ├── feature_importance.csv
│   └── deployment_prediction_demo.csv
│
├── .gitignore
├── requirements.txt
└── README.md

```

## Dataset

Dataset diunduh dari [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing). Simpan file `bank-full.csv` di `dataset/raw/bank-full.csv`. Detail sumber, format, dan atribusi terdapat pada `dataset/README.md`.

Atribut `duration`, `campaign`, `contact`, `day`, dan `month` dikeluarkan dari kandidat fitur karena rancangan bisnis proyek menargetkan prediksi sebelum panggilan/kampanye berjalan. Nilai `pdays = -1` ditangani dengan indikator `never_contacted_before` dan nilai jarak `pdays` yang diubah menjadi missing sebelum imputasi.

## Menjalankan proyek

Disarankan menggunakan Python 3.10 atau lebih baru.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/train.py
```

Sebelum menjalankan `src/train.py`, pastikan `dataset/raw/bank-full.csv` tersedia. Notebook lengkap dan output eksperimen juga tersedia pada `notebooks/capstone_bank_marketing.ipynb`; notebook dapat dijalankan di Google Colab.

## Hasil eksperimen dari notebook

Data dibagi secara stratified menjadi 80% training (36.168 baris) dan 20% testing (9.043 baris). Dari 34 fitur hasil encoding, RFE mempertahankan 24 fitur. Random Oversampling membuat data training seimbang (31.937 sampel per kelas); data testing tidak di-oversample.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8345 | 0.3181 | 0.3629 | 0.3391 | 0.6957 | 0.3133 | 0.6299 |
| MLP | 0.7199 | 0.2131 | 0.5180 | 0.3020 | 0.6690 | 0.2884 | 0.6323 |

Confusion Matrix:

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Random Forest | 7.162 | 823 | 674 | 384 |
| MLP | 5.962 | 2.023 | 510 | 548 |

Random Forest memiliki Accuracy, Precision, F1-Score, ROC-AUC, dan Average Precision lebih tinggi. MLP memiliki Recall dan Balanced Accuracy sedikit lebih tinggi. Pemilihan Random Forest sebagai model prototipe mempertimbangkan kinerja keseluruhan, tetapi precision kelas positif yang masih rendah berarti hasil prediksi belum layak menjadi keputusan pemasaran otomatis.

Fitur dengan importance tertinggi pada Random Forest adalah `num__balance` (0.4026), `num__age` (0.2583), `num__pdays` (0.0652), dan `cat__poutcome_success` (0.0420). Feature importance menunjukkan kontribusi relatif dalam model, bukan hubungan sebab-akibat.

## Catatan metodologis dan keterbatasan

1. Skor evaluasi di atas adalah hasil yang tercatat pada notebook yang diserahkan. Pipeline modular `src/train.py` disediakan untuk mereproduksi alur pelatihan; hasil dapat sedikit berubah jika versi library atau lingkungan berbeda.
2. MLP memakai early stopping setelah oversampling. Karena validasi internal dibentuk dari data yang sudah di-oversample, sampel duplikat berpotensi tersebar ke bagian pelatihan dan validasi internal. Ini perlu diperbaiki pada eksperimen lanjutan dengan memisahkan validation set asli sebelum oversampling.
3. Threshold prediksi prototipe masih 0.5 dan belum disesuaikan dengan biaya pemasaran atau kapasitas telemarketing.
4. Dataset merupakan data historis; uji validasi eksternal dan evaluasi fairness diperlukan sebelum penggunaan operasional.
5. Model adalah alat bantu keputusan, bukan penentu otomatis. Hasil prediksi perlu ditinjau oleh petugas yang berwenang.

## Luaran

- Notebook eksperimen yang dapat dijalankan ulang.
- Modul Python untuk preprocessing, seleksi fitur, modeling, evaluasi, dan prediksi.
- CSV hasil seleksi fitur, evaluasi, confusion matrix, feature importance, dan demonstrasi prediksi.
- Model deployment (`.joblib`) dibuat saat menjalankan pipeline training dan tidak disertakan pada paket awal.

## Referensi

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
