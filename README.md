# ♻️ Garbage Material Classification with Deep Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![MobileNetV2](https://img.shields.io/badge/Architecture-MobileNetV2%20Custom-purple)
![Accuracy](https://img.shields.io/badge/Accuracy-95%25-green)

Proyek ini adalah implementasi *Computer Vision* untuk mengklasifikasikan limbah sampah ke dalam 6 kategori material. Model dikembangkan menggunakan teknik **Transfer Learning** dengan arsitektur dasar **MobileNetV2** yang dimodifikasi dengan layer konvolusi tambahan dan strategi regularisasi yang kuat.

![Inference Result](Images/Inference)
*(Gambar: Contoh hasil prediksi model pada data uji dengan confidence score)*

---

## 📂 Dataset & Data Pipeline

Dataset yang digunakan berasal dari Kaggle dan telah melalui proses augmentasi untuk meningkatkan variasi data.

* **Sumber Dataset:** [Garbage Classification (Kaggle)](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
* **Total Data:** ~11.000+ gambar (setelah augmentasi).
* **Image Size:** 150x150 pixels.
* **Batch Size:** 64.

### Pembagian Folder
Direktori dataset dibagi secara proporsional:
* `dataset_split/train`: Data untuk pelatihan.
* `dataset_split/val`: Data untuk validasi saat training.
* `dataset_split/test`: Data untuk pengujian akhir (*Unseen Data*).

---

## 🧠 Custom Architecture

Model ini tidak hanya menempelkan classifier di atas MobileNet, tetapi menambahkan blok konvolusi ekstra untuk ekstraksi fitur yang lebih spesifik.

**Pipeline Arsitektur:**
1.  **Input Layer:** `(150, 150, 3)`
2.  **Preprocessing:** `Rescaling (1./127.5, offset=-1)` (Standar MobileNet).
3.  **In-Model Augmentation:**
    * `RandomFlip("vertical")`
    * `RandomRotation(0.1)`
    * `RandomZoom(0.1)`
4.  **Backbone:** `MobileNetV2` (Weights='imagenet', Trainable=False).
5.  **Post-Backbone Processing:**
    * `MaxPooling2D (2,2)`: Mereduksi dimensi spasial.
    * `Conv2D (75 filters, kernel 3x3)`: Ekstraksi fitur visual tambahan dari output backbone.
6.  **Classifier Head:**
    * `Flatten`
    * `Dense (64 units)` dengan **L2 Regularization (0.001)**.
    * `BatchNormalization`: Menstabilkan pembelajaran.
    * `Dropout (0.37)`: Mencegah overfitting.
    * `Output Layer (6 units, Softmax)`.

---

## ⚙️ Strategi Pelatihan (Training Config)

Model dilatih dengan konfigurasi yang dirancang untuk menangani *imbalanced data* dan *noisy labels*:

* **Optimizer:** `Adam` dengan Learning Rate **0.0005**.
* **Loss Function:** `CategoricalCrossentropy` dengan **Label Smoothing = 0.1** (Mencegah model terlalu percaya diri pada label yang mungkin ambigu).
* **Handling Imbalance:** Menggunakan **Class Weights** saat proses `model.fit()`.
* **Callbacks:**
    1.  `ReduceLROnPlateau`: Menurunkan Learning Rate jika validasi loss stagnan (Factor: 0.2, Patience: 3).
    2.  `StopOnPoint` (Custom): Menghentikan training otomatis jika **Akurasi > 99%** DAN **Val Akurasi > 94%**.

---

## 📊 Hasil Evaluasi & Visualisasi

Berikut adalah dokumentasi performa model selama pelatihan dan pengujian.

### 1. Grafik Metrik (Accuracy & Loss)
![Training Graphics](Images/Graphics)
*(Grafik: Pergerakan Training vs Validation Accuracy dan Loss)*

### 2. Confusion Matrix
![Confusion Matrix](Images/CM)
*(Gambar: Detail performa model pada setiap kelas, menunjukkan di mana model sering bingung)*

### 3. Final Accuracy
![Accuracy Metrics](Images/Accuracy)
*(Gambar: Skor akurasi akhir pada data uji)*

> **Catatan:** Dengan menggunakan teknik **Test Time Augmentation (TTA)**, model berhasil mencapai akurasi **95.76%** pada data testing.

---

## 🚀 Deployment

Model telah diekspor dan siap digunakan dalam berbagai format:

1.  **SavedModel:** Untuk deployment server (TF Serving).
2.  **TFLite:** Teroptimasi untuk Android/IoT (dengan metadata).
3.  **TFJS:** Siap untuk integrasi Web Frontend.

### Cara Menjalankan Inference (TFLite)
Script ini menyertakan simulasi inferensi menggunakan TFLite Interpreter untuk memastikan model berjalan tanpa ketergantungan pada variabel memori Python.

```python
# Contoh output inference
Label Asli      : Plastic
Prediksi TFLite : Plastic
Confidence      : 99.85%