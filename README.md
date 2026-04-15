# AI Fusion Dashboard: FER + Emotic Integration

A multi-modal emotion analysis tool that combines **Facial Expression Recognition (FER)** with **Contextual Emotion Analysis (Emotic)**.

## Installation

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Linux/macOS
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Real-time Webcam Mode
```bash
python app.py --webcam
```

### Static Image Mode
```bash
python app.py --image images/your_photo.jpg
```

---

## Technical Algorithms & Logic

Sistem ini tidak hanya sekadar menggabungkan dua model, tetapi menggunakan beberapa algoritma kustom untuk memastikan hasil deteksi yang stabil dan logis secara emosional:

### 1. Bi-directional Emotion Filtering (The "Sanity Check")
Masalah utama pada model konteks (Emotic) adalah sering terjadinya salah deteksi (misal: orang tertawa dianggap kesakitan karena postur tubuhnya). Sistem ini menggunakan wajah (FER) sebagai "Ground Truth" untuk menyaring hasil konteks:
- **Happy Filter:** Jika wajah terdeteksi Bahagia, emosi negatif ekstrem dari konteks seperti *Pain, Shame, Suffering, Disconnect* akan dihapus otomatis.
- **Sad/Angry Filter:** Jika wajah terdeteksi Sedih/Marah, emosi positif dari konteks seperti *Happiness, Pleasure, Peace* akan disembunyikan untuk menonjolkan empati konteks yang sesuai.
- **Neutral Extreme Filter:** Jika wajah Netral, emosi dengan intensitas VAD sangat tinggi dari konteks akan dibuang untuk menghindari *false positive* akibat noise.

### 2. FER Sensitivity Control (Valence Gating)
Model FER seringkali terlalu sensitif mendeteksi wajah diam sebagai "Happy". Kita menerapkan **Valence Gating**:
- **Happy Gating:** Label *Happy* hanya akan diterima jika nilai **Valence > 0.3**. Jika tidak, label dipaksa menjadi *Neutral*.
- **Sad Rescue:** Jika model menebak *Neutral* tetapi nilai **Valence < -0.25**, sistem akan secara otomatis "menyelamatkan" prediksi tersebut menjadi *Sad*.

### 3. Temporal Stability (Smoothing & Debouncing)
Untuk menghindari tampilan yang berkedip-kedip (*flickering*), sistem menerapkan dua lapis stabilitas:
- **VAD Moving Average:** Nilai intensitas emosi (Valence, Arousal, Dominance) dihitung berdasarkan rata-rata bergerak (*rolling average*) dari 12 frame terakhir. Ini menghasilkan pergerakan bar yang halus (cinematic movement).
- **Label Majority Vote:** Nama emosi yang muncul di layar didasarkan pada suara terbanyak dalam histori frame. Sebuah emosi baru hanya akan ditampilkan jika ia muncul secara konsisten (minimal 70% dari histori), mencegah perubahan teks yang terlalu instan dan mengganggu.

---

## Model Architecture
- **Body Detection:** YOLOv8 (Ultralytics)
- **Face Detection:** YuNet (OpenCV Zoo)
- **Facial Emotion:** VAD Multi-task Model (ResNet-18 based)
- **Context Emotion:** Emotic Two-Stream Model
