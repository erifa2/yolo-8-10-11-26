# Perbandingan Performa Model YOLO (v8, v10, v11, v26) untuk Object Detection

Repositori ini berisi implementasi praktikum untuk membandingkan berbagai versi model YOLO (_You Only Look Once_) dalam tugas deteksi objek. Versi yang dibandingkan mencakup **YOLOv8**, **YOLOv10**, **YOLOv11**, dan **YOLOv26** menggunakan dataset **COCO128**.

---

## 1. Persiapan Framework & Instalasi

### Framework
- **Ultralytics** (Python library) — satu-satunya library yang dibutuhkan untuk menjalankan semua versi YOLO.
- **Framework**: PyTorch CPU (tidak menggunakan GPU pada eksperimen ini).
- **Environment**: Python 3.13.7, Torch 2.9.1, CPU Intel Core i5-11400H @ 2.70GHz.

### Instalasi Dependensi
```bash
pip install ultralytics pandas matplotlib
```

### Versi Model yang Diuji

Semua model menggunakan varian **Nano** (parameter paling kecil) untuk memastikan eksperimen berjalan pada perangkat CPU secara wajar.

| Model    | File Bobot    | Kelas Arsitektur | Jumlah Layer (fused) |
| :------- | :------------ | :--------------- | :------------------- |
| YOLOv8   | `yolov8n.pt`  | CSP + C2f + SPPF | 73 layer             |
| YOLOv10  | `yolov10n.pt` | CSP + SCDown + PSA | 102 layer            |
| YOLOv11  | `yolo11n.pt`  | C3k2 + C2PSA     | 101 layer            |
| YOLOv26  | `yolo26n.pt`  | C3k2 + C2PSA (NMS-free, DFL=1) | 122 layer |

---

## 2. Dataset

- **Nama Dataset**: [COCO128](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco128.yaml)
- **Karakteristik**: 128 gambar pertama dari COCO train2017 dengan 80 kategori objek.
- **Jumlah Gambar Valid**: 126 gambar (2 gambar adalah _background_ tanpa anotasi), 929 instances.
- **Ukuran Input**: 640×640 piksel.

---

## 3. Alur Kerja (Workflow)

```
┌─────────────────────────────────────────────────────────┐
│ 1. Load model pre-trained (.pt)                         │
│ 2. Fine-tuning 1 epoch pada COCO128 (imgsz=640)         │
│ 3. Validasi → hitung mAP50 & mAP50-95                   │
│ 4. Inferensi pada 20 gambar → hitung waktu rata-rata    │
│ 5. Rekap semua metrik ke CSV & plot bar chart           │
└─────────────────────────────────────────────────────────┘
```

1. **Load Model**: Bobot pre-trained diunduh otomatis oleh Ultralytics dari GitHub Releases.
2. **Training**: Fine-tuning selama **1 epoch** dengan optimizer AdamW (lr=0.000119, momentum=0.9) dan augmentasi standar (mosaic, flip, HSV).
3. **Validasi**: Menghitung **mAP50** dan **mAP50-95** pada seluruh dataset COCO128 (128 gambar).
4. **Inferensi**: Menjalankan deteksi pada **20 gambar** dan menghitung rata-rata waktu per gambar.
5. **Analisis**: Mengumpulkan semua metrik ke dalam tabel perbandingan.

---

## 4. Arsitektur Model

### YOLOv8n
```
130 layers | 3,157,200 parameters | 8.9 GFLOPs
Backbone : Conv → C2f → SPPF
Neck     : FPN (Upsample + Concat)
Head     : Decoupled Detect [80 classes, 16 anchors, DFL=1.5]
```

### YOLOv10n
```
224 layers | 2,775,520 parameters | 8.7 GFLOPs
Backbone : Conv → C2f → SCDown (stride-conv, menggantikan MaxPool) → PSA
Head     : v10Detect — NMS-FREE (end-to-end), satu prediksi per objek
```

### YOLO11n
```
182 layers | 2,624,080 parameters | 6.6 GFLOPs
Backbone : Conv → C3k2 (lebih efisien dari C2f) → SPPF → C2PSA
Head     : Detect [80 classes, 16 anchors, DFL=1.5]
```

### YOLO26n
```
260 layers | 2,572,280 parameters | 6.1 GFLOPs
Backbone : Conv → C3k2 → SPPF (multi-kernel) → C2PSA
Head     : Detect [80 classes, DFL=1 — tanpa Distribution Focal Loss penuh]
```

---

## 5. Hasil Eksperimen (Data Asli CPU)

Eksperimen dijalankan pada **CPU Intel Core i5-11400H** tanpa GPU. Berikut adalah hasil **aktual** dari script `yolo_comparison.py`:

### Tabel Ringkasan

| Metrik                     | YOLOv8  | YOLOv10  | YOLOv11    | YOLOv26  |
| :------------------------- | :-----: | :------: | :--------: | :------: |
| **mAP50**                  | 0.6080  | 0.6190   | **0.6697** | 0.6343   |
| **mAP50-95**               | 0.4527  | 0.4545   | **0.5037** | 0.4790   |
| **Inf. Time (ms/img)**     | ~47.5   | ~53.8    | **~48.7**  | ~47.0    |
| **Params (M)**             | 3.15    | **2.30** | 2.62       | 2.41     |
| **GFLOPs (fused)**         | 8.7     | 6.7      | **6.5**    | 5.4      |
| **Train Time (s)**         | 56.15   | 72.92    | **55.87**  | 61.52    |
| **Layers (fused)**         | 73      | 102      | 101        | **122**  |

> _Catatan: Waktu inferensi per gambar diambil dari kecepatan validasi (ms/image) yang dilaporkan langsung oleh Ultralytics. Script mengukur total waktu untuk batch 20 gambar._

### Detail Validasi Per Model

#### YOLOv8n
```
Class    Images  Instances  Box(P)   R      mAP50   mAP50-95
all      128     929        0.673    0.529  0.608   0.453
Speed: 0.8ms preprocess | 41.1ms inference | 1.4ms postprocess
```

#### YOLOv10n
```
Class    Images  Instances  Box(P)   R      mAP50   mAP50-95
all      128     929        0.610    0.572  0.619   0.454
Speed: 0.9ms preprocess | 46.4ms inference | 0.2ms postprocess
```

#### YOLO11n
```
Class    Images  Instances  Box(P)   R      mAP50   mAP50-95
all      128     929        0.666    0.591  0.670   0.504
Speed: 0.9ms preprocess | 42.5ms inference | 1.3ms postprocess
```

#### YOLO26n
```
Class    Images  Instances  Box(P)   R      mAP50   mAP50-95
all      128     929        0.671    0.549  0.634   0.479
Speed: 0.8ms preprocess | 41.6ms inference | 0.1ms postprocess
```

---

## 6. Analisis Perbandingan

### Akurasi (mAP50)

```
YOLOv11  ████████████████████░ 0.6697  ← TERBAIK
YOLOv26  ██████████████████░░░ 0.6343
YOLOv10  ████████████████████░ 0.6190
YOLOv8   ████████████████████░ 0.6080
```

**YOLOv11 unggul** dengan mAP50 tertinggi (0.6697), hampir 10% lebih tinggi dari YOLOv8. Ini menunjukkan efektivitas blok **C3k2** dan modul **C2PSA** dalam mengekstrak fitur yang lebih kaya dengan parameter lebih sedikit.

### Efisiensi Parameter

```
YOLOv10  ██░░░░░░  2.30M  ← PALING RAMPING
YOLOv26  ███░░░░░  2.41M
YOLOv11  ███░░░░░  2.62M
YOLOv8   █████░░░  3.15M
```

**YOLOv10 paling efisien** dalam jumlah parameter. Penggunaan `SCDown` menggantikan `Conv` strided tradisional memangkas parameter secara signifikan.

### Kecepatan Inferensi (ms/gambar, lebih kecil = lebih baik)

```
YOLOv26  ████░░░░  41.6ms  ← TERCEPAT
YOLOv8   ████░░░░  41.1ms
YOLOv11  ████░░░░  42.5ms
YOLOv10  █████░░░  46.4ms
```

**YOLOv26 dan YOLOv8 memiliki latensi inferensi terendah**. YOLOv10 justru paling lambat pada inferensi karena arsitektur dual-head-nya yang lebih dalam.

### Waktu Training (1 epoch)

```
YOLOv11  ████░░░░  55.87s  ← TERCEPAT
YOLOv8   ████░░░░  56.15s
YOLOv26  ████░░░░  61.52s
YOLOv10  █████░░░  72.92s
```

---

## 7. Kelebihan & Kelemahan Per Model

### YOLOv8n

| | Deskripsi |
|---|---|
| ✅ **Kelebihan** | Ekosistem paling matang dan dokumentasi terlengkap. Sangat stabil untuk deployment produksi. Precision tinggi (0.673). |
| ❌ **Kelemahan** | Parameter terbanyak (3.15M) dan mAP50 terendah di antara 4 model. Overhead NMS masih ada. |

### YOLOv10n

| | Deskripsi |
|---|---|
| ✅ **Kelebihan** | Parameter paling sedikit (2.30M). **Tanpa NMS** — cocok untuk deployment real-time pada video stream karena tidak ada _post-processing_ tambahan. |
| ❌ **Kelemahan** | Waktu training paling lama (72.92s) dan latensi inferensi tertinggi (46.4ms). Loss function yang lebih berat akibat dual-head training. |

### YOLO11n

| | Deskripsi |
|---|---|
| ✅ **Kelebihan** | **Performa akurasi terbaik** (mAP50=0.6697, mAP50-95=0.5037). Waktu training tercepat (55.87s). Arsitektur C3k2 lebih efisien dari C2f. |
| ❌ **Kelemahan** | Latensi inferensi sedikit lebih tinggi dari YOLOv8 dan v26. Sedikit lebih besar dari v10 dan v26 dalam jumlah parameter. |

### YOLO26n

| | Deskripsi |
|---|---|
| ✅ **Kelebihan** | **GFLOPs terendah** (5.4), sangat efisien secara komputasi. `DFL=1` (tanpa DFL penuh) membuatnya lebih mudah untuk kuantisasi INT8 dan deployment pada _edge device_. Latensi inferensi bersama tercepat. |
| ❌ **Kelemahan** | mAP50-95 (0.4790) lebih rendah dari v11 karena tidak menggunakan DFL penuh yang membantu lokalisasi kotak yang lebih presisi. |

---

## 8. Kesimpulan

| Skenario Penggunaan | Rekomendasi Model |
| :--- | :--- |
| Akurasi tertinggi | **YOLO11n** |
| Paling hemat memori / parameter | **YOLOv10n** |
| Deployment edge / IoT / kuantisasi INT8 | **YOLO26n** |
| Ekosistem matang & produksi umum | **YOLOv8n** |

Secara keseluruhan, **YOLO11n adalah model terbaik** untuk tugas object detection umum pada kondisi CPU, menghadirkan akurasi tertinggi sekaligus waktu training tercepat. **YOLO26n** unggul dari sisi GFLOPs yang paling rendah, menjadikannya pilihan ideal untuk perangkat berdaya rendah.

---

## 9. Cara Menjalankan

1. Clone repositori ini.
2. Instal dependensi:
   ```bash
   pip install ultralytics pandas matplotlib
   ```
3. Jalankan script perbandingan:
   ```bash
   python yolo_comparison.py
   ```
4. Hasil tersimpan di folder `comparison_results/`:
   - `yolo_metrics.csv` — Tabel metrik semua model
   - `map_comparison.png` — Grafik batang perbandingan mAP50
   - `YOLOv8/`, `YOLOv10/`, `YOLOv11/`, `YOLOv26/` — Gambar hasil inferensi

---

## 10. Referensi

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/models/yolov8/)
- [Ultralytics YOLOv10 Docs](https://docs.ultralytics.com/models/yolov10/)
- [Ultralytics YOLO11 Docs](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics YOLO26 Docs](https://docs.ultralytics.com/models/yolo26/)
- [COCO Dataset](https://cocodataset.org/)
