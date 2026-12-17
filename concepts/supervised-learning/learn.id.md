# Pembelajaran Terawasi (Supervised Learning)

- **Concept ID:** `artificial-intelligence.fundamentals.supervised-learning`
- **Versi:** `0.1.0` | **Tingkat:** Pemula (`beginner`) | **Validasi:** `L0`

## 1. Tujuan Pembelajaran

1. Membedakan tugas **regresi** (keluaran kontinu) dan **klasifikasi** (keluaran kategori) pada himpunan data berlabel.
2. Menghitung parameter regresi linear sederhana dan multivariat menggunakan *Ordinary Least Squares* (OLS) serta memahami syarat keterbalikan matriks desain.
3. Menggunakan fungsi sigmoid logistik untuk memodelkan probabilitas kelas biner dan menentukan batas keputusan (*decision boundary*).
4. Menerapkan klasifikasi *$k$-Nearest Neighbors* ($k$-NN) dengan aturan pemecahan seri (*tie-breaking*) yang deterministik.
5. Membedakan tujuan estimasi statistik (penjelasan hubungan variabel) dari kinerja prediktif pada data baru.

## 2. Penjelasan Intuitif

Dalam pembelajaran terawasi, algoritma belajar layaknya siswa yang memiliki soal beserta kunci jawabannya. Setiap contoh berisi masukan fitur $\mathbf{x}_i$ dan jawaban benar $y_i$. Jika jawabannya berupa angka kontinu (misalnya estimasi hasil panen atau energi listrik), tugasnya disebut **regresi**. Jika jawabannya berupa kelas diskret (misalnya jenis bunga atau kategori kualitas produk), tugasnya disebut **klasifikasi**.

Tiga pendekatan dasar menunjukkan keragaman cara kerja pembelajaran terawasi: **regresi linear** menarik garis atau bidang lurus terbaik secara global; **regresi logistik** mengubah skor linear menjadi probabilitas kelas di antara 0 dan 1; sedangkan **$k$-NN** tidak menyusun rumus global, melainkan bertanya kepada $k$ tetangga terdekat dari titik uji.

## 3. Definisi Istilah Penting

- **Dataset Berlabel:** Kumpulan pasangan $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$.
- **Ordinary Least Squares (OLS):** Metode estimasi parameter regresi linear yang meminimalkan jumlah kuadrat residual $\sum (y_i - \hat{y}_i)^2$.
- **Fungsi Sigmoid Logistik:** Fungsi $\sigma(z) = \frac{1}{1 + e^{-z}}$ yang memetakan bilangan real $(-\infty, +\infty)$ secara mulus ke peluang $(0, 1)$.
- **Batas Keputusan (*Decision Boundary*):** Kumpulan titik fitur tempat peluang kelas mencapai ambang keputusan $\tau$ (umumnya $\tau = 0.5$, saat $z = 0$).
- **Tetangga Terdekat ($k$-NN):** Metode nonparametrik yang mengklasifikasikan titik uji berdasarkan suara terbanyak dari $k$ data latih dengan jarak Euclidean terkecil.
- **Multikolinearitas Sempurna:** Kondisi ketika satu fitur adalah kombinasi linear tepat dari fitur lain sehingga $(\mathbf{X}^{\top}\mathbf{X})^{-1}$ tidak ada.

## 4. Analogi yang Relevan

Regresi linear ibarat memasang penggaris kaku di atas sebaran paku pada papan agar jumlah kuadrat jarak vertikal semua paku ke penggaris sekecil mungkin. Regresi logistik bekerja seperti tuas peredup lampu: skor negatif besar meredupkan peluang mendekati 0, skor positif besar menerangkan peluang mendekati 1, dan skor 0 tepat berada di tengah (0.5). Sementara itu, $k$-NN bekerja seperti menentukan kategori bangunan baru berdasarkan mayoritas jenis $k$ bangunan terdekat di lingkungan yang sama.

## 5. Penjelasan Persamaan

1. **Persamaan Normal OLS:**
   $$\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}$$
   Persamaan ini menghasilkan koefisien tunggal terbaik dalam arti jumlah kuadrat galat minimum selama kolom-kolom matriks $\mathbf{X}$ bebas linear.

2. **Probabilitas dan Batas Keputusan Regresi Logistik 1D:**
   $$P(y = 1 \mid x) = \sigma(w_0 + w_1 x) = \frac{1}{1 + e^{-(w_0 + w_1 x)}}, \qquad x^* = \frac{\ln\!\big(\frac{\tau}{1-\tau}\big) - w_0}{w_1}.$$
   Saat $\tau = 0.5$, nilai $\ln(1) = 0$ sehingga batas keputusannya sederhana: $x^* = -w_0 / w_1$.

3. **Aturan Suara Mayoritas $k$-NN:**
   $$\hat{y}(\mathbf{x}) = \arg\max_{c \in \mathcal{C}} \sum_{i \in \mathcal{N}_k(\mathbf{x})} \mathbb{I}(y_i = c).$$

## 6. Contoh Perhitungan Langkah demi Langkah

### Contoh A: Regresi Linear Sederhana (OLS)
Titik data: $(1, 3), (2, 5), (3, 6), (4, 10)$.
1. Hitung rata-rata: $\bar{x} = (1+2+3+4)/4 = 2.5$ dan $\bar{y} = (3+5+6+10)/4 = 6.0$.
2. Hitung $S_{xx} = (1-2.5)^2 + (2-2.5)^2 + (3-2.5)^2 + (4-2.5)^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5.0$.
3. Hitung $S_{xy} = (-1.5)(-3) + (-0.5)(-1) + (0.5)(0) + (1.5)(4) = 4.5 + 0.5 + 0 + 6.0 = 11.0$.
4. Parameter OLS: $\hat{w}_1 = 11/5 = 2.2$ dan $\hat{w}_0 = 6.0 - 2.2 \times 2.5 = 0.5$.
5. Prediksi: $\hat{y} = (2.7, 4.9, 7.1, 9.3)$ dengan $\operatorname{MSE} = \frac{0.09 + 0.01 + 1.21 + 0.49}{4} = 0.45$ dan $R^2 = 121/130 \approx 0.9308$.

### Contoh B: Batas Keputusan Logistik 1D
Diketahui $w_0 = -3$, $w_1 = 2$. Untuk ambang standar $\tau = 0.5$, batas keputusannya adalah $x^* = (0 - (-3))/2 = 1.5$. Untuk ambang lebih ketat $\tau = 0.8$, nilai $\ln(0.8/0.2) = \ln(4) \approx 1.3863$, sehingga $x^* = (1.3863 + 3)/2 \approx 2.1931$.

## 7. Hubungan dengan Matematika dan Statistika

Regresi OLS terhubung langsung dengan materi korelasi dan regresi linear (`statistics.modeling.correlation-regression`). Aljabar matriks (perkalian dan invers matriks) menjadi landasan solusi multivariat, sedangkan distribusi Bernoulli mendasari regresi logistik. Dalam statistika eksplanatori, fokus utama adalah ketidakbiasan koefisien $\hat{\boldsymbol{\beta}}$; dalam pembelajaran mesin prediktif, fokus utamanya adalah galat terkecil pada data baru sehingga penaksir yang sedikit bias namun jauh lebih rendah variansnya dapat lebih akurat.

## 8. Kesalahan Pemahaman Umum

1. **Mengira regresi logistik dipakai untuk target kontinu:** Sebenarnya regresi logistik digunakan untuk **klasifikasi** dengan keluaran peluang kelas.
2. **Mengabaikan skala fitur pada $k$-NN:** Jika fitur pertama berskala 0–1000 dan fitur kedua berskala 0–1, jarak Euclidean akan didominasi penuh oleh fitur pertama.
3. **Menganggap nilai $R^2$ tinggi di data latih otomatis membuktikan prediksi baik di data baru:** Model bisa saja terlalu cocok dengan sampel kecil atau gagal di luar rentang data latih.

## 9. Latihan Konseptual

1. Mengapa solusi OLS tunggal gagal diperoleh ketika dua fitur masukan memenuhi hubungan tepat $x_2 = 2x_1$?
2. Jelaskan perbedaan antara tujuan **estimasi parameter statistik** dan tujuan **kinerja prediktif** menggunakan gagasan bias dan varians.

## 10. Latihan Numerik

1. Hitung koefisien OLS $(\hat{w}_0, \hat{w}_1)$ untuk tiga titik data sintetis $(0, 1), (2, 3), (4, 7)$.
2. Sebuah model regresi logistik 1D memiliki parameter $w_0 = -4$ dan $w_1 = 2$. Tentukan batas keputusan $x^*$ pada ambang $\tau = 0.5$, dan hitung probabilitas prediksi $P(y=1 \mid x = 3)$.

## 11. Pembahasan dan Jawaban

- **Jawaban Konseptual 1:** Karena kolom $x_2$ merupakan kelipatan kolom $x_1$, matriks desain $\mathbf{X}$ tidak berperingkat penuh (*rank-deficient*), sehingga $\mathbf{X}^{\top}\mathbf{X}$ singular (determinan nol) dan tidak memiliki invers unik.
- **Jawaban Konseptual 2:** Estimasi statistik eksplanatori mengutamakan penaksir koefisien yang tak bias untuk menguji hipotesis hubungan antarvariabel; sebaliknya, pemodelan prediktif meminimalkan total galat harapan ($\text{Bias}^2 + \text{Varians} + \sigma^2$), sehingga penaksir yang sedikit bias namun jauh lebih rendah variansnya dapat lebih akurat pada data baru.
- **Jawaban Numerik 1:** Rata-ratanya $\bar{x} = (0 + 2 + 4)/3 = 2$ dan $\bar{y} = (1 + 3 + 7)/3 = 11/3$. Diperoleh $S_{xx} = (-2)^2 + 0^2 + 2^2 = 8$ dan $S_{xy} = (-2)(1 - 11/3) + 0 + (2)(7 - 11/3) = 16/3 + 20/3 = 12$. Maka $\hat{w}_1 = 12/8 = 3/2 = 1.5$ dan $\hat{w}_0 = 11/3 - 1.5(2) = 2/3 \approx 0.6667$.
- **Jawaban Numerik 2:** Batas keputusan ($\tau = 0.5$) adalah $x^* = (0 - (-4))/2 = 2.0$. Pada $x = 3$, skor $z = -4 + 2(3) = 2$, sehingga $P(y=1 \mid x=3) = \frac{1}{1 + e^{-2}} \approx 0.8808$.

## 12. Kesimpulan

Pembelajaran terawasi membangun pemetaan prediktif dari pasangan data berlabel. OLS memberikan solusi tertutup untuk regresi linear di bawah syarat peringkat penuh, regresi logistik memodelkan peluang kelas lewat fungsi sigmoid dan log-odds linear, dan $k$-NN mengklasifikasikan secara lokal berbasis jarak—dengan perbedaan jelas antara estimasi statistik eksplanatori dan generalisasi prediktif.
