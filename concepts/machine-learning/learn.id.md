# Pembelajaran Mesin (Machine Learning)

- **Concept ID:** `artificial-intelligence.fundamentals.machine-learning`
- **Versi:** `0.1.0` | **Tingkat:** Pemula (`beginner`) | **Validasi:** `L0`

## 1. Tujuan Pembelajaran

1. Membedakan kecerdasan buatan (*artificial intelligence*), pembelajaran mesin (*machine learning*), dan pembelajaran mendalam (*deep learning*) secara konseptual.
2. Menjelaskan arti fitur, observasi, label, target, parameter, hiperparameter, serta perbedaan fase pelatihan (*training*) dan inferensi (*inference*).
3. Membandingkan pembelajaran terawasi (*supervised*), tak terawasi (*unsupervised*), dan pembelajaran penguatan (*reinforcement learning*).
4. Menghitung risiko empiris (*empirical risk*), celah generalisasi (*generalization gap*), serta komponen dekomposisi bias–varians (*bias–variance decomposition*).
5. Mengidentifikasi gejala *underfitting*, *overfitting*, bias induktif, serta tantangan kualitas data, reprodusibilitas, dan AI yang bertanggung jawab.

## 2. Penjelasan Intuitif

Pada pemrograman tradisional, manusia menuliskan aturan eksplisit langkah demi langkah: jika kondisi A terpenuhi, lakukan B. Pendekatan ini bekerja sangat baik untuk menghitung pajak atau mengurutkan daftar angka, tetapi gagal ketika aturan di dunia nyata terlalu rumit atau penuh derau (*noise*)—misalnya membedakan tulisan tangan angka 0 hingga 9 yang bentuknya berbeda untuk setiap orang.

**Pembelajaran mesin** membalik pendekatan tersebut. Alih-alih menuliskan aturan secara manual, kita memberikan sekumpulan contoh data dan sebuah ukuran kesalahan (*loss function*) kepada komputer. Algoritma kemudian mencari fungsi matematis dari sebuah keluarga kandidat (*hypothesis space*) yang paling cocok dengan pola pada data tersebut. Tujuannya bukan sekadar menghafal contoh yang sudah dilihat, melainkan mampu memprediksi contoh baru secara akurat—kemampuan inilah yang disebut **generalisasi**.

## 3. Definisi Istilah Penting

- **Observasi (*observation* / sampel):** Satu baris data yang merepresentasikan satu objek atau kejadian, ditulis sebagai vektor fitur $\mathbf{x}_i \in \mathbb{R}^d$.
- **Fitur (*feature*):** Variabel masukan terukur yang mendeskripsikan suatu observasi (misalnya suhu, luas area, atau intensitas piksel).
- **Target dan Label:** Nilai keluaran yang ingin diprediksi ($y_i$). Istilah *label* lazim dipakai untuk kategori diskret (klasifikasi), sedangkan *target* dipakai untuk nilai kontinu (regresi).
- **Parameter:** Bilangan internal model yang diestimasi secara otomatis dari data saat pelatihan (misalnya kemiringan garis regresi atau nilai ambang klasifikasi).
- **Hiperparameter:** Pengaturan yang ditetapkan sebelum pelatihan dimulai untuk mengendalikan kapasitas atau perilaku algoritma (misalnya derajat polinomial atau jumlah tetangga $k$).
- **Pelatihan (*Training*) vs. Inferensi (*Inference*):** Pelatihan adalah proses mencari parameter dari data latih; inferensi adalah proses memakai model yang sudah jadi untuk memprediksi data baru tanpa mengubah parameternya.
- **Pembelajaran Terawasi (*Supervised Learning*):** Data memiliki pasangan masukan–keluaran berlabel $(\mathbf{x}_i, y_i)$ untuk mempelajari fungsi prediksi.
- **Pembelajaran Tak Terawasi (*Unsupervised Learning*):** Data hanya berupa masukan $\mathbf{x}_i$ tanpa label; algoritma mencari pengelompokan (*clustering*) atau sumbu variasi utama.
- **Pembelajaran Penguatan (*Reinforcement Learning*):** Agen belajar memilih tindakan melalui interaksi berulang dengan lingkungan berdasarkan sinyal imbalan (*reward*).
- **Bias Induktif (*Inductive Bias*):** Asumsi awal yang membatasi ruang hipotesis agar model dapat mengambil kesimpulan dari data terbatas ke data baru.

## 4. Analogi yang Relevan

Bayangkan seorang siswa yang belajar menghadapi ujian matematika dari 20 soal latihan. Jika siswa hanya menghafal satu rumus terlalu sederhana untuk semua jenis soal, ia mengalami **underfitting (bias tinggi)**: nilainya rendah baik pada soal latihan maupun ujian sesungguhnya. Sebaliknya, jika ia menghafal persis kunci jawaban ke-20 soal latihan tanpa memahami konsepnya, ia mengalami **overfitting (varians tinggi)**: nilainya 100% pada soal latihan yang sama, tetapi anjlok saat menemui soal ujian baru dengan angka berbeda. **Generalisasi yang baik** tercapai saat siswa memahami prinsip dasar di balik latihan sehingga mampu menjawab soal baru dengan akurat.

## 5. Penjelasan Persamaan

1. **Risiko Empiris (*Empirical Risk*):**
   $$\hat{R}_n(h) = \frac{1}{n}\sum_{i=1}^{n}\ell\big(h(\mathbf{x}_i), y_i\big)$$
   Persamaan ini adalah rata-rata kerugian $\ell$ pada $n$ data latih. Jika memakai galat kuadrat (*squared error*), maka $\ell(\hat{y}_i, y_i) = (\hat{y}_i - y_i)^2$. Jika memakai kerugian 0–1 (*0–1 loss*) pada klasifikasi biner, nilainya 1 bila prediksi salah dan 0 bila benar.

2. **Dekomposisi Bias–Varians–Derau:**
   $$\mathbb{E}_{D,\varepsilon}\big[(y - \hat{f}_D(\mathbf{x}_0))^2\big] = \big(\mathbb{E}_D[\hat{f}_D(\mathbf{x}_0)] - f(\mathbf{x}_0)\big)^2 + \operatorname{Var}_D\big(\hat{f}_D(\mathbf{x}_0)\big) + \sigma^2$$
   Dengan asumsi $y = f(\mathbf{x}_0) + \varepsilon$ (derau aditif rata-rata nol, varians $\sigma^2$, independen dari data latih), galat kuadrat rata-rata harapan di titik $\mathbf{x}_0$ tepat terpecah menjadi tiga suku: kuadrat **bias** (seberapa jauh rata-rata prediksi dari nilai sejati $f$), **varians** (seberapa besar prediksi berubah-ubah jika data latih diganti), dan **galat tak tereduksi** ($\sigma^2$, batas bawah alami akibat derau pengamatan).

## 6. Contoh Perhitungan Langkah demi Langkah

### Contoh A: Risiko Empiris Galat Kuadrat
Diketahui nilai target sintetis $y = (2, 4, 6, 8)$ dan prediksi model $\hat{y} = (2.5, 3.5, 6.5, 7.5)$.
1. Hitung residual $r_i = \hat{y}_i - y_i$: $(+0.5, -0.5, +0.5, -0.5)$.
2. Kuadratkan setiap residual: $(0.25, 0.25, 0.25, 0.25)$.
3. Ambil rata-rata untuk $n = 4$:
   $$\hat{R}_4^{\text{sq}} = \frac{0.25 + 0.25 + 0.25 + 0.25}{4} = 0.25.$$

### Contoh B: Verifikasi Dekomposisi Bias–Varians
Pada titik tetap $\mathbf{x}_0$, nilai benar $f(\mathbf{x}_0) = 10$ dan varians derau $\sigma^2 = 0.25$. Misalkan empat himpunan data latih yang sama peluangnya menghasilkan prediksi $\hat{f} \in \{9, 10, 11, 12\}$.
1. Rata-rata prediksi: $\mu = (9 + 10 + 11 + 12)/4 = 10.5$.
2. Bias dan kuadrat bias: $\text{Bias} = 10.5 - 10 = 0.5$, sehingga $\text{Bias}^2 = 0.25$.
3. Varians prediksi: $\operatorname{Var} = \frac{(9-10.5)^2 + (10-10.5)^2 + (11-10.5)^2 + (12-10.5)^2}{4} = \frac{2.25 + 0.25 + 0.25 + 2.25}{4} = 1.25$.
4. Jumlah dekomposisi: $0.25 + 1.25 + 0.25 = 1.75$.
5. Pengecekan langsung MSE: $\frac{(9-10)^2 + (10-10)^2 + (11-10)^2 + (12-10)^2}{4} + 0.25 = 6/4 + 0.25 = 1.75$ (tepat sama).

## 7. Hubungan dengan Matematika dan Statistika

Pembelajaran mesin bertumpu langsung pada statistika (`statistics.modeling.correlation-regression`) dan desain algoritma (`computer-science.algorithms.algorithm-design`). Statistika menyediakan konsep ekspektasi, varians, sampel acak i.i.d., dan regresi; ilmu komputer menyediakan algoritma pencarian efisien dan analisis kompleksitas ruang/waktu untuk meminimalkan risiko empiris pada ruang hipotesis.

## 8. Kesalahan Pemahaman Umum

1. **Mengira kesalahan latih nol berarti model sempurna:** Model yang terlalu kompleks bisa memiliki $\hat{R}_{\text{train}} = 0$ namun gagal total pada data uji (*overfitting*).
2. **Menganggap ada satu algoritma terbaik untuk semua masalah:** Teorema *No Free Lunch* menunjukkan bahwa tanpa asumsi struktur data (bias induktif), tidak ada algoritma yang unggul secara universal di atas rata-rata seragam semua fungsi target.
3. **Mengira memperbesar sampel otomatis menghapus bias data:** Jika pengambilan sampel sejak awal timpang (*sampling bias*), memperbanyak data dari sumber bias yang sama tidak akan memperbaiki representasi populasi.

## 9. Latihan Konseptual

1. Jelaskan mengapa pengklasifikasi ambang 1D (*1D threshold stump*) tidak pernah bisa mencapai risiko empiris 0 pada data $x = (1, 2, 3)$ dengan label $y = (0, 1, 0)$. Termasuk jenis bias atau varians apakah kegagalan ini?
2. Mengapa penetapan *random seed* dan dokumentasi pembagian data latih–uji sangat penting dalam penelitian pembelajaran mesin yang reprodusibel?

## 10. Latihan Numerik

1. Diketahui target $y = (10, 12, 14, 16)$ dan prediksi $\hat{y} = (11, 11, 15, 17)$. Hitung risiko empiris galat kuadrat ($\hat{R}_4^{\text{sq}}$).
2. Pada suatu titik uji $\mathbf{x}_0$, nilai fungsi sejati adalah $f(\mathbf{x}_0) = 5$ dan varians derau tak tereduksi adalah $\sigma^2 = 0.5$. Empat penarikan data latih menghasilkan prediksi $\{4, 6, 8, 6\}$. Hitung rata-rata prediksi, bias, $\text{Bias}^2$, varians, dan total MSE harapan, lalu buktikan bahwa hasilnya sama dengan perhitungan MSE langsung.

## 11. Pembahasan dan Jawaban

- **Jawaban Konseptual 1:** Pengklasifikasi ambang 1D hanya membagi garis bilangan menjadi dua selang ($x < t$ dan $x \ge t$), sedangkan pola $(0, 1, 0)$ membutuhkan dua batas untuk mengapit $x = 2$. Ini adalah kegagalan akibat **bias restriksi tinggi** (*underfitting* / galat aproksimasi).
- **Jawaban Konseptual 2:** Tanpa *seed* tetap dan dokumentasi pembagian data, hasil eksperimen berubah-ubah antar eksekusi sehingga klaim peningkatan kinerja tidak dapat diverifikasi ulang oleh peneliti lain.
- **Jawaban Numerik 1:** Residualnya adalah $(+1, -1, +1, +1)$. Kuadrat setiap residual bernilai 1, sehingga $\hat{R}_4^{\text{sq}} = (1 + 1 + 1 + 1)/4 = 1.0$.
- **Jawaban Numerik 2:** Rata-rata prediksi $\mu = (4 + 6 + 8 + 6)/4 = 6$, sehingga $\text{Bias} = 6 - 5 = 1$ dan $\text{Bias}^2 = 1$. Varians prediksi adalah $\big((4-6)^2 + (6-6)^2 + (8-6)^2 + (6-6)^2\big)/4 = (4 + 0 + 4 + 0)/4 = 2$. Total MSE harapan $= 1 + 2 + 0.5 = 3.5$. Pengecekan langsung menghasilkan $\frac{(4-5)^2 + (6-5)^2 + (8-5)^2 + (6-5)^2}{4} + 0.5 = 12/4 + 0.5 = 3.5$ (cocok tepat).

## 12. Kesimpulan

Pembelajaran mesin mengubah data menjadi model prediktif melalui minimisasi risiko empiris di dalam ruang hipotesis yang terstruktur. Keberhasilan generalisasi menuntut keseimbangan antara bias dan varians, kesesuaian bias induktif dengan domain, reprodusibilitas komputasional, serta kesadaran terhadap batasan data dan etika penerapan.
