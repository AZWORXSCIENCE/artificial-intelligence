# Pembelajaran Tak Terawasi (Unsupervised Learning)

- **Concept ID:** `artificial-intelligence.fundamentals.unsupervised-learning`
- **Versi:** `0.1.0` | **Tingkat:** Menengah (`intermediate`) | **Validasi:** `L0`

## 1. Tujuan Pembelajaran

1. Memahami representasi data tak berlabel, jarak Euclidean, ketakmiripan, dan standardisasi fitur (*z-score*).
2. Menjalankan algoritma pengelompokan **K-means (Lloyd)**, menghitung *Within-Cluster Sum of Squares* (WCSS), dan menjelaskan kepekaannya terhadap inisialisasi awal.
3. Menghitung **Principal Component Analysis (PCA)** dua dimensi dari matriks kovarians beserta rasio varians terjelaskan (*explained variance ratio*).
4. Mengenali kasus degenerasi (seri jarak, klaster kosong, data duplikat, varians nol, dan kovarians isotropik) serta memahami mengapa pola tak terawasi tidak otomatis merepresentasikan kategori dunia nyata.

## 2. Penjelasan Intuitif

Bayangkan Anda menerima ratusan sampel batu tanpa label nama. Tidak ada guru yang memberi tahu jenis setiap batu. Yang bisa Anda lakukan adalah mengukur sifat fisiknya (misalnya massa jenis dan kekerasan), lalu mengelompokkan batu-batu yang letaknya saling berdekatan (**klasterisasi / *clustering***), atau mencari satu sumbu gabungan yang paling banyak merangkum variasi seluruh batu tersebut (**reduksi dimensi / PCA**).

Karena tidak ada kunci jawaban, algoritma tak terawasi murni bekerja berdasarkan **geometri** ruang fitur. Jika Anda mengubah satuan ukur tanpa standardisasi, atau mengubah jumlah klaster $K$, hasil pengelompokannya ikut berubah.

## 3. Definisi Istilah Penting

- **Jarak Euclidean ($d_2$):** Panjang garis lurus antara dua vektor fitur $\mathbf{x}$ dan $\mathbf{z}$: $d_2(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_{j=1}^{d}(x_j - z_j)^2}$.
- **Standardisasi Fitur (*z-score*):** Mengubah setiap kolom fitur menjadi $(x_{ij} - \mu_j)/\sigma_j$ agar memiliki rata-rata 0 dan simpangan baku 1 (syarat $\sigma_j > 0$).
- **Sentroid Klaster ($\boldsymbol{\mu}_k$):** Titik rata-rata seluruh anggota klaster ke-$k$.
- **WCSS (*Within-Cluster Sum of Squares*):** Total jumlah kuadrat jarak setiap titik ke sentroid klasternya.
- **Komponen Utama (*Principal Component*):** Arah vektor satuan ortogonal pada data terpusat yang memaksimalkan varians proyeksi sekaligus meminimalkan galat kuadrat rekonstruksi.

## 4. Analogi yang Relevan

**K-means** ibarat menempatkan $K$ pos pemadam kebakaran di sebuah kota: setiap rumah dilayani pos terdekat, lalu setiap pos dipindahkan ke titik tengah rumah-rumah yang dilayaninya hingga pos berhenti berpindah; penempatan awal yang buruk dapat menjebak konfigurasi di lokasi yang kurang optimal. **PCA** ibarat memilih sudut pemotretan terbaik untuk sekumpulan titik sehingga proyeksinya tampak paling terbentang dan paling sedikit kehilangan bentuk aslinya.

## 5. Penjelasan Persamaan

1. **Objektif K-Means (WCSS):**
   $$J(\{C_k\}, \{\boldsymbol{\mu}_k\}) = \sum_{k=1}^{K}\sum_{\mathbf{x}_i \in C_k}\|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2.$$
   Algoritma Lloyd menurunkan (atau mempertahankan) nilai $J$ pada setiap iterasi penugasan klaster dan pembaruan sentroid, tetapi tidak menjamin mencapai nilai minimum global.

2. **Persamaan Eigen PCA 2D dan Rasio Varians Terjelaskan:**
   $$\mathbf{S}\mathbf{u}_k = \lambda_k \mathbf{u}_k, \qquad \text{EVR}_k = \frac{\lambda_k}{\lambda_1 + \lambda_2}.$$
   Nilai eigen $\lambda_1 \ge \lambda_2 \ge 0$ mengukur besar varians data sepanjang arah satuan $\mathbf{u}_1$ dan $\mathbf{u}_2$.

## 6. Contoh Perhitungan Langkah demi Langkah

### Contoh A: Kepekaan Inisialisasi K-Means
Tinjau empat titik persegi panjang $(0,0), (0,2), (6,0), (6,2)$ dengan $K = 2$. Dengan **inisialisasi baik** $\boldsymbol{\mu}_0 = (0,0)$ dan $\boldsymbol{\mu}_1 = (6,0)$, klaster 0 menerima $(0,0)$ dan $(0,2)$ (sentroid baru $(0,1)$), sedangkan klaster 1 menerima $(6,0)$ dan $(6,2)$ (sentroid baru $(6,1)$); algoritma konvergen di iterasi ke-2 dengan $\text{WCSS} = 1^2 + 1^2 + 1^2 + 1^2 = 4.0$. Sebaliknya, dengan **inisialisasi buruk** $\boldsymbol{\mu}_0 = (3,0)$ dan $\boldsymbol{\mu}_1 = (3,2)$, klaster 0 menerima $(0,0)$ dan $(6,0)$ (sentroid tetap $(3,0)$) dan klaster 1 menerima $(0,2)$ dan $(6,2)$ (sentroid tetap $(3,2)$); algoritma langsung berhenti di minimum lokal dengan $\text{WCSS} = 3^2 + 3^2 + 3^2 + 3^2 = 36.0$ (9 kali lebih buruk).

### Contoh B: PCA 2D Eksak
Empat titik berpusat di asal: $(-2,-1), (-1,-2), (1,2), (2,1)$ dengan $\text{ddof} = 1$ (pembagi $n - 1 = 3$).
1. Matriks kovarians: $S_{11} = (4+1+1+4)/3 = 10/3$, $S_{22} = 10/3$, $S_{12} = (2+2+2+2)/3 = 8/3$.
2. Nilai eigen: $\lambda_1 = (10 + 8)/3 = 6$ dan $\lambda_2 = (10 - 8)/3 = 2/3$.
3. Vektor eigen satuan: $\mathbf{u}_1 = \frac{1}{\sqrt{2}}(1, 1)^{\top}$ dan $\mathbf{u}_2 = \frac{1}{\sqrt{2}}(1, -1)^{\top}$.
4. Rasio varians terjelaskan: $\text{EVR}_1 = \frac{6}{20/3} = 0.9$ (90%) dan $\text{EVR}_2 = 0.1$ (10%).
5. MSE rekonstruksi 1D: $\frac{n-1}{n}\lambda_2 = \frac{3}{4}\cdot\frac{2}{3} = 0.5$.

## 7. Hubungan dengan Matematika dan Statistika

Materi ini memadukan geometri vektor 2D (`math.geometry.vectors-2d`: jarak, norma, hasil kali titik, proyeksi ortogonal) dengan statistika deskriptif (`statistics.descriptive.summary`: rata-rata, varians, kovarians). PCA menghubungkan aljabar linear (nilai eigen dan vektor eigen) langsung dengan ringkasan varians statistika.

## 8. Kesalahan Pemahaman Umum

1. **Mengira klaster K-means selalu mencerminkan kategori alami:** Algoritma tetap membelah data acak seragam menjadi $K$ kelompok.
2. **Mengira PCA selalu menghapus derau:** Jika derau memiliki varians terbesar (misalnya karena skala satuan besar), PCA justru akan menjadikan derau itu sebagai komponen utama pertama.
3. **Mengira tanda vektor eigen bersifat unik:** Jika $\mathbf{u}_1$ adalah vektor eigen satuan, maka $-\mathbf{u}_1$ juga sah dengan nilai eigen identik.

## 9. Latihan Konseptual

1. Apa yang terjadi pada perhitungan sentroid K-means jika suatu sentroid awal diletakkan sangat jauh sehingga tidak mendapat satu pun titik data (*empty cluster*)? Sebutkan dua kebijakan penanganannya.
2. Mengapa PCA pada empat titik simetris $(1,0), (-1,0), (0,1), (0,-1)$ menghasilkan arah komponen utama yang tidak unik?

## 10. Latihan Numerik

1. Hitung nilai WCSS untuk empat titik $(0,0), (2,0), (10,0), (12,0)$ yang dipetakan ke dua sentroid $\boldsymbol{\mu}_0 = (1,0)$ dan $\boldsymbol{\mu}_1 = (11,0)$.
2. Hitung matriks kovarians ($\text{ddof}=1$), nilai eigen $(\lambda_1, \lambda_2)$, rasio varians terjelaskan, dan MSE rekonstruksi 1D untuk empat titik kolinear $(-3,-3), (-1,-1), (1,1), (3,3)$.

## 11. Pembahasan dan Jawaban

- **Jawaban Konseptual 1:** Rata-rata himpunan kosong ($0/0$) tidak terdefinisi. Implementasi deterministik harus secara eksplisit memilih kebijakan: memunculkan galat (*error*) atau mempertahankan posisi sentroid lama (*keep*) sambil menandai kejadian klaster kosong.
- **Jawaban Konseptual 2:** Matriks kovariansnya berbentuk kelipatan matriks identitas ($\mathbf{S} = c\mathbf{I}_2$) sehingga $\lambda_1 = \lambda_2$ (isotropik). Setiap pasangan sumbu ortogonal di bidang 2D memiliki varians proyeksi sama besar.
- **Jawaban Numerik 1:** Jarak kuadrat ke sentroid terdekat untuk keempat titik adalah 1, 1, 1, dan 1, sehingga $\text{WCSS} = 1 + 1 + 1 + 1 = 4.0$.
- **Jawaban Numerik 2:** Rata-ratanya $(0,0)$, jumlah kuadrat masing-masing koordinat dan jumlah hasil kalinya sama-sama 20. Dengan pembagi $n - 1 = 3$, $\mathbf{S} = \frac{1}{3}\begin{pmatrix} 20 & 20 \\ 20 & 20 \end{pmatrix}$, menghasilkan $\lambda_1 = 40/3$, $\lambda_2 = 0$, $\text{EVR} = (1.0, 0.0)$, dan MSE rekonstruksi 1D = 0.0 karena semua titik berada tepat pada garis $y = x$.

## 12. Kesimpulan

Pembelajaran tak terawasi menemukan struktur geometris pada data tak berlabel melalui pengelompokan (K-means) dan proyeksi linier bervarians maksimum (PCA). Pemahaman terhadap skala fitur, sensitivitas inisialisasi, kasus degenerasi, dan batasan interpretasi sangat penting agar pola matematis tidak disalahartikan sebagai kebenaran domain.
