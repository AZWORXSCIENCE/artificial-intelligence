# Fungsi Kerugian (Loss Functions)

- **Concept ID:** `artificial-intelligence.fundamentals.loss-functions`
- **Versi:** `0.1.0` | **Tingkat:** Menengah (`intermediate`) | **Validasi:** `L0`

## 1. Tujuan Pembelajaran

1. Membedakan **kerugian titik (*loss*)**, **biaya empiris (*cost / objective*)**, dan **risiko populasi (*risk*)**.
2. Menghitung dan membandingkan MSE, MAE (termasuk subgradien di nol), *binary cross-entropy* (BCE), dan *categorical cross-entropy* (CCE).
3. Menerapkan formulasi stabil secara numerik (*log-sum-exp* dan identitas logit) untuk mencegah *overflow* dan galat domain logaritma.
4. Menganalisis dinamika konvergensi **penurunan gradien (*gradient descent*)** terhadap laju belajar $\eta$ serta peran regularisasi $L_1$ dan $L_2$.
5. Memahami mengapa meminimalkan kerugian latih tidak otomatis menjamin generalisasi yang baik.

## 2. Penjelasan Intuitif

Agar sebuah model dapat belajar, komputer membutuhkan ukuran numerik untuk menilai seberapa jauh prediksinya meleset dari target sebenarnya. Ukuran inilah yang disebut **fungsi kerugian (*loss function*)**. Pada regresi, kita lazim memakai galat kuadrat (MSE) atau galat mutlak (MAE); pada klasifikasi probabilistik, kita memakai **entropi silang (*cross-entropy*)** yang memberi penalti besar ketika model sangat yakin namun salah.

Setelah fungsi biaya dibentuk, **penurunan gradien (*gradient descent*)** memperbarui parameter berulang kali melawan arah gradien guna menuruni permukaan biaya—dengan kesadaran bahwa kerugian latih terendah belum tentu menghasilkan kinerja terbaik pada data baru.

## 3. Definisi Istilah Penting

- **Residual ($r_i$):** Selisih bertanda $r_i = \hat{y}_i - y_i$.
- **Loss vs. Cost vs. Risk:** *Loss* mengukur galat satu observasi; *cost* adalah rata-rata *loss* pada dataset (sering ditambah penalti regularisasi); *risk* adalah nilai harapan *loss* pada seluruh populasi tak terlihat.
- **Subgradien:** Pengganti turunan untuk fungsi konveks bersudut tajam (seperti $|r|$ di $r = 0$, dengan himpunan subgradien $[-1, 1]$).
- **Konveks vs. Non-Konveks:** Fungsi konveks berbentuk mangkuk tunggal sehingga setiap minimum lokal pasti minimum global; fungsi non-konveks memiliki banyak lembah lokal dan titik pelana (*saddle points*).
- **Regularisasi $L_1$ dan $L_2$:** Penalti $\lambda_1 \|\mathbf{w}\|_1$ (mendorong bobot tepat nol/sparsitas) dan $\lambda_2 \|\mathbf{w}\|_2^2$ (menyusutkan bobot secara halus untuk mengurangi varians). Suku bias lazimnya tidak dikenai penalti.

## 4. Analogi yang Relevan

Bayangkan seorang pendaki menuruni lembah berkabut di malam hari: kontur lembah adalah permukaan biaya, gradien adalah arah tanjakan paling curam di bawah kakinya sehingga ia melangkah berlawanan arah ($-\nabla J$), dan laju belajar $\eta$ adalah panjang langkahnya. Langkah terlalu kecil memperlambat penurunan, sedangkan langkah terlalu lebar membuatnya melompati dasar lembah hingga berosilasi atau menjauh (*diverge*).

## 5. Penjelasan Persamaan

1. **MSE dan MAE:**
   $$\mathcal{L}_{\text{MSE}} = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2, \qquad \mathcal{L}_{\text{MAE}} = \frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i - y_i|.$$
   MSE menguadratkan residual sehingga amat sensitif terhadap pencilan (*outlier*), sedangkan MAE tumbuh linear.

2. **BCE dan Identitas Logit Stabil (basis logaritma natural $\ln$):**
   $$\mathcal{L}_{\text{BCE}} = -\frac{1}{n}\sum_{i=1}^{n}\big[y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i)\big], \quad \ell_{\text{BCE}}(y, z) = \max(z, 0) - zy + \ln(1 + e^{-|z|}).$$
   Bentuk logit menghindari $\ln(0)$ dan mencegah *overflow* $e^{1000}$.

3. **Pembaruan Penurunan Gradien dan Regularisasi:**
   $$\theta^{(t+1)} = \theta^{(t)} - \eta \nabla J(\theta^{(t)}), \qquad J(\theta) = \hat{R}_n(\theta) + \lambda_1 \|\mathbf{w}\|_1 + \lambda_2 \|\mathbf{w}\|_2^2.$$

## 6. Contoh Perhitungan Langkah demi Langkah

### Contoh A: Kepekaan terhadap Pencilan (MSE vs. MAE)
Target $y = (0, 0, 0, 0)$ dan prediksi $\hat{y} = (0, 0, 0, 10)$ memiliki residual $(0, 0, 0, 10)$. Nilai $\text{MAE} = (0+0+0+10)/4 = 2.5$, sedangkan $\text{MSE} = (0+0+0+100)/4 = 25.0$ (10 kali lebih besar).

### Contoh B: Penurunan Gradien Kuadratik 1D
Fungsi $f(x) = \frac{1}{2}(2)(x - 3)^2 = (x - 3)^2$ memiliki kelengkungan $a = 2$, minimum $x^* = 3$, dan turunan $f'(x) = 2(x - 3)$. Dari $x_0 = 7$ dengan $\eta = 0.25$:
1. Faktor kontraksi: $1 - \eta a = 1 - 0.25(2) = 0.5$.
2. Langkah 1: $x_1 = 7 - 0.25 \times 2(7 - 3) = 5.0$.
3. Langkah 2: $x_2 = 5 - 0.25 \times 2(5 - 3) = 4.0$.
4. Langkah 3: $x_3 = 4 - 0.25 \times 2(4 - 3) = 3.5$, dengan kerugian akhir $f(3.5) = 0.25$.
Pada batas kritis $\eta = 2/a = 1.0$ dari $x_0 = 5$, faktor kontraksi $-1$ menghasilkan osilasi tetap $5 \to 1 \to 5$.

## 7. Hubungan dengan Matematika dan Statistika

Materi ini memperluas turunan kalkulus (`math.calculus.derivative-intro`) menjadi optimisasi iteratif dan subgradien. Dari statistika dan teori informasi, MSE berpadanan dengan kemungkinan maksimum galat Gaussian, MAE dengan galat Laplace, dan *cross-entropy* dengan divergensi Kullback–Leibler.

## 8. Kesalahan Pemahaman Umum

1. **Mengira kerugian latih minimum menjamin akurasi uji terbaik:** Model berkapasitas tinggi dapat mencapai kerugian latih mendekati nol namun mengalami *overfitting*.
2. **Memasukkan $\hat{p} = 0$ langsung ke $\ln(\hat{p})$:** $\ln(0)$ tak terdefinisi; gunakan formulasi berbasis logit (*log-sum-exp*) atau validasi domain ketat.
3. **Mengira penalti $L_1$ dan $L_2$ dikenakan pada suku bias:** Secara konvensi baku, regularisasi dikenakan pada bobot fitur $\mathbf{w}$, bukan pada intersep/bias.

## 9. Latihan Konseptual

1. Mengapa penalti $L_1$ cenderung menghasilkan bobot yang tepat nol dibandingkan penalti $L_2$?
2. Jelaskan mengapa trik *log-sum-exp* $\ln\sum_j e^{z_j} = m + \ln\sum_j e^{z_j - m}$ (dengan $m = \max_j z_j$) secara matematis eksak sekaligus aman dari *overflow*.

## 10. Latihan Numerik

1. Diberikan fungsi kuadratik konveks $f(x) = \frac{1}{2}(4)(x - 2)^2 = 2(x - 2)^2$ dengan titik awal $x_0 = 6$. Hitung posisi $x_1$ untuk $\eta = 0.25$, serta $x_1$ dan $x_2$ untuk $\eta = 0.6$. Jelaskan perbedaan perilakunya.
2. Hitung nilai *Binary Cross-Entropy* (dalam nat) untuk $y = (1, 0)$ dan prediksi probabilitas $\hat{p} = (0.8, 0.2)$.

## 11. Pembahasan dan Jawaban

- **Jawaban Konseptual 1:** Kontur kendala $L_1$ ($\|\mathbf{w}\|_1 \le t$) memiliki sudut tajam tepat pada sumbu koordinat dan subgradien konstan $\pm\lambda_1$ di dekat nol sehingga bobot kecil terdorong tepat menjadi 0; kontur $L_2$ mulus dengan gradien $2\lambda_2 w_j$ yang mengecil mendekati nol sehingga bobot menyusut tanpa tepat nol.
- **Jawaban Konseptual 2:** Mengeluarkan $e^m$ dari jumlah menghasilkan $\ln(e^m \sum e^{z_j - m}) = m + \ln\sum e^{z_j - m}$ (identitas eksak). Karena setiap $z_j - m \le 0$, maka $0 < e^{z_j - m} \le 1$, sehingga *overflow* eksponensial tidak dapat terjadi.
- **Jawaban Numerik 1:** Kelengkungan $a = 4$, batas stabilitas $\eta < 2/4 = 0.5$. Untuk $\eta = 0.25$, faktor kontraksi $1 - 0.25(4) = 0$ sehingga $x_1 = 2.0$ (konvergen tepat dalam 1 langkah). Untuk $\eta = 0.6 > 0.5$, faktor kontraksi $-1.4$ menyebabkan divergensi berosilasi: $x_1 = 2 + (-1.4)(4) = -3.60$ dan $x_2 = 2 + (-1.4)^2(4) = 9.84$.
- **Jawaban Numerik 2:** $\mathcal{L}_{\text{BCE}} = \frac{1}{2}[-(1)\ln(0.8) - (1-0)\ln(1-0.2)] = -\ln(0.8) \approx 0.2231$ nat.

## 12. Kesimpulan

Fungsi kerugian menerjemahkan sasaran pembelajaran ke dalam objektif optimisasi yang terukur. Pemilihan kerugian, regularisasi $L_1$/$L_2$, stabilitas numerik berbasis logit, dan pengendalian laju belajar merupakan fondasi matematis bagi pelatihan jaringan saraf dan model terawasi lainnya.
