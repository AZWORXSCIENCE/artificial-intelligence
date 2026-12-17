# Jaringan Saraf Tiruan (Neural Networks)

- **Concept ID:** `artificial-intelligence.fundamentals.neural-networks`
- **Versi:** `0.1.0` | **Tingkat:** Menengah (`intermediate`) | **Validasi:** `L0`

## 1. Tujuan Pembelajaran

1. Memahami struktur matematis neuron tiruan, perceptron ambang tunggal, dan *Multilayer Perceptron* (MLP) dengan lapisan masukan, tersembunyi, dan keluaran.
2. Membandingkan fungsi aktivasi *identity*, *sigmoid*, *tanh*, dan *ReLU* beserta turunannya.
3. Melakukan perhitungan **propagasi maju (*forward propagation*)**, **propagasi balik (*backpropagation*)** melalui aturan rantai, dan pembaruan parameter pada jaringan kecil 2–2–1.
4. Menjelaskan fenomena gradien menghilang/meledak (*vanishing/exploding gradients*), batas makna aproksimasi universal, serta perbedaan penting antara neuron tiruan dan neuron biologis.

## 2. Penjelasan Intuitif

Satu neuron linear (perceptron) hanya bisa menggambar satu garis lurus untuk memisahkan dua kelas. Jika pola data memerlukan batas non-linear seperti fungsi logika **XOR**, satu garis lurus mustahil memisahkannya.

**Jaringan saraf tiruan berlapis (*Multilayer Perceptron*)** mengatasi batas ini dengan menyusun neuron ke dalam **lapisan tersembunyi (*hidden layer*)** yang memakai **fungsi aktivasi nonlinear**. Lapisan tersembunyi mengubah koordinat masukan menjadi representasi baru sehingga lapisan keluaran dapat memisahkannya secara linear. Untuk melatih seluruh bobot secara bersamaan, kita menggunakan **propagasi balik (*backpropagation*)**, yakni penerapan efisien aturan rantai kalkulus dari kerugian mundur ke setiap bobot.

## 3. Definisi Istilah Penting

- **Neuron Tiruan:** Unit komputasi yang menghitung jumlah berbobot $z = \mathbf{w}^{\top}\mathbf{x} + b$ lalu menerapkan aktivasi $a = \phi(z)$.
- **Perceptron:** Pengklasifikasi ambang linear biner $\hat{y} = \mathbb{I}(\mathbf{w}^{\top}\mathbf{x} + b \ge 0)$.
- **Lapisan Masukan, Tersembunyi, dan Keluaran:** Masukan menerima vektor fitur $\mathbf{x}$; lapisan tersembunyi membentuk fitur perantara nonlinear $\mathbf{a}^{(1)}$; lapisan keluaran menghasilkan prediksi akhir $\hat{y}$.
- **Fungsi Aktivasi:** Pemetaan nonlinear seperti sigmoid $\sigma(z)$, $\tanh(z)$, atau $\operatorname{ReLU}(z) = \max(0, z)$. Tanpa aktivasi nonlinear, tumpukan lapisan linear setara dengan satu lapisan linear saja.
- **Graf Komputasi & Propagasi Balik:** Graf berarah tak bersiklus yang mencatat urutan operasi maju sehingga turunan parsial kerugian terhadap setiap bobot dan bias dihitung terbalik dari keluaran.
- **Gradien Menghilang / Meledak:** Mengecilnya atau membesarnya gradien secara eksponensial akibat perkalian berulang turunan dan bobot lintas banyak lapisan.

## 4. Analogi yang Relevan

Bayangkan lini produksi berantai di pabrik: setiap pekerja di lapisan tersembunyi merakit sub-komponen dari bahan mentah masukan, lalu pekerja akhir menyusun produk jadi. Jika produk jadi meleset dari spesifikasi (kerugian $\ell$), umpan balik kesalahan dikirim mundur (**propagasi balik**) sebanding dengan kontribusi tiap pekerja terhadap kesalahan akhir (**aturan rantai**) agar tiap pekerja menyetel ulang parameternya.

## 5. Penjelasan Persamaan

1. **Propagasi Maju MLP 2–2–1:**
   $$\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}, \qquad \mathbf{a}^{(1)} = \phi(\mathbf{z}^{(1)}), \qquad \hat{y} = \psi(\mathbf{w}^{(2)\top}\mathbf{a}^{(1)} + b^{(2)}).$$
2. **Propagasi Balik untuk $\ell = \frac{1}{2}(\hat{y} - y)^2$:**
   $$\delta^{(2)} = (\hat{y} - y)\psi'(z^{(2)}), \qquad \boldsymbol{\delta}^{(1)} = (\delta^{(2)}\mathbf{w}^{(2)}) \odot \phi'(\mathbf{z}^{(1)}).$$
   Dari sinyal galat $\delta$, gradien bobot langsung diperoleh sebagai $\nabla_{\mathbf{w}^{(2)}}\ell = \delta^{(2)}\mathbf{a}^{(1)}$ dan $\nabla_{\mathbf{W}^{(1)}}\ell = \boldsymbol{\delta}^{(1)}\mathbf{x}^{\top}$.

## 6. Contoh Perhitungan Langkah demi Langkah

Tinjau MLP 2–2–1 dengan masukan $\mathbf{x} = (1, 2)^{\top}$, target $y = 5$, aktivasi tersembunyi ReLU, keluaran *identity*, dan $\eta = 0.025$:
$$\mathbf{W}^{(1)} = \begin{pmatrix} 1 & 0 \\ -1 & 1 \end{pmatrix}, \quad \mathbf{b}^{(1)} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}, \quad \mathbf{w}^{(2)} = \begin{pmatrix} 2 \\ 1 \end{pmatrix}, \quad b^{(2)} = 0.$$
1. **Maju:** $z^{(1)}_1 = 1(1) + 0(2) = 1$, $z^{(1)}_2 = -1(1) + 1(2) = 1$. Keduanya $> 0$, maka $\mathbf{a}^{(1)} = (1, 1)^{\top}$, $\hat{y} = 2(1) + 1(1) = 3$, dan kerugian $\ell = \frac{1}{2}(3 - 5)^2 = 2.0$.
2. **Balik:** $\delta^{(2)} = (3 - 5)(1) = -2$, sehingga $\nabla_{\mathbf{w}^{(2)}}\ell = (-2, -2)^{\top}$ dan $\partial \ell/\partial b^{(2)} = -2$. Karena turunan ReLU di $1 > 0$ bernilai 1, $\boldsymbol{\delta}^{(1)} = (-4, -2)^{\top}$, $\nabla_{\mathbf{W}^{(1)}}\ell = \begin{pmatrix} -4 & -8 \\ -2 & -4 \end{pmatrix}$, dan $\nabla_{\mathbf{b}^{(1)}}\ell = (-4, -2)^{\top}$.
3. **Pembaruan ($\eta = 0.025$):** $\mathbf{W}^{(1)}_{\text{baru}} = \begin{pmatrix} 1.1 & 0.2 \\ -0.95 & 1.1 \end{pmatrix}$, $\mathbf{b}^{(1)}_{\text{baru}} = (0.1, 0.05)^{\top}$, $\mathbf{w}^{(2)}_{\text{baru}} = (2.05, 1.05)^{\top}$, $b^{(2)}_{\text{baru}} = 0.05$.
4. **Cek maju pasca-pembaruan:** $\mathbf{z}^{(1)}_{\text{baru}} = (1.6, 1.3)^{\top} \implies \hat{y}_{\text{baru}} = 4.695$ dan kerugian turun tajam dari 2.0 menjadi $\frac{1}{2}(4.695 - 5)^2 = 0.0465125$.

## 7. Hubungan dengan Matematika dan Statistika

Setiap lapisan memanfaatkan perkalian vektor/matriks (`math.geometry.vectors-2d`), aturan rantai kalkulus (`math.calculus.derivative-intro`), serta fungsi kerugian dan regularisasi $L_2$ (`loss-functions`). Pengecekan gradien dengan beda hingga pusat (*finite difference*) menjadi cara numerik independen untuk menguji kebenaran implementasi propagasi balik.

## 8. Kesalahan Pemahaman Umum

1. **Menganggap jaringan saraf tiruan bekerja persis seperti otak manusia:** Neuron biologis bekerja dalam waktu kontinu dengan lonjakan listrik (*spikes*), integrasi dendrit nonlinear, dan plastisitas lokal, bukan lintasan maju–balik sinkron dengan transport bobot simetris.
2. **Mengira teorema aproksimasi universal menjamin pelatihan selalu berhasil:** Teorema Cybenko/Hornik hanya membuktikan *keberadaan* bobot, bukan bahwa penurunan gradien pasti menemukannya atau bahwa model akan tergeneralisasi dari data terbatas.
3. **Mengira aktivasi linear berlapis menambah daya ekspresi:** Komposisi dua fungsi linear tetap fungsi linear.

## 9. Latihan Konseptual

1. Mengapa jaringan sigmoid yang sangat dalam dengan bobot bernilai 1 rentan mengalami *vanishing gradients*? Hitung batas atas perkalian turunan untuk kedalaman 6 lapisan (5 kali perkalian).
2. Apa yang dimaksud dengan fenomena *dying ReLU*, dan mengapa gradien bobot lapisan tersembunyi menjadi tepat nol ketika hal itu terjadi?

## 10. Latihan Numerik

1. Sebuah neuron ReLU tunggal menerima $\mathbf{x} = (2, -1)^{\top}$ dengan bobot $\mathbf{w} = (3, 4)^{\top}$, bias $b = -1$, dan target $y = 3$ di bawah kerugian $\ell = \frac{1}{2}(\hat{y} - y)^2$. Hitung $z$, $\hat{y} = \operatorname{ReLU}(z)$, $\ell$, serta gradien $\nabla_{\mathbf{w}}\ell$ dan $\partial \ell/\partial b$.
2. Hitung nilai eksak $\sigma(\ln 3)$ dan turunannya $\sigma'(\ln 3)$.

## 11. Pembahasan dan Jawaban

- **Jawaban Konseptual 1:** Nilai maksimum turunan sigmoid adalah $\sigma'(0) = 0.25$. Melewati 5 transisi lapisan (kedalaman 6), faktor pengali gradien paling besar $(0.25)^5 = 1/1024 \approx 0.0009766$, sehingga sinyal pembaruan di lapisan awal hampir hilang.
- **Jawaban Konseptual 2:** Jika pra-aktivasi $z < 0$, maka $\operatorname{ReLU}(z) = 0$ dan turunannya 0. Dalam aturan rantai, faktor 0 mematikan seluruh gradien yang melewati unit tersebut sehingga bobotnya berhenti diperbarui.
- **Jawaban Numerik 1:** $z = 3(2) + 4(-1) - 1 = 1 > 0 \implies \hat{y} = 1$, $\ell = \frac{1}{2}(1 - 3)^2 = 2$. Karena $z > 0$, $\operatorname{ReLU}'(1) = 1$, maka $\delta = \hat{y} - y = -2$, sehingga $\nabla_{\mathbf{w}}\ell = (-2)(2, -1)^{\top} = (-4, 2)^{\top}$ dan $\partial \ell/\partial b = -2$.
- **Jawaban Numerik 2:** $e^{-\ln 3} = 1/3$, maka $\sigma(\ln 3) = \frac{1}{1 + 1/3} = 3/4 = 0.75$, dan $\sigma'(\ln 3) = 0.75 \times 0.25 = 3/16 = 0.1875$.

## 12. Kesimpulan

Jaringan saraf tiruan memperluas model linear melalui komposisi lapisan tersembunyi nonlinear yang dilatih dengan propagasi balik berbasis aturan rantai. Keberhasilan pemodelannya bergantung pada pilihan aktivasi, laju belajar, regularisasi, dan pemahaman kritis terhadap keterbatasan optimisasi maupun analogi biologis.
