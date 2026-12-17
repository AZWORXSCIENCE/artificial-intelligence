# Evaluasi Model (Model Evaluation)

- **Concept ID:** `artificial-intelligence.fundamentals.model-evaluation`
- **Versi:** `0.1.0` | **Tingkat:** Menengah (`intermediate`) | **Validasi:** `L0`

## 1. Tujuan Pembelajaran

1. Merancang pembagian data latih, validasi, dan uji secara bersih tanpa **kebocoran data (*data leakage*)** menggunakan *holdout* dan *K-fold cross-validation*.
2. Menghitung matriks kebingungan (*confusion matrix*), akurasi, presisi, *recall*, spesifisitas, skor $F_1$, serta kurva ROC dan AUC yang menangani skor seri (*ties*).
3. Menghitung metrik regresi (MAE, MSE, RMSE, $R^2$) termasuk kasus $R^2$ negatif dan target konstan.
4. Mengukur **kalibrasi probabilitas** melalui *Brier score* dan *Expected Calibration Error* (ECE), serta menghitung ketidakpastian sampel kecil dan perbandingan *baseline*.

## 2. Penjelasan Intuitif

Melatih model tanpa evaluasi independen seperti menilai kemampuan siswa menggunakan soal yang persis sama dengan soal yang baru saja dihafalkannya. **Evaluasi model** menyediakan prosedur uji yang adil dan ukuran kinerja yang tepat untuk menjawab dua pertanyaan ilmiah utama: seberapa baik model bekerja pada data baru, dan seberapa besar keyakinan kita terhadap angka evaluasi tersebut.

Tidak ada satu metrik pun yang selalu cocok. Akurasi tinggi bisa menipu pada data tak seimbang, AUC tinggi belum tentu berarti probabilitasnya terkalibrasi, dan sampel uji yang kecil menyebabkan rentang ketidakpastian yang lebar.

## 3. Definisi Istilah Penting

- **Data Latih / Validasi / Uji:** Data latih untuk mengestimasi parameter; validasi untuk memilih hiperparameter/model; uji disimpan terpisah penuh untuk estimasi akhir generalisasi.
- **Validasi Silang $K$-Lipatan (*K-Fold Cross-Validation*):** Membagi data menjadi $K$ bagian saling lepas; tiap bagian bergantian menjadi data validasi sementara $K-1$ bagian sisanya menjadi data latih.
- **Kebocoran Data (*Data Leakage*):** Masuknya informasi dari data uji ke dalam proses pelatihan atau prapemrosesan (misalnya menghitung rata-rata standardisasi memakai seluruh data sebelum dibagi), menghasilkan skor evaluasi yang semu dan terlalu optimistis.
- **Matriks Kebingungan:** Tabel cacah $TP$ (positif benar), $FP$ (positif palsu), $TN$ (negatif benar), dan $FN$ (negatif palsu).
- **Kurva ROC dan AUC:** Grafik *True Positive Rate* terhadap *False Positive Rate* di semua ambang skor; AUC adalah luas di bawah kurva ROC (peluang pasangan positif–negatif terurut benar, dengan kredit 0.5 untuk skor seri).
- **Kalibrasi Probabilitas:** Kesesuaian antara probabilitas prediksi dan frekuensi kejadian sebenarnya (diukur dengan *Brier score* dan ECE).

## 4. Analogi yang Relevan

**Kebocoran data** ibarat panitia ujian yang tidak sengaja membocorkan lembar soal ke kelas bimbingan sebelum ujian berlangsung: nilainya melambung, tetapi tidak mencerminkan kemampuan sebenarnya. **Kalibrasi** ibarat prakiraan cuaca: jika peramal menyatakan peluang hujan 80% pada 100 hari, hujan semestinya benar-benar turun sekitar 80 hari—bukan 40 hari atau 100 hari.

## 5. Penjelasan Persamaan

1. **Presisi, *Recall*, dan Skor $F_1$:**
   $$\text{Presisi} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Presisi} \cdot \text{Recall}}{\text{Presisi} + \text{Recall}}.$$
   Bila penyebutnya nol, metrik secara matematis **tak terdefinisi** (`None`)—jangan diganti angka sembarang tanpa dokumentasi eksplisit.

2. **Koefisien Determinasi ($R^2$) dan *Expected Calibration Error* (ECE):**
   $$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}, \qquad \text{ECE} = \sum_{m=1}^{M}\frac{|B_m|}{n}\big|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\big|.$$

3. **Galat Baku Binomial Akurasi Uji:**
   $$\text{SE} = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n_{\text{test}}}}.$$

## 6. Contoh Perhitungan Langkah demi Langkah

### Contoh A: Matriks Kebingungan dan Jebakan Ketidakseimbangan Kelas
Pada sampel seimbang ($N = 10$) dengan $TP = 3, FP = 1, TN = 4, FN = 2$, diperoleh Akurasi $= (3 + 4)/10 = 0.7$, Presisi $= 3/4 = 0.75$, *Recall* $= 3/5 = 0.6$, Spesifisitas $= 4/5 = 0.8$, dan $F_1 = (2 \times 0.75 \times 0.6)/(0.75 + 0.6) = 2/3 \approx 0.6667$. Sebaliknya, pada data tak seimbang (9 negatif, 1 positif) di mana model selalu menebak 0 ($TP=0, FP=0, TN=9, FN=1$), Akurasi mencapai 90% dan Spesifisitas 100%, tetapi *Recall* = 0, sedangkan Presisi ($0/0$) dan $F_1$ **tak terdefinisi**.

### Contoh B: ROC-AUC dengan Skor Seri
Label $y = [1, 1, 0, 0]$, skor $s = [0.9, 0.5, 0.5, 0.1]$. Keempat pasangan (positif, negatif) memberi kredit: $(0.9, 0.5) \to 1$, $(0.9, 0.1) \to 1$, $(0.5, 0.5) \to 0.5$ (seri), dan $(0.5, 0.1) \to 1$, sehingga $\text{AUC} = 3.5/4 = 0.875$.

### Contoh C: Kalibrasi Sempurna
Lima sampel dengan prediksi 0.8 (4 positif, frekuensi 0.8) dan lima sampel dengan prediksi 0.2 (1 positif, frekuensi 0.2) memiliki selisih $|\operatorname{acc} - \operatorname{conf}| = 0$ di setiap keranjang, sehingga $\text{ECE} = 0.0$ dan *Brier score* $= (8 \times 0.04 + 2 \times 0.64)/10 = 0.16$.

## 7. Hubungan dengan Matematika dan Statistika

Evaluasi model menggabungkan pembelajaran terawasi (`supervised-learning`), fungsi kerugian (`loss-functions`), dan distribusi peluang (`statistics.probability.distributions`, khususnya sebaran Binomial untuk varians akurasi uji).

## 8. Kesalahan Pemahaman Umum

1. **Mengira $R^2$ tidak bisa bernilai negatif:** Jika model pada data uji lebih buruk daripada sekadar menebak rata-rata $\bar{y}$, maka $\text{SSE} > \text{SST}$ sehingga $R^2 < 0$.
2. **Menyimpulkan keandalan tinggi dari sampel uji 10 data:** Akurasi 8/10 (80%) memiliki galat baku $\sqrt{0.8 \times 0.2 / 10} \approx 12.65\%$, sehingga interval kepercayaan 95%-nya sangat lebar (sekitar 55.2%–100%).
3. **Mengira AUC 0.9 berarti probabilitas prediksi sudah terkalibrasi:** Mengalikan semua skor positif dengan 0.5 tidak mengubah urutan maupun AUC, tetapi merusak kalibrasi.

## 9. Latihan Konseptual

1. Mengapa melakukan standardisasi fitur (*z-score*) pada keseluruhan dataset **sebelum** membagi data latih dan data uji termasuk kebocoran data?
2. Kapan target regresi membuat $R^2$ tidak terdefinisi, dan bagaimana seharusnya kode ilmiah menanganinya?

## 10. Latihan Numerik

1. Sebuah pengklasifikasi biner pada $N = 20$ data uji menghasilkan $TP = 6, FP = 2, TN = 10, FN = 2$. Hitung akurasi, presisi, *recall*, spesifisitas, dan skor $F_1$.
2. Hitung MAE, MSE, RMSE, dan $R^2$ untuk target $y = [1, 2, 3]$ dan prediksi konstan yang buruk $\hat{y} = [5, 5, 5]$.

## 11. Pembahasan dan Jawaban

- **Jawaban Konseptual 1:** Karena rata-rata dan simpangan baku prapemrosesan sudah menyerap informasi distribusi data uji ke dalam proses pelatihan; parameter penskalaan harus selalu diestimasi *hanya* dari lipatan latih, lalu diterapkan ke data uji.
- **Jawaban Konseptual 2:** Ketika seluruh nilai target $y_i$ konstan ($y_i = \bar{y}$), maka $\text{SST} = \sum(y_i - \bar{y})^2 = 0$, sehingga $R^2 = 1 - \text{SSE}/0$ tidak terdefinisi. Kode harus mengembalikan `None` (tanda tak terdefinisi eksplisit), bukan nilai angka rekaan.
- **Jawaban Numerik 1:** Akurasi $= (6 + 10)/20 = 0.8$; Presisi $= 6/8 = 0.75$; *Recall* $= 6/8 = 0.75$; Spesifisitas $= 10/12 = 5/6 \approx 0.8333$; dan $F_1 = (2 \times 0.75 \times 0.75)/(0.75 + 0.75) = 0.75$.
- **Jawaban Numerik 2:** Galat mutlak $(4, 3, 2)$ memberi $\text{MAE} = 9/3 = 3.0$; kuadrat galat $(16, 9, 4)$ memberi $\text{SSE} = 29$, $\text{MSE} = 29/3 \approx 9.6667$, dan $\text{RMSE} = \sqrt{29/3} \approx 3.1091$; karena $\bar{y} = 2$ dan $\text{SST} = 2$, maka $R^2 = 1 - 29/2 = -13.5$ (jauh lebih buruk daripada *baseline* rata-rata).

## 12. Kesimpulan

Evaluasi model yang sahih menuntut pemisahan data bebas kebocoran, metrik yang selaras dengan ketidakseimbangan kelas dan kebutuhan kalibrasi, kejujuran terhadap kasus tak terdefinisi dan ketidakpastian sampel kecil, serta perbandingan eksplisit terhadap *baseline* sederhana.
