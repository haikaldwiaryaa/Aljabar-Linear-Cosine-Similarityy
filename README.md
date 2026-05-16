# Program Cosine Similarity Berbasis Vector Space Model (VSM)

Program ini mengimplementasikan sistem pencarian informasi atau dokumen yang relevan terhadap suatu kueri menggunakan pendekatan Vector Space Model (VSM). Kedekatan antara dokumen dengan kueri dievaluasi menggunakan metrik **Cosine Similarity**.

## Cara Menjalankan Program

1. **Instalasi Dependencies (Jika Diperlukan)**:
   Program ini memerlukan pustaka `nltk` untuk pemrosesan bahasa alami (tokenisasi teks, stemming, dan stopword removal).
   Secara default, jika Anda belum memilikinya, program akan mencoba menginstalnya melalui file `requirements.txt`. Namun, Anda juga dapat menginstalnya secara manual di terminal/command prompt:

   ```bash
   pip install nltk
   ```

2. **Eksekusi Program**:
   Buka terminal, arahkan ke direktori program ini berada, dan jalankan perintah di bawah ini dengan memberikan argumen file yang memuat daftar nama dokumen (contoh: `base.txt`):
   ```bash
   python vsm.py base.txt
   ```
   **Catatan:**
   - Pastikan Anda telah memiliki file `base.txt` yang berisi baris-baris nama file dokumen yang akan dijadikan basis pengetahuan (contoh: `doc1.txt`, `doc2.txt`).
   - Sediakan file kueri dengan penamaan `query1.txt`, `query2.txt`, dan seterusnya di dalam folder yang sama. Program akan mendeteksi file kueri tersebut secara berurutan.

## Penjelasan Singkat Algoritma

Program ini bekerja berdasarkan algoritma **Vector Space Model (VSM)** dengan pembobotan **TF-IDF** dan pengukuran jarak menggunakan **Cosine Similarity**. Berikut langkah-langkah utamanya:

1. **Pra-pemrosesan Teks (Preprocessing)**:
   - **Case Folding:** Menyeragamkan seluruh huruf di dalam dokumen maupun kueri menjadi huruf kecil (lowercase).
   - **Tokenizing & Filtering:** Memecah teks menjadi token-token kata tunggal, serta hanya mempertahankan karakter alfanumerik.
   - **Stopword Removal:** Membuang kata-kata hubung atau kata umum yang tidak bermakna spesifik (seperti "the", "is", "of") memanfaatkan _corpus_ bahasa Inggris bawaan `nltk`.
   - **Stemming:** Mengembalikan bentuk kata yang memiliki imbuhan ke bentuk dasarnya (contoh: "running" menjadi "run") menggunakan algoritma _Porter Stemmer_.

2. **Perhitungan Bobot (TF-IDF)**:
   - **Term Frequency (TF):** Menghitung frekuensi kemunculan sebuah kata di dalam dokumen dan menskalakannya secara logaritmik dengan rumus: $TF = 1 + \log_{10}(frekuensi)$.
   - **Inverse Document Frequency (IDF):** Menghitung signifikansi sebuah kata lintas dokumen dengan rumus: $IDF = \log_{10}(N / DF)$, di mana $N$ adalah total jumlah dokumen dan $DF$ adalah banyaknya dokumen yang memuat kata tersebut.
   - Bobot akhir setiap kata di dalam suatu dokumen maupun kueri adalah hasil kali: $Bobot = TF \times IDF$.

3. **Perhitungan Cosine Similarity**:
   - Dokumen dan kueri direpresentasikan ke dalam bentuk _vektor_ berdasarkan bobot TF-IDF.
   - Program menghitung **Dot Product** antara vektor dokumen dengan vektor kueri.
   - Cosine similarity didapatkan dengan membagi nilai _dot product_ tersebut dengan perkalian magnitudo (panjang vektor Euclidean) kueri dan dokumen.
   - Nilai kemiripan ini (berkisar antara 0 sampai 1) digunakan untuk merangking dokumen. Dokumen yang dianggap relevan adalah dokumen yang memiliki skor minimal di atas ambang batas tertentu (`> 0.001`).

## Contoh Hasil Keluaran Program

Setelah program sukses dijalankan, ia akan otomatis membuat _inverted index_ ke file `index.txt`, hasil pembobotan TF-IDF ke `weights.txt`, dan hasil pencarian kueri ke dalam file berekstensi `response[X].txt` sesuai jumlah kueri Anda.

**Keluaran pada Console Terminal:**

```text
Selesai memproses: query1.txt -> response1.txt
Selesai memproses: query2.txt -> response2.txt
Selesai memproses: query3.txt -> response3.txt
```

**Isi dari contoh keluaran `response1.txt`:**

```text
2
doc1.txt 0.6172
doc2.txt 0.0349
```

**Penjelasan Keluaran:**

- Baris pertama (`2`) menunjukkan jumlah dokumen yang lolos ambang batas (memiliki kemiripan `> 0.001` terhadap kueri).
- Baris-baris berikutnya menampilkan nama file dokumen diikuti dengan skor Cosine Similarity-nya.
- Pada contoh di atas, hasil telah **diurutkan (sorted)** di mana `doc1.txt` memiliki tingkat kemiripan paling tinggi sebesar `0.6172`, diikuti oleh `doc2.txt` dengan kemiripan `0.0349`.
