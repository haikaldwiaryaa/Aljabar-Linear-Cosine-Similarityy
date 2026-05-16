import sys
import subprocess
import os
import math

try:
    import nltk
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

if len(sys.argv) < 2:
    print("Cara pakai: python vsm.py base.txt")
    sys.exit()

file_base = sys.argv[1]

with open(file_base, 'r') as f:
    nama_dokumen = f.read().splitlines()

N = len(nama_dokumen)
if N == 0:
    sys.exit()

koleksi_kata = {}
df = {}

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

for doc in nama_dokumen:
    with open(doc, 'r') as f:
        teks = f.read()
    
    kata_kata = word_tokenize(teks.lower())
    kata_bersih = []
    for kata in kata_kata:
        if kata.isalnum() and kata not in stop_words:
            kata_bersih.append(stemmer.stem(kata))
            
    koleksi_kata[doc] = kata_bersih
    
    kata_unik = set(kata_bersih)
    for kata in kata_unik:
        df[kata] = df.get(kata, 0) + 1

bobot_tfidf = {}
inverted_index = {}

for doc, kata_kata in koleksi_kata.items():
    bobot_tfidf[doc] = {}
    
    frekuensi_kata = {}
    for kata in kata_kata:
        frekuensi_kata[kata] = frekuensi_kata.get(kata, 0) + 1
        
    for kata, freq in frekuensi_kata.items():
        tf = 1 + math.log10(freq)
        idf = math.log10(N / df[kata])
        bobot = tf * idf
        
        bobot_tfidf[doc][kata] = bobot
        
        if kata not in inverted_index:
            inverted_index[kata] = {}
        inverted_index[kata][doc] = bobot

with open('index.txt', 'w') as f:
    for kata, data_doc in sorted(inverted_index.items()):
        doc_str = " ".join([f"{d},{w:.4f}" for d, w in data_doc.items()])
        f.write(f"{kata}: {doc_str}\n")

with open('weights.txt', 'w') as f:
    for doc, bobot in bobot_tfidf.items():
        bobot_str = " ".join([f"{k}, {b:.4f}" for k, b in bobot.items()])
        f.write(f"{doc}: {bobot_str}\n")

indeks_query = 1
while True:
    file_query = f"query{indeks_query}.txt"
    
    if not os.path.exists(file_query):
        break

    with open(file_query, 'r') as f:
        teks_query = f.read()

    kata_kata_query = word_tokenize(teks_query.lower())
    query_bersih = []
    for kata in kata_kata_query:
        if kata.isalnum() and kata not in stop_words:
            query_bersih.append(stemmer.stem(kata))

    frekuensi_query = {}
    for kata in query_bersih:
        frekuensi_query[kata] = frekuensi_query.get(kata, 0) + 1

    bobot_query = {}
    for kata, freq in frekuensi_query.items():
        if kata in df:
            tf = 1 + math.log10(freq)
            idf = math.log10(N / df[kata])
            bobot_query[kata] = tf * idf

    hasil_similarity = []
    panjang_vektor_query = math.sqrt(sum(b**2 for b in bobot_query.values()))

    for doc in nama_dokumen:
        panjang_vektor_doc = math.sqrt(sum(b**2 for b in bobot_tfidf[doc].values()))
        
        dot_product = 0
        for kata in bobot_query:
            if kata in bobot_tfidf[doc]:
                dot_product += bobot_query[kata] * bobot_tfidf[doc][kata]
                
        if panjang_vektor_query == 0 or panjang_vektor_doc == 0:
            sim = 0.0
        else:
            sim = dot_product / (panjang_vektor_query * panjang_vektor_doc)
            
        if sim > 0.001: 
            hasil_similarity.append((doc, sim))

    hasil_similarity.sort(key=lambda x: x[1], reverse=True)

    nama_file_response = f"response{indeks_query}.txt"
    with open(nama_file_response, 'w') as f:
        f.write(f"{len(hasil_similarity)}\n")
        for doc, sim in hasil_similarity:
            f.write(f"{doc} {sim:.4f}\n")
            
    print(f"Selesai memproses: {file_query} -> {nama_file_response}")
    
    indeks_query += 1