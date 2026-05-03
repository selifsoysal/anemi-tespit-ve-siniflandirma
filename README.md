# Anemi Tespit ve Sınıflandırma Sistemi 🩸

Bu proje, kan tahlili verilerini (hemogram sonuçları) kullanarak hastanın anemik olup olmadığını tespit eden ve eğer anemik ise anemi türünü sınıflandıran makine öğrenmesi tabanlı bir web uygulamasıdır. Arayüz için **Streamlit** kullanılmıştır.

## Özellikler

Sistem iki aşamalı bir model hattından (pipeline) oluşmaktadır:

1. **Model 1 (İkili Sınıflandırma - Binary Classification):** 
   - Hastanın kan değerlerine bakarak **Anemik** veya **Normal** olup olmadığını tahmin eder.
   - Bu aşamada temel olarak **Random Forest (Rastgele Orman)** algoritması kullanılmaktadır.

2. **Model 2 (Çok Sınıflı Sınıflandırma - Multi-class Classification):**
   - Eğer birinci model hastanın "Anemik" olduğuna karar verirse devreye girer.
   - Kan değerlerinin daha detaylı analizini yaparak spesifik anemi türünü sınıflandırır (Ör: Demir Eksikliği Anemisi, Makrositik Anemi, Trombositopeni vb.).
   - Model eğitimi sırasında Random Forest, MLP, SVM, Logistic Regression ve Gradient Boosting algoritmaları karşılaştırılmış, en iyi sonuçları veren **Gradient Boosting** algoritması nihai tahmin için seçilmiştir.

## Kullanılan Teknolojiler

- **Python** (Veri manipülasyonu ve modelleme)
- **Streamlit** (Web arayüzü)
- **Scikit-learn** (Makine öğrenmesi algoritmaları ve ön işleme)
- **Pandas** (Veri setlerinin işlenmesi)
- **Matplotlib** (Model başarım grafiklerinin çizimi)

## Veri Setleri

- `binary_anemia.csv`: Hastaların genel kan değerlerini ve anemi durumunu içeren temel veri seti.
- `anemia_types.csv`: Spesifik anemi teşhisleri konmuş hastaların detaylı kan parametrelerini içeren veri seti.

*(Model eğitiminden önce EDA süreçleri için `jp.ipynb` notebook dosyası mevcuttur.)*

## Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları takip edebilirsiniz:

1. **Depoyu Klonlayın:**
   ```bash
   git clone https://github.com/kullanici_adiniz/repo_adi.git
   cd repo_adi
   ```

2. **Sanal Ortam (Virtual Environment) Oluşturun (Önerilir):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Mac/Linux için
   venv\Scripts\activate     # Windows için
   ```

3. **Gerekli Kütüphaneleri Yükleyin:**
   ```bash
   pip install streamlit pandas scikit-learn matplotlib
   ```

4. **Uygulamayı Çalıştırın:**
   ```bash
   streamlit run app.py
   ```
   
   Bu komutu girdikten sonra tarayıcınızda uygulamanın arayüzü (genellikle `http://localhost:8501`) açılacaktır. Arayüz üzerinden hasta kan değerlerini girerek "Tahmin Et" butonu ile sonucu görebilirsiniz.
