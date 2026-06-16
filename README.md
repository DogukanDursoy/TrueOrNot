# Yapay Zeka Destekli Sahte Haber Tespit Sistemi (Fake News Detector)

Bu proje, doğal dil işleme (NLP) ve makine öğrenimi teknikleri kullanılarak,
İngilizce haber metinlerinin gerçek veya sahte olduğunu tespit etmek amacıyla geliştirilmiştir.
Proje olabildiğince temiz kodla yazılmıştır ve streamlit ile arayüzü geliştirilerek sadelik hedeflenmiştir.

## Proje Demo Videosu
Uygulamanın arayüzünü ve test aşamalarını aşağıdaki bağlantıdan izleyebilirsiniz:
**[Demo Videosunu İzlemek İçin Tıklayın](https://www.youtube.com/watch?v=wJXu9UJwk-A)**

---

## Dosya ve Klasör Yapısı
Proje, karmaşıklığı önlemek adına modüler bir yapıda (OOP) tasarlanmıştır:

* `data/` : Modelin eğitilmesi için kullanılan veri setlerini barındırır.
* `models/` : Eğitilmiş makine öğrenimi modelinin kaydedildiği `.pkl` dosyasını içerir.
* `src/` : Projenin ana kod mimarisinin bulunduğu klasördür.
  * `preprocessor.py` : Metin temizleme işlemlerini yapan sınıf.
  * `trainer.py` : Veriyi yükleyen, işleyen ve Logistic Regression modelini eğiten sınıf.
* `app.py` : Kullanıcıların modelle etkileşime girmesini sağlayan Streamlit web arayüzü.
* `requirements.txt` : Projenin çalışması için gereken kütüphanelerin listesi.

---

## Teknik Detaylar ve Optimizasyonlar

Bu projede performanslı ve temiz bir kod mimarisi hedeflenmiştir:

1. **Nesne Yönelimli Programlama (OOP):** Ön işleme ve model eğitim süreçleri spagetti kod yerine, `TextPreprocessor` ve `ModelTrainer` sınıfları içerisinde kapsüllenmiştir. Tüm fonksiyonlar açıklayıcı **docstring**'ler içermektedir.
2. **Time-Complexity (Zaman Karmaşıklığı) Optimizasyonu:** * `preprocessor.py` içerisinde stopword'ler standart bir liste yerine küme veri yapısında tutulmuştur. Bu sayede kelime arama işleminin zaman karmaşıklığı **O(N)'den O(1)'e** düşürülerek büyük veri setlerinde hız artışı sağlanmıştır.
   * Noktalama işaretleri temizlenirken yavaş çalışan döngüler veya RegEx yerine, C seviyesinde çalışan çok daha hızlı `str.maketrans` yöntemi kullanılmıştır.
3. **Scikit-Learn Pipeline:** TF-IDF vektörleştirici ve Logistic Regression modeli ayrı ayrı işlenmek yerine bir `Pipeline` içine alınmış ve tek bir model olarak dışa aktarılmıştır. Bu sayede arayüz tarafında veri sızıntısı engellenmiş ve kod sadeleştirilmiştir.

4. ## Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları sırasıyla izleyebilirsiniz:

**1. Gerekli kütüphaneleri yükleyin:**
Projenin bağımlılıklarını kurmak için ve projeyi çalıştırmak için terminalde şu komutları çalıştırın:
```bash
pip install -r requirements.txt
python -m src.trainer
streamlit run app.py
