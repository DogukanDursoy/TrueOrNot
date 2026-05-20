import string
import nltk
from nltk.corpus import stopwords

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class TextPreprocessor:
    """
    Metin ön işleme (preprocessing) işlemlerini gerçekleştiren optimize edilmiş sınıf.
    
    Bu sınıf, doğal dil işleme (NLP) projelerinde metin verilerini modele
    hazırlamak için kullanılır. Noktalama işaretlerini kaldırma, küçük harfe
    çevirme ve stopword'leri (etkisiz kelimeleri) temizleme işlemlerini
    time complexity (zaman karmaşıklığı) açısından optimize edilmiş yöntemlerle yapar.
    """

    def __init__(self, language: str = 'english'):
        """
        TextPreprocessor sınıfını başlatır.
        
        Stopword'ler listesi yerine küme (set) yapısında tutularak arama 
        işlemlerinin O(1) zaman karmaşıklığında yapılması sağlanır. Ayrıca,
        noktalama işaretlerini hızlıca temizlemek için bir çeviri tablosu (maketrans)
        oluşturulur.
        
        Args:
            language (str): Stopword'lerin hangi dilde kullanılacağını belirtir.
                            Varsayılan olarak 'english'.
        """
        self.language = language
        
        # Stopword aramalarını O(1) sürede yapmak için veri yapısını 'set' olarak ayarlıyoruz.
        self.stop_words = set(stopwords.words(self.language))
        
        # str.translate(), regex veya döngülere göre çok daha hızlıdır (C seviyesinde çalışır).
        self.punctuation_table = str.maketrans('', '', string.punctuation)

    def clean_text(self, text: str) -> str:
        """
        Verilen metni temizler ve NLP modeline hazır hale getirir.
        
        İşlem sırası:
        1. Metin küçük harfe çevrilir.
        2. Noktalama işaretleri kaldırılır (str.translate ile).
        3. Metin kelimelere (token) bölünür.
        4. Stopword (etkisiz) kelimeler filtrelenir (O(1) lookup).
        5. Kalan kelimeler tek bir boşlukla birleştirilir.
        
        Args:
            text (str): İşlenecek ham metin.
            
        Returns:
            str: Temizlenmiş ve makine öğrenimi modeline hazır hale gelmiş metin.
        """
        # Gelen verinin string olup olmadığını kontrol ediyoruz (boş veya NaN veriler için).
        if not isinstance(text, str):
            return ""

        # 1. Küçük harfe çevirme
        text = text.lower()

        # 2. Noktalama işaretlerini temizleme (Optimize edilmiş O(N) hızında C implementasyonu)
        text = text.translate(self.punctuation_table)

        # 3. Kelimelere ayırma
        words = text.split()

        # 4. Stopword filtreleme (set kullandığımız için 'in' operatörü O(1) hızında çalışır)
        cleaned_words = [word for word in words if word not in self.stop_words]

        # 5. Kelimeleri tekrar string olarak birleştirme
        return " ".join(cleaned_words)

# Test amaçlı küçük bir blok (Sadece bu dosya çalıştırılırsa tetiklenir)
if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    ornek_metin = "BREAKING: The quick brown fox jumps over the lazy dog!!! This is 100% a Fake News test."
    print("Orijinal:", ornek_metin)
    print("Temizlenmiş:", preprocessor.clean_text(ornek_metin))