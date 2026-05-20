import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils import shuffle

from src.preprocessor import TextPreprocessor

class ModelTrainer:
    """
    İki ayrı (True ve Fake) CSV veri setini okuyup birleştiren, metinleri işleyen 
    ve Logistic Regression ile ikili sınıflandırma modeli eğiten sınıf.
    """

    def __init__(self, true_data_path: str, fake_data_path: str, model_save_path: str):
        self.true_data_path = true_data_path
        self.fake_data_path = fake_data_path
        self.model_save_path = model_save_path
        self.preprocessor = TextPreprocessor()
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000)), 
            ('clf', LogisticRegression(random_state=42, n_jobs=-1)) 
        ])

    def load_and_prepare_data(self) -> tuple:
        print("Veri setleri yükleniyor...")
        # 1. Dosyaları oku
        df_true = pd.read_csv(self.true_data_path)
        df_fake = pd.read_csv(self.fake_data_path)
        
        # 2. Etiketleri (label) ekle
        df_true['label'] = 1  # 1: Gerçek Haber
        df_fake['label'] = 0  # 0: Sahte Haber
        
        print("Veriler birleştiriliyor ve karıştırılıyor...")
        # 3. İki veri setini alt alta birleştir
        df = pd.concat([df_true, df_fake], ignore_index=True)
        
        # 4. Veriyi karıştır (Modelin sağlıklı öğrenmesi için zorunlu)
        df = shuffle(df, random_state=42).reset_index(drop=True)
        
        # Sadece ihtiyacımız olan 'text' ve 'label' kolonlarını alıp boşlukları temizleyelim
        df = df.dropna(subset=['text', 'label'])
        
        print("Metinler temizleniyor (Veri seti büyük olduğu için 1-2 dakika sürebilir)...")
        df['clean_text'] = df['text'].apply(self.preprocessor.clean_text)
        
        return df['clean_text'], df['label']

    def train_and_evaluate(self):
        X, y = self.load_and_prepare_data()
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Model eğitiliyor...")
        self.pipeline.fit(X_train, y_train)
        
        print("Model değerlendiriliyor...\n")
        y_pred = self.pipeline.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model Doğruluğu (Accuracy): %{accuracy * 100:.2f}")
        print("\nSınıflandırma Raporu:")
        print(classification_report(y_test, y_pred))

    def save_model(self):
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        joblib.dump(self.pipeline, self.model_save_path)
        print(f"Model başarıyla kaydedildi: {self.model_save_path}")


if __name__ == "__main__":
    TRUE_FILE = "data/True.csv"
    FAKE_FILE = "data/Fake.csv"
    MODEL_FILE = "models/fake_news_model.pkl"
    
    if os.path.exists(TRUE_FILE) and os.path.exists(FAKE_FILE):
        trainer = ModelTrainer(true_data_path=TRUE_FILE, fake_data_path=FAKE_FILE, model_save_path=MODEL_FILE)
        trainer.train_and_evaluate()
        trainer.save_model()
    else:
        print("HATA: True.csv veya Fake.csv bulunamadı. Lütfen veri setlerini data/ klasörüne ekleyin.")