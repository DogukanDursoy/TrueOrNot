import streamlit as st
import joblib
import os
from src.preprocessor import TextPreprocessor

# Sayfa ayarları
st.set_page_config(page_title="Sahte Haber Tespit Sistemi", page_icon="📰", layout="centered")

st.title("📰 Yapay Zeka Destekli Sahte Haber Tespit Sistemi")
st.markdown("Bu uygulama, girdiğiniz İngilizce haber metninin gerçek mi yoksa sahte (*fake news*) mi olduğunu tahmin eder.(Haber dilinin ingilizce olmasına özen gösteriniz)")
st.divider()

@st.cache_resource 
def load_model():
    model_path = "models/fake_news_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.error("🚨 Model dosyası bulunamadı! Lütfen önce terminalden modeli eğitin.")
else:
    tab1, tab2 = st.tabs(["✍️ Metin Gir", "📁 .txt Dosyası Yükle"])
    
    user_input = None
    
    # 1. Sekme: Manuel Metin Girişi
    with tab1:
        text_input = st.text_area("Analiz edilecek haber metnini buraya yapıştırın:", height=200)
        if st.button("🔍 Metni Analiz Et", key="btn_text", use_container_width=True):
            if text_input.strip() == "":
                st.warning("⚠️ Lütfen analiz etmek için bir metin girin!")
            else:
                user_input = text_input

    # 2. Sekme: Dosya Yükleme (Hocanın PDF'te istediği özellik)
    with tab2:
        uploaded_file = st.file_uploader("Bir metin (.txt) dosyası yükleyin", type=["txt"])
        if uploaded_file is not None:
            file_text = uploaded_file.read().decode("utf-8")
            st.text_area("Yüklenen Dosyanın İçeriği:", value=file_text, height=150, disabled=True)
            
            if st.button("🔍 Dosyayı Analiz Et", key="btn_file", use_container_width=True):
                if file_text.strip() == "":
                    st.warning("⚠️ Yüklediğiniz dosya boş!")
                else:
                    user_input = file_text

    # Eğer herhangi bir butona basıldıysa ve input varsa tahmin işlemini yap
    if user_input:
        with st.spinner("Yapay zeka analiz ediyor..."):
            prediction = model.predict([user_input])[0]
            
            st.divider()
            st.subheader("Analiz Sonucu:")
            
            if prediction == 1:
                st.success("✅ **REAL NEWS (GERÇEK HABER)**")
                st.info("Modelimiz bu metnin güvenilir ve gerçek bir haber olduğunu tahmin etti.")
            else:
                st.error("🚨 **FAKE NEWS (SAHTE HABER)**")
                st.warning("Modelimiz bu metnin sahte, manipülatif veya yanıltıcı olduğunu tahmin etti.")