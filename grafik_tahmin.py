import tensorflow as tf
import numpy as np
import wfdb
import os
import pandas as pd
import matplotlib.pyplot as plt

# 1. Ayarlar ve Modeli Yükle
# Model dosyanın isminin doğru olduğundan emin ol
model = tf.keras.models.load_model("teknofest_ekg_modeli.keras")

# Veri setinin bilgisayarındaki tam yolu
ana_dizin = r"C:\Users\osman\OneDrive\Masaüstü\vs code sağlıkta yapay zeka\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
df = pd.read_csv(os.path.join(ana_dizin, "ptbxl_database.csv"))

# Hastalık sınıflarını listele (Alfabetik sırada olması eğitimle uyum için önemlidir)
hastaliklar = sorted(list(set(df['scp_codes'].apply(lambda x: list(eval(x).keys())[0]))))

# 2. Rastgele bir EKG Seç ve Analiz Et
rastgele_id = np.random.randint(0, len(df))
dosya_yolu = df.iloc[rastgele_id]['filename_lr']
gercek_tani = list(eval(df.iloc[rastgele_id]['scp_codes']).keys())[0]

# 3. Sinyali Yükle ve Formata Sok (Yapay zekanın beklediği 1000 uzunluk, 12 kanal)
kayit, _ = wfdb.rdsamp(os.path.join(ana_dizin, dosya_yolu))
sinyal = kayit[:1000, :].reshape(1, 1000, 12)

# 4. Yapay Zeka Tahmini
tahmin = model.predict(sinyal, verbose=0)
tahmin_edilen_indeks = np.argmax(tahmin)
tahmin_edilen_ad = hastaliklar[tahmin_edilen_indeks]
eminlik_orani = np.max(tahmin) * 100

# 5. GÖRSELLEŞTİRME (EKG Grafiği)
plt.figure(figsize=(12, 5))
plt.plot(kayit[:1000, 0], color='red', linewidth=1.5, label='Lead I (Kalp Sinyali)') 

# Başlıkta sonuçları göster
plt.title(f"EKG ANALİZ SONUCU\nGerçek Tanı: {gercek_tani} | YZ Tahmini: {tahmin_edilen_ad} (%{eminlik_orani:.2f})", 
          fontsize=12, fontweight='bold', color='darkblue')

plt.xlabel("Zaman (Örnekleme)")
plt.ylabel("Voltaj (mV)")
plt.grid(True, alpha=0.3, linestyle='--')
plt.legend()

# Eğer tahmin doğruysa başlığı yeşil, yanlışsa kırmızı yapabilirsin (Opsiyonel)
print(f"Analiz Tamamlandı! Tahmin: {tahmin_edilen_ad} (Eminlik: %{eminlik_orani:.2f})")

plt.show()
import tensorflow as tf
import numpy as np
import wfdb
import os
import pandas as pd
import matplotlib.pyplot as plt

# 1. Klasör Yollarını Tanımla
ana_dizin = r"C:\Users\osman\OneDrive\Masaüstü\vs code sağlıkta yapay zeka\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
model_yolu = "teknofest_ekg_modeli.keras"

# 2. Modeli ve Veri Veritabanını Yükle
print("Model yükleniyor, lütfen bekleyin...")
model = tf.keras.models.load_model(model_yolu)
df = pd.read_csv(os.path.join(ana_dizin, "ptbxl_database.csv"))

# Hastalık listesini eğitimdeki sırayla oluştur
hastaliklar = sorted(list(set(df['scp_codes'].apply(lambda x: list(eval(x).keys())[0]))))

# 3. Rastgele Bir Hasta Seç
rastgele_id = np.random.randint(0, len(df))
dosya_yolu = df.iloc[rastgele_id]['filename_lr']
gercek_tani = list(eval(df.iloc[rastgele_id]['scp_codes']).keys())[0]

# 4. Sinyali Oku ve Hazırla
kayit, _ = wfdb.rdsamp(os.path.join(ana_dizin, dosya_yolu))
# Model 1000 uzunluk ve 12 kanal bekliyor
sinyal = kayit[:1000, :].reshape(1, 1000, 12)

# 5. Yapay Zeka Tahmini Yap
tahmin = model.predict(sinyal, verbose=0)
tahmin_edilen_ad = hastaliklar[np.argmax(tahmin)]
eminlik = np.max(tahmin) * 100

# 6. Sonucu Ekrana Çizdir
plt.figure(figsize=(12, 6))
plt.plot(kayit[:1000, 0], color='red', label='EKG Sinyali (Lead I)') # İlk kanalı çizdiriyoruz
plt.title(f"Yapay Zeka EKG Analizi\nHasta ID: {rastgele_id} | Gerçek: {gercek_tani} | Tahmin: {tahmin_edilen_ad} (%{eminlik:.2f})")
plt.xlabel("Zaman")
plt.ylabel("Genlik (mV)")
plt.legend()
plt.grid(True, alpha=0.3)

print(f"\nAnaliz Sonucu: {tahmin_edilen_ad} (Eminlik: %{eminlik:.2f})")
plt.show()