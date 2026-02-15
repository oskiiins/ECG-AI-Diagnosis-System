import customtkinter as ctk
import tensorflow as tf
import numpy as np
import wfdb
import os
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# 1. Tema ve Görünüm Ayarları
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class EKGApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Teknofest EKG - Yapay Zeka Teşhis Sistemi")
        self.geometry("1100x700")

        # Modeli ve Verileri Yükle
        model_yolu = "teknofest_ekg_modeli.keras"
        if not os.path.exists(model_yolu):
            print("HATA: Model dosyası bulunamadı!")
            return
            
        self.model = tf.keras.models.load_model(model_yolu)
        self.ana_dizin = r"C:\Users\osman\OneDrive\Masaüstü\vs code sağlıkta yapay zeka\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
        self.df = pd.read_csv(os.path.join(self.ana_dizin, "ptbxl_database.csv"))
        self.hastaliklar = sorted(list(set(self.df['scp_codes'].apply(lambda x: list(eval(x).keys())[0]))))

        # --- ARAYÜZ TASARIMI ---
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.pack(side="left", fill="y", padx=10, pady=10)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="EKG ANALİZ", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(pady=20)

        self.btn_analiz = ctk.CTkButton(self.sidebar, text="Rastgele Hasta Analiz Et", command=self.analiz_et, height=40)
        self.btn_analiz.pack(pady=20, padx=20)

        self.label_gercek = ctk.CTkLabel(self.sidebar, text="Gerçek Tanı: -", font=("Arial", 14))
        self.label_gercek.pack(pady=10)

        self.label_tahmin = ctk.CTkLabel(self.sidebar, text="YZ Tahmini: -", font=("Arial", 16, "bold"))
        self.label_tahmin.pack(pady=10)

        self.label_eminlik = ctk.CTkLabel(self.sidebar, text="Eminlik: -", font=("Arial", 14))
        self.label_eminlik.pack(pady=10)

        # Grafik Alanı
        self.canvas_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.canvas_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        self.fig, self.ax = plt.subplots(figsize=(8, 4), dpi=100)
        self.fig.patch.set_facecolor('#242424') # Koyu tema uyumu
        self.ax.set_facecolor('#242424')
        self.ax.tick_params(colors='white')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def analiz_et(self):
        # Rastgele Hasta Seç
        rastgele_id = np.random.randint(0, len(self.df))
        dosya_yolu = self.df.iloc[rastgele_id]['filename_lr']
        gercek_tani = list(eval(self.df.iloc[rastgele_id]['scp_codes']).keys())[0]

        # Sinyal Yükle ve Tahmin Et
        kayit, _ = wfdb.rdsamp(os.path.join(self.ana_dizin, dosya_yolu))
        sinyal = kayit[:1000, :].reshape(1, 1000, 12)
        tahmin = self.model.predict(sinyal, verbose=0)
        tahmin_edilen = self.hastaliklar[np.argmax(tahmin)]
        olasilik = np.max(tahmin) * 100

        # Arayüzü Güncelle
        self.label_gercek.configure(text=f"Gerçek Tanı: {gercek_tani}")
        self.label_tahmin.configure(text=f"YZ Tahmini: {tahmin_edilen}", 
                                    text_color="#2ECC71" if gercek_tani == tahmin_edilen else "#E74C3C")
        self.label_eminlik.configure(text=f"Eminlik: %{olasilik:.2f}")

        # Grafiği Çiz
        self.ax.clear()
        self.ax.plot(kayit[:1000, 0], color='#FF3B30', linewidth=1.5)
        self.ax.set_title(f"Hasta ID: {rastgele_id} | Sinyal Analizi", color="white")
        self.ax.grid(True, alpha=0.2, color="gray")
        self.canvas.draw()

if __name__ == "__main__":
    app = EKGApp()
    app.mainloop()