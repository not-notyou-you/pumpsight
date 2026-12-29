=================================
PUMP IT UP - DEPLOYMENT MODEL
=================================
Proyek ini merupakan sistem prediksi status pompa air menggunakan model Random Forest. Sistem dapat memprediksi 3 kategori status:
1. Functional (berfungsi dengan baik)
2. Non Functional (tidak berfungsi)
3. Functional needs repair (berfungsi tetapi perlu perbaikan)

=================================
STRUKTUR FOLDER
=================================
pumpsight/
├── app/                  
│   ├── app.py           
│   └── requirements.txt 
├── notebooks/            
│   ├── random_forest_model.pkl 
│   ├── preprocessor.pkl  
│   └── your_notebook.ipynb
├── photos/               
│   ├── arsyan.png 
│   ├── kenneth.png 
│   ├── lucky.png 
│   ├── quenessa.png
│   └── hakim.png 
└── data/                
    ├── training set labels.csv
    └── training set values.csv

=================================
PANDUAN INSTALASI
=================================
1. Pastikan Python 3.8+ terinstall di sistem Anda
2. Clone repository ini atau download sebagai ZIP lalu ekstak ZIP
3. Buka terminal/command prompt dan navigasi ke folder proyek
4. Lakukan navigasi ke dalam folder app :
   cd app
4. Install dependensi yang diperlukan:
   pip install -r app/requirements.txt
5. Jalankan aplikasi Streamlit:
   streamlit run app/app.py

=================================
PANDUAN PENGGUNAAN
=================================
1. Setelah aplikasi Streamlit berjalan, buka browser dan akses URL yang ditampilkan
2. Input data yang ingin diprediksi
3. Klik tombol "Predict" untuk melihat hasil prediksi
4. Hasil akan menampilkan prediksi status pompa air

=================================
REQUIREMENTS UTAMA
=================================
- streamlit>=1.28.0
- pandas>=2.1.0
- numpy>=1.26.0
- scikit-learn>=1.3.0
- joblib>=1.3.2
- matplotlib>=3.7.2
- seaborn>=0.12.2
- Pillow>=10.0.0
- plotly>=5.15.0
- imblearn>=0.0
- imbalanced-learn>=0.12.0

=================================
TIM PENGEMBANG
=================================
- Arsyan
- Kenneth
- Lucky
- Quenessa
- Hakim

=================================
CATATAN
=================================
1. Pastikan file data yang diupload mengikuti format yang sama dengan data training
2. Untuk hasil terbaik, gunakan data yang sudah melalui preprocessing yang sama
3. Model ini dikembangkan untuk tujuan [sebutkan tujuan]