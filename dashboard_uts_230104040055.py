# ==============================================================================
# DASHBOARD STREAMLIT - (STABLE)
# ==============================================================================

import streamlit as st
from pyspark.sql import SparkSession
import plotly.express as px
import pandas as pd
from sklearn.linear_model import LinearRegression
import os

# --- Sesi 2: Pengaturan Alamat & Judul (Config) ---
# DYNAMIC PATH CONFIG
# Mencari lokasi folder output secara otomatis agar stabil di Linux/WSL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Mengatur judul dan lebar tampilan web
st.set_page_config(page_title="Traffic Dashboard", layout="wide")
st.title("🏙️ Smart City AI Traffic Dashboard")

# --- Sesi 3: Menghubungkan Dashboard ke Mesin Data (Init Spark) ---
# Menggunakan cache agar resource tidak dimuat ulang setiap interaksi user
@st.cache_resource
def get_spark():
    return SparkSession.builder.appName("Dashboard_App").getOrCreate()

spark = get_spark()

# --- Sesi 4: Mengambil Hidangan dari Dapur (Data Loading) ---
def load_parquet(folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    if not os.path.exists(path):
        st.error(f"⚠️ Folder data '{folder_name}' tidak ditemukan! Jalankan main script dulu.")
        st.stop()
    return spark.read.parquet(path).toPandas()

# Mengambil 3 jenis data: Total, Tren Waktu, dan Data untuk AI
try:
    pdf = load_parquet("traffic")
    pdf_time = load_parquet("traffic_time")
    pdf_ml = load_parquet("ml_data")
except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()

# --- Sesi 5: Membuat Menu Interaktif (Sidebar & Filter) ---
# Mengambil daftar lokasi unik (AreaA, AreaB, AreaC)
locations = pdf["location"].unique()
selected_loc = st.sidebar.selectbox("Pilih Lokasi Analisis", locations)

# Menyaring data berdasarkan pilihan user di sidebar
filtered_pdf = pdf[pdf["location"] == selected_loc]

# --- Sesi 6: Menampilkan Kartu Informasi (KPI Metrics) ---
st.subheader("Key Performance Indicators")
col1, col2 = st.columns(2)

with col1:
    st.metric("Total Kendaraan (All)", int(pdf["total_vehicle"].sum()))
with col2:
    st.metric(f"Total di {selected_loc}", int(filtered_pdf["total_vehicle"].sum()))

# --- Sesi 7: Menampilkan Grafik Tren (Visualization) ---
st.markdown("---")
c1, c2 = st.columns(2)

with c1:
    st.subheader("Traffic Time Series")
    # Memperbaiki format waktu dari struktur window Spark agar bisa dibaca Plotly
    pdf_time["start_time"] = pdf_time["window"].apply(lambda x: x[0] if isinstance(x, tuple) else x.start)
    
    # Membuat grafik garis interaktif
    fig_line = px.line(pdf_time, x="start_time", y="total_vehicle", color="location", 
                       title="Tren Kepadatan per 10 Menit")
    st.plotly_chart(fig_line, use_container_width=True)

# --- Sesi 8: Menampilkan Prediksi Pintar (AI Prediction) ---
with c2:
    st.subheader("AI Prediction (Linear Regression)")
    
    # Menyiapkan data untuk Linear Regression
    X = pdf_ml[["hour"]]
    y = pdf_ml["vehicle_count"]
    
    # Melatih model secara instan (Real-time serving)
    model = LinearRegression()
    model.fit(X, y)
    
    # Input interaktif menggunakan slider untuk memilih jam
    hour_input = st.slider("Prediksi Jam Ke- (0-23)", 0, 23, 12)
    pred = model.predict([[hour_input]])
    
    # Menampilkan hasil prediksi dalam box berwarna hijau (success)
    st.success(f"Prediksi jumlah kendaraan pada jam {hour_input}:00 adalah **{int(pred[0])}**")