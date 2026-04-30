# ==============================================================================
# MAIN UTS BIG DATA (STABLE) - 230104040055
# ==============================================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, window, sum as _sum, hour
import random
from datetime import datetime, timedelta
import os
import shutil

# --- Sesi 1: Menyiapkan Alat dan Lokasi Kerja ---
# Mendapatkan Absolute Path agar tidak terjadi error folder di Linux/WSL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# --- Sesi 2: Menyalakan Mesin Utama (Spark) ---
# Inisialisasi Spark Session dengan kompresi snappy untuk efisiensi
spark = SparkSession.builder \
    .appName("UTS_BigData_Processing_230104040055") \
    .config("spark.sql.parquet.compression.codec", "snappy") \
    .getOrCreate()

# Mengatur log level agar hanya menampilkan error
spark.sparkContext.setLogLevel("ERROR")
print("🚀 Spark Ready. Memulai Pemrosesan Data...")

# --- Sesi 3: Membersihkan Gudang Penyimpanan ---
# Menghapus folder output lama jika ada untuk menghindari konflik data[cite: 1]
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Sesi 4: Membuat Data Simulasi (Data Palsu) ---
# Simulasi data sensor dari 3 area selama 100 menit[cite: 1]
locations = ["AreaA", "AreaB", "AreaC"]
start_time = datetime(2026, 1, 1, 7, 0)
sensor_data = []

for i in range(100):
    for loc in locations:
        sensor_data.append((
            start_time + timedelta(minutes=i),
            loc,
            random.randint(10, 100) # Volume kendaraan acak[cite: 1]
        ))

# Mengonversi list data menjadi DataFrame Spark[cite: 1]
sensor_df = spark.createDataFrame(sensor_data, ["timestamp", "location", "vehicle_count"])

# --- Sesi 5: Mengolah Data Menjadi Informasi ---
# 1. Menghitung total kendaraan per lokasi[cite: 1]
traffic_df = sensor_df.groupBy("location") \
    .agg(_sum("vehicle_count").alias("total_vehicle"))

# 2. Mengelompokkan data per jendela waktu 10 menit (Tren)[cite: 1]
traffic_time_df = sensor_df.groupBy(
    window(col("timestamp"), "10 minutes"),
    "location"
).agg(_sum("vehicle_count").alias("total_vehicle"))

# 3. Ekstraksi jam untuk kebutuhan fitur Machine Learning[cite: 1]
ml_df = sensor_df.withColumn("hour", hour(col("timestamp")))

# --- Sesi 6: Menyimpan Hasil dalam Format Parquet ---
# Fungsi untuk menyimpan DataFrame ke folder output dalam format Parquet[cite: 1]
def save_data(df, folder_name):
    try:
        path = os.path.join(OUTPUT_DIR, folder_name)
        print(f"📂 Menyimpan data ke: {path}...")
        df.write.mode("overwrite").parquet(path)
    except Exception as e:
        print(f"\n❌ ERROR SAAT MENULIS DATA: {str(e)}")

# Eksekusi penyimpanan untuk ketiga jenis data[cite: 1]
save_data(traffic_df, "traffic")
save_data(traffic_time_df, "traffic_time")
save_data(ml_df, "ml_data")

print("\n✅ SEMUA DATA BERHASIL DISIMPAN KE FOLDER OUTPUT")

# --- Sesi 7: Mematikan Mesin ---
# Menghentikan Spark Session untuk membebaskan RAM[cite: 1]
spark.stop()
print("🛑 Spark Session Closed. Silakan jalankan Dashboard sekarang.")