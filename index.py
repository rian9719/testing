import numpy as np
from sklearn.linear_model import LogisticRegression

# 1. Data Latihan (X = Jam Belajar, y = Status Lulus)
# 0 = Gagal, 1 = Lulus
jam_belajar = np.array([[1], [2], [2.5], [3], [4], [5]])
status      = np.array([ 0,   0,    0,    1,   1,   1 ]) 

# 2. Bikin Model & Latihan
model_logistik = LogisticRegression()
model_logistik.fit(jam_belajar, status)

# 3. Prediksi!
# Siswa A belajar 1.5 jam, Siswa B belajar 4.5 jam. Lulus gak?
siswa_baru = np.array([[1.5], [4.5]])
prediksi = model_logistik.predict(siswa_baru)

print(f"Siswa A (1.5 jam): {'Lulus' if prediksi[0]==1 else 'Gagal'}")
print(f"Siswa B (4.5 jam): {'Lulus' if prediksi[1]==1 else 'Gagal'}")