import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

# ── 1. DỮ LIỆU (đọc từ CSV) ──────────────────────────────────────────────────
import pandas as pd, numpy as np
# Đọc chuỗi từ CSV do chuoidulieu.py sinh ra (nguồn dữ liệu duy nhất, tránh gõ cứng)
_tt = pd.read_csv("chuoi_toan_truong.csv", encoding="utf-8-sig")
_ng = pd.read_csv("chuoi_theo_nganh.csv", encoding="utf-8-sig")
toan_truong = pd.Series(_tt["So_trung_tuyen"].values, index=_tt["Nam"].values, name="Toàn trường")
TEN_NGANH = ["Giáo dục Tiểu học (ĐH)", "Kế toán (ĐH)", "Giáo dục Mầm non (ĐH)", "Du lịch (ĐH)"]
nganh_data = {n: _ng[_ng["Nganh"] == n].sort_values("Nam")["So_trung_tuyen"].tolist() for n in TEN_NGANH}

TAT_CA = {"Toàn trường": toan_truong}
for ten, vals in nganh_data.items():
    TAT_CA[ten] = pd.Series(vals, index=range(2017, 2025), name=ten)

# ── 2. HÀM KIỂM ĐỊNH ADF ─────────────────────────────────────────────────────
def kiem_dinh_adf(chuoi, ten):
    ket_qua = adfuller(chuoi.dropna(), autolag='AIC')
    adf_stat = ket_qua[0]
    p_value  = ket_qua[1]
    tinh_dung = "Dừng ✓" if p_value < 0.05 else "Không dừng ✗"
    print(f"  {ten:<35} | ADF = {adf_stat:7.4f} | p = {p_value:.4f} | {tinh_dung}")
    return p_value < 0.05

# ── 3. KIỂM ĐỊNH CHUỖI GỐC ───────────────────────────────────────────────────
print("=" * 75)
print("KIỂM ĐỊNH ADF — CHUỖI GỐC (chưa sai phân)")
print("=" * 75)
print(f"  {'Chuỗi':<35} | {'ADF Statistic':>13} | {'p-value':>8} | Kết luận")
print("-" * 75)

ket_qua_goc = {}
for ten, chuoi in TAT_CA.items():
    ket_qua_goc[ten] = kiem_dinh_adf(chuoi, ten)

# ── 4. KIỂM ĐỊNH SAU SAI PHÂN BẬC 1 ─────────────────────────────────────────
print("\n" + "=" * 75)
print("KIỂM ĐỊNH ADF — SAU SAI PHÂN BẬC 1 (d=1)")
print("=" * 75)
print(f"  {'Chuỗi':<35} | {'ADF Statistic':>13} | {'p-value':>8} | Kết luận")
print("-" * 75)

ket_qua_d1 = {}
for ten, chuoi in TAT_CA.items():
    chuoi_sp1 = chuoi.diff().dropna()
    ket_qua_d1[ten] = kiem_dinh_adf(chuoi_sp1, ten)

# ── 5. TỔNG HỢP GIÁ TRỊ d ────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("TỔNG HỢP GIÁ TRỊ d ĐỀ XUẤT")
print("=" * 75)
for ten in TAT_CA:
    if ket_qua_goc[ten]:
        d = 0
    elif ket_qua_d1[ten]:
        d = 1
    else:
        d = 2
    print(f"  {ten:<35} → d = {d}")

# ── 6. VẼ CHUỖI THỜI GIAN TOÀN TRƯỜNG ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(toan_truong.index, toan_truong.values,
        marker='o', linewidth=2, color='steelblue', label='Thực tế')
ax.axvline(x=2021, color='orange', linestyle='--', alpha=0.7, label='Nội suy 2021')
ax.axvspan(2022.5, 2024.5, alpha=0.08, color='red', label='Tập test (2023–2024)')
ax.set_title('Chuỗi thời gian — Số thí sinh trúng tuyển toàn trường (2017–2024)',
             fontsize=12, pad=12)
ax.set_xlabel('Năm')
ax.set_ylabel('Số thí sinh trúng tuyển')
ax.set_xticks(range(2017, 2025))
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('bieu_do_chuoi_toan_truong.png', dpi=150)
plt.close()
print("\nĐã lưu: bieu_do_chuoi_toan_truong.png")

# ── 7. VẼ ACF / PACF — dùng lags=2 vì chuỗi ngắn ────────────────────────────
chuoi_sp1 = toan_truong.diff().dropna()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

plot_acf(chuoi_sp1, lags=2, ax=axes[0],
         title='ACF — Chuỗi sai phân bậc 1 (Toàn trường)')
plot_pacf(chuoi_sp1, lags=2, ax=axes[1],
          title='PACF — Chuỗi sai phân bậc 1 (Toàn trường)',
          method='ywm')

plt.tight_layout()
plt.savefig('bieu_do_acf_pacf_toan_truong.png', dpi=150)
plt.close()
print("Đã lưu: bieu_do_acf_pacf_toan_truong.png")

# ── 8. VẼ CHUỖI THEO NGÀNH ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

nganh_list = list(nganh_data.keys())
for i, ten in enumerate(nganh_list):
    chuoi = TAT_CA[ten]
    axes[i].plot(chuoi.index, chuoi.values,
                 marker='o', linewidth=2, color='steelblue')
    axes[i].axvline(x=2021, color='orange', linestyle='--', alpha=0.7)
    axes[i].set_title(ten, fontsize=10)
    axes[i].set_xticks(range(2017, 2025))
    axes[i].tick_params(axis='x', rotation=45)
    axes[i].grid(axis='y', alpha=0.3)

for j in range(len(nganh_list), len(axes)):
    axes[j].set_visible(False)

fig.suptitle('Chuỗi thời gian theo ngành (2017–2024)', fontsize=13)
plt.tight_layout()
plt.savefig('bieu_do_chuoi_theo_nganh.png', dpi=150, bbox_inches='tight')
plt.close()
print("Đã lưu: bieu_do_chuoi_theo_nganh.png")
