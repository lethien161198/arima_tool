import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

# ── Cấu hình font cho tiếng Việt (nếu cần) ──────────────────────
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# ── Dữ liệu chuỗi thời gian (đọc từ CSV do chuoidulieu.py sinh ra) ──
_tt = pd.read_csv("chuoi_toan_truong.csv", encoding="utf-8-sig")
_ng = pd.read_csv("chuoi_theo_nganh.csv", encoding="utf-8-sig")
years       = _tt["Nam"].tolist()
toan_truong = _tt["So_trung_tuyen"].tolist()
_g = lambda n: _ng[_ng["Nganh"] == n].sort_values("Nam")["So_trung_tuyen"].tolist()
tieu_hoc = _g("Giáo dục Tiểu học (ĐH)")
ke_toan  = _g("Kế toán (ĐH)")
mam_non  = _g("Giáo dục Mầm non (ĐH)")
du_lich  = _g("Du lịch (ĐH)")

train_end = 6   # index 0-5 là train (2017-2022), 6-7 là test
colors = {"train": "#2196F3", "test": "#4CAF50", "forecast": "#F44336"}

# ═══════════════════════════════════════════════════════════════════
# HÌNH 2.2 — Chuỗi thời gian toàn trường
# ═══════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(years[:train_end], toan_truong[:train_end],
        "o-", color=colors["train"], linewidth=2, markersize=7,
        label="Tập huấn luyện (2017–2022)")
ax.plot(years[train_end:], toan_truong[train_end:],
        "s-", color=colors["test"], linewidth=2, markersize=7,
        label="Tập kiểm tra (2023–2024)")

# Đánh dấu năm nội suy 2021
ax.axvline(x=2021, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
ax.annotate("2021\n(nội suy)", xy=(2021, 162),
            xytext=(2021.1, 200), fontsize=9, color="gray")

ax.set_xlabel("Năm", fontsize=12)
ax.set_ylabel("Số thí sinh trúng tuyển", fontsize=12)
ax.set_title("Hình 2.2: Chuỗi thời gian số thí sinh trúng tuyển toàn trường (2017–2024)",
             fontsize=12, pad=12)
ax.set_xticks(years)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("hinh_2_2_chuoi_toan_truong.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Đã xuất hinh_2_2_chuoi_toan_truong.png")

# ═══════════════════════════════════════════════════════════════════
# HÌNH 2.3 — Chuỗi thời gian theo ngành (lưới 2x2)
# ═══════════════════════════════════════════════════════════════════
nganh_data = {
    "Giáo dục Tiểu học (ĐH)": tieu_hoc,
    "Kế toán (ĐH)":            ke_toan,
    "Giáo dục Mầm non (ĐH)":  mam_non,
    "Du lịch (ĐH)":            du_lich,
}

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(
    "Hình 2.3: Chuỗi thời gian số thí sinh trúng tuyển theo ngành (2017–2024)",
    fontsize=12, y=1.01)

for ax, (ten_nganh, data) in zip(axes.flatten(), nganh_data.items()):
    ax.plot(years[:train_end], data[:train_end],
            "o-", color=colors["train"], linewidth=2, markersize=6,
            label="Train")
    ax.plot(years[train_end:], data[train_end:],
            "s-", color=colors["test"], linewidth=2, markersize=6,
            label="Test")
    ax.axvline(x=2021, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title(ten_nganh, fontsize=10)
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelsize=8, rotation=30)
    ax.set_ylabel("Số trúng tuyển", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.4)

plt.tight_layout()
plt.savefig("hinh_2_3_chuoi_theo_nganh.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Đã xuất hinh_2_3_chuoi_theo_nganh.png")

# ═══════════════════════════════════════════════════════════════════
# HÌNH 2.4 — ACF và PACF chuỗi sai phân bậc 1 toàn trường
# ═══════════════════════════════════════════════════════════════════
series_train = pd.Series(toan_truong[:train_end], index=pd.to_datetime(
    [f"{y}-01-01" for y in years[:train_end]]))
series_diff = series_train.diff().dropna()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle(
    "Hình 2.4: Biểu đồ ACF và PACF chuỗi sai phân bậc 1 — Toàn trường",
    fontsize=12)

plot_acf(series_diff, lags=2, ax=axes[0], title="ACF (lags=2)")
plot_pacf(series_diff, lags=2, ax=axes[1], title="PACF (lags=2)", method="ywm")

plt.tight_layout()
plt.savefig("hinh_2_4_acf_pacf.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Đã xuất hinh_2_4_acf_pacf.png")

# ═══════════════════════════════════════════════════════════════════
# HÌNH 2.10 — Dự báo vs thực tế (lưới 2x3, 5 chuỗi + ô trống)
# ═══════════════════════════════════════════════════════════════════
# Chạy lại grid search đơn giản để lấy giá trị dự báo
all_series = {
    "Toàn trường":             (toan_truong, (1,1,0)),
    "Giáo dục Tiểu học (ĐH)": (tieu_hoc,    (1,1,1)),
    "Kế toán (ĐH)":            (ke_toan,     (0,1,0)),
    "Giáo dục Mầm non (ĐH)":  (mam_non,     (2,1,2)),
    "Du lịch (ĐH)":            (du_lich,     (0,1,0)),
}

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle(
    "Hình 2.10: Giá trị thực tế và dự báo của các mô hình ARIMA (2023–2024)",
    fontsize=12, y=1.01)

for ax, (ten, (data, order)) in zip(axes.flatten(), all_series.items()):
    train = data[:train_end]
    test  = data[train_end:]

    try:
        model  = ARIMA(train, order=order)
        result = model.fit()
        fc     = result.get_forecast(steps=2)
        mean   = fc.predicted_mean
        ci     = fc.conf_int(alpha=0.05)
    except Exception:
        mean = [train[-1], train[-1]]
        ci   = None

    ax.plot(years[:train_end], train,
            "o-", color=colors["train"], linewidth=2, markersize=5,
            label="Thực tế (train)")
    ax.plot(years[train_end:], test,
            "s-", color=colors["test"], linewidth=2, markersize=7,
            label="Thực tế (test)")
    ax.plot(years[train_end:], mean,
            "D--", color=colors["forecast"], linewidth=2, markersize=7,
            label=f"Dự báo ARIMA{order}")
    if ci is not None:
        ax.fill_between(years[train_end:],
                        np.asarray(ci)[:, 0], np.asarray(ci)[:, 1],
                        color=colors["forecast"], alpha=0.15, label="KTC 95%")

    ax.axvline(x=years[train_end-1] + 0.5,
               color="gray", linestyle=":", linewidth=1)
    ax.set_title(ten, fontsize=9)
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.set_ylabel("Số trúng tuyển", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.35)

# Ẩn ô thứ 6 (trống)
axes[1][2].set_visible(False)

plt.tight_layout()
plt.savefig("hinh_2_10_du_bao_vs_thuc_te.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Đã xuất hinh_2_10_du_bao_vs_thuc_te.png")

print("\n✅ Hoàn tất. Kiểm tra 4 file PNG trong thư mục hiện tại.")
