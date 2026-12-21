"""
du_bao_va_danh_gia.py
─────────────────────────────────────────────────────────────────────────
Sinh số liệu cho Mục 2.3.4 (Đánh giá mô hình dự báo) trong luận văn:
    • Hình 2.X (forecast_2023_2024.png) — Thực tế vs dự báo + CI 95%
    • Bảng 2.29 (bang_2_29_chi_so_danh_gia.csv) — RMSE/MAE/MAPE
    • Bảng 2.30 (bang_2_30_so_sanh_naive.csv) — ARIMA vs Naive

Đầu vào: chuoi_toan_truong.csv, chuoi_theo_nganh.csv (cùng thư mục)
Chạy:    Right-click → Run trong IntelliJ (dùng venv hiện có)
─────────────────────────────────────────────────────────────────────────
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── 1. THAM SỐ TỐI ƯU (từ kết quả grid search — Bảng 2.28) ──────────────
BEST_ORDERS = {
    "Toàn trường":            (1, 1, 0),
    "Giáo dục Tiểu học (ĐH)": (1, 1, 1),
    "Kế toán (ĐH)":           (0, 1, 0),
    "Giáo dục Mầm non (ĐH)":  (2, 1, 2),
    "Du lịch (ĐH)":           (0, 1, 0),
}
# Thứ tự hiển thị (5 chuỗi — loại Việt Nam học, QTKD theo thiết kế luận văn)
SERIES_ORDER = list(BEST_ORDERS.keys())

# ── 2. ĐỌC DỮ LIỆU ──────────────────────────────────────────────────────
def load_series():
    """Trả về dict {ten_chuoi: pd.Series index=Năm}."""
    df_tt = pd.read_csv("chuoi_toan_truong.csv", encoding="utf-8-sig")
    df_ng = pd.read_csv("chuoi_theo_nganh.csv",   encoding="utf-8-sig")

    chuoi = {"Toàn trường": pd.Series(
        df_tt["So_trung_tuyen"].values,
        index=df_tt["Nam"].values,
        name="Toàn trường",
    )}
    for ten in SERIES_ORDER[1:]:
        sub = df_ng[df_ng["Nganh"] == ten].sort_values("Nam")
        chuoi[ten] = pd.Series(
            sub["So_trung_tuyen"].values,
            index=sub["Nam"].values,
            name=ten,
        )
    return chuoi

# ── 3. HÀM ĐÁNH GIÁ — KHỚP arima_gridsearch.py ─────────────────────────
def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def metrics(y_true, y_pred):
    return (
        np.sqrt(mean_squared_error(y_true, y_pred)),
        mean_absolute_error(y_true, y_pred),
        mape(y_true, y_pred),
    )

# ── 4. FIT ARIMA + DỰ BÁO + CI 95% ─────────────────────────────────────
def fit_forecast(train, order, steps):
    model = ARIMA(train.values, order=order)
    fit   = model.fit()
    fc    = fit.get_forecast(steps=steps)

    mean   = np.maximum(fc.predicted_mean, 0)
    mean_i = np.round(mean).astype(int)              # chỉ để hiển thị
    ci     = fc.conf_int(alpha=0.05)
    lower  = np.maximum(ci[:, 0], 0)
    upper  = np.maximum(ci[:, 1], 0)
    return mean_i, lower, upper, mean

# ── 5. CHẠY DỰ BÁO ─────────────────────────────────────────────────────
chuoi_all = load_series()
rows_29, rows_30 = [], []
forecast_store = {}

print("=" * 72)
print("ĐÁNH GIÁ MÔ HÌNH DỰ BÁO — 5 CHUỖI THỜI GIAN")
print("=" * 72)

for ten in SERIES_ORDER:
    s     = chuoi_all[ten]
    train = s[s.index <= 2022]
    test  = s[s.index >= 2023]
    order = BEST_ORDERS[ten]

    # ARIMA
    fc, lo, up, fc_raw = fit_forecast(train, order, steps=len(test))
    rmse, mae, mp   = metrics(test.values, fc_raw)

    # Naive (dự báo = giá trị 2022 cho cả 2 năm)
    naive_pred      = np.full(len(test), train.iloc[-1])
    rmse_n, mae_n, mp_n = metrics(test.values, naive_pred)

    forecast_store[ten] = {
        "train": train, "test": test, "fc": fc, "lo": lo, "up": up,
        "order": order, "naive": naive_pred,
    }
    rows_29.append({
        "Chuỗi thời gian": ten,
        "Mô hình": f"ARIMA({order[0]},{order[1]},{order[2]})",
        "RMSE": round(rmse, 2),
        "MAE":  round(mae,  2),
        "MAPE (%)": round(mp, 2),
    })
    delta = round(rmse, 2) - round(rmse_n, 2)
    if abs(delta) < 0.01:
        ket_luan = "Tương đương"
    elif delta < 0:
        ket_luan = "ARIMA tốt hơn"
    else:
        ket_luan = "Naive tốt hơn"
    rows_30.append({
        "Chuỗi thời gian": ten,
        "RMSE ARIMA": round(rmse,   2),
        "RMSE Naive": round(rmse_n, 2),
        "Chênh lệch": round(delta,  2),
        "Kết luận":   ket_luan,
    })

    print(f"\n[{ten}]  ARIMA{order}")
    print(f"  Train (2017–2022): {list(train.values)}")
    print(f"  Test  (2023–2024): {list(test.values)}")
    print(f"  Dự báo:            {list(fc)}")
    print(f"  ARIMA → RMSE={rmse:7.2f}  MAE={mae:7.2f}  MAPE={mp:7.2f}%")
    print(f"  Naive → RMSE={rmse_n:7.2f}  MAE={mae_n:7.2f}  MAPE={mp_n:7.2f}%")

# ── 6. XUẤT BẢNG CSV ───────────────────────────────────────────────────
df_29 = pd.DataFrame(rows_29)
df_30 = pd.DataFrame(rows_30)
df_29.to_csv("bang_2_29_chi_so_danh_gia.csv",  index=False, encoding="utf-8-sig")
df_30.to_csv("bang_2_30_so_sanh_naive.csv",    index=False, encoding="utf-8-sig")

print("\n" + "=" * 72)
print("BẢNG 2.29 — CHỈ SỐ ĐÁNH GIÁ")
print("=" * 72)
print(df_29.to_string(index=False))

print("\n" + "=" * 72)
print("BẢNG 2.30 — SO SÁNH VỚI NAIVE")
print("=" * 72)
print(df_30.to_string(index=False))

# ── 7. VẼ HÌNH 2.X — 3x2 grid, đường thực tế + dự báo + CI 95% ──────────
fig, axes = plt.subplots(3, 2, figsize=(13, 12))
axes = axes.flatten()
years_train = list(range(2017, 2023))
years_test  = [2023, 2024]
years_all   = years_train + years_test

for idx, ten in enumerate(SERIES_ORDER):
    d  = forecast_store[ten]
    ax = axes[idx]

    actual = list(d["train"].values) + list(d["test"].values)

    ax.plot(years_all, actual, "o-", color="#1f4e79",
            linewidth=2, markersize=6, label="Thực tế")
    ax.plot(years_test, d["fc"], "s--", color="#c0504d",
            linewidth=2, markersize=7, label="Dự báo ARIMA")
    ax.fill_between(years_test, d["lo"], d["up"],
                    color="#c0504d", alpha=0.18, label="CI 95%")
    ax.axvline(2022.5, color="gray", linestyle=":", linewidth=1)

    # nhãn giá trị
    for x, y in zip(years_test, d["test"].values):
        ax.annotate(str(int(y)), (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#1f4e79")
    for x, y in zip(years_test, d["fc"]):
        ax.annotate(str(int(y)), (x, y), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8, color="#c0504d")

    o = d["order"]
    ax.set_title(f"{ten} — ARIMA({o[0]},{o[1]},{o[2]})",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Số thí sinh trúng tuyển")
    ax.set_xticks(years_all)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

axes[5].axis("off")  # ẩn ô trống

fig.suptitle("Giá trị thực tế và giá trị dự báo của các mô hình ARIMA "
             "giai đoạn 2023–2024",
             fontsize=13, fontweight="bold", y=1.00)
fig.tight_layout()
fig.savefig("forecast_2023_2024.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nĐã lưu:")
print("  • forecast_2023_2024.png")
print("  • bang_2_29_chi_so_danh_gia.csv")
print("  • bang_2_30_so_sanh_naive.csv")
