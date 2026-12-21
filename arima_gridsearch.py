import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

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

# ── 2. HÀM TÍNH MAPE ─────────────────────────────────────────────────────────
def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ── 3. HÀM GRID SEARCH ARIMA ─────────────────────────────────────────────────
def grid_search_arima(train, test, ten):
    p_range = range(0, 3)
    d_range = range(0, 2)
    q_range = range(0, 3)

    ket_qua = []
    for p in p_range:
        for d in d_range:
            for q in q_range:
                try:
                    model = ARIMA(train, order=(p, d, q))
                    fit   = model.fit()
                    # Dự báo n bước = độ dài test
                    forecast = fit.forecast(steps=len(test))
                    forecast = np.maximum(forecast, 0)  # không âm

                    rmse_val = np.sqrt(mean_squared_error(test, forecast))
                    mae_val  = mean_absolute_error(test, forecast)
                    mape_val = mape(test, forecast)
                    aic_val  = fit.aic

                    ket_qua.append({
                        "p": p, "d": d, "q": q,
                        "AIC":  round(aic_val,  2),
                        "RMSE": round(rmse_val, 2),
                        "MAE":  round(mae_val,  2),
                        "MAPE": round(mape_val, 2),
                    })
                except Exception:
                    continue

    df_kq = pd.DataFrame(ket_qua).sort_values("RMSE")
    print(f"\n  Top 5 tham số tốt nhất [{ten}]:")
    print(df_kq.head(5).to_string(index=False))
    return df_kq.iloc[0]  # trả về hàng RMSE thấp nhất

# ── 4. CHẠY GRID SEARCH VÀ HUẤN LUYỆN ───────────────────────────────────────
print("=" * 70)
print("GRID SEARCH ARIMA — KẾT QUẢ TỐT NHẤT")
print("=" * 70)

ket_qua_cuoi = {}
for ten, chuoi in TAT_CA.items():
    train = chuoi[chuoi.index <= 2022]
    test  = chuoi[chuoi.index >= 2023]
    best  = grid_search_arima(train, test, ten)
    ket_qua_cuoi[ten] = best

# ── 5. TỔNG HỢP KẾT QUẢ TỐT NHẤT ────────────────────────────────────────────
print("\n" + "=" * 70)
print("TỔNG HỢP MÔ HÌNH TỐT NHẤT")
print("=" * 70)
print(f"  {'Chuỗi':<35} | (p,d,q)   |   AIC  |  RMSE  |  MAE  | MAPE%")
print("-" * 70)
for ten, row in ket_qua_cuoi.items():
    print(f"  {ten:<35} | ({int(row.p)},{int(row.d)},{int(row.q)})     "
          f"| {row.AIC:6.1f} | {row.RMSE:6.1f} | {row.MAE:5.1f} | {row.MAPE:.1f}%")

# ── 6. VẼ BIỂU ĐỒ DỰ BÁO ────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for i, (ten, chuoi) in enumerate(TAT_CA.items()):
    train = chuoi[chuoi.index <= 2022]
    test  = chuoi[chuoi.index >= 2023]
    row   = ket_qua_cuoi[ten]

    model   = ARIMA(train, order=(int(row.p), int(row.d), int(row.q)))
    fit     = model.fit()
    forecast_raw = np.maximum(fit.forecast(steps=len(test)), 0)
    forecast = np.round(forecast_raw).astype(int)

    ax = axes[i]
    ax.plot(train.index, train.values,
            marker='o', color='steelblue', label='Train')
    ax.plot(test.index, test.values,
            marker='o', color='green', label='Thực tế (test)')
    ax.plot(test.index, forecast,
            marker='s', linestyle='--', color='red', label='Dự báo')

    # Gán nhãn giá trị
    for x, y in zip(test.index, test.values):
        ax.annotate(str(y), (x, y), textcoords="offset points",
                    xytext=(0, 8), ha='center', fontsize=8, color='green')
    for x, y in zip(test.index, forecast):
        ax.annotate(str(y), (x, y), textcoords="offset points",
                    xytext=(0, -14), ha='center', fontsize=8, color='red')

    mape_val = mape(test.values, forecast_raw)  # khớp Bảng 3.7 (dự báo chưa làm tròn)
    ax.set_title(f"{ten}\nARIMA({int(row.p)},{int(row.d)},{int(row.q)})  "
                 f"MAPE={mape_val:.1f}%", fontsize=9)
    ax.set_xticks(range(2017, 2025))
    ax.tick_params(axis='x', rotation=45)
    ax.legend(fontsize=7)
    ax.grid(axis='y', alpha=0.3)

for j in range(len(TAT_CA), len(axes)):
    axes[j].set_visible(False)

fig.suptitle('Kết quả dự báo ARIMA — Toàn trường và theo ngành', fontsize=13)
plt.tight_layout()
plt.savefig('bieu_do_du_bao_arima.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nĐã lưu: bieu_do_du_bao_arima.png")

# ── 7. IN CHI TIẾT GIÁ TRỊ DỰ BÁO SO VỚI THỰC TẾ ───────────────────────────
print("\n" + "=" * 70)
print("CHI TIẾT DỰ BÁO SO VỚI THỰC TẾ")
print("=" * 70)
for ten, chuoi in TAT_CA.items():
    train = chuoi[chuoi.index <= 2022]
    test  = chuoi[chuoi.index >= 2023]
    row   = ket_qua_cuoi[ten]

    model    = ARIMA(train, order=(int(row.p), int(row.d), int(row.q)))
    fit      = model.fit()
    forecast = np.maximum(fit.forecast(steps=len(test)), 0)
    forecast = np.round(forecast).astype(int)

    print(f"\n  [{ten}]  ARIMA({int(row.p)},{int(row.d)},{int(row.q)})")
    print(f"  {'Năm':<6} | {'Thực tế':>8} | {'Dự báo':>8} | {'Sai lệch':>10}")
    print(f"  {'-'*40}")
    for nam, thuc, du in zip(test.index, test.values, forecast):
        lech = int(du) - int(thuc)
        print(f"  {nam:<6} | {thuc:>8} | {du:>8} | {lech:>+10}")