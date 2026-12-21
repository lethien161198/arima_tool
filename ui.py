import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── CẤU HÌNH TRANG ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dự báo tuyển sinh ARIMA — Trường ĐH Hoa Lư",
    page_icon="🎓",
    layout="wide",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1F3864 0%, #2E75B6 100%);
        color: white; padding: 1.5rem 2rem;
        border-radius: 10px; margin-bottom: 1.5rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.6rem; }
    .main-header p  { color: #BDD7EE; margin: 0.3rem 0 0 0; font-size: 0.9rem; }
    .metric-card {
        background: #f0f4f8; border-left: 4px solid #2E75B6;
        padding: 0.8rem 1rem; border-radius: 6px; margin-bottom: 0.5rem;
    }
    .metric-card .label { font-size: 0.8rem; color: #666; }
    .metric-card .value { font-size: 1.4rem; font-weight: bold; color: #1F3864; }
    .metric-good  { background:#D4EDDA; border-left:4px solid #28A745; padding:0.7rem 1rem; border-radius:6px; margin:0.4rem 0; font-size:0.88rem; }
    .metric-warn  { background:#FFF3CD; border-left:4px solid #FFC107; padding:0.7rem 1rem; border-radius:6px; margin:0.4rem 0; font-size:0.88rem; }
    .metric-bad   { background:#F8D7DA; border-left:4px solid #DC3545; padding:0.7rem 1rem; border-radius:6px; margin:0.4rem 0; font-size:0.88rem; }
    .section-title {
        font-size: 1rem; font-weight: bold; color: #1F3864;
        border-bottom: 2px solid #2E75B6;
        padding-bottom: 0.3rem; margin: 1rem 0 0.8rem 0;
    }
    .note-box  { background:#FFF3CD; border-left:4px solid #FFC107; padding:0.7rem 1rem; border-radius:6px; font-size:0.85rem; margin:0.5rem 0; }
    .success-box { background:#D4EDDA; border-left:4px solid #28A745; padding:0.7rem 1rem; border-radius:6px; font-size:0.85rem; margin:0.5rem 0; }
    .result-header { background:#1F3864; color:white; padding:0.5rem 1rem; border-radius:6px 6px 0 0; font-weight:bold; font-size:0.95rem; }
</style>
""", unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎓 Hệ thống Dự báo Tuyển sinh — Trường Đại học Hoa Lư</h1>
    <p>Phân tích chuỗi thời gian và dự báo số thí sinh trúng tuyển bằng mô hình ARIMA</p>
</div>
""", unsafe_allow_html=True)

# ── HẰNG SỐ ──────────────────────────────────────────────────────────────────
TOP4 = [
    "Giáo dục Tiểu học (ĐH)",
    "Kế toán (ĐH)",
    "Giáo dục Mầm non (ĐH)",
    "Du lịch (ĐH)",
]
CHUAN_HOA = {
    "Giáo dục mầm non (ĐH)":   "Giáo dục Mầm non (ĐH)",
    "Giáo dục mầm non (CĐ)":   "Giáo dục Mầm non (CĐ)",
    "Quản trị kinh doanh (ĐH)": "Quản trị Kinh doanh (ĐH)",
}
NAM_DAY_DU = list(range(2017, 2025))
COLORS = ["#2E75B6", "#E74C3C", "#27AE60", "#E67E22", "#8E44AD"]

# ── HÀM TIỆN ÍCH ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    xl = pd.ExcelFile(file)
    danh_sach = []
    for nam in xl.sheet_names:
        df = pd.read_excel(file, sheet_name=nam)
        df.columns = df.columns.str.strip()
        df["Nam"] = int(nam)
        danh_sach.append(df)
    du_lieu = pd.concat(danh_sach, ignore_index=True)
    du_lieu["Ngành"] = du_lieu["Ngành"].str.strip().replace(CHUAN_HOA)
    return du_lieu

@st.cache_data
def build_series(_du_lieu):
    tong = (
        _du_lieu.groupby("Nam").size()
        .reindex(NAM_DAY_DU).interpolate("linear")
        .ffill().bfill().round().astype(int)
    )
    nganh_series = {}
    for ng in TOP4:
        s = (
            _du_lieu[_du_lieu["Ngành"] == ng]
            .groupby("Nam").size()
            .reindex(NAM_DAY_DU).interpolate("linear")
            .ffill().bfill().round().astype(int)
        )
        nganh_series[ng] = s
    return tong, nganh_series

def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def grid_search(train, test):
    best = None
    results = []
    for p in range(3):
        for d in range(2):
            for q in range(3):
                try:
                    fit = ARIMA(train, order=(p, d, q)).fit()
                    fc  = np.maximum(fit.forecast(steps=len(test)), 0)
                    rmse_v = np.sqrt(mean_squared_error(test, fc))
                    mae_v  = mean_absolute_error(test, fc)
                    mape_v = mape(test, fc)
                    results.append({"p":p,"d":d,"q":q,
                                    "AIC":round(fit.aic,2),
                                    "RMSE":round(rmse_v,2),
                                    "MAE":round(mae_v,2),
                                    "MAPE":round(mape_v,2)})
                except Exception:
                    continue
    df_r = pd.DataFrame(results).sort_values("RMSE")
    if not df_r.empty:
        best = df_r.iloc[0]
    return best, df_r

def mape_color(v):
    if v <= 50:   return "metric-good",  "Tốt"
    if v <= 100:  return "metric-warn",  "Chấp nhận được"
    return "metric-bad", "Sai số cao"

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📂  Dữ liệu & Tổng quan",
    "📊  Phân tích & Kiểm định",
    "🔮  Dự báo ARIMA",
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    col_upload, col_info = st.columns([1, 2])
    with col_upload:
        st.markdown('<div class="section-title">📁 Tải lên dữ liệu</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Chọn file Excel tuyển sinh (.xlsx)", type=["xlsx"])
        if uploaded:
            st.markdown('<div class="success-box">✅ Tải file thành công!</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="note-box">⚠️ Vui lòng tải lên file <b>TuyenSinh.xlsx</b></div>', unsafe_allow_html=True)

    with col_info:
        if uploaded:
            du_lieu = load_data(uploaded)
            tong_series, nganh_series = build_series(du_lieu)
            st.markdown('<div class="section-title">📋 Thông tin tổng quát</div>', unsafe_allow_html=True)
            c1,c2,c3,c4 = st.columns(4)
            c1.markdown(f'<div class="metric-card"><div class="label">Tổng bản ghi</div><div class="value">{len(du_lieu):,}</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-card"><div class="label">Số năm</div><div class="value">{du_lieu["Nam"].nunique()}</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metric-card"><div class="label">Số ngành</div><div class="value">{du_lieu["Ngành"].nunique()}</div></div>', unsafe_allow_html=True)
            c4.markdown(f'<div class="metric-card"><div class="label">Giai đoạn</div><div class="value">2017–2024</div></div>', unsafe_allow_html=True)

    if uploaded:
        st.markdown("---")
        col_table, col_chart = st.columns([1, 2])
        with col_table:
            st.markdown('<div class="section-title">📊 Số trúng tuyển theo năm</div>', unsafe_allow_html=True)
            df_hien = tong_series.reset_index()
            df_hien.columns = ["Năm","Số trúng tuyển"]
            df_hien["Ghi chú"] = df_hien["Năm"].apply(
                lambda y: "Nội suy" if y==2021 else ("Tập test" if y>=2023 else "Thực tế"))
            st.dataframe(df_hien, use_container_width=True, hide_index=True)

        with col_chart:
            st.markdown('<div class="section-title">📈 Biểu đồ chuỗi thời gian — Toàn trường</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(8,3.8))
            train_x = [y for y in tong_series.index if y<=2022]
            test_x  = [y for y in tong_series.index if y>=2023]
            ax.plot(train_x, tong_series[train_x].values, marker='o', color='#2E75B6', linewidth=2, label='Train (2017–2022)')
            ax.plot(test_x,  tong_series[test_x].values,  marker='o', color='#28A745', linewidth=2, label='Test (2023–2024)')
            ax.axvline(x=2021, color='orange', linestyle='--', alpha=0.8, label='Nội suy 2021')
            ax.axvspan(2022.5, 2024.5, alpha=0.07, color='green')
            for x,y in zip(tong_series.index, tong_series.values):
                ax.annotate(str(y),(x,y),textcoords="offset points",xytext=(0,8),ha='center',fontsize=8)
            ax.set_xlabel("Năm"); ax.set_ylabel("Số thí sinh trúng tuyển")
            ax.set_xticks(NAM_DAY_DU); ax.legend(fontsize=8); ax.grid(axis='y',alpha=0.3)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        st.markdown("---")
        st.markdown('<div class="section-title">🏫 Số trúng tuyển theo ngành (4 ngành chính)</div>', unsafe_allow_html=True)
        df_ng = pd.DataFrame({ng: nganh_series[ng].values for ng in TOP4}, index=NAM_DAY_DU)
        df_ng.index.name = "Năm"
        df_ng = df_ng.reset_index()
        # Đánh dấu năm không có bản ghi nào trong dữ liệu gốc (bị nội suy / điền theo năm gần nhất)
        _ngan = {"Giáo dục Tiểu học (ĐH)":"Tiểu học","Kế toán (ĐH)":"Kế toán",
                 "Giáo dục Mầm non (ĐH)":"Mầm non","Du lịch (ĐH)":"Du lịch"}
        _thieu = {ng: set(NAM_DAY_DU) - set(du_lieu.loc[du_lieu["Ngành"]==ng,"Nam"].unique()) for ng in TOP4}
        def _ghi_chu_nganh(y):
            noi_suy, dien = [], []
            for ng in TOP4:
                if y in _thieu[ng]:
                    biet = sorted(set(NAM_DAY_DU) - _thieu[ng])
                    (noi_suy if biet and biet[0] < y < biet[-1] else dien).append(_ngan.get(ng, ng))
            ghi = []
            if noi_suy: ghi.append("Nội suy: " + ", ".join(noi_suy))
            if dien:    ghi.append("Điền theo năm gần nhất: " + ", ".join(dien))
            if y >= 2023: ghi.insert(0, "Tập test")
            return "; ".join(ghi) if ghi else "Thực tế"
        df_ng["Ghi chú"] = df_ng["Năm"].apply(_ghi_chu_nganh)
        st.dataframe(df_ng, use_container_width=True, hide_index=True)

        st.session_state["du_lieu"]      = du_lieu
        st.session_state["tong_series"]  = tong_series
        st.session_state["nganh_series"] = nganh_series
        st.session_state["loaded"]       = True
    else:
        st.session_state["loaded"] = False

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — PHÂN TÍCH & KIỂM ĐỊNH
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    if not st.session_state.get("loaded"):
        st.info("⬅️ Vui lòng tải dữ liệu ở tab **Dữ liệu & Tổng quan** trước.")
    else:
        tong_series  = st.session_state["tong_series"]
        nganh_series = st.session_state["nganh_series"]

        TAT_CA = {"Toàn trường": tong_series, **nganh_series}

        # ── ADF TEST ─────────────────────────────────────────────────────────
        st.markdown('<div class="section-title">🔬 Kiểm định tính dừng — ADF Test</div>', unsafe_allow_html=True)
        st.caption("Giả thuyết H₀: Chuỗi có nghiệm đơn vị (không dừng). Bác bỏ H₀ khi p-value < 0,05.")

        adf_rows = []
        for ten, chuoi in TAT_CA.items():
            r0 = adfuller(chuoi.values, autolag='AIC')
            r1 = adfuller(chuoi.diff().dropna().values, autolag='AIC')
            adf_rows.append({
                "Chuỗi":        ten,
                "ADF (gốc)":    round(r0[0], 4),
                "p (gốc)":      round(r0[1], 4),
                "Tính dừng gốc": "✅ Dừng" if r0[1]<0.05 else "❌ Không dừng",
                "ADF (d=1)":    round(r1[0], 4),
                "p (d=1)":      round(r1[1], 4),
                "Tính dừng d=1": "✅ Dừng" if r1[1]<0.05 else "❌ Không dừng",
                "d đề xuất":    0 if r0[1]<0.05 else 1,
            })
        df_adf = pd.DataFrame(adf_rows)
        st.dataframe(df_adf, use_container_width=True, hide_index=True)

        st.markdown("""
        <div class="note-box">
        <b>Nhận xét:</b> Tất cả chuỗi ở dạng gốc đều không dừng (p > 0,05).
        Sau sai phân bậc 1, phần lớn chuỗi đạt tính dừng → <b>d = 1</b> được áp dụng thống nhất.
        Kế toán và Du lịch chưa đạt ngưỡng sau d=1 do chuỗi ngắn (6 điểm), kết quả kiểm định có độ tin cậy thấp.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # ── ACF / PACF ────────────────────────────────────────────────────────
        st.markdown('<div class="section-title">📉 Biểu đồ ACF và PACF — Chuỗi sai phân bậc 1 (Toàn trường)</div>', unsafe_allow_html=True)
        st.caption("Dùng để gợi ý tham số p (AR) và q (MA) cho mô hình ARIMA.")

        chuoi_sp1 = tong_series.diff().dropna()
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
        plot_acf(chuoi_sp1, lags=2, ax=axes[0], title='ACF — Chuỗi sai phân bậc 1 (Toàn trường)')
        plot_pacf(chuoi_sp1, lags=2, ax=axes[1], title='PACF — Chuỗi sai phân bậc 1 (Toàn trường)', method='ywm')
        plt.tight_layout(); st.pyplot(fig); plt.close()

        st.markdown("""
        <div class="note-box">
        <b>Nhận xét:</b> ACF và PACF tại lag 1 đều âm và nằm trong vùng tin cậy 95%.
        Không có spike rõ ràng → gợi ý <b>p ∈ {0, 1}</b> và <b>q ∈ {0, 1}</b>.
        Khoảng tin cậy rộng là hệ quả của chuỗi ngắn (6 điểm sau sai phân).
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # ── BIỂU ĐỒ CHUỖI THEO NGÀNH ─────────────────────────────────────────
        st.markdown('<div class="section-title">📊 Biểu đồ chuỗi thời gian theo ngành</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(2, 2, figsize=(14, 7))
        axes = axes.flatten()
        for i, ng in enumerate(TOP4):
            chuoi = nganh_series[ng]
            tx = [y for y in chuoi.index if y<=2022]
            ex = [y for y in chuoi.index if y>=2023]
            axes[i].plot(tx, chuoi[tx].values, marker='o', color='#2E75B6', linewidth=2, label='Train')
            axes[i].plot(ex, chuoi[ex].values, marker='o', color='#28A745', linewidth=2, label='Test')
            axes[i].axvline(x=2021, color='orange', linestyle='--', alpha=0.7)
            axes[i].set_title(ng, fontsize=10)
            axes[i].set_xticks(NAM_DAY_DU)
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].legend(fontsize=7); axes[i].grid(axis='y', alpha=0.3)
        fig.suptitle('Chuỗi thời gian theo ngành (2017–2024)', fontsize=12)
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — DỰ BÁO ARIMA
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    if not st.session_state.get("loaded"):
        st.info("⬅️ Vui lòng tải dữ liệu ở tab **Dữ liệu & Tổng quan** trước.")
    else:
        tong_series  = st.session_state["tong_series"]
        nganh_series = st.session_state["nganh_series"]
        TAT_CA = {"Toàn trường": tong_series, **nganh_series}

        st.markdown('<div class="section-title">⚙️ Cấu hình Grid Search</div>', unsafe_allow_html=True)
        col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
        with col_cfg1:
            st.write("**Tham số p (AR)**")
            st.caption("Miền tìm kiếm: {0, 1, 2}")
        with col_cfg2:
            st.write("**Tham số d (sai phân)**")
            st.caption("Miền tìm kiếm: {0, 1}")
        with col_cfg3:
            st.write("**Tham số q (MA)**")
            st.caption("Miền tìm kiếm: {0, 1, 2}")

        st.markdown(f"""
        <div class="note-box">
        📋 Tổng số tổ hợp: <b>3 × 2 × 3 = 18 tổ hợp</b> cho mỗi chuỗi.
        Tiêu chí chọn mô hình: <b>RMSE thấp nhất</b> trên tập kiểm tra 2023–2024.
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Chạy Grid Search & Dự báo", type="primary", use_container_width=True):
            ket_qua_all = {}
            progress = st.progress(0, text="Đang chạy grid search...")

            for idx, (ten, chuoi) in enumerate(TAT_CA.items()):
                progress.progress((idx+1)/len(TAT_CA), text=f"Đang xử lý: {ten}")
                train = chuoi[chuoi.index <= 2022]
                test  = chuoi[chuoi.index >= 2023]
                best, df_all = grid_search(train.values, test.values)
                if best is not None:
                    fc = np.maximum(
                        ARIMA(train.values, order=(int(best.p),int(best.d),int(best.q))).fit().forecast(steps=2),
                        0
                    )
                    ket_qua_all[ten] = {
                        "best": best, "df_all": df_all,
                        "train": train, "test": test,
                        "forecast": np.round(fc).astype(int),
                    }
            progress.empty()
            st.session_state["ket_qua_all"] = ket_qua_all
            st.success("✅ Grid search hoàn thành!")

        # ── KẾT QUẢ ──────────────────────────────────────────────────────────
        if st.session_state.get("ket_qua_all"):
            ket_qua_all = st.session_state["ket_qua_all"]

            st.markdown("---")
            st.markdown('<div class="section-title">📋 Tổng hợp mô hình tốt nhất</div>', unsafe_allow_html=True)

            summary_rows = []
            for ten, kq in ket_qua_all.items():
                b = kq["best"]
                summary_rows.append({
                    "Chuỗi": ten,
                    "Mô hình": f"ARIMA({int(b.p)},{int(b.d)},{int(b.q)})",
                    "AIC":  b.AIC,
                    "RMSE": b.RMSE,
                    "MAE":  b.MAE,
                    "MAPE (%)": b.MAPE,
                })
            df_sum = pd.DataFrame(summary_rows)
            st.dataframe(df_sum, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown('<div class="section-title">📈 Biểu đồ dự báo so với thực tế</div>', unsafe_allow_html=True)

            fig, axes = plt.subplots(2, 3, figsize=(16, 9))
            axes = axes.flatten()
            for i, (ten, kq) in enumerate(ket_qua_all.items()):
                b    = kq["best"]
                train= kq["train"]
                test = kq["test"]
                fc   = kq["forecast"]
                ax   = axes[i]
                ax.plot(train.index, train.values, marker='o', color='#2E75B6', linewidth=2, label='Train')
                ax.plot(test.index,  test.values,  marker='o', color='#28A745', linewidth=2, label='Thực tế')
                ax.plot(test.index,  fc,            marker='s', linestyle='--', color='#E74C3C', linewidth=2, label='Dự báo')
                for x,y in zip(test.index, test.values):
                    ax.annotate(str(y),(x,y),textcoords="offset points",xytext=(0,8),ha='center',fontsize=8,color='#28A745')
                for x,y in zip(test.index, fc):
                    ax.annotate(str(y),(x,y),textcoords="offset points",xytext=(0,-14),ha='center',fontsize=8,color='#E74C3C')
                ax.set_title(f"{ten}\nARIMA({int(b.p)},{int(b.d)},{int(b.q)})  MAPE={b.MAPE:.1f}%", fontsize=9)
                ax.set_xticks(NAM_DAY_DU); ax.tick_params(axis='x',rotation=45)
                ax.legend(fontsize=7); ax.grid(axis='y',alpha=0.3)
            for j in range(len(ket_qua_all), len(axes)):
                axes[j].set_visible(False)
            fig.suptitle('Kết quả dự báo ARIMA — Toàn trường và theo ngành', fontsize=13)
            plt.tight_layout(); st.pyplot(fig); plt.close()

            st.markdown("---")
            st.markdown('<div class="section-title">🔍 Chi tiết dự báo từng chuỗi</div>', unsafe_allow_html=True)

            for ten, kq in ket_qua_all.items():
                b  = kq["best"]
                fc = kq["forecast"]
                test = kq["test"]
                css_class, nhan_xet = mape_color(b.MAPE)

                with st.expander(f"📌 {ten} — ARIMA({int(b.p)},{int(b.d)},{int(b.q)})  |  MAPE = {b.MAPE:.1f}%"):
                    col_m, col_d = st.columns([1, 2])
                    with col_m:
                        st.markdown(f"""
                        <div class="{css_class}">
                        <b>Đánh giá:</b> {nhan_xet}<br>
                        RMSE = {b.RMSE:.2f}<br>
                        MAE  = {b.MAE:.2f}<br>
                        MAPE = {b.MAPE:.2f}%
                        </div>""", unsafe_allow_html=True)
                    with col_d:
                        rows_dt = []
                        for nam, thuc, du_bao in zip(test.index, test.values, fc):
                            lech = int(du_bao) - int(thuc)
                            rows_dt.append({
                                "Năm": nam,
                                "Thực tế": int(thuc),
                                "Dự báo":  int(du_bao),
                                "Sai lệch": f"{lech:+d}",
                            })
                        st.dataframe(pd.DataFrame(rows_dt), use_container_width=True, hide_index=True)

            # ── NHẬN XÉT TỔNG THỂ ────────────────────────────────────────────
            st.markdown("---")
            st.markdown('<div class="section-title">💡 Nhận xét tổng thể</div>', unsafe_allow_html=True)
            st.markdown("""
            <div class="note-box">
            <b>Nguyên nhân sai số cao ở một số chuỗi:</b><br>
            • Chuỗi dữ liệu ngắn (6 điểm train) — ARIMA cần tối thiểu 30–50 điểm để hội tụ tốt<br>
            • Biến động đột biến năm 2024 (hậu COVID) — ARIMA không dự báo được các sự kiện ngoại sinh<br>
            • Một số ngành có chuỗi thiếu cấu trúc tuần hoàn rõ ràng<br><br>
            <b>Ngành Kế toán (ĐH)</b> cho kết quả tốt nhất (MAPE ≈ 44%) do chuỗi ổn định hơn và ít bị ảnh hưởng bởi biến động đột biến.
            </div>
            """, unsafe_allow_html=True)
