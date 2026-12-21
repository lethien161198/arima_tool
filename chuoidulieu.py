import pandas as pd
import warnings
warnings.filterwarnings('ignore')

FILE = "TuyenSinh.xlsx"

# ── 1. ĐỌC VÀ GỘP DỮ LIỆU ───────────────────────────────────────────────────
xl = pd.ExcelFile(FILE)
danh_sach = []
for nam in xl.sheet_names:
    df = pd.read_excel(FILE, sheet_name=nam)
    df.columns = df.columns.str.strip()
    df["Nam"] = int(nam)
    danh_sach.append(df)

du_lieu = pd.concat(danh_sach, ignore_index=True)
du_lieu["Ngành"] = du_lieu["Ngành"].str.strip()

# ── 2. CHUẨN HÓA TÊN NGÀNH ───────────────────────────────────────────────────
chuan_hoa = {
    "Giáo dục mầm non (ĐH)": "Giáo dục Mầm non (ĐH)",
    "Giáo dục mầm non (CĐ)": "Giáo dục Mầm non (CĐ)",
    "Quản trị kinh doanh (ĐH)": "Quản trị Kinh doanh (ĐH)",
}
du_lieu["Ngành"] = du_lieu["Ngành"].replace(chuan_hoa)

print("=== SAU CHUẨN HÓA — KIỂM TRA TÊN NGÀNH ===")
print(du_lieu["Ngành"].value_counts().to_string())

# ── 3. CHỌN TOP 5 NGÀNH ──────────────────────────────────────────────────────
TOP5 = [
    "Giáo dục Tiểu học (ĐH)",
    "Kế toán (ĐH)",
    "Giáo dục Mầm non (ĐH)",
    "Du lịch (ĐH)",
    "Việt Nam học (ĐH)",
]

# ── 4. XÂY DỰNG CHUỖI THỜI GIAN TOÀN TRƯỜNG ─────────────────────────────────
NAM_DAY_DU = list(range(2017, 2025))  # 2017–2024

tong_theo_nam = (
    du_lieu.groupby("Nam")
    .size()
    .reindex(NAM_DAY_DU)
    .reset_index()
)
tong_theo_nam.columns = ["Nam", "So_trung_tuyen"]

# Nội suy tuyến tính năm 2021
tong_theo_nam["So_trung_tuyen"] = (
    tong_theo_nam["So_trung_tuyen"]
    .interpolate(method="linear")
    .round()
    .astype(int)
)

print("\n=== CHUỖI THỜI GIAN TOÀN TRƯỜNG (đã nội suy 2021) ===")
print(tong_theo_nam.to_string(index=False))
print("  * Năm 2021 được nội suy tuyến tính từ 2020 và 2022")

# ── 5. XÂY DỰNG CHUỖI THỜI GIAN THEO NGÀNH ──────────────────────────────────
theo_nganh = (
    du_lieu[du_lieu["Ngành"].isin(TOP5)]
    .groupby(["Nam", "Ngành"])
    .size()
    .reset_index(name="So_trung_tuyen")
)

ket_qua_nganh = []
print("\n=== CHUỖI THỜI GIAN THEO TỪNG NGÀNH (đã nội suy 2021) ===")

for nganh in TOP5:
    df_n = (
        theo_nganh[theo_nganh["Ngành"] == nganh]
        .set_index("Nam")["So_trung_tuyen"]
        .reindex(NAM_DAY_DU)
    )

    # Nội suy tuyến tính (chỉ điền được giá trị nằm giữa hai điểm đã biết)
    df_n = df_n.interpolate(method="linear")

    # Điền NaN còn lại ở đầu/cuối bằng giá trị lân cận (forward/backward fill)
    df_n = df_n.ffill().bfill()

    df_n = df_n.round().astype(int)
    df_n = df_n.reset_index()
    df_n.columns = ["Nam", "So_trung_tuyen"]
    df_n["Nganh"] = nganh
    ket_qua_nganh.append(df_n)

    print(f"\n  [{nganh}]")
    print(df_n.to_string(index=False))

df_nganh_all = pd.concat(ket_qua_nganh, ignore_index=True)

# ── 6. PHÂN CHIA TRAIN / TEST ─────────────────────────────────────────────────
print("\n=== PHÂN CHIA TRAIN / TEST ===")
print("  Train: 2017–2022 (6 năm)")
print("  Test : 2023–2024 (2 năm)")

train_tong = tong_theo_nam[tong_theo_nam["Nam"] <= 2022]
test_tong  = tong_theo_nam[tong_theo_nam["Nam"] >= 2023]
print("\n  [Toàn trường — Train]")
print(train_tong.to_string(index=False))
print("\n  [Toàn trường — Test]")
print(test_tong.to_string(index=False))

# ── 7. LƯU KẾT QUẢ ───────────────────────────────────────────────────────────
tong_theo_nam.to_csv("chuoi_toan_truong.csv", index=False, encoding="utf-8-sig")
df_nganh_all.to_csv("chuoi_theo_nganh.csv", index=False, encoding="utf-8-sig")

print("\n=== ĐÃ LƯU ===")
print("  - chuoi_toan_truong.csv")
print("  - chuoi_theo_nganh.csv")
