import pandas as pd
import warnings
warnings.filterwarnings('ignore')

FILE = "TuyenSinh.xlsx"

# ── 1. ĐỌC DỮ LIỆU ──────────────────────────────────────────────────────────
xl = pd.ExcelFile(FILE)
print("=== CÁC SHEET TRONG FILE ===")
print(xl.sheet_names)

danh_sach = []
for nam in xl.sheet_names:
    df = pd.read_excel(FILE, sheet_name=nam)
    df.columns = df.columns.str.strip()
    df["Nam"] = int(nam)
    danh_sach.append(df)

du_lieu = pd.concat(danh_sach, ignore_index=True)

print("\n=== CẤU TRÚC DỮ LIỆU ===")
print(f"Tổng số dòng: {len(du_lieu)}")
print(f"Các cột: {list(du_lieu.columns)}")

# ── 2. LÀM SẠCH ─────────────────────────────────────────────────────────────
print("\n=== KIỂM TRA GIÁ TRỊ THIẾU ===")
print(du_lieu.isnull().sum())

print("\n=== KIỂM TRA TRÙNG LẶP ===")
so_trung = du_lieu.duplicated().sum()
print(f"Số dòng trùng lặp: {so_trung}")

# Chuẩn hóa tên ngành (xóa khoảng trắng thừa)
du_lieu["Ngành"] = du_lieu["Ngành"].str.strip()

# ── 3. TỔNG HỢP THEO NĂM (TOÀN TRƯỜNG) ─────────────────────────────────────
tong_theo_nam = (
    du_lieu.groupby("Nam")
    .size()
    .reset_index(name="So_trung_tuyen")
)
print("\n=== TỔNG SỐ TRÚNG TUYỂN THEO NĂM (TOÀN TRƯỜNG) ===")
print(tong_theo_nam.to_string(index=False))

# ── 4. TỔNG HỢP THEO NGÀNH ───────────────────────────────────────────────────
theo_nganh = (
    du_lieu.groupby(["Nam", "Ngành"])
    .size()
    .reset_index(name="So_trung_tuyen")
)

# Tính tổng mỗi ngành qua tất cả các năm để xếp hạng
tong_moi_nganh = (
    theo_nganh.groupby("Ngành")["So_trung_tuyen"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)
tong_moi_nganh.columns = ["Ngành", "Tong_qua_cac_nam"]

print("\n=== DANH SÁCH NGÀNH XẾP THEO TỔNG SỐ TRÚNG TUYỂN ===")
print(tong_moi_nganh.to_string(index=False))

# ── 5. LƯU KẾT QUẢ ───────────────────────────────────────────────────────────
tong_theo_nam.to_csv("ket_qua_tong_theo_nam.csv", index=False, encoding="utf-8-sig")
tong_moi_nganh.to_csv("ket_qua_xep_hang_nganh.csv", index=False, encoding="utf-8-sig")
theo_nganh.to_csv("ket_qua_theo_nganh_theo_nam.csv", index=False, encoding="utf-8-sig")

print("\n=== ĐÃ LƯU 3 FILE CSV ===")
print("  - ket_qua_tong_theo_nam.csv")
print("  - ket_qua_xep_hang_nganh.csv")
print("  - ket_qua_theo_nganh_theo_nam.csv")
