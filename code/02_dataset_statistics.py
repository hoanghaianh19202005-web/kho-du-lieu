from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "car_sales_data.csv",
    BASE_DIR / "car_sales_data.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500_000

# Ánh xạ hãng xe - dòng xe chuẩn ngoài thực tế để kiểm định tính nhất quán miền giá trị
CANONICAL_MAKE_MODEL = {
    "Chevrolet": "Silverado",
    "Ford": "F-150",
    "Honda": "Civic",
    "Nissan": "Altima",
    "Toyota": "Corolla",
}

print("=" * 72)
print("THONG KE MO TA VA KIEM DINH CHAT LUONG BO DU LIEU BAN HANG O TO")
print("=" * 72)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay tep du lieu: {DATA_PATH}")

total_rows = 0
missing_counts = None
column_names = []
data_types = {}
in_chunk_duplicate_count = 0
row_hash_parts = []

monthly_parts = []
make_model_parts = []
unique_salespersons = set()
unique_customers = set()
min_date = None
max_date = None

sum_price = 0.0
sum_comm = 0.0
min_price = float("inf")
max_price = float("-inf")
max_comm_formula_diff = 0.0

for chunk_idx, chunk in enumerate(pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE), start=1):
    total_rows += len(chunk)

    if missing_counts is None:
        column_names = list(chunk.columns)
        missing_counts = pd.Series(0, index=column_names, dtype="int64")
        data_types = {col: str(dtype) for col, dtype in chunk.dtypes.items()}

    missing_counts += chunk.isna().sum()
    in_chunk_duplicate_count += int(chunk.duplicated().sum())
    row_hash_parts.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64))

    unique_salespersons.update(chunk["Salesperson"].dropna().unique())
    unique_customers.update(chunk["Customer Name"].dropna().unique())

    dates = pd.to_datetime(chunk["Date"])
    c_min, c_max = dates.min(), dates.max()
    min_date = c_min if min_date is None else min(min_date, c_min)
    max_date = c_max if max_date is None else max(max_date, c_max)

    sum_price += float(chunk["Sale Price"].sum())
    sum_comm += float(chunk["Commission Earned"].sum())
    min_price = min(min_price, float(chunk["Sale Price"].min()))
    max_price = max(max_price, float(chunk["Sale Price"].max()))

    formula_diff = (chunk["Sale Price"] * chunk["Commission Rate"] - chunk["Commission Earned"]).abs().max()
    max_comm_formula_diff = max(max_comm_formula_diff, float(formula_diff))

    chunk["Month"] = dates.dt.to_period("M").astype(str)
    m_agg = chunk.groupby("Month", as_index=False).agg(
        so_giao_dich=("Sale Price", "count"),
        tong_doanh_so=("Sale Price", "sum"),
        tong_hoa_hong=("Commission Earned", "sum"),
    )
    monthly_parts.append(m_agg)

    mm_agg = chunk.groupby(["Car Make", "Car Model"], as_index=False).agg(
        so_xe_ban=("Sale Price", "count"),
        tong_doanh_so=("Sale Price", "sum"),
        tong_hoa_hong=("Commission Earned", "sum"),
    )
    make_model_parts.append(mm_agg)

    print(f"Da xu ly chunk {chunk_idx}: {len(chunk):,} dong")

# Kiểm tra trùng lặp xuyên toàn bộ các chunk bằng mã băm 64-bit
all_hashes = np.concatenate(row_hash_parts)
potential_hash_collisions = int(len(all_hashes) - len(np.unique(all_hashes)))
if potential_hash_collisions == 0:
    global_duplicate_rows = 0
else:
    # Nếu có va chạm hash, kiểm tra chính xác trên toàn bảng
    full_check_df = pd.read_csv(DATA_PATH)
    global_duplicate_rows = int(full_check_df.duplicated().sum())
    del full_check_df

monthly_df = (
    pd.concat(monthly_parts, ignore_index=True)
    .groupby("Month", as_index=False)
    .sum()
    .sort_values("Month")
)
monthly_df["gia_ban_tb"] = (monthly_df["tong_doanh_so"] / monthly_df["so_giao_dich"]).round(2)

make_model_df = (
    pd.concat(make_model_parts, ignore_index=True)
    .groupby(["Car Make", "Car Model"], as_index=False)
    .sum()
    .sort_values("tong_doanh_so", ascending=False)
)
make_model_df["gia_ban_tb"] = (make_model_df["tong_doanh_so"] / make_model_df["so_xe_ban"]).round(2)
make_model_df["tong_hoa_hong"] = make_model_df["tong_hoa_hong"].round(2)
make_model_df["la_to_hop_hang_dong_thuc_te"] = make_model_df.apply(
    lambda r: CANONICAL_MAKE_MODEL.get(r["Car Make"]) == r["Car Model"], axis=1
)

canonical_rows = int(make_model_df.loc[make_model_df["la_to_hop_hang_dong_thuc_te"], "so_xe_ban"].sum())
synthetic_cross_rows = int(total_rows - canonical_rows)

validity_audit_df = pd.DataFrame([
    {
        "nhom_kiem_dinh": "Tổ hợp Hãng - Dòng xe khớp thực tế (5 cặp chuẩn)",
        "so_to_hop": int(make_model_df["la_to_hop_hang_dong_thuc_te"].sum()),
        "so_giao_dich": canonical_rows,
        "ty_le_phan_tram": round(canonical_rows / total_rows * 100, 2),
    },
    {
        "nhom_kiem_dinh": "Tổ hợp Hãng - Dòng xe ghép chéo giả lập (20 cặp ngẫu nhiên)",
        "so_to_hop": int((~make_model_df["la_to_hop_hang_dong_thuc_te"]).sum()),
        "so_giao_dich": synthetic_cross_rows,
        "ty_le_phan_tram": round(synthetic_cross_rows / total_rows * 100, 2),
    },
])

summary_df = pd.DataFrame([{
    "file": DATA_PATH.name,
    "rows": total_rows,
    "columns": len(column_names),
    "size_MB": round(DATA_PATH.stat().st_size / (1024 * 1024), 2),
    "global_duplicate_rows": global_duplicate_rows,
    "duplicate_rows_in_chunks": in_chunk_duplicate_count,
    "unique_salespersons": len(unique_salespersons),
    "unique_customers": len(unique_customers),
    "date_min": str(min_date.date()),
    "date_max": str(max_date.date()),
    "total_revenue_usd": round(sum_price, 2),
    "avg_sale_price_usd": round(sum_price / total_rows, 2),
    "min_sale_price_usd": round(min_price, 2),
    "max_sale_price_usd": round(max_price, 2),
    "total_commission_usd": round(sum_comm, 2),
    "max_commission_formula_diff_usd": round(max_comm_formula_diff, 6),
    "canonical_make_model_rows": canonical_rows,
    "synthetic_cross_make_model_rows": synthetic_cross_rows,
}])

missing_df = pd.DataFrame([
    {
        "attribute": col,
        "dtype": data_types[col],
        "missing_count": int(missing_counts[col]),
        "missing_percent": round(missing_counts[col] / total_rows * 100, 4) if total_rows else 0.0,
    }
    for col in column_names
])

summary_df.to_csv(RESULT_DIR / "dataset_summary.csv", index=False, encoding="utf-8-sig")
missing_df.to_csv(RESULT_DIR / "missing_values.csv", index=False, encoding="utf-8-sig")
monthly_df.to_csv(RESULT_DIR / "monthly_sales_summary.csv", index=False, encoding="utf-8-sig")
make_model_df.to_csv(RESULT_DIR / "make_model_summary.csv", index=False, encoding="utf-8-sig")
validity_audit_df.to_csv(RESULT_DIR / "make_model_validity_audit.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 72)
print("KET QUA THONG KE TONG QUAN & KIEM DINH DU LIEU")
print("=" * 72)
print(summary_df.T.to_string(header=False))

print("\nKIEM DINH TO HOP HANG XE - DONG XE (PHAT HIEN DU LIEU GIA LAP):")
print(validity_audit_df.to_string(index=False))

print("\nTHONG KE THEO THANG:")
print(monthly_df.to_string(index=False))

print("\nDa luu:")
print("- results/dataset_summary.csv")
print("- results/missing_values.csv")
print("- results/monthly_sales_summary.csv")
print("- results/make_model_summary.csv")
print("- results/make_model_validity_audit.csv")
