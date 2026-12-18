from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
WEKA_DIR = DATA_DIR / "weka"
RESULT_DIR = BASE_DIR / "results"
CODE_DIR = BASE_DIR / "code"
REPORT_DIR = BASE_DIR / "report"

errors = []
warnings = []
passed = 0
total = 0


def check(condition, description):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"[OK] {description}")
    else:
        errors.append(description)
        print(f"[LOI] {description}")


def check_warning(condition, description):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"[OK] {description}")
    else:
        warnings.append(description)
        print(f"[CAN KIEM TRA] {description}")


def read_csv_file(filename, folder=RESULT_DIR):
    path = folder / filename
    if not path.exists():
        errors.append(f"Khong tim thay {filename}")
        print(f"[LOI] Khong tim thay {filename}")
        return None
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:
        errors.append(f"Khong doc duoc {filename}: {exc}")
        print(f"[LOI] Khong doc duoc {filename}: {exc}")
        return None


print("\n" + "=" * 72)
print("KIEM TRA TONG THE DU AN & KIEM DINH PHUONG PHAP LUAN KHOA HOC")
print("=" * 72)

# =====================================================================
# PHAN 1: CAU TRUC THU MUC CHUAN HOA & DU LIEU
# =====================================================================
print("\n" + "-" * 72)
print("PHAN 1. KIEM TRA CAU TRUC THU MUC CHUAN HOA & TEP CAU HINH")
print("-" * 72)

for folder in [DATA_DIR, RAW_DIR, PROCESSED_DIR, WEKA_DIR, RESULT_DIR, CODE_DIR, REPORT_DIR]:
    check(folder.is_dir(), f"Thu muc chuan ton tai: {folder.relative_to(BASE_DIR)}")

check(not (BASE_DIR / "car_sales_data.csv").is_dir(), "Khong con thu muc long sai ten car_sales_data.csv/")
check((RAW_DIR / "car_sales_data.csv").is_file(), "Tep du lieu goc nam dung vi tri data/raw/car_sales_data.csv")
check((BASE_DIR / "README.md").is_file() and (BASE_DIR / "README.md").stat().st_size > 500, "README.md o thu muc goc day du noi dung")
check((BASE_DIR / "requirements.txt").is_file(), "Ton tai tep requirements.txt")
check((BASE_DIR / ".gitignore").is_file(), "Ton tai tep .gitignore")
check((WEKA_DIR / "salesperson_h1_h2_active_5k.arff").is_file(), "Ton tai tep Weka ARFF data/weka/salesperson_h1_h2_active_5k.arff")

# Kiểm tra dữ liệu trung gian nếu đã chạy bước 03 cục bộ
if (PROCESSED_DIR / "sampled_transactions.csv").is_file():
    sampled_tx = read_csv_file("sampled_transactions.csv", PROCESSED_DIR)
    if sampled_tx is not None:
        check(len(sampled_tx) == 100_000, "sampled_transactions.csv co 100.000 dong")
        check((sampled_tx["Date"] <= "2023-04-30").all(), "sampled_transactions.csv da loai bo dong nhat ngay le 2023-05-01")

# =====================================================================
# PHAN 2: KIEM DINH LOGIC THONG KE, MO HINH, BASELINE, CV & KPI
# =====================================================================
print("\n" + "-" * 72)
print("PHAN 2. KIEM DINH KET QUA THONG KE, MO HINH VA LOGIC NGHIEP VU")
print("-" * 72)

expected_csvs = {
    "preprocessing_summary.csv": 1,
    "dataset_summary.csv": 1,
    "missing_values.csv": 9,
    "monthly_sales_summary.csv": 13,
    "make_model_summary.csv": 25,
    "make_model_validity_audit.csv": 2,
    "dt_regressor_comparison.csv": 5,
    "dt_transaction_commission_comparison.csv": 6,
    "dt_classifier_comparison.csv": 5,
    "dt_classifier_3class_comparison.csv": 5,
    "dt_regressor_feature_importance.csv": 16,
    "dt_classifier_feature_importance.csv": 16,
    "decision_tree_rules_vi.csv": 8,
    "top20_salespersons.csv": 20,
    "performance_tier_summary.csv": 4,
    "salesperson_evaluation_vi.csv": 500,
}

loaded_tables = {}
for fname, expected_rows in expected_csvs.items():
    df = read_csv_file(fname)
    loaded_tables[fname] = df
    if df is None:
        check(False, f"Doc duoc {fname}")
        continue
    check(len(df) == expected_rows, f"{fname}: {expected_rows} dong (thuc te: {len(df)})")

prep_df = loaded_tables.get("preprocessing_summary.csv")
if prep_df is not None:
    check(int(prep_df["max_active_months_12m"].iloc[0]) == 12, "So thang hoat dong toi da trong ky 12 thang = 12 (khong con loi 13 thang)")
    check(int(prep_df["removed_partial_day_2023_05_01_rows"].iloc[0]) == 6839, "Da loc dong nhat 6.839 dong ngay le 2023-05-01")

reg_df = loaded_tables.get("dt_regressor_comparison.csv")
if reg_df is not None:
    check("cv5_r2" in reg_df.columns, "Bang Regressor co cot danh gia cheo 5-fold CV (cv5_r2) tren tap Train")
    check("Baseline_OLS" in set(reg_df["experiment"]), "Bang Regressor co mo hinh tham chieu Baseline_OLS")

tx_df = loaded_tables.get("dt_transaction_commission_comparison.csv")
if tx_df is not None:
    check({"NoLeakage", "FormulaApprox"} == set(tx_df["regime"]), "Bang Hoa hong doi chung ro rang giua NoLeakage va FormulaApprox")

cls_df = loaded_tables.get("dt_classifier_comparison.csv")
if cls_df is not None:
    check("cv5_f1_macro" in cls_df.columns, "Bang Classifier co cot danh gia cheo 5-fold CV (cv5_f1_macro)")
    check("TN5_Pruned" in set(cls_df["experiment"]), "Bang Classifier co mo hinh cat tia hau nghiem TN5_Pruned (ccp_alpha)")

top20_df = loaded_tables.get("top20_salespersons.csv")
if top20_df is not None:
    check(top20_df["diem_kpi_tong_hop"].is_monotonic_decreasing, "Bang xep hang Top 20 don dieu giam dan dung theo Diem KPI tong hop")
    check(int(top20_df["so_thang_hoat_dong"].max()) <= 12, "Top 20 nhan vien co so thang hoat dong <= 12")

check((RESULT_DIR / "decision_tree_pruned_rules_vi.txt").is_file(), "Ton tai tap luat cay sau cat tia decision_tree_pruned_rules_vi.txt")

# =====================================================================
# PHAN 3: KIEM TRA 7 BIEU DO PNG
# =====================================================================
print("\n" + "-" * 72)
print("PHAN 3. KIEM TRA 7 BIEU DO TRUC QUAN HOA")
print("-" * 72)

charts = [
    "Bieu_do_1_Doanh_so_theo_thang.png",
    "Bieu_do_2_So_sanh_DecisionTree_Regressor.png",
    "Bieu_do_3_So_sanh_DecisionTree_Classifier.png",
    "Bieu_do_4_Muc_do_quan_trong_dac_trung.png",
    "Bieu_do_5_Ma_tran_nham_lan_va_phan_bo_hieu_suat.png",
    "Bieu_do_6_Cay_quyet_dinh_truc_quan.png",
    "Bieu_do_7_Top10_nhan_vien_xuat_sac.png",
]

for chart in charts:
    path = RESULT_DIR / chart
    check(path.is_file(), f"Ton tai bieu do {chart}")
    if path.is_file():
        size_kb = path.stat().st_size / 1024
        check(size_kb > 10, f"{chart} dung luong hop ly ({size_kb:.1f} KB)")

# =====================================================================
# PHAN 4: KIEM TRA MA NGUON, BAO CAO & LIEN KET HONG
# =====================================================================
print("\n" + "-" * 72)
print("PHAN 4. KIEM TRA MA NGUON, BAO CAO VA LIEN KET TUONG DOI")
print("-" * 72)

scripts = [
    "01_check_data.py",
    "02_dataset_statistics.py",
    "03_preprocess_and_feature_engineering.py",
    "04_decision_tree_sales_prediction.py",
    "05_decision_tree_performance_classification.py",
    "06_salesperson_performance_ranking.py",
    "07_visualize_results.py",
    "08_final_project_check.py",
]

for script in scripts:
    check((CODE_DIR / script).is_file(), f"Ton tai ma nguon {script}")

for md_file in [BASE_DIR / "README.md", REPORT_DIR / "BAO_CAO_KET_QUA.md", REPORT_DIR / "TIEU_LUAN_KHAI_PHA_DU_LIEU.md"]:
    check(md_file.is_file(), f"Ton tai tai lieu {md_file.relative_to(BASE_DIR)}")
    if md_file.is_file():
        text = md_file.read_text(encoding="utf-8")
        check("file:///f:/" not in text.lower() and "dowload" not in text.lower(),
              f"{md_file.name} khong con chua lien ket cuc bo loi (file:///f:/dowload/...)")

# =====================================================================
# TONG KET
# =====================================================================
print("\n" + "=" * 72)
print("TONG KET KIEM TRA DU AN")
print("=" * 72)
print(f"Tong so muc kiem tra: {total}")
print(f"So muc dat: {passed}")
print(f"So loi: {len(errors)}")
print(f"So canh bao: {len(warnings)}")

if not errors and not warnings:
    print("\nKET LUAN: TAT CA CAC MUC KIEM TRA DEU DAT.")
elif not errors:
    print("\nKET LUAN: KHONG CO LOI BAT BUOC, CAN BO SUNG TAI LIEU CANH BAO.")
else:
    print("\nKET LUAN: DU AN CON LOI, CAN KHAC PHUC.")
    raise SystemExit(1)
print("=" * 72)
