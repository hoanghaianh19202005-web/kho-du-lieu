from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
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


print("\n" + "=" * 68)
print("KIEM TRA TONG THE DU AN CAY QUYET DINH BAN HANG O TO")
print("=" * 68)

# =====================================================================
# PHAN 1: CAU TRUC THU MUC VA DU LIEU GOC
# =====================================================================
print("\n" + "-" * 68)
print("PHAN 1. KIEM TRA CAU TRUC THU MUC VA DU LIEU DA XU LY")
print("-" * 68)

for folder in [DATA_DIR, PROCESSED_DIR, RESULT_DIR, CODE_DIR, REPORT_DIR]:
    check(folder.is_dir(), f"Thu muc ton tai: {folder.name}")

raw_exists = (BASE_DIR / "car_sales_data.csv").is_file() or (DATA_DIR / "raw" / "car_sales_data.csv").is_file()
check(raw_exists, "Ton tai tep du lieu goc car_sales_data.csv")

sampled_tx = read_csv_file("sampled_transactions.csv", PROCESSED_DIR)
if sampled_tx is not None:
    check(len(sampled_tx) == 100_000, f"sampled_transactions.csv co 100.000 dong (thuc te: {len(sampled_tx):,})")
    check({"Date", "Salesperson", "Sale Price", "Commission Earned"}.issubset(sampled_tx.columns),
          "sampled_transactions.csv co day du cac cot co ban")
else:
    check(False, "Doc duoc sampled_transactions.csv")

sp_h1_h2 = read_csv_file("salesperson_h1_h2_features.csv", PROCESSED_DIR)
if sp_h1_h2 is not None:
    check(len(sp_h1_h2) == 372_619, f"salesperson_h1_h2_features.csv co 372.619 nhan vien (thuc te: {len(sp_h1_h2):,})")
    check(sp_h1_h2["Salesperson"].is_unique, "Ma/ten nhan vien trong salesperson_h1_h2_features.csv khong trung lap")
    active_n = int((sp_h1_h2["la_nhan_vien_thuong_xuyen"] == 1).sum())
    check(active_n == 116_120, f"So nhan vien hoat dong thuong xuyen H1 (>=3 xe) = 116.120 (thuc te: {active_n:,})")
else:
    check(False, "Doc duoc salesperson_h1_h2_features.csv")

sp_kpi = read_csv_file("salesperson_kpi_summary.csv", PROCESSED_DIR)
if sp_kpi is not None:
    check(len(sp_kpi) == 518_657, f"salesperson_kpi_summary.csv co 518.657 nhan vien (thuc te: {len(sp_kpi):,})")
else:
    check(False, "Doc duoc salesperson_kpi_summary.csv")

# =====================================================================
# PHAN 2: KET QUA THONG KE & MO HINH CAY QUYET DINH
# =====================================================================
print("\n" + "-" * 68)
print("PHAN 2. KIEM TRA KET QUA THONG KE VA CAY QUYET DINH")
print("-" * 68)

expected_csvs = {
    "dataset_summary.csv": 1,
    "missing_values.csv": 9,
    "monthly_sales_summary.csv": 13,
    "make_model_summary.csv": 25,
    "dt_regressor_comparison.csv": 3,
    "dt_transaction_commission_comparison.csv": 3,
    "dt_classifier_comparison.csv": 3,
    "dt_classifier_3class_comparison.csv": 3,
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

reg_df = loaded_tables.get("dt_regressor_comparison.csv")
if reg_df is not None and "test_r2" in reg_df.columns:
    check(reg_df["test_r2"].max() >= 0.85, f"Mo hinh Regressor dat Test R2 >= 0.85 (thuc te max: {reg_df['test_r2'].max():.4f})")

cls_df = loaded_tables.get("dt_classifier_comparison.csv")
if cls_df is not None and "test_accuracy" in cls_df.columns:
    check(cls_df["test_accuracy"].max() >= 0.75, f"Mo hinh Classifier 2 lop dat Accuracy >= 75% (thuc te max: {cls_df['test_accuracy'].max():.4f})")

rules_vi = loaded_tables.get("decision_tree_rules_vi.csv")
if rules_vi is not None and "rule_if" in rules_vi.columns:
    check(rules_vi["rule_if"].notna().all(), "Tap luat cay quyet dinh tieng Viet khong bi trong")

# =====================================================================
# PHAN 3: KIEM TRA 7 BIEU DO PNG
# =====================================================================
print("\n" + "-" * 68)
print("PHAN 3. KIEM TRA 7 BIEU DO TRUC QUAN HOA")
print("-" * 68)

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
# PHAN 4: KIEM TRA MA NGUON VA TAI LIEU
# =====================================================================
print("\n" + "-" * 68)
print("PHAN 4. KIEM TRA MA NGUON VA TAI LIEU")
print("-" * 68)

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

check_warning((BASE_DIR / "README.txt").is_file(), "Ton tai tep README.txt")
check_warning((REPORT_DIR / "BAO_CAO_KET_QUA.md").is_file(), "Ton tai bao cao tom tat report/BAO_CAO_KET_QUA.md")

# =====================================================================
# TONG KET
# =====================================================================
print("\n" + "=" * 68)
print("TONG KET KIEM TRA DU AN")
print("=" * 68)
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
print("=" * 68)
