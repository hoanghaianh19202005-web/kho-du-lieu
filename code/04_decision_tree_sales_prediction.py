from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURE_LABELS_VI = {
    "h1_so_xe": "Số xe bán H1",
    "h1_doanh_so": "Tổng doanh số H1 (USD)",
    "h1_gia_ban_tb": "Giá bán trung bình H1 (USD)",
    "h1_gia_ban_max": "Giá bán cao nhất H1 (USD)",
    "h1_gia_ban_std": "Độ lệch chuẩn giá bán H1",
    "h1_ty_le_hh_tb": "Tỷ lệ hoa hồng TB H1",
    "h1_tong_hoa_hong": "Tổng hoa hồng H1 (USD)",
    "h1_so_thang_hoat_dong": "Số tháng hoạt động H1",
    "h1_so_hang_xe": "Số hãng xe đã bán H1",
    "h1_so_dong_xe": "Số dòng xe đã bán H1",
    "h1_ty_le_cuoi_tuan": "Tỷ lệ bán cuối tuần H1",
    "h1_ty_le_xe_doi_moi": "Tỷ lệ xe đời mới (>=2018) H1",
    "h1_ty_le_xe_gia_cao": "Tỷ lệ xe giá cao (>=40k) H1",
    "h1_doanh_so_nua_dau": "Doanh số 3 tháng đầu H1",
    "h1_doanh_so_nua_sau": "Doanh số 3 tháng sau H1",
    "h1_tang_truong_noi_ky": "Tăng trưởng nội kỳ H1",
}

FEATURE_COLS = list(FEATURE_LABELS_VI.keys())

print("=" * 72)
print("MO HINH CAY QUYET DINH DU DOAN DOANH SO (DECISION TREE REGRESSOR)")
print("=" * 72)

# =====================================================================
# PHAN 1: DU DOAN DOANH SO NHAN VIEN GIAI DOAN H2 TU DAC TRUNG H1
# (Bo sung Baseline OLS/Dummy va chon sieu tham so bang 5-fold CV tren tap Train)
# =====================================================================
print("\n[PHAN 1] Du doan doanh so nhan vien giai doan H2 (6 thang cuoi)")

sp_df = pd.read_csv(PROCESSED_DIR / "salesperson_h1_h2_features.csv", encoding="utf-8-sig")
X = sp_df[FEATURE_COLS]
y = sp_df["h2_doanh_so"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Tap huan luyen: {len(X_train):,} nhan vien | Tap kiem thu: {len(X_test):,} nhan vien")

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
reg_results = []

# 1. Baseline 0: Dự báo trung bình (DummyRegressor)
dummy = DummyRegressor(strategy="mean")
dummy_cv = float(cross_val_score(dummy, X_train, y_train, cv=kf, scoring="r2").mean())
dummy.fit(X_train, y_train)
p_tr_dum = dummy.predict(X_train)
p_te_dum = dummy.predict(X_test)
reg_results.append({
    "experiment": "Baseline_Mean",
    "model_type": "DummyRegressor (Trung bình)",
    "max_depth": 0,
    "min_samples_leaf": len(X_train),
    "actual_depth": 0,
    "n_leaves": 1,
    "cv5_r2": round(dummy_cv, 4),
    "train_r2": round(r2_score(y_train, p_tr_dum), 4),
    "test_r2": round(r2_score(y_test, p_te_dum), 4),
    "test_mae_usd": round(mean_absolute_error(y_test, p_te_dum), 2),
    "test_rmse_usd": round(root_mean_squared_error(y_test, p_te_dum), 2),
})

# 2. Baseline 1: Hồi quy tuyến tính đơn biến (OLS chỉ dùng h1_so_xe)
ols_1var = LinearRegression()
ols_cv = float(cross_val_score(ols_1var, X_train[["h1_so_xe"]], y_train, cv=kf, scoring="r2").mean())
ols_1var.fit(X_train[["h1_so_xe"]], y_train)
p_tr_ols = ols_1var.predict(X_train[["h1_so_xe"]])
p_te_ols = ols_1var.predict(X_test[["h1_so_xe"]])
reg_results.append({
    "experiment": "Baseline_OLS",
    "model_type": "LinearRegression (1 biến h1_so_xe)",
    "max_depth": -1,
    "min_samples_leaf": -1,
    "actual_depth": -1,
    "n_leaves": -1,
    "cv5_r2": round(ols_cv, 4),
    "train_r2": round(r2_score(y_train, p_tr_ols), 4),
    "test_r2": round(r2_score(y_test, p_te_ols), 4),
    "test_mae_usd": round(mean_absolute_error(y_test, p_te_ols), 2),
    "test_rmse_usd": round(root_mean_squared_error(y_test, p_te_ols), 2),
})

# 3. Các thực nghiệm Cây quyết định CART (chọn mô hình tốt nhất bằng 5-fold CV trên tập Train)
experiments_sp = [
    {"experiment": "TN1", "max_depth": 3, "min_samples_leaf": 50, "min_samples_split": 100},
    {"experiment": "TN2", "max_depth": 5, "min_samples_leaf": 20, "min_samples_split": 40},
    {"experiment": "TN3", "max_depth": 10, "min_samples_leaf": 5, "min_samples_split": 10},
]

best_dt_model = None
best_cv_r2 = float("-inf")
best_name = ""
tn1_model = None

for cfg in experiments_sp:
    model = DecisionTreeRegressor(
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        min_samples_split=cfg["min_samples_split"],
        random_state=RANDOM_STATE,
    )
    cv_r2 = float(cross_val_score(model, X_train, y_train, cv=kf, scoring="r2").mean())
    model.fit(X_train, y_train)

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    train_r2 = r2_score(y_train, pred_train)
    test_r2 = r2_score(y_test, pred_test)
    test_mae = mean_absolute_error(y_test, pred_test)
    test_rmse = root_mean_squared_error(y_test, pred_test)

    reg_results.append({
        "experiment": cfg["experiment"],
        "model_type": "DecisionTreeRegressor (16 biến)",
        "max_depth": cfg["max_depth"],
        "min_samples_leaf": cfg["min_samples_leaf"],
        "actual_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "cv5_r2": round(cv_r2, 4),
        "train_r2": round(train_r2, 4),
        "test_r2": round(test_r2, 4),
        "test_mae_usd": round(test_mae, 2),
        "test_rmse_usd": round(test_rmse, 2),
    })

    if cfg["experiment"] == "TN1":
        tn1_model = model

    # Chọn siêu tham số tối ưu hoàn toàn dựa trên 5-fold CV của tập Train (không rò rỉ tập Test)
    if cv_r2 > best_cv_r2:
        best_cv_r2 = cv_r2
        best_dt_model = model
        best_name = cfg["experiment"]

reg_comp_df = pd.DataFrame(reg_results)
reg_comp_df.to_csv(RESULT_DIR / "dt_regressor_comparison.csv", index=False, encoding="utf-8-sig")

print("\nBANG SO SANH BASELINE VA 3 THUC NGHIEM DECISION TREE DU DOAN DOANH SO H2:")
print(reg_comp_df.to_string(index=False))
print(f"Cay quyet dinh tot nhat chon qua 5-fold CV (Train): {best_name} (CV R2 = {best_cv_r2:.4f})")

fi_df = pd.DataFrame({
    "feature": FEATURE_COLS,
    "feature_vi": [FEATURE_LABELS_VI[c] for c in FEATURE_COLS],
    "importance": best_dt_model.feature_importances_,
}).sort_values("importance", ascending=False)
fi_df["importance_percent"] = (fi_df["importance"] * 100).round(2)
fi_df.to_csv(RESULT_DIR / "dt_regressor_feature_importance.csv", index=False, encoding="utf-8-sig")

pred_best = best_dt_model.predict(X_test)
pred_sample = pd.DataFrame({
    "Salesperson": sp_df.loc[X_test.index, "Salesperson"].values,
    "h1_so_xe": X_test["h1_so_xe"].values,
    "h1_doanh_so": X_test["h1_doanh_so"].values,
    "h2_doanh_so_thuc_te": y_test.values,
    "h2_doanh_so_du_doan": pred_best.round(2),
})
pred_sample["sai_so_tuyet_doi"] = (
    pred_sample["h2_doanh_so_thuc_te"] - pred_sample["h2_doanh_so_du_doan"]
).abs().round(2)
pred_sample.head(1000).to_csv(
    RESULT_DIR / "dt_regressor_predictions_sample.csv", index=False, encoding="utf-8-sig"
)

rules_text = export_text(tn1_model, feature_names=[FEATURE_LABELS_VI[c] for c in FEATURE_COLS])
(RESULT_DIR / "dt_regressor_rules.txt").write_text(rules_text, encoding="utf-8")

# =====================================================================
# PHAN 2: PHAN TICH HOA HONG GIAO DICH (DOI CHUNG CHONG RO RI CONG THUC)
# - Kịch bản A (Không rò rỉ / No-Leakage): Ẩn Commission Rate, dự báo kỳ vọng
#   hoa hồng từ thuộc tính xe & giá bán trước khi chốt % hoa hồng.
# - Kịch bản B (Kiểm thử toán học / Formula Surface): Đưa cả Sale Price và
#   Commission Rate vào để kiểm chứng khả năng xấp xỉ bề mặt nhân Z = X1 * X2
#   (LƯU Ý: Không dùng cho dự báo nghiệp vụ vì Commission = round(Price*Rate, 2)).
# =====================================================================
print("\n[PHAN 2] Phan tich hoa hong giao dich: Doi chung No-Leakage vs Xap xi ham nhan P*R")

tx_df = pd.read_csv(PROCESSED_DIR / "sampled_transactions.csv", encoding="utf-8-sig")
formula_max_err = float((tx_df["Sale Price"] * tx_df["Commission Rate"] - tx_df["Commission Earned"]).abs().max())
print(f"Kiem dinh cong thuc goc max |Sale Price * Commission Rate - Commission Earned| = ${formula_max_err:.6f}")

tx_no_leak_features = pd.get_dummies(
    tx_df[["Car Make", "Car Model", "Car Year", "Sale Price", "Month", "DayOfWeek", "IsWeekend"]],
    columns=["Car Make", "Car Model"],
    drop_first=False,
)
tx_surface_features = pd.get_dummies(
    tx_df[["Car Make", "Car Model", "Car Year", "Sale Price", "Commission Rate", "Month", "DayOfWeek", "IsWeekend"]],
    columns=["Car Make", "Car Model"],
    drop_first=False,
)
tx_target = tx_df["Commission Earned"]

train_idx, test_idx = train_test_split(tx_df.index, test_size=0.2, random_state=RANDOM_STATE)

experiments_tx = [
    {"tag": "TN1", "max_depth": 4, "min_samples_leaf": 50},
    {"tag": "TN2", "max_depth": 7, "min_samples_leaf": 20},
    {"tag": "TN3", "max_depth": 12, "min_samples_leaf": 5},
]

tx_results = []
for regime_code, regime_desc, feat_mat in [
    ("NoLeakage", "Dự báo không rò rỉ (ẩn Commission Rate)", tx_no_leak_features),
    ("FormulaApprox", "Kiểm thử xấp xỉ hàm nhân P*R (có Commission Rate)", tx_surface_features),
]:
    X_tx_tr, X_tx_te = feat_mat.loc[train_idx], feat_mat.loc[test_idx]
    y_tx_tr, y_tx_te = tx_target.loc[train_idx], tx_target.loc[test_idx]

    for cfg in experiments_tx:
        model = DecisionTreeRegressor(
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )
        cv_r2 = float(cross_val_score(model, X_tx_tr, y_tx_tr, cv=kf, scoring="r2").mean())
        model.fit(X_tx_tr, y_tx_tr)
        p_tr = model.predict(X_tx_tr)
        p_te = model.predict(X_tx_te)

        tx_results.append({
            "experiment": f"{cfg['tag']}_{regime_code}",
            "regime": regime_code,
            "regime_vi": regime_desc,
            "max_depth": cfg["max_depth"],
            "min_samples_leaf": cfg["min_samples_leaf"],
            "actual_depth": model.get_depth(),
            "n_leaves": model.get_n_leaves(),
            "cv5_r2": round(cv_r2, 4),
            "train_r2": round(r2_score(y_tx_tr, p_tr), 4),
            "test_r2": round(r2_score(y_tx_te, p_te), 4),
            "test_mae_usd": round(mean_absolute_error(y_tx_te, p_te), 2),
            "test_rmse_usd": round(root_mean_squared_error(y_tx_te, p_te), 2),
        })

tx_comp_df = pd.DataFrame(tx_results)
tx_comp_df.to_csv(
    RESULT_DIR / "dt_transaction_commission_comparison.csv", index=False, encoding="utf-8-sig"
)

print("\nBANG DOI CHUNG DU BAO KHONG RO RI VS XAP XI CONG THUC HOA HONG:")
print(tx_comp_df.to_string(index=False))
print("\nDa luu cac tep ket qua Regressor trong results/.")
