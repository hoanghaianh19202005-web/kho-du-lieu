from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "car_sales_data.csv",
    BASE_DIR / "car_sales_data.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])

print("=" * 65)
print("KIEM TRA DU LIEU BAN HANG O TO (CAR SALES DATA)")
print("=" * 65)
print(f"\nTep du lieu: {DATA_PATH}")

if not DATA_PATH.exists():
    print("TRANG THAI: KHONG TIM THAY TEP DU LIEU!")
    raise SystemExit(1)

try:
    df = pd.read_csv(DATA_PATH, nrows=5)
    size_mb = DATA_PATH.stat().st_size / (1024 * 1024)

    print("Trang thai: OK")
    print(f"Dung luong: {size_mb:.2f} MB")
    print(f"So cot: {len(df.columns)}")
    print("Ten cot:", list(df.columns))
    print("\n5 dong du lieu dau tien:")
    print(df.head().to_string(index=False))
except Exception as error:
    print("Loi doc tep:", error)
    raise

print("\n" + "=" * 65)
print("DA HOAN THANH KIEM TRA DU LIEU")
print("=" * 65)
