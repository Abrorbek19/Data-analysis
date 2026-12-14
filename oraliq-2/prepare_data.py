"""Xom Kaggle faylidan (US_Regional_Sales_Data.csv) tozalangan sales_clean.csv ni hosil qiladi.

Ishlatish:  python prepare_data.py US_Regional_Sales_Data.csv data/sales_clean.csv
Qadamlar: BOM ni olib tashlash, vergulli sonlarni float ga o'tkazish, sanalarni (dd/mm/yy) o'qish,
ustun nomlarini snake_case ga o'zgartirish, doimiy ustunni (CurrencyCode) olib tashlash,
tushum/foyda/marja/yetkazish muddatini hisoblash, IQR bo'yicha outlier belgilash (o'chirmasdan).
"""
import sys
from pathlib import Path
import pandas as pd

raw_path = sys.argv[1] if len(sys.argv) > 1 else "US_Regional_Sales_Data.csv"
out_path = sys.argv[2] if len(sys.argv) > 2 else "data/sales_clean.csv"

def to_num(s):  # "1,001.18" -> 1001.18
    return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")

raw = pd.read_csv(raw_path, encoding="utf-8-sig", dtype=str)
df = raw.copy()
df.columns = (df.columns.str.replace("﻿", "", regex=False).str.strip().str.lstrip("_")
              .str.replace(" ", "_").str.replace(r"(?<=[a-z])(?=[A-Z])", "_", regex=True).str.lower())
for c in ["procured_date", "order_date", "ship_date", "delivery_date"]:
    df[c] = pd.to_datetime(df[c], format="%d/%m/%y")
for c in ["unit_price", "unit_cost", "discount_applied"]:
    df[c] = to_num(df[c])
df["order_quantity"] = df["order_quantity"].astype(int)
for c in ["sales_team_id", "customer_id", "store_id", "product_id"]:
    df[c] = df[c].astype(int)
df = df.drop(columns=["currency_code"])
df["sales_channel"] = df["sales_channel"].str.strip().astype("category")
df["warehouse_code"] = df["warehouse_code"].astype("category")

df["revenue"] = df["order_quantity"] * df["unit_price"] * (1 - df["discount_applied"])
df["cost"] = df["order_quantity"] * df["unit_cost"]
df["profit"] = df["revenue"] - df["cost"]
df["margin"] = df["profit"] / df["revenue"]
df["lead_time_days"] = (df["delivery_date"] - df["order_date"]).dt.days
df["ship_days"] = (df["ship_date"] - df["order_date"]).dt.days
df["order_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
df["weekday"] = df["order_date"].dt.day_name()
df["partial_month"] = df["order_date"] < "2018-06-01"

q1, q3 = df["revenue"].quantile([0.25, 0.75]); iqr = q3 - q1
df["is_outlier"] = (df["revenue"] < q1 - 1.5 * iqr) | (df["revenue"] > q3 + 1.5 * iqr)

Path(out_path).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Saqlandi: {out_path} | {df.shape[0]} satr, {df.shape[1]} ustun | outlier: {int(df['is_outlier'].sum())}")
