from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")

PRODUCTS = [
    # product_id, name, category, list_price, unit_cost, popularity, typical_qty
    ("P001", "Laptop Pro 14", "Electronics", 1299.0, 950.0, 6, 1),
    ("P002", "Laptop Air 13", "Electronics", 999.0, 720.0, 7, 1),
    ("P003", "4K Monitor 27", "Electronics", 349.0, 240.0, 8, 2),
    ("P004", "Wireless Mouse", "Accessories", 29.0, 12.0, 10, 4),
    ("P005", "Wired Mouse Basic", "Accessories", 12.0, 6.0, 6, 5),  # declines in 2025
    ("P006", "Mechanical Keyboard", "Accessories", 89.0, 45.0, 8, 2),
    ("P007", "USB-C Hub", "Accessories", 49.0, 22.0, 9, 3),
    ("P008", "Noise-Cancelling Headset", "Electronics", 199.0, 120.0, 7, 2),
    ("P009", "Ergonomic Chair", "Furniture", 449.0, 300.0, 5, 1),
    ("P010", "Standing Desk", "Furniture", 599.0, 410.0, 4, 1),
    ("P011", "Desk Organizer Classic", "Office Supplies", 19.0, 11.0, 1, 2),  # underperformer
    ("P012", "Printer Paper (Box)", "Office Supplies", 39.0, 25.0, 9, 6),
    ("P013", "Whiteboard 120cm", "Office Supplies", 129.0, 80.0, 3, 1),
    ("P014", "Webcam HD", "Electronics", 79.0, 40.0, 6, 2),
    ("P015", "Filing Cabinet", "Furniture", 259.0, 190.0, 1, 1),  # underperformer
]
REGIONS, REGION_W = ["West", "North", "East", "South", "Central"], [0.28, 0.22, 0.20, 0.17, 0.13]
SEGMENTS, SEGMENT_W = ["Enterprise", "SMB", "Consumer"], [0.2, 0.45, 0.35]
COUNTRIES = ["India", "United Kingdom", "United States", "Germany", "UAE", "Singapore"]
NAME_A = [
    "Apex",
    "Blue",
    "Bright",
    "Cedar",
    "Crest",
    "Delta",
    "Eagle",
    "Evergreen",
    "Falcon",
    "Granite",
    "Harbor",
    "Horizon",
    "Iron",
    "Juniper",
    "Keystone",
    "Lumen",
    "Maple",
    "Nimbus",
    "Oak",
    "Pioneer",
    "Quartz",
    "Redwood",
    "Summit",
    "Tidal",
    "Vertex",
]
NAME_B = [
    "Traders",
    "Systems",
    "Labs",
    "Retail",
    "Partners",
    "Supplies",
    "Solutions",
    "Works",
    "Group",
    "Ventures",
]
MONTH_SEASON = {
    1: 0.85,
    2: 0.85,
    3: 0.95,
    4: 0.95,
    5: 1.0,
    6: 1.0,
    7: 0.95,
    8: 0.95,
    9: 1.05,
    10: 1.1,
    11: 1.35,
    12: 1.5,
}
SPIKE_DAY = pd.Timestamp("2025-07-14")


def make_products() -> pd.DataFrame:
    cols = ["product_id", "product_name", "category", "list_price", "unit_cost"]
    return pd.DataFrame([p[:5] for p in PRODUCTS], columns=cols)


def make_customers(rng: np.random.Generator, n: int = 150) -> pd.DataFrame:
    names = rng.permutation([f"{a} {b}" for a in NAME_A for b in NAME_B])[:n]
    signup = START - pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(1, n + 1)],
            "customer_name": names,
            "segment": rng.choice(SEGMENTS, n, p=SEGMENT_W),
            "country": rng.choice(COUNTRIES, n),
            "signup_date": signup.strftime("%Y-%m-%d"),
        }
    )


def _order(rng, day, customers, cust_w, prod_w) -> dict:
    idx = rng.choice(len(PRODUCTS), p=prod_w)
    if PRODUCTS[idx][0] == "P005" and day.year == 2025 and rng.random() < 0.7:
        idx = rng.choice(len(PRODUCTS), p=prod_w)  # Wired Mouse Basic loses buyers in 2025
    pid, _, _, price, _, _, typical_qty = PRODUCTS[idx]
    qty = 1 + int(rng.poisson(typical_qty))
    discount = float(rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2]))
    return {
        "order_date": day,
        "customer_id": customers.customer_id.iat[rng.choice(len(customers), p=cust_w)],
        "product_id": pid,
        "region": rng.choice(REGIONS, p=REGION_W),
        "quantity": qty,
        "unit_price": price,
        "discount": discount,
    }


def make_sales(rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    # Pareto-like customer weights: a few big customers buy most (makes "top 5" interesting).
    cust_w = 1 / np.arange(1, len(customers) + 1) ** 0.9
    cust_w = rng.permutation(cust_w / cust_w.sum())
    prod_w = np.array([p[5] for p in PRODUCTS], dtype=float)
    prod_w /= prod_w.sum()

    days = pd.date_range(START, END, freq="D")
    rows = []
    for t, day in enumerate(days):
        growth = 1 + 0.25 * t / len(days)  # business grows ~25% over two years
        n_orders = rng.poisson(8 * MONTH_SEASON[day.month] * growth)
        if day == SPIKE_DAY:
            n_orders += 55  # planted anomaly: order-volume spike
        rows += [_order(rng, day, customers, cust_w, prod_w) for _ in range(n_orders)]
    sales = pd.DataFrame(rows)

    # --- Planted anomalies (documented in data/samples/README.md) ---
    picks = rng.choice(len(sales), 10, replace=False)
    sales.loc[picks[:5], "quantity"] *= 45  # 5 bulk orders, far larger than normal
    sales.loc[picks[5:7], "quantity"] = -sales.loc[picks[5:7], "quantity"]  # data-entry errors
    sales.loc[picks[7:10], "unit_price"] *= 10  # 3 pricing errors

    sales["revenue"] = (sales.quantity * sales.unit_price * (1 - sales.discount)).round(2)

    # --- Planted data-quality issues ---
    sales.loc[rng.choice(len(sales), 90, replace=False), "discount"] = np.nan
    sales.loc[rng.choice(len(sales), 30, replace=False), "region"] = None

    sales = sales.sort_values("order_date", kind="stable").reset_index(drop=True)
    sales.insert(0, "order_id", [f"ORD-{i:06d}" for i in range(1, len(sales) + 1)])
    sales["order_date"] = sales.order_date.dt.strftime("%Y-%m-%d")
    dupes = sales.iloc[rng.choice(len(sales), 10, replace=False)]
    return pd.concat([sales, dupes]).sort_values("order_id", kind="stable").reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    customers = make_customers(rng)
    sales = make_sales(rng, customers)
    for name, df in [("products", make_products()), ("customers", customers), ("sales", sales)]:
        path = OUT_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path.relative_to(OUT_DIR.parent.parent)}: {len(df):,} rows")


if __name__ == "__main__":
    main()
