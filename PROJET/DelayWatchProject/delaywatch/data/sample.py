"""Génération d'un CSV brut **synthétique** au format DataCo (53 colonnes).

Sert à la CI et aux tests, où le vrai dataset n'est pas disponible. La structure reproduit
celle observée sur les vraies données (phase 1) :
- délai promis déterminé par le mode (Same Day 0, First Class 1, Second Class 2, Standard 4) ;
- retard ≈ 55 %, dépendant du mode et légèrement du marché ;
- date d'expédition = date de commande + délai réel (comme dans DataCo : d'où la fuite de
  la variante B) ;
- environ 4 % de commandes annulées ou suspectées de fraude (étiquette de retard à 0) ;
- colonnes personnelles masquées ``XXXXXXXXX`` ou fictives.

Aucune valeur n'est copiée du vrai fichier : tout est tiré au hasard avec la graine donnée.

Usage : ``python -m delaywatch.data.sample --out data/raw/sample.csv [--n-orders 3000]``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from delaywatch.config import RAW_COLUMNS, get_params

MASK = "XXXXXXXXX"

SHIPPING_MODES = {  # mode : (probabilité, délai promis)
    "Standard Class": (0.60, 4),
    "Second Class": (0.19, 2),
    "First Class": (0.15, 1),
    "Same Day": (0.06, 0),
}
# Délais réels possibles et probabilités par mode (synthétiques, ≈ 55 % de retards au total)
REAL_DAYS = {
    "Standard Class": ([2, 3, 4, 5, 6], [0.20, 0.20, 0.22, 0.19, 0.19]),
    "Second Class": ([1, 2, 3, 4, 5, 6], [0.08, 0.12, 0.20, 0.20, 0.20, 0.20]),
    "First Class": ([1, 2], [0.05, 0.95]),
    "Same Day": ([0, 1], [0.50, 0.50]),
}
MARKETS = {  # marché : (probabilité, {région : [pays]})
    "LATAM": (
        0.29,
        {"Central America": ["México", "Honduras"], "South America": ["Brasil", "Perú"]},
    ),
    "Europe": (0.28, {"Western Europe": ["Francia", "Alemania"], "Southern Europe": ["Italia"]}),
    "Pacific Asia": (0.23, {"Southeast Asia": ["Indonesia"], "Oceania": ["Australia"]}),
    "USCA": (0.14, {"US Center": ["Estados Unidos"], "Canada": ["Canada"]}),
    "Africa": (0.06, {"West Africa": ["Nigeria"], "North Africa": ["Egipto", "Marruecos"]}),
}
MARKET_LATE_SHIFT = {
    "LATAM": 0.0, "Europe": 0.0, "Pacific Asia": 0.03, "USCA": -0.03, "Africa": 0.05
}
CATEGORIES = [  # (catégorie, département, prix)
    ("Cleats", "Apparel", 59.99),
    ("Men's Footwear", "Apparel", 129.99),
    ("Women's Apparel", "Golf", 50.0),
    ("Indoor/Outdoor Games", "Fan Shop", 49.98),
    ("Fishing", "Fan Shop", 399.98),
    ("Water Sports", "Fan Shop", 199.99),
    ("Camping & Hiking", "Fan Shop", 99.99),
    ("Cardio Equipment", "Footwear", 99.99),
    ("Shop By Sport", "Golf", 39.99),
    ("Electronics", "Outdoors", 31.99),
]
DEPARTMENT_IDS = {d: k + 2 for k, d in enumerate(sorted({c[1] for c in CATEGORIES}))}
PAYMENT_TYPES = (["DEBIT", "TRANSFER", "PAYMENT", "CASH"], [0.38, 0.28, 0.23, 0.11])
SEGMENTS = (["Consumer", "Corporate", "Home Office"], [0.52, 0.30, 0.18])
DATE_START = pd.Timestamp("2015-01-01")
DATE_END = pd.Timestamp("2018-01-31 23:59")
# Le format brut DataCo n'a pas de zéro initial (« 1/31/2018 22:56 ») ; %m/%d le relit sans peine.
OUT_DATE_FORMAT = "%m/%d/%Y %H:%M"


def _choice(rng: np.random.Generator, values: list, probs: list, n: int) -> np.ndarray:
    return rng.choice(np.asarray(values, dtype=object), size=n, p=np.asarray(probs) / sum(probs))


def make_sample(n_orders: int = 3000, seed: int | None = None) -> pd.DataFrame:
    """Retourne un DataFrame brut synthétique (une ligne par article, 53 colonnes DataCo)."""
    seed = get_params().seed if seed is None else seed
    rng = np.random.default_rng(seed)

    # --- Niveau commande ---------------------------------------------------------------
    modes = _choice(rng, list(SHIPPING_MODES), [p for p, _ in SHIPPING_MODES.values()], n_orders)
    markets = _choice(rng, list(MARKETS), [p for p, _ in MARKETS.values()], n_orders)
    span_min = int((DATE_END - DATE_START).total_seconds() // 60)
    order_dates = DATE_START + pd.to_timedelta(rng.integers(0, span_min, n_orders), unit="min")
    scheduled = np.array([SHIPPING_MODES[m][1] for m in modes])
    real = np.empty(n_orders, dtype=int)
    regions, countries = [], []
    for i, (mode, market) in enumerate(zip(modes, markets, strict=True)):
        values, probs = REAL_DAYS[mode]
        real[i] = rng.choice(values, p=probs)
        # léger effet marché : on décale parfois d'un jour
        if rng.random() < abs(MARKET_LATE_SHIFT[market]):
            real[i] = max(0, real[i] + int(np.sign(MARKET_LATE_SHIFT[market])))
        region_map = MARKETS[market][1]
        region = rng.choice(list(region_map))
        regions.append(region)
        countries.append(rng.choice(region_map[region]))
    late = (real > scheduled).astype(int)
    cancelled = rng.random(n_orders) < 0.04
    fraud = cancelled & (rng.random(n_orders) < 0.5)
    delivery_status = np.where(
        cancelled,
        "Shipping canceled",
        np.where(late == 1, "Late delivery", np.where(real == scheduled, "Shipping on time",
                                                       "Advance shipping")),
    )
    late = np.where(cancelled, 0, late)
    order_status = np.where(
        fraud,
        "SUSPECTED_FRAUD",
        np.where(cancelled, "CANCELED", _choice(rng, ["COMPLETE", "PENDING", "PROCESSING",
                                                      "CLOSED"], [4, 2, 2, 1], n_orders)),
    )
    ship_dates = order_dates + pd.to_timedelta(real, unit="D")
    orders = pd.DataFrame(
        {
            "Order Id": np.arange(1, n_orders + 1),
            "Shipping Mode": modes,
            "Market": markets,
            "Order Region": regions,
            "Order Country": countries,
            "Days for shipment (scheduled)": scheduled,
            "Days for shipping (real)": real,
            "Late_delivery_risk": late,
            "Delivery Status": delivery_status,
            "Order Status": order_status,
            "Type": _choice(rng, *PAYMENT_TYPES, n_orders),
            "Customer Segment": _choice(rng, *SEGMENTS, n_orders),
            "Order Customer Id": rng.integers(1, max(2, n_orders // 2), n_orders),
            "order date (DateOrders)": order_dates.strftime(OUT_DATE_FORMAT),
            "shipping date (DateOrders)": ship_dates.strftime(OUT_DATE_FORMAT),
            "n_items": rng.integers(1, 6, n_orders),
        }
    )

    # --- Niveau article -------------------------------------------------------------------
    items = orders.loc[orders.index.repeat(orders["n_items"])].drop(columns="n_items")
    n = len(items)
    cat_idx = rng.integers(0, len(CATEGORIES), n)
    price = np.array([CATEGORIES[i][2] for i in cat_idx])
    qty = rng.integers(1, 6, n)
    discount_rate = rng.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.25], n)
    sales = np.round(price * qty, 2)
    discount = np.round(sales * discount_rate, 2)
    total = np.round(sales - discount, 2)
    profit_ratio = np.round(rng.uniform(-0.5, 0.5, n), 2)
    profit = np.round(total * profit_ratio, 2)
    items = items.assign(
        **{
            "Benefit per order": profit,
            "Sales per customer": total,
            "Category Id": cat_idx + 1,
            "Category Name": [CATEGORIES[i][0] for i in cat_idx],
            "Customer City": "Caguas",
            "Customer Country": "Puerto Rico",
            "Customer Email": MASK,
            "Customer Fname": "Mary",
            "Customer Id": items["Order Customer Id"].to_numpy(),
            "Customer Lname": "Smith",
            "Customer Password": MASK,
            "Customer State": "PR",
            "Customer Street": "1 Fake Street",
            "Customer Zipcode": 725,
            "Department Id": [DEPARTMENT_IDS[CATEGORIES[i][1]] for i in cat_idx],
            "Department Name": [CATEGORIES[i][1] for i in cat_idx],
            "Latitude": np.round(rng.uniform(18.0, 18.5, n), 6),
            "Longitude": np.round(rng.uniform(-66.5, -66.0, n), 6),
            "Order City": "Ciudad",
            "Order Item Cardprod Id": cat_idx * 100 + 1,
            "Order Item Discount": discount,
            "Order Item Discount Rate": discount_rate,
            "Order Item Id": np.arange(1, n + 1),
            "Order Item Product Price": price,
            "Order Item Profit Ratio": profit_ratio,
            "Order Item Quantity": qty,
            "Sales": sales,
            "Order Item Total": total,
            "Order Profit Per Order": profit,
            "Order State": "Estado",
            "Order Zipcode": np.nan,
            "Product Card Id": cat_idx * 100 + 1,
            "Product Category Id": cat_idx + 1,
            "Product Description": np.nan,
            "Product Image": "http://images.example/product.jpg",
            "Product Name": [f"Produit {CATEGORIES[i][0]}" for i in cat_idx],
            "Product Price": price,
            "Product Status": 0,
        }
    )
    return items[RAW_COLUMNS].reset_index(drop=True)


def write_sample(out: Path, n_orders: int = 3000, seed: int | None = None) -> Path:
    """Écrit l'échantillon en CSV latin-1, comme le fichier DataCo d'origine."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sample(n_orders, seed).to_csv(out, index=False, encoding=get_params().data.encoding)
    return out


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Génère un CSV DataCo synthétique.")
    parser.add_argument("--out", type=Path, default=Path("data/raw/sample.csv"))
    parser.add_argument("--n-orders", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=None, help="Défaut : seed de params.yaml.")
    args = parser.parse_args(argv)
    path = write_sample(args.out, args.n_orders, args.seed)
    print(f"Échantillon synthétique écrit : {path}")


if __name__ == "__main__":
    main()
