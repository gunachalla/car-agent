import joblib, numpy as np, pandas as pd
from pathlib import Path

_DIR = Path(__file__).parent / "artifacts"
_B = joblib.load(_DIR / "valuation_bundle.joblib")
_LOOK = pd.read_csv(_DIR / "spec_lookup.csv")
_need = {"brand", "model", "fuel_type", "transmission_type", "engine", "max_power", "mileage", "seats", "n"}
assert _need <= set(_LOOK.columns), f"spec_lookup.csv missing: {_need - set(_LOOK.columns)}"
CAT, NUM, LEVELS, Q, QHAT = _B["cat"], _B["num"], _B["levels"], _B["q"], _B["qhat"]
SPECS = ["engine", "max_power", "mileage", "seats"]
_LOOK["_b"], _LOOK["_m"] = _LOOK.brand.str.lower(), _LOOK.model.str.lower()


def _fill_specs(car):
    rows = _LOOK[(_LOOK._b == car["brand"].lower()) & (_LOOK._m == car["model"].lower())]
    if rows.empty:
        return None, None
    same = rows[(rows.fuel_type.str.lower() == car["fuel_type"].lower()) &
                (rows.transmission_type.str.lower() == car["transmission_type"].lower())]
    src = same if not same.empty else rows
    spec = {c: float(np.average(src[c], weights=src.n)) for c in SPECS}
    spec["seats"] = int(round(spec["seats"]))
    return spec, (rows.iloc[0].brand, rows.iloc[0].model)


def predict_range(car: dict) -> dict:
    """car: brand, model, fuel_type, transmission_type, vehicle_age, km_driven.
    Optional: seller_type (default Individual), engine, max_power, mileage, seats."""
    car = dict(car)
    car.setdefault("seller_type", "Individual")
    assumed = []
    if not all(k in car for k in SPECS):
        spec, names = _fill_specs(car)
        if spec is None:
            known = sorted(_LOOK[_LOOK._b == car["brand"].lower()].model.unique())[:20]
            return {"error": "unknown_model", "known_models_for_brand": known}
        car["brand"], car["model"] = names
        for k in SPECS:
            if k not in car:
                car[k] = spec[k]; assumed.append(k)

    d = pd.DataFrame([car])
    d["km_per_year"] = d.km_driven / d.vehicle_age.clip(lower=1)
    d["power_per_litre"] = d.max_power / (d.engine / 1000)
    for c in ("brand", "model"):
        d[c] = d[c].where(d[c].isin(LEVELS[c]), "Other")
    for c in CAT:
        d[c] = pd.Categorical(d[c], categories=LEVELS[c])
    d = d[CAT + NUM]

    p10, p50, p90 = (Q[a].predict(d)[0] for a in (0.1, 0.5, 0.9))
    low, high = min(p10, p90) - QHAT, max(p10, p90) + QHAT
    return {"low": round(float(np.exp(low)), -3),
            "mid": round(float(np.exp(p50)), -3),
            "high": round(float(np.exp(high)), -3),
            "assumed_specs": assumed,
            "coverage_note": "~80% range from asking-price data, not a transaction price"}