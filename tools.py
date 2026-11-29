import sqlite3, uuid, json
from datetime import datetime
from pathlib import Path
from valuation import predict_range

DB = Path(__file__).parent / "data" / "agent.db"
DB.parent.mkdir(exist_ok=True)
STAGES = ["new", "valuation_given", "inspection_booked", "lost"]


def _db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS bookings(id TEXT PRIMARY KEY, name TEXT, phone TEXT, "
                "city TEXT, slot TEXT, car TEXT, created TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS crm(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, "
                "stage TEXT, notes TEXT, created TEXT)")
    return con


def get_valuation(brand, model, fuel_type, transmission_type, vehicle_age, km_driven,
                  engine=None, max_power=None, mileage=None, seats=None):
    if not (0 <= vehicle_age <= 25 and 0 <= km_driven <= 500_000):
        return {"error": "vehicle_age must be 0-25 and km_driven 0-500000"}
    car = dict(brand=brand, model=model, fuel_type=fuel_type, transmission_type=transmission_type,
               vehicle_age=int(vehicle_age), km_driven=int(km_driven))
    for k, v in dict(engine=engine, max_power=max_power, mileage=mileage, seats=seats).items():
        if v is not None:
            car[k] = v
    out = predict_range(car)
    if "error" not in out:
        out["currency"] = "INR"
    return out


PLACEHOLDER_NAMES = {"", "customer", "user", "unknown", "client", "seller", "n/a", "none"}


def book_inspection(name, phone, city, slot, car_summary):
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) != 10:
        return {"error": "phone must have 10 digits"}
    try:
        when = datetime.fromisoformat(slot)
    except ValueError:
        return {"error": "slot must be ISO format, e.g. 2026-12-05T11:00"}
    if when < datetime.now():
        return {"error": "slot is in the past"}
    bid = "INS-" + uuid.uuid4().hex[:6].upper()
    with _db() as con:
        con.execute("INSERT INTO bookings VALUES (?,?,?,?,?,?,?)",
                    (bid, name, digits, city, slot, car_summary, datetime.now().isoformat()))
    return {"booking_id": bid, "status": "confirmed (mock)", "city": city, "slot": slot}


def update_crm(name, stage, notes=""):
    if str(name).strip().lower() in PLACEHOLDER_NAMES:
        return {"error": "need the user's real name; ask for it before updating the CRM"}
    if stage not in STAGES:
        return {"error": f"stage must be one of {STAGES}"}
    with _db() as con:
        con.execute("INSERT INTO crm(name, stage, notes, created) VALUES (?,?,?,?)",
                    (name, stage, notes, datetime.now().isoformat()))
    return {"status": "saved (mock)", "name": name, "stage": stage}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


S, N = {"type": "string"}, {"type": "number"}
TOOLS = [
    _fn("get_valuation",
        "Estimate the asking-price range (INR) for a used car. Optional specs: pass them only if the "
        "user stated them; otherwise omit and the tool assumes typical ones and reports which.",
        {"brand": S, "model": S, "fuel_type": S, "transmission_type": S,
         "vehicle_age": {"type": "integer"}, "km_driven": {"type": "integer"},
         "engine": N, "max_power": N, "mileage": N, "seats": {"type": "integer"}},
        ["brand", "model", "fuel_type", "transmission_type", "vehicle_age", "km_driven"]),
    _fn("book_inspection", "Book a mock inspection. Only call after the user confirmed all details.",
        {"name": S, "phone": S, "city": S, "slot": {"type": "string", "description": "ISO datetime"},
         "car_summary": S}, ["name", "phone", "city", "slot", "car_summary"]),
    _fn("update_crm", "Record the lead's stage and notes in the CRM (mock).",
        {"name": S, "stage": {"type": "string", "enum": STAGES}, "notes": S}, ["name", "stage"]),
]
DISPATCH = {"get_valuation": get_valuation, "book_inspection": book_inspection, "update_crm": update_crm}