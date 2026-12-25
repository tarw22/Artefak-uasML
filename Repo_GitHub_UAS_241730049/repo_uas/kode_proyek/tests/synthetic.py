"""Generator CSV SINTETIS berformat Zomato, HANYA untuk uji otomatis (smoke test). Bukan data penelitian dan tidak boleh dilaporkan sebagai hasil."""
import numpy as np
import pandas as pd


def buat_csv_sintetis(path, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    tgl = pd.date_range("2022-02-11", periods=60).strftime("%d-%m-%Y").to_numpy()
    idx = np.sort(rng.integers(0, len(tgl), n))
    lat1 = rng.uniform(12.9, 13.1, n); lon1 = rng.uniform(77.5, 77.7, n)
    lat2 = lat1 + rng.uniform(0.01, 0.15, n); lon2 = lon1 + rng.uniform(0.01, 0.15, n)
    traffic = rng.choice(["Low ", "Medium ", "High ", "Jam "], n, p=[.3, .3, .25, .15])
    multi = rng.choice([0, 1, 2, 3], n, p=[.5, .3, .15, .05])
    cuaca = rng.choice(["conditions Sunny", "conditions Cloudy", "conditions Fog", "conditions Stormy", "conditions Sandstorms", "conditions Windy"], n)
    kota = rng.choice(["Urban ", "Metropolitian ", "Semi-Urban "], n, p=[.3, .6, .1])
    jarak = np.hypot(lat2 - lat1, lon2 - lon1) * 111
    skor = 12 + 1.8 * jarak + 4 * multi + 4 * np.array([{"Low ": 0, "Medium ": 1, "High ": 2, "Jam ": 3}[t] for t in traffic]) + 3 * (cuaca == "conditions Fog") + rng.normal(0, 4, n)
    d = pd.DataFrame({
        "ID": [f"0x{i:04x}" for i in range(n)], "Delivery_person_ID": [f"R{rng.integers(1, 90):03d}" for _ in range(n)],
        "Delivery_person_Age": rng.integers(20, 40, n).astype(str), "Delivery_person_Ratings": np.round(rng.uniform(3.5, 5, n), 1).astype(str),
        "Restaurant_latitude": lat1, "Restaurant_longitude": lon1, "Delivery_location_latitude": lat2, "Delivery_location_longitude": lon2,
        "Order_Date": tgl[idx], "Time_Orderd": "11:30", "Time_Order_picked": [f"{rng.integers(8, 23):02d}:15:00" for _ in range(n)],
        "Weatherconditions": cuaca, "Road_traffic_density": traffic, "Vehicle_condition": rng.integers(0, 3, n),
        "Type_of_order": rng.choice(["Snack ", "Meal ", "Drinks ", "Buffet "], n), "Type_of_vehicle": rng.choice(["motorcycle ", "scooter ", "electric_scooter "], n),
        "multiple_deliveries": multi.astype(str), "Festival": rng.choice(["No ", "Yes "], n, p=[.95, .05]), "City": kota,
        "Time_taken(min)": ["(min) " + str(int(max(8, round(v)))) for v in skor]})
    d.loc[rng.choice(n, 40, replace=False), "Delivery_person_Age"] = "NaN "          # nilai hilang gaya dataset asli
    d.to_csv(path, index=False)
    return path
