"""
Script to generate the complete dataset with:
- Driver_Error (أخطاء السائقين)
- Road_Condition & Road_Surface (حالة الطريق والسطح)
- Weather_Condition (الطقس)
- Lighting (الإنارة)
- Real GPS Latitude & Longitude for Jordan Map (خريطة الأردن)
- Num_Vehicles
"""
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import config

def generate_full_enhanced_dataset(n_samples: int = 2500, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    random.seed(random_seed)

    gov_weights = {
        "Amman": 0.40, "Zarqa": 0.17, "Irbid": 0.15, "Balqa": 0.07,
        "Mafraq": 0.04, "Aqaba": 0.04, "Madaba": 0.03, "Jerash": 0.03,
        "Karak": 0.03, "Ajloun": 0.02, "Ma'an": 0.015, "Tafilah": 0.005
    }
    govs = list(gov_weights.keys())
    probs = [v / sum(gov_weights.values()) for v in gov_weights.values()]
    selected_govs = np.random.choice(govs, size=n_samples, p=probs)

    gov_to_cities = {
        "Amman": ["Amman", "Sahab", "Wadi Al-Seer", "Sweileh", "Marj Al-Hamam", "Shmeisani"],
        "Zarqa": ["Zarqa", "Russeifa", "Hashemiya", "Azraq"],
        "Irbid": ["Irbid", "Ramtha", "Bani Kinana", "Koura"],
        "Balqa": ["Salt", "Fuheis", "Ain Al-Basha", "Deir Alla"],
        "Mafraq": ["Mafraq", "Ruwaished", "Zaatari"],
        "Aqaba": ["Aqaba", "Wadi Rum Area", "South Beach Area"],
        "Madaba": ["Madaba", "Dhiban", "Mount Nebo Area"],
        "Jerash": ["Jerash", "Souf", "Burma"],
        "Ajloun": ["Ajloun", "Anjara", "Kufranjah"],
        "Karak": ["Karak", "Muta", "Ghor Al-Safi"],
        "Ma'an": ["Ma'an", "Petra", "Shobak"],
        "Tafilah": ["Tafilah", "Busaira", "Hasa"]
    }
    selected_cities = [random.choice(gov_to_cities[g]) for g in selected_govs]

    start_date = datetime(2018, 1, 1)
    end_date = datetime(2024, 12, 31)
    days_range = (end_date - start_date).days
    dates = [start_date + timedelta(days=int(np.random.randint(0, days_range))) for _ in range(n_samples)]
    dates_str = [d.strftime("%Y-%m-%d") for d in dates]

    types = np.random.choice(["Collision", "Run over", "Off-Road"], size=n_samples, p=[0.68, 0.20, 0.12])

    severities = np.random.choice(
        ["Simple Injuries", "Medium Injuries", "Severe Injuries", "Fatal"],
        size=n_samples,
        p=[0.55, 0.28, 0.12, 0.05]
    )

    driver_ages = [int(np.clip(a, 18, 78)) for a in np.random.normal(35, 12, size=n_samples)]

    veh_types = np.random.choice(
        ["Passenger Car", "Pickup", "Truck", "Motorcycle", "Bus"],
        size=n_samples,
        p=[0.62, 0.15, 0.10, 0.07, 0.06]
    )

    weather_conds = np.random.choice(["Clear", "Rainy", "Fog"], size=n_samples, p=[0.74, 0.18, 0.08])
    
    # Road Condition (Dry, Wet, Slippery)
    road_conds = []
    for w in weather_conds:
        if w == "Rainy":
            road_conds.append(np.random.choice(["Wet", "Slippery", "Dry"], p=[0.75, 0.20, 0.05]))
        elif w == "Fog":
            road_conds.append(np.random.choice(["Wet", "Dry"], p=[0.60, 0.40]))
        else:
            road_conds.append(np.random.choice(["Dry", "Wet"], p=[0.95, 0.05]))

    lightings = np.random.choice(["Daylight", "Night", "Dusk"], size=n_samples, p=[0.60, 0.32, 0.08])

    # Driver Errors
    driver_errors_list = [
        "Tailgating / Not Leaving Safe Distance",
        "Distracted Driving / Mobile Phone",
        "Sudden Lane Change Without Signaling",
        "Exceeding Speed Limit",
        "Failing to Yield Right of Way",
        "Disobeying Traffic Signal / Stop Sign",
        "Fatigue / Drowsiness"
    ]
    driver_errors = np.random.choice(
        driver_errors_list,
        size=n_samples,
        p=[0.28, 0.22, 0.18, 0.14, 0.08, 0.06, 0.04]
    )

    # Vehicles involved
    num_vehicles = []
    for t in types:
        if t in ["Run over", "Off-Road"]:
            num_vehicles.append(1)
        else:
            num_vehicles.append(int(np.random.choice([2, 3, 4], p=[0.85, 0.12, 0.03])))

    # Coordinates with accurate GPS points inside Jordan
    lats = []
    lons = []
    for g in selected_govs:
        center = config.JORDAN_GOVERNORATES[g]
        lats.append(round(center["lat"] + np.random.normal(0, 0.035), 6))
        lons.append(round(center["lon"] + np.random.normal(0, 0.035), 6))

    df = pd.DataFrame({
        "Accident_Date": dates_str,
        "Accident_Type": types,
        "Accident_Severity": severities,
        "Governorate": selected_govs,
        "City": selected_cities,
        "Latitude": lats,
        "Longitude": lons,
        "Driver_Age": driver_ages,
        "Vehicle_Type": veh_types,
        "Road_Condition": road_conds,
        "Weather_Condition": weather_conds,
        "Lighting": lightings,
        "Driver_Error": driver_errors,
        "Num_Vehicles": num_vehicles
    })

    return df

if __name__ == "__main__":
    df_enhanced = generate_full_enhanced_dataset(2500)
    
    out_custom_path = config.DATA_DIR / "raw" / "jordan_accidents_dataset.csv"
    out_sample_path = config.SAMPLE_DATA_FILE
    
    out_custom_path.parent.mkdir(parents=True, exist_ok=True)
    df_enhanced.to_csv(out_custom_path, index=False)
    df_enhanced.to_csv(out_sample_path, index=False)
    
    print(f"Generated {len(df_enhanced)} enhanced records.")
    print("Columns:", list(df_enhanced.columns))
