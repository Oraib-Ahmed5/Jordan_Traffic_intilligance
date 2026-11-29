"""
Generator for realistic Jordanian Traffic Accidents Dataset (JO-TAD format benchmark).
Includes realistic geographic dispersion around all 12 Jordanian governorates,
realistic severity distributions, driver behavior patterns, and environmental factors.
"""
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import config

def generate_sample_jordan_dataset(n_samples: int = 2500, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    random.seed(random_seed)

    # Governorate weights based on population & traffic density in Jordan
    gov_distribution = {
        "Amman": 0.42,
        "Zarqa": 0.16,
        "Irbid": 0.15,
        "Balqa": 0.06,
        "Mafraq": 0.04,
        "Aqaba": 0.04,
        "Madaba": 0.03,
        "Jerash": 0.03,
        "Karak": 0.025,
        "Ajloun": 0.02,
        "Ma'an": 0.015,
        "Tafilah": 0.01
    }
    gov_names = list(gov_distribution.keys())
    gov_probs = list(gov_distribution.values())
    gov_probs = [p / sum(gov_probs) for p in gov_probs]  # Normalize

    governorates = np.random.choice(gov_names, size=n_samples, p=gov_probs)

    # City mapping
    gov_to_cities = {
        "Amman": ["Amman Downtown", "Wadi Al-Seer", "Sweileh", "Jabal Amman", "Shmeisani", "Abdoun", "Marj Al-Hamam", "Sahab"],
        "Zarqa": ["Zarqa City", "Russeifa", "Hashemiya", "Azraq"],
        "Irbid": ["Irbid City", "Ramtha", "Bani Kinana", "Koura"],
        "Balqa": ["Salt", "Fuheis", "Ain Al-Basha", "Deir Alla"],
        "Mafraq": ["Mafraq City", "Ruwaished", "Zaatari"],
        "Aqaba": ["Aqaba City", "Wadi Rum Road", "South Beach Area"],
        "Madaba": ["Madaba City", "Dhiban", "Mount Nebo Area"],
        "Jerash": ["Jerash City", "Souf", "Burma"],
        "Ajloun": ["Ajloun City", "Anjara", "Kufranjah"],
        "Karak": ["Karak City", "Muta", "Ghor Al-Safi"],
        "Ma'an": ["Ma'an City", "Petra / Wadi Musa", "Shobak"],
        "Tafilah": ["Tafilah City", "Busaira", "Hasa"]
    }

    cities = [random.choice(gov_to_cities[g]) for g in governorates]

    # Realistic coordinates with slight jitter around governorate center
    lats = []
    lons = []
    for g in governorates:
        center = config.JORDAN_GOVERNORATES[g]
        # Jitter within ~5-15km radius
        jitter_lat = np.random.normal(0, 0.04)
        jitter_lon = np.random.normal(0, 0.04)
        lats.append(round(center["lat"] + jitter_lat, 6))
        lons.append(round(center["lon"] + jitter_lon, 6))

    # Dates spanning 2023 - 2024
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)
    time_delta_days = (end_date - start_date).days

    dates = [start_date + timedelta(days=int(np.random.randint(0, time_delta_days))) for _ in range(n_samples)]
    dates_str = [d.strftime("%Y-%m-%d") for d in dates]

    # Time with peak rush hours: 07:30-09:30, 14:00-17:00, 20:00-22:30
    hours = []
    times_str = []
    for _ in range(n_samples):
        r = random.random()
        if r < 0.25:
            hr = random.randint(7, 9)
        elif r < 0.60:
            hr = random.randint(14, 18)
        elif r < 0.85:
            hr = random.randint(19, 23)
        else:
            hr = random.randint(0, 6)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        hours.append(hr)
        times_str.append(f"{hr:02d}:{minute:02d}:{second:02d}")

    # Accident Severity Distribution:
    # Property Damage Only: 62%, Slight Injury: 26%, Severe Injury: 9%, Fatal: 3%
    severity_options = config.SEVERITY_LEVELS
    severity_probs = [0.62, 0.26, 0.09, 0.03]
    severities = np.random.choice(severity_options, size=n_samples, p=severity_probs)

    # Driver Age: normal distribution around 34, truncated between 18 and 82
    raw_ages = np.random.normal(35, 12, size=n_samples)
    driver_ages = [int(np.clip(a, 18, 80)) for a in raw_ages]

    # Driver Gender: in Jordan reported traffic statistics, ~82% male drivers, ~18% female drivers
    driver_genders = np.random.choice(["Male", "Female"], size=n_samples, p=[0.82, 0.18])

    # Accident Types
    acc_types = np.random.choice(
        config.ACCIDENT_TYPES,
        size=n_samples,
        p=[0.40, 0.12, 0.10, 0.11, 0.12, 0.10, 0.05]
    )

    # Driver Errors
    driver_errors = np.random.choice(
        config.DRIVER_ERRORS,
        size=n_samples,
        p=[0.24, 0.18, 0.20, 0.14, 0.09, 0.06, 0.03, 0.03, 0.03]
    )

    # Weather Conditions in Jordan (predominantly Clear/Sunny)
    weather = np.random.choice(
        config.WEATHER_CONDITIONS,
        size=n_samples,
        p=[0.72, 0.13, 0.09, 0.04, 0.02]
    )

    # Lighting Conditions based on accident hour
    lighting = []
    for hr in hours:
        if 6 <= hr <= 17:
            lighting.append("Daylight")
        elif hr in [18, 19]:
            lighting.append(random.choice(["Dusk / Dawn", "Darkness - Street Lights On"]))
        else:
            lighting.append(np.random.choice(["Darkness - Street Lights On", "Darkness - Street Lights Off / None"], p=[0.80, 0.20]))

    # Road Surface & Condition
    road_surfaces = []
    for w in weather:
        if w in ["Rainy", "Foggy / Low Visibility"]:
            road_surfaces.append(np.random.choice(["Wet Asphalt", "Oily / Slippery", "Dry Asphalt"], p=[0.75, 0.15, 0.10]))
        else:
            road_surfaces.append(np.random.choice(["Dry Asphalt", "Gravel / Unpaved", "Oily / Slippery"], p=[0.94, 0.04, 0.02]))

    road_conditions = np.random.choice(
        config.ROAD_CONDITIONS,
        size=n_samples,
        p=[0.70, 0.12, 0.06, 0.08, 0.04]
    )

    # Vehicles involved
    num_vehicles = []
    for acc in acc_types:
        if acc in ["Pedestrian Run-over", "Collision with Fixed Object", "Overturning / Rollover"]:
            num_vehicles.append(1)
        elif acc in ["Rear-end Collision", "Head-on Collision", "Side-swipe"]:
            num_vehicles.append(np.random.choice([2, 3, 4], p=[0.84, 0.13, 0.03]))
        else:
            num_vehicles.append(np.random.choice([2, 3, 4, 5], p=[0.78, 0.16, 0.04, 0.02]))

    # Casualties based on severity
    num_casualties = []
    for sev in severities:
        if sev == "Property Damage Only":
            num_casualties.append(0)
        elif sev == "Slight Injury":
            num_casualties.append(np.random.choice([1, 2, 3], p=[0.78, 0.18, 0.04]))
        elif sev == "Severe Injury":
            num_casualties.append(np.random.choice([1, 2, 3, 4], p=[0.60, 0.28, 0.09, 0.03]))
        else:  # Fatal
            num_casualties.append(np.random.choice([1, 2, 3, 5], p=[0.65, 0.22, 0.09, 0.04]))

    # Speed limit (urban vs highway)
    speed_limits = np.random.choice([40, 50, 60, 80, 90, 100, 110], size=n_samples, p=[0.08, 0.22, 0.32, 0.20, 0.10, 0.05, 0.03])

    # Vehicle types
    vehicle_types = np.random.choice(
        config.VEHICLE_TYPES,
        size=n_samples,
        p=[0.55, 0.18, 0.10, 0.07, 0.04, 0.03, 0.03]
    )

    df = pd.DataFrame({
        "accident_id": [f"JOR-2023-{(i+1):05d}" if i < n_samples//2 else f"JOR-2024-{(i+1):05d}" for i in range(n_samples)],
        "accident_date": dates_str,
        "accident_time": times_str,
        "governorate": governorates,
        "city": cities,
        "accident_type": acc_types,
        "accident_severity": severities,
        "driver_age": driver_ages,
        "driver_gender": driver_genders,
        "vehicle_type": vehicle_types,
        "weather_conditions": weather,
        "lighting_conditions": lighting,
        "road_surface": road_surfaces,
        "road_condition": road_conditions,
        "driver_error": driver_errors,
        "num_vehicles": num_vehicles,
        "num_casualties": num_casualties,
        "speed_limit_kmh": speed_limits,
        "latitude": lats,
        "longitude": lons,
    })

    return df

if __name__ == "__main__":
    df = generate_sample_jordan_dataset(2500)
    config.SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.SAMPLE_DATA_FILE
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} sample records saved to {out_path}")
