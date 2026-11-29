"""
Jordan Traffic Intelligence (JTI) - Configuration Module
Palette: Blue (#2563EB / #38BDF8), Slate Grey (#1E293B / #334155 / #64748B), 
White (#FFFFFF / #F8FAFC), with Accent Yellow (#FACC15 / #F59E0B)
"""
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
GENERATED_REPORTS_DIR = REPORTS_DIR / "generated_reports"
ASSETS_DIR = BASE_DIR / "assets"

# File Paths
SAMPLE_DATA_FILE = SAMPLE_DATA_DIR / "jordan_traffic_accidents_sample.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "jti_cleaned_dataset.csv"
MODEL_FILE = MODELS_DIR / "trained_model.joblib"
METRICS_FILE = MODELS_DIR / "model_metrics.joblib"

# Color Palette: Blue + Slate Grey + Crisp White + Golden Yellow Accent
THEME = {
    "bg_color": "#0F172A",          # Deep Slate 900
    "sidebar_color": "#1E293B",     # Rich Slate 800
    "card_color": "#1E293B",        # Card Slate 800
    "card_alt": "#243248",          # Elevated Card Slate
    "border_color": "#334155",      # Slate 700 Border
    "primary_blue": "#2563EB",      # Royal Blue
    "sky_blue": "#38BDF8",          # Light Vibrant Blue
    "electric_blue": "#60A5FA",     # Soft Glow Blue
    "accent_yellow": "#FACC15",     # Golden Sunshine Yellow
    "warm_yellow": "#F59E0B",       # Amber Yellow
    "pure_white": "#FFFFFF",        # Pure White
    "off_white": "#F8FAFC",         # Slate 50 Off-White
    "muted_grey": "#94A3B8",        # Slate 400 Muted Grey
    "border_light": "rgba(255, 255, 255, 0.08)",
}

# Jordan Geographic Coordinates & Reference Centers
JORDAN_CENTER = {"lat": 31.9522, "lon": 35.9284}  # Amman center
JORDAN_GOVERNORATES = {
    "Amman": {"lat": 31.9539, "lon": 35.9106, "region": "Central"},
    "Zarqa": {"lat": 32.0728, "lon": 36.0880, "region": "Central"},
    "Irbid": {"lat": 32.5568, "lon": 35.8469, "region": "North"},
    "Aqaba": {"lat": 29.5321, "lon": 35.0063, "region": "South"},
    "Mafraq": {"lat": 32.3438, "lon": 36.2081, "region": "North"},
    "Balqa": {"lat": 32.0392, "lon": 35.7272, "region": "Central"},
    "Madaba": {"lat": 31.7160, "lon": 35.7939, "region": "Central"},
    "Jerash": {"lat": 32.2747, "lon": 35.8961, "region": "North"},
    "Ajloun": {"lat": 32.3326, "lon": 35.7517, "region": "North"},
    "Karak": {"lat": 31.1853, "lon": 35.7048, "region": "South"},
    "Tafilah": {"lat": 30.8375, "lon": 35.6177, "region": "South"},
    "Ma'an": {"lat": 30.1927, "lon": 35.7360, "region": "South"},
}

STANDARD_COLUMNS = [
    "accident_id",
    "accident_date",
    "accident_time",
    "governorate",
    "city",
    "accident_type",
    "accident_severity",
    "driver_age",
    "driver_gender",
    "vehicle_type",
    "weather_conditions",
    "lighting_conditions",
    "road_surface",
    "road_condition",
    "driver_error",
    "num_vehicles",
    "num_casualties",
    "speed_limit_kmh",
    "latitude",
    "longitude",
]

# Standard Categorical Values & Visual Coding (Blue, Yellow, Grey, White)
SEVERITY_LEVELS = ["Property Damage Only", "Slight Injury", "Severe Injury", "Fatal"]
SEVERITY_COLORS = {
    "Property Damage Only": "#38BDF8",  # Sky Blue
    "Slight Injury": "#60A5FA",          # Soft Blue
    "Severe Injury": "#FACC15",          # Radiant Yellow
    "Fatal": "#F59E0B",                  # Deep Amber / Golden Yellow
}

ACCIDENT_TYPES = [
    "Collision with Vehicle",
    "Pedestrian Run-over",
    "Overturning / Rollover",
    "Collision with Fixed Object",
    "Side-swipe",
    "Rear-end Collision",
    "Head-on Collision",
]

DRIVER_ERRORS = [
    "Tailgating / Not Leaving Safe Distance",
    "Sudden Lane Change Without Signaling",
    "Distracted Driving / Mobile Phone",
    "Exceeding Speed Limit",
    "Failing to Yield Right of Way",
    "Disobeying Traffic Signal / Stop Sign",
    "Wrong-way Driving",
    "Fatigue / Drowsiness",
    "None / Mechanical Failure",
]

WEATHER_CONDITIONS = ["Clear", "Cloudy", "Rainy", "Foggy / Low Visibility", "Dust Storm / Sandy"]
LIGHTING_CONDITIONS = ["Daylight", "Darkness - Street Lights On", "Darkness - Street Lights Off / None", "Dusk / Dawn"]
ROAD_SURFACES = ["Dry Asphalt", "Wet Asphalt", "Gravel / Unpaved", "Oily / Slippery"]
ROAD_CONDITIONS = ["Good / Level", "Potholes / Uneven", "Under Construction", "Curved / Sharp Turn", "Steep Incline"]
VEHICLE_TYPES = ["Sedan / Saloon", "SUV / 4x4", "Light Pickup Truck", "Heavy Truck / Trailer", "Public Bus / Coaster", "Motorcycle", "Taxi"]
