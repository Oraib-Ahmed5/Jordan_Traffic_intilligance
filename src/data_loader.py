"""
Data Loader Module for Jordan Traffic Intelligence (JTI).
Handles flexible file ingestion (CSV and Excel), dynamic schema detection,
column mapping, data validation, and automated data quality reporting.
"""
from typing import Dict, Any, Tuple, Optional, List
import pandas as pd
import numpy as np
from pathlib import Path
import config

class DataLoader:
    """Flexible dataset loader with robust schema alignment and validation."""

    ALIASES = {
        "accident_id": ["id", "acc_id", "accidentid", "accident_no", "report_id", "record_id", "رقم_الحادث", "معرف"],
        "accident_date": ["date", "acc_date", "incident_date", "crash_date", "day", "تاريخ", "تاريخ_الحادث"],
        "accident_time": ["time", "acc_time", "incident_time", "crash_time", "hour", "hours", "accident_hour", "ساعة", "الوقت", "وقت", "ساعة_الحادث", "وقت_الحادث", "توقيت", "التوقيت"],
        "governorate": ["gov", "province", "mohafazah", "region", "state", "district", "المحافظة", "محافظة"],
        "city": ["location", "town", "municipality", "area", "zone", "المدينة", "المنطقة", "اللواء", "القضاء"],
        "accident_type": ["type", "collision_type", "crash_type", "accident_category", "collision", "run_over", "off_road", "نوع_الحادث", "الحادث"],
        "accident_severity": ["severity", "severity_level", "injury_severity", "damage_level", "injury", "الشدة", "شدة_الحادث", "درجة_الحادث"],
        "driver_age": ["age", "driver_age_years", "age_of_driver", "العمر", "عمر_السائق", "عمر"],
        "driver_gender": ["gender", "sex", "driver_sex", "الجنس", "جنس_السائق"],
        "vehicle_type": ["vehicle", "car_type", "vehicle_category", "transport_mode", "نوع_المركبة", "المركبة", "نوع_السيارة"],
        "weather_conditions": ["weather", "weather_condition", "climate", "atmosphere", "الطقس", "حالة_الطقس", "الجو"],
        "lighting_conditions": ["lighting", "light", "light_conditions", "day_night", "إنارة", "الانارة", "ظروف_الانارة", "الإضاءة", "اضاءة"],
        "road_surface": ["surface", "road_surface_condition", "pavement", "سطح_الطريق"],
        "road_condition": ["road_type", "track_condition", "roadway", "حالة_الطريق", "الطريق"],
        "driver_error": ["cause", "primary_cause", "driver_mistake", "error", "violation", "سبب_الحادث", "خطأ_السائق", "مخالفة", "سبب"],
        "num_vehicles": ["vehicles_involved", "vehicles_count", "n_vehicles", "cars_count", "عدد_المركبات", "مركبات"],
        "num_casualties": ["casualties", "injuries", "casualty_count", "deaths_injuries", "إصابات", "عدد_الإصابات"],
        "speed_limit_kmh": ["speed_limit", "max_speed", "speed", "السرعة_المحددة", "السرعة"],
        "latitude": ["lat", "y_coord", "gps_lat", "latitude_deg", "خط_العرض", "العرض"],
        "longitude": ["lon", "long", "lng", "x_coord", "gps_lon", "longitude_deg", "خط_الطول", "الطول"],
    }

    @classmethod
    def read_file(cls, file_path_or_buffer: Any) -> pd.DataFrame:
        """Reads CSV or Excel file safely into a pandas DataFrame."""
        if isinstance(file_path_or_buffer, (str, Path)):
            path = Path(file_path_or_buffer)
            suffix = path.suffix.lower()
            if suffix in [".csv", ".txt"]:
                # Try UTF-8 then fallback to latin1/cp1256 for Arabic/English texts
                try:
                    df = pd.read_csv(path, encoding="utf-8")
                except UnicodeDecodeError:
                    df = pd.read_csv(path, encoding="cp1256")
            elif suffix in [".xlsx", ".xls"]:
                df = pd.read_excel(path)
            else:
                raise ValueError(f"Unsupported file format: {suffix}. Expected CSV or Excel.")
        else:
            # File buffer from Streamlit file_uploader
            file_name = getattr(file_path_or_buffer, "name", "").lower()
            if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
                df = pd.read_excel(file_path_or_buffer)
            else:
                try:
                    df = pd.read_csv(file_path_or_buffer, encoding="utf-8")
                except Exception:
                    file_path_or_buffer.seek(0)
                    df = pd.read_csv(file_path_or_buffer, encoding="cp1256")
        return df

    @classmethod
    def auto_map_columns(cls, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """
        Maps incoming columns to standard JTI schema using alias dictionaries.
        Preserves original columns that don't match standard aliases.
        """
        mapping = {}
        cleaned_col_names = {c: c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns}

        for orig_col, norm_col in cleaned_col_names.items():
            mapped = False
            for std_col, aliases in cls.ALIASES.items():
                if norm_col == std_col or norm_col in aliases:
                    mapping[orig_col] = std_col
                    mapped = True
                    break
            if not mapped:
                mapping[orig_col] = norm_col

        df_mapped = df.rename(columns=mapping)
        return df_mapped, mapping

    @classmethod
    def generate_quality_report(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Creates a comprehensive data quality and health report."""
        total_rows, total_cols = df.shape
        missing_counts = df.isnull().sum().to_dict()
        missing_pcts = {k: round((v / total_rows) * 100, 2) if total_rows > 0 else 0 for k, v in missing_counts.items()}
        duplicate_count = int(df.duplicated().sum())

        has_coords = "latitude" in df.columns and "longitude" in df.columns
        valid_coords = 0
        if has_coords:
            coord_mask = df["latitude"].notnull() & df["longitude"].notnull()
            coord_mask &= (df["latitude"].between(29.0, 33.5)) & (df["longitude"].between(34.8, 39.5))
            valid_coords = int(coord_mask.sum())

        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

        return {
            "total_records": total_rows,
            "total_columns": total_cols,
            "columns": list(df.columns),
            "duplicate_records": duplicate_count,
            "missing_counts": missing_counts,
            "missing_percentages": missing_pcts,
            "has_gps_coordinates": has_coords and valid_coords > 0,
            "valid_gps_count": valid_coords,
            "gps_coverage_pct": round((valid_coords / total_rows * 100), 2) if total_rows > 0 else 0,
            "dtypes": dtypes,
        }

    @classmethod
    def load_dataset(cls, file_source: Optional[Any] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """High-level entry point to load, map, and inspect data."""
        if file_source is None:
            # Fallback to default sample dataset
            if not config.SAMPLE_DATA_FILE.exists():
                from generate_sample_data import generate_sample_jordan_dataset
                sample_df = generate_sample_jordan_dataset()
                config.SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
                sample_df.to_csv(config.SAMPLE_DATA_FILE, index=False)
            file_source = config.SAMPLE_DATA_FILE

        df_raw = cls.read_file(file_source)
        df_mapped, _ = cls.auto_map_columns(df_raw)
        quality_report = cls.generate_quality_report(df_mapped)
        return df_mapped, quality_report
