"""
Feature Engineering Module for Jordan Traffic Intelligence (JTI).
Creates temporal, environmental, demographic, and risk features
without data leakage (e.g. no post-accident casualties used as pre-accident features).
"""
import pandas as pd
import numpy as np

class FeatureEngineer:
    """Feature derivation pipeline maintaining temporal and causal integrity."""

    @classmethod
    def engineer_features(cls, df: pd.DataFrame) -> pd.DataFrame:
        df_feat = df.copy()

        # 1. Temporal feature extraction (when accident_date is available)
        if "accident_date" in df_feat.columns and pd.api.types.is_datetime64_any_dtype(df_feat["accident_date"]):
            df_feat["year"] = df_feat["accident_date"].dt.year
            df_feat["month"] = df_feat["accident_date"].dt.month
            df_feat["month_name"] = df_feat["accident_date"].dt.strftime("%B")
            df_feat["day_of_month"] = df_feat["accident_date"].dt.day
            df_feat["day_of_week"] = df_feat["accident_date"].dt.day_name()
            df_feat["day_of_week_num"] = df_feat["accident_date"].dt.dayofweek
            # Jordanian weekend: Friday (4) and Saturday (5)
            df_feat["is_weekend"] = df_feat["day_of_week_num"].isin([4, 5]).astype(int)

            # Seasonal category in Jordan
            def get_season(m):
                if m in [12, 1, 2]:
                    return "Winter"
                elif m in [3, 4, 5]:
                    return "Spring"
                elif m in [6, 7, 8]:
                    return "Summer"
                elif m in [9, 10, 11]:
                    return "Autumn"
                return "Unknown"

            df_feat["season"] = df_feat["month"].apply(get_season)

        # 2. Time of Day Bins
        if "accident_hour" in df_feat.columns:
            def categorize_time_period(hr):
                if pd.isna(hr):
                    return "Unknown"
                hr = int(hr)
                if 7 <= hr <= 9:
                    return "Morning Rush (07:00-09:59)"
                elif 10 <= hr <= 13:
                    return "Midday (10:00-13:59)"
                elif 14 <= hr <= 17:
                    return "Afternoon Rush (14:00-17:59)"
                elif 18 <= hr <= 22:
                    return "Evening / Night (18:00-22:59)"
                else:
                    return "Late Night / Dawn (23:00-06:59)"

            df_feat["time_period"] = df_feat["accident_hour"].apply(categorize_time_period)
            df_feat["is_nighttime"] = df_feat["accident_hour"].apply(
                lambda h: 1 if pd.notnull(h) and (h >= 19 or h <= 5) else 0
            )

        # 3. Driver Age Groups (WHO / Traffic Safety Standards)
        if "driver_age" in df_feat.columns:
            def categorize_age(age):
                if pd.isna(age):
                    return "Unknown"
                if age < 25:
                    return "Young Adult (<25)"
                elif age <= 40:
                    return "Prime Adult (25-40)"
                elif age <= 60:
                    return "Middle Aged (41-60)"
                else:
                    return "Senior (>60)"

            df_feat["age_group"] = df_feat["driver_age"].apply(categorize_age)

        # 4. Binary Severity indicator (Severe/Fatal vs Property Damage/Slight)
        if "accident_severity" in df_feat.columns:
            df_feat["is_high_severity"] = df_feat["accident_severity"].isin(["Severe Injury", "Fatal"]).astype(int)

        # 5. Adverse Environmental Indicator
        if "weather_conditions" in df_feat.columns and "road_surface" in df_feat.columns:
            adverse_weather = df_feat["weather_conditions"].isin(["Rainy", "Foggy / Low Visibility", "Dust Storm / Sandy"])
            adverse_surface = df_feat["road_surface"].isin(["Wet Asphalt", "Oily / Slippery", "Gravel / Unpaved"])
            df_feat["is_adverse_condition"] = (adverse_weather | adverse_surface).astype(int)

        return df_feat
