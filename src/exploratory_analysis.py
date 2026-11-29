"""
Exploratory Data Analysis (EDA) Module for Jordan Traffic Intelligence (JTI).
Computes rigorous descriptive and inferential statistics for traffic patterns.
"""
from typing import Dict, Any, List
import pandas as pd
import numpy as np

class ExploratoryAnalysis:
    """Computes statistical summaries across temporal, spatial, and human factors."""

    @classmethod
    def get_summary_kpis(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates primary KPIs for executive dashboard and reports."""
        total_accidents = len(df)
        if total_accidents == 0:
            return {
                "total_accidents": 0,
                "fatal_accidents": 0,
                "severe_accidents": 0,
                "avg_driver_age": 0.0,
                "top_accident_type": "N/A",
                "num_cities": 0,
                "num_governorates": 0,
                "total_casualties": 0,
                "fatal_rate_pct": 0.0,
                "severe_rate_pct": 0.0,
            }

        fatal_count = int((df["accident_severity"] == "Fatal").sum()) if "accident_severity" in df.columns else 0
        severe_count = int((df["accident_severity"] == "Severe Injury").sum()) if "accident_severity" in df.columns else 0
        avg_age = round(float(df["driver_age"].dropna().mean()), 1) if "driver_age" in df.columns and not df["driver_age"].dropna().empty else 0.0

        top_type = df["accident_type"].mode()[0] if "accident_type" in df.columns and not df["accident_type"].dropna().empty else "N/A"
        num_cities = int(df["city"].nunique()) if "city" in df.columns else 0
        num_govs = int(df["governorate"].nunique()) if "governorate" in df.columns else 0
        total_cas = int(df["num_casualties"].sum()) if "num_casualties" in df.columns else 0

        return {
            "total_accidents": total_accidents,
            "fatal_accidents": fatal_count,
            "severe_accidents": severe_count,
            "avg_driver_age": avg_age,
            "top_accident_type": top_type,
            "num_cities": num_cities,
            "num_governorates": num_govs,
            "total_casualties": total_cas,
            "fatal_rate_pct": round((fatal_count / total_accidents) * 100, 2),
            "severe_rate_pct": round((severe_count / total_accidents) * 100, 2),
        }

    @classmethod
    def analyze_severity_distribution(cls, df: pd.DataFrame) -> pd.DataFrame:
        if "accident_severity" not in df.columns or df.empty:
            return pd.DataFrame(columns=["accident_severity", "count", "percentage"])
        counts = df["accident_severity"].value_counts().reset_index()
        counts.columns = ["accident_severity", "count"]
        counts["percentage"] = (counts["count"] / len(df) * 100).round(2)
        return counts

    @classmethod
    def analyze_governorates(cls, df: pd.DataFrame) -> pd.DataFrame:
        if "governorate" not in df.columns or df.empty:
            return pd.DataFrame()
        res = df.groupby("governorate").agg(
            total_accidents=("accident_id", "count") if "accident_id" in df.columns else ("governorate", "count"),
            fatal_accidents=("accident_severity", lambda s: (s == "Fatal").sum()) if "accident_severity" in df.columns else ("governorate", lambda _: 0),
            severe_accidents=("accident_severity", lambda s: (s == "Severe Injury").sum()) if "accident_severity" in df.columns else ("governorate", lambda _: 0),
            total_casualties=("num_casualties", "sum") if "num_casualties" in df.columns else ("governorate", lambda _: 0)
        ).reset_index()
        res["percentage"] = (res["total_accidents"] / len(df) * 100).round(2)
        return res.sort_values(by="total_accidents", ascending=False)

    @classmethod
    def analyze_driver_errors(cls, df: pd.DataFrame) -> pd.DataFrame:
        if "driver_error" not in df.columns or df.empty:
            return pd.DataFrame()
        counts = df["driver_error"].value_counts().reset_index()
        counts.columns = ["driver_error", "count"]
        counts["percentage"] = (counts["count"] / len(df) * 100).round(2)
        return counts

    @classmethod
    def analyze_time_patterns(cls, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        results = {}
        if "accident_hour" in df.columns and not df["accident_hour"].dropna().empty:
            hr_df = df["accident_hour"].dropna().astype(int).value_counts().sort_index().reset_index()
            hr_df.columns = ["hour", "count"]
            results["by_hour"] = hr_df

        if "day_of_week" in df.columns and not df["day_of_week"].dropna().empty:
            days_order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
            dow_df = df["day_of_week"].value_counts().reindex(days_order).fillna(0).reset_index()
            dow_df.columns = ["day_of_week", "count"]
            results["by_day_of_week"] = dow_df

        if "month_name" in df.columns and not df["month_name"].dropna().empty:
            month_order = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December"
            ]
            m_df = df["month_name"].value_counts().reindex(month_order).fillna(0).reset_index()
            m_df.columns = ["month", "count"]
            results["by_month"] = m_df

        return results

    @classmethod
    def compute_correlations(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Computes correlation matrix for numeric indicators."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols_to_keep = [c for c in numeric_cols if c not in ["latitude", "longitude", "year"]]
        if len(cols_to_keep) < 2:
            return pd.DataFrame()
        return df[cols_to_keep].corr().round(3)
