"""
Jordan Traffic Intelligence (JTI)
Main Streamlit Application - Fully Bilingual (Arabic / English)
A premium, Blue & Slate Grey theme with Crisp White & Sunshine Yellow highlights.
Designed for Jordan Traffic Accident Intelligence & Graduation Presentation.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import importlib

import config
import src.translations
importlib.reload(src.translations)
from src.translations import TRANSLATIONS
from src.data_loader import DataLoader
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.exploratory_analysis import ExploratoryAnalysis
from src.visualization import Visualizer, DARK_LAYOUT
from src.machine_learning import MLPipeline
from src.report_generator import ReportGenerator

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="Jordan Traffic Intelligence (JTI)",
    page_icon="🇯🇴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- LOAD STYLES -----------------
def load_css():
    css_file = config.ASSETS_DIR / "styles.css"
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ----------------- CACHED DATA INGESTION -----------------
@st.cache_data(show_spinner=False)
def load_and_process_data(file_buffer=None):
    if file_buffer is not None:
        raw_df = DataLoader.read_file(file_buffer)
        df_mapped, _ = DataLoader.auto_map_columns(raw_df)
        quality = DataLoader.generate_quality_report(df_mapped)
    else:
        df_mapped, quality = DataLoader.load_dataset(config.SAMPLE_DATA_FILE)

    clean_df, audit = DataCleaner.clean_dataset(df_mapped)
    feat_df = FeatureEngineer.engineer_features(clean_df)
    return feat_df, quality, audit

# ----------------- SIDEBAR CONTROLS -----------------
# Language Selector at the very top of Sidebar
lang_choice = st.sidebar.radio("🌐 Language / اللغة", ["العربية (Arabic)", "English"], index=0)
lang = "ar" if "العربية" in lang_choice else "en"
t = TRANSLATIONS[lang]
is_rtl = (lang == "ar")
rtl_class = "rtl" if is_rtl else ""

# Header Branding Card
st.sidebar.markdown(f"""
<div style="text-align: center; padding: 0.6rem 0.2rem; background: linear-gradient(145deg, #1E293B, #0F172A); border: 1px solid #334155; border-radius: 12px; margin-bottom: 1rem;">
    <div style="font-size: 1.8rem; line-height: 1.2;">🇯🇴</div>
    <h2 style="color: #FFFFFF; margin: 0.2rem 0 0 0; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em;">
        {t['title'].split()[0]} <span style="color: #FACC15;">{' '.join(t['title'].split()[1:])}</span>
    </h2>
    <p style="color: #38BDF8; font-size: 0.78rem; font-weight: 600; margin: 0.2rem 0 0 0; text-transform: uppercase; letter-spacing: 0.05em;">{t['subtitle']}</p>
</div>
""", unsafe_allow_html=True)

# Navigation Options mapped to translations
PAGE_KEYS = [
    "page_1", "page_2", "page_3", "page_4", "page_comp",
    "page_5", "page_6", "page_7", "page_8", "page_dict"
]
page_labels = [t[k] for k in PAGE_KEYS]
selected_label = st.sidebar.radio(t["nav_menu"], page_labels, index=0)
selected_page_key = PAGE_KEYS[page_labels.index(selected_label)]

st.sidebar.markdown("---")
st.sidebar.markdown(f"### {t['data_ingestion']}")
uploaded_file = st.sidebar.file_uploader(t["upload_label"], type=["csv", "xlsx", "xls"])

df_full, quality_rep, audit_rep = load_and_process_data(uploaded_file)

# Dynamic Global Filters
st.sidebar.markdown(f"### {t['global_filters']}")

# Governorate Filter
gov_options = [t["all_governorates"]] + sorted(df_full["governorate"].dropna().unique().tolist()) if "governorate" in df_full.columns else [t["all_governorates"]]
selected_gov = st.sidebar.selectbox(t["governorate"], gov_options)

# Severity Filter
sev_options = [t["all_severities"]] + sorted(df_full["accident_severity"].dropna().unique().tolist()) if "accident_severity" in df_full.columns else [t["all_severities"]]
selected_sev = st.sidebar.selectbox(t["severity"], sev_options)

# Filter Application
df_filtered = df_full.copy()
if selected_gov != t["all_governorates"]:
    df_filtered = df_filtered[df_filtered["governorate"] == selected_gov]
if selected_sev != t["all_severities"]:
    df_filtered = df_filtered[df_filtered["accident_severity"] == selected_sev]

# Reset Filters Button
if st.sidebar.button(t["reset_filters"], use_container_width=True):
    st.rerun()

# ----------------- HELPER FOR KPI CARDS -----------------
def render_kpi(col, title, value, subtitle=None, badge=None, badge_type="blue"):
    badge_class = "jti-badge"
    if badge_type == "yellow":
        badge_class = "jti-badge jti-badge-yellow"
    elif badge_type == "white":
        badge_class = "jti-badge jti-badge-white"

    badge_html = f"<span class='{badge_class}'>{badge}</span>" if badge else ""
    sub_html = f"<div class='jti-stat-subtitle'>{subtitle}</div>" if subtitle else ""
    card_rtl = "rtl" if is_rtl else ""
    col.markdown(f"""
    <div class="jti-stat-card {card_rtl}">
        <div class="jti-stat-top">
            <div class="jti-stat-title">{title}</div>
            {badge_html}
        </div>
        <div class="jti-stat-value">{value}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)

kpis = ExploratoryAnalysis.get_summary_kpis(df_filtered)

# =========================================================================
# PAGE 1: OVERVIEW DASHBOARD
# =========================================================================
if selected_page_key == "page_1":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p1_header']}</h1>
            <p>{t['p1_desc']}</p>
        </div>
        <div>
            <span class="jti-badge jti-badge-yellow" style="font-size: 0.82rem; padding: 0.35rem 0.8rem;">{t['badge_live']}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    render_kpi(c1, t["kpi_total"], f"{kpis.get('total_accidents', 0):,}", t["badge_active"], badge=t["badge_active"], badge_type="blue")
    render_kpi(c2, t["kpi_fatal"], f"{kpis.get('fatal_accidents', 0):,}", f"{kpis.get('fatal_rate_pct', 0.0)}%", badge=t["badge_critical"], badge_type="yellow")
    render_kpi(c3, t["kpi_severe"], f"{kpis.get('severe_accidents', 0):,}", f"{kpis.get('severe_rate_pct', 0.0)}%", badge=t["badge_severe"], badge_type="yellow")
    render_kpi(c4, t["kpi_age"], f"{kpis.get('avg_driver_age', 0.0)}", t["years"], badge=t["badge_mean"], badge_type="white")
    render_kpi(c5, t["kpi_type"], str(kpis.get('top_accident_type', 'N/A')).split()[0], t["most_freq"], badge=t["badge_pattern"], badge_type="blue")
    render_kpi(c6, t["kpi_cities"], f"{kpis.get('num_cities', 0)}", f"{kpis.get('num_governorates', 0)} {t['governorate']}", badge=t["badge_jordan"], badge_type="white")

    st.markdown("<div style='margin-top: 1.4rem;'></div>", unsafe_allow_html=True)

    row1_c1, row1_c2 = st.columns([1, 1])
    with row1_c1:
        st.plotly_chart(Visualizer.plot_severity_donut(df_filtered), use_container_width=True)
    with row1_c2:
        st.plotly_chart(Visualizer.plot_monthly_trend(df_filtered), use_container_width=True)

    row2_c1, row2_c2 = st.columns([1, 1])
    with row2_c1:
        st.plotly_chart(Visualizer.plot_top_governorates(df_filtered), use_container_width=True)
    with row2_c2:
        st.plotly_chart(Visualizer.plot_hourly_distribution(df_filtered), use_container_width=True)

# =========================================================================
# PAGE 2: ACCIDENT ANALYSIS
# =========================================================================
elif selected_page_key == "page_2":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p2_header']}</h1>
            <p>{t['p2_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        acc_type_counts = df_filtered["accident_type"].value_counts().reset_index()
        acc_type_counts.columns = ["Type", "Count"]
        fig_type = px.bar(
            acc_type_counts, x="Count", y="Type", orientation="h",
            title=f"<b>{t['p2_dist_types']}</b>",
            color="Count", color_continuous_scale=["#1E293B", "#2563EB", "#38BDF8", "#FACC15"]
        )
        fig_type.update_layout(**DARK_LAYOUT, coloraxis_showscale=False, yaxis_title=None)
        st.plotly_chart(fig_type, use_container_width=True)

    with col2:
        if "num_vehicles" in df_filtered.columns:
            fig_veh = px.histogram(
                df_filtered, x="num_vehicles", color="accident_severity",
                barmode="group", color_discrete_map=config.SEVERITY_COLORS,
                title=f"<b>{t['p2_veh_hist']}</b>"
            )
            fig_veh.update_layout(**DARK_LAYOUT, xaxis_title="Vehicles", yaxis_title="Accidents")
            st.plotly_chart(fig_veh, use_container_width=True)
        else:
            # Fallback to accident severity count if num_vehicles not in dataset
            fig_sev = Visualizer.plot_severity_donut(df_filtered)
            st.plotly_chart(fig_sev, use_container_width=True)

    st.markdown("<div style='margin-top: 1.2rem;'></div>", unsafe_allow_html=True)

    col3, col4 = st.columns([1, 1])
    with col3:
        if "vehicle_type" in df_filtered.columns:
            veh_cat = df_filtered["vehicle_type"].value_counts().reset_index()
            veh_cat.columns = ["Vehicle Type", "Count"]
            fig_veh_pie = px.pie(
                veh_cat, names="Vehicle Type", values="Count", hole=0.5,
                title=f"<b>{t['p2_veh_type']}</b>",
                color_discrete_sequence=["#38BDF8", "#60A5FA", "#FACC15", "#94A3B8", "#2563EB", "#F59E0B"]
            )
            fig_veh_pie.update_layout(**DARK_LAYOUT)
            st.plotly_chart(fig_veh_pie, use_container_width=True)

    with col4:
        if "driver_error" in df_filtered.columns:
            st.plotly_chart(Visualizer.plot_driver_errors_bar(df_filtered), use_container_width=True)
        else:
            # Fallback to top governorates bar chart
            st.plotly_chart(Visualizer.plot_top_governorates(df_filtered), use_container_width=True)

# =========================================================================
# PAGE 3: TIME ANALYSIS
# =========================================================================
elif selected_page_key == "page_3":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p3_header']}</h1>
            <p>{t['p3_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(Visualizer.plot_hourly_distribution(df_filtered), use_container_width=True)
    with col2:
        st.plotly_chart(Visualizer.plot_weekday_severity(df_filtered), use_container_width=True)

    st.markdown("<div style='margin-top: 1.2rem;'></div>", unsafe_allow_html=True)

    if "time_period" in df_filtered.columns:
        tp_counts = df_filtered["time_period"].value_counts().reset_index()
        tp_counts.columns = ["Time Interval", "Incidents"]
        fig_tp = px.bar(
            tp_counts, x="Time Interval", y="Incidents",
            title=f"<b>{t['p3_windows']}</b>",
            color="Incidents", color_continuous_scale=["#1E293B", "#38BDF8", "#FACC15"]
        )
        fig_tp.update_layout(**DARK_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig_tp, use_container_width=True)

# =========================================================================
# PAGE 4: GEOGRAPHIC ANALYSIS
# =========================================================================
elif selected_page_key == "page_4":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p4_header']}</h1>
            <p>{t['p4_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    map_df = df_filtered.copy()
    
    # Check if exact coordinates exist
    has_exact_coords = (
        "latitude" in map_df.columns and "longitude" in map_df.columns and
        map_df["latitude"].notnull().any() and map_df["longitude"].notnull().any()
    )

    # If coordinates are missing, fill them with official Jordan Governorate coordinates automatically!
    if not has_exact_coords or map_df["latitude"].isnull().all():
        if "governorate" in map_df.columns:
            map_df["latitude"] = map_df["governorate"].map(lambda g: config.JORDAN_GOVERNORATES.get(str(g), {}).get("lat", config.JORDAN_CENTER["lat"]))
            map_df["longitude"] = map_df["governorate"].map(lambda g: config.JORDAN_GOVERNORATES.get(str(g), {}).get("lon", config.JORDAN_CENTER["lon"]))
        else:
            map_df["latitude"] = config.JORDAN_CENTER["lat"]
            map_df["longitude"] = config.JORDAN_CENTER["lon"]

    map_df = map_df.dropna(subset=["latitude", "longitude"]).copy()

    col_m1, col_m2 = st.columns([3, 1])
    with col_m2:
        st.markdown(f"#### {t['p4_settings']}")
        map_view_type = st.radio(t["p4_mode"], [t["p4_scatter"], t["p4_density"]])
        available_color_attrs = [c for c in ["accident_severity", "governorate", "accident_type", "weather_conditions"] if c in map_df.columns]
        point_color = st.selectbox(t["p4_color_by"], available_color_attrs if available_color_attrs else ["latitude"])

    with col_m1:
        scatter_map_fn = getattr(px, "scatter_map", getattr(px, "scatter_mapbox", None))
        density_map_fn = getattr(px, "density_map", getattr(px, "density_mapbox", None))
        map_style_param = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"

        hover_data_dict = {
            "latitude": ":.4f",
            "longitude": ":.4f",
        }
        if "accident_severity" in map_df.columns:
            hover_data_dict["accident_severity"] = True
        if "accident_type" in map_df.columns:
            hover_data_dict["accident_type"] = True

        if map_view_type == t["p4_scatter"]:
            kwargs = {
                "data_frame": map_df,
                "lat": "latitude",
                "lon": "longitude",
                "color": point_color,
                "color_discrete_map": config.SEVERITY_COLORS if point_color == "accident_severity" else None,
                "hover_name": "city" if "city" in map_df.columns else ("governorate" if "governorate" in map_df.columns else None),
                "hover_data": hover_data_dict,
                "zoom": 7.0,
                "center": config.JORDAN_CENTER,
                "title": f"<b>{t['p4_header']}</b>",
                map_style_param: "carto-darkmatter"
            }
            fig_map = scatter_map_fn(**kwargs)
        else:
            kwargs = {
                "data_frame": map_df,
                "lat": "latitude",
                "lon": "longitude",
                "radius": 18,
                "center": config.JORDAN_CENTER,
                "zoom": 7.0,
                "title": f"<b>{t['p4_header']}</b>",
                map_style_param: "carto-darkmatter"
            }
            fig_map = density_map_fn(**kwargs)

        fig_map.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_map, use_container_width=True)

    st.markdown(f"**{t['p4_records_plotted']}** `{len(map_df):,}`")

# =========================================================================
# PAGE COMP: HEAD-TO-HEAD GOVERNORATE COMPARISON
# =========================================================================
elif selected_page_key == "page_comp":
    title_comp = t.get("p4_compare_title", "أداة المقارنة المباشرة بين محافظتين (Head-to-Head Comparison) ⚖️" if is_rtl else "Head-to-Head Governorate Comparison ⚖️")
    desc_comp = t.get("p4_compare_desc", "قارن بين محافظتين أردنيتين وجهاً لوجه من حيث مؤشرات السلامة، نسب الوفيات والإصابات، وساعات الذروة." if is_rtl else "Interactive comparative analysis between two Jordanian governorates.")
    
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>⚖️ {title_comp}</h1>
            <p>{desc_comp}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    source_gov_df = df_full if "governorate" in df_full.columns else df_filtered
    available_govs = sorted([g for g in source_gov_df["governorate"].dropna().unique().tolist() if str(g).strip()]) if "governorate" in source_gov_df.columns else []

    if len(available_govs) >= 2:
        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            default_idx1 = 0
            if "Amman" in available_govs:
                default_idx1 = available_govs.index("Amman")
            lbl_gov1 = t.get("p4_select_gov1", "المحافظة الأولى (أ):" if is_rtl else "First Governorate (A):")
            gov_a = st.selectbox(lbl_gov1, available_govs, index=default_idx1, key="comp_gov_a")
        with col_sel2:
            default_idx2 = 1 if len(available_govs) > 1 else 0
            if "Irbid" in available_govs and available_govs.index("Irbid") != default_idx1:
                default_idx2 = available_govs.index("Irbid")
            elif "Zarqa" in available_govs and available_govs.index("Zarqa") != default_idx1:
                default_idx2 = available_govs.index("Zarqa")
            lbl_gov2 = t.get("p4_select_gov2", "المحافظة الثانية (ب):" if is_rtl else "Second Governorate (B):")
            gov_b = st.selectbox(lbl_gov2, available_govs, index=default_idx2, key="comp_gov_b")

        df_a = source_gov_df[source_gov_df["governorate"] == gov_a]
        df_b = source_gov_df[source_gov_df["governorate"] == gov_b]

        tot_a, tot_b = len(df_a), len(df_b)
        
        # Calculate rates defensively
        def calc_rates(sub_df):
            n = len(sub_df)
            if n == 0:
                return 0.0, 0.0, "N/A", "N/A"
            fat_pct = (sub_df["accident_severity"] == "Fatal").mean() * 100 if "accident_severity" in sub_df.columns else 0.0
            sev_pct = (sub_df["accident_severity"] == "Severe Injuries").mean() * 100 if "accident_severity" in sub_df.columns else 0.0
            top_t = str(sub_df["accident_type"].mode()[0]) if "accident_type" in sub_df.columns and not sub_df["accident_type"].dropna().empty else "N/A"
            pk_h = f"{int(sub_df['accident_hour'].mode()[0]):02d}:00" if "accident_hour" in sub_df.columns and not sub_df["accident_hour"].dropna().empty else "N/A"
            return fat_pct, sev_pct, top_t, pk_h

        fat_a, sev_a, typ_a, hr_a = calc_rates(df_a)
        fat_b, sev_b, typ_b, hr_b = calc_rates(df_b)

        lbl_fat_pct = t.get("p4_comp_fatal_pct", "معدل الوفيات (% من الإجمالي)" if is_rtl else "Fatal Rate (%)")
        lbl_sev_pct = t.get("p4_comp_severe_pct", "معدل الإصابات البليغة (% من الإجمالي)" if is_rtl else "Severe Rate (%)")
        lbl_pk_h = t.get("p4_comp_peak_hour", "ساعة الذروة الأكثر تسجيلاً" if is_rtl else "Peak Risk Hour")
        lbl_top_t = t.get("p4_comp_top_type", "نوع الاصطدام السائد" if is_rtl else "Top Collision Type")
        lbl_tot = t.get("kpi_total", "إجمالي الحوادث" if is_rtl else "Total Incidents")

        # Side-by-side scorecard
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown(f"""
            <div style="background: rgba(37,99,235,0.08); border: 2px solid #2563EB; border-radius: 12px; padding: 1.2rem; margin-bottom: 1rem;" class="{rtl_class}">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
                    <h3 style="margin: 0; color: #60A5FA; font-size: 1.3rem;">🏛️ {gov_a}</h3>
                    <span style="background: #2563EB; color: white; padding: 2px 10px; border-radius: 6px; font-weight: bold; font-size: 0.85rem;">{tot_a:,} {lbl_tot}</span>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; font-size: 0.95rem;">
                    <div><span style="color: #94A3B8;">{lbl_fat_pct}:</span> <b style="color: {'#EF4444' if fat_a >= fat_b else '#F8FAFC'}">{fat_a:.1f}%</b></div>
                    <div><span style="color: #94A3B8;">{lbl_sev_pct}:</span> <b style="color: {'#F59E0B' if sev_a >= sev_b else '#F8FAFC'}">{sev_a:.1f}%</b></div>
                    <div><span style="color: #94A3B8;">{lbl_pk_h}:</span> <b style="color: #FACC15;">{hr_a}</b></div>
                    <div><span style="color: #94A3B8;">{lbl_top_t}:</span> <b style="color: #38BDF8;">{typ_a}</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_c2:
            st.markdown(f"""
            <div style="background: rgba(250,204,21,0.06); border: 2px solid #FACC15; border-radius: 12px; padding: 1.2rem; margin-bottom: 1rem;" class="{rtl_class}">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
                    <h3 style="margin: 0; color: #FACC15; font-size: 1.3rem;">🏛️ {gov_b}</h3>
                    <span style="background: #FACC15; color: #0F172A; padding: 2px 10px; border-radius: 6px; font-weight: bold; font-size: 0.85rem;">{tot_b:,} {lbl_tot}</span>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; font-size: 0.95rem;">
                    <div><span style="color: #94A3B8;">{lbl_fat_pct}:</span> <b style="color: {'#EF4444' if fat_b >= fat_a else '#F8FAFC'}">{fat_b:.1f}%</b></div>
                    <div><span style="color: #94A3B8;">{lbl_sev_pct}:</span> <b style="color: {'#F59E0B' if sev_b >= sev_a else '#F8FAFC'}">{sev_b:.1f}%</b></div>
                    <div><span style="color: #94A3B8;">{lbl_pk_h}:</span> <b style="color: #FACC15;">{hr_b}</b></div>
                    <div><span style="color: #94A3B8;">{lbl_top_t}:</span> <b style="color: #38BDF8;">{typ_b}</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Comparative Charts (Row 1: Severity Comparison & Hourly Comparison)
        ch_col1, ch_col2 = st.columns(2)
        
        with ch_col1:
            if "accident_severity" in source_gov_df.columns:
                sev_order = ["Fatal", "Severe Injuries", "Medium Injuries", "Simple Injuries"]
                comp_rows = []
                for s in sev_order:
                    cnt_a = (df_a["accident_severity"] == s).sum()
                    cnt_b = (df_b["accident_severity"] == s).sum()
                    comp_rows.append({"Severity": s, "Governorate": gov_a, "Percent": (cnt_a/tot_a*100) if tot_a > 0 else 0})
                    comp_rows.append({"Severity": s, "Governorate": gov_b, "Percent": (cnt_b/tot_b*100) if tot_b > 0 else 0})
                
                df_sev_chart = pd.DataFrame(comp_rows)
                lbl_chart_sev = t.get("p4_chart_severity", "مقارنة توزيع شدة الحوادث" if is_rtl else "Severity Distribution Comparison")
                fig_comp_sev = px.bar(
                    df_sev_chart,
                    x="Severity",
                    y="Percent",
                    color="Governorate",
                    barmode="group",
                    color_discrete_map={gov_a: "#2563EB", gov_b: "#FACC15"},
                    title=f"<b>{lbl_chart_sev}</b>",
                    labels={"Percent": "% of Incidents", "Severity": "Severity Level"}
                )
                fig_comp_sev.update_layout(**DARK_LAYOUT, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                st.plotly_chart(fig_comp_sev, use_container_width=True)

        with ch_col2:
            if "accident_hour" in source_gov_df.columns:
                hr_rows = []
                for h in range(24):
                    ha_cnt = (df_a["accident_hour"] == h).sum()
                    hb_cnt = (df_b["accident_hour"] == h).sum()
                    hr_rows.append({"Hour": h, "Governorate": gov_a, "Incidents": ha_cnt})
                    hr_rows.append({"Hour": h, "Governorate": gov_b, "Incidents": hb_cnt})
                
                df_hr_chart = pd.DataFrame(hr_rows)
                lbl_chart_hr = t.get("p4_chart_hourly", "مقارنة الساعات الـ 24 وساعات الذروة" if is_rtl else "24-Hour Cycle Comparison")
                fig_comp_hr = px.line(
                    df_hr_chart,
                    x="Hour",
                    y="Incidents",
                    color="Governorate",
                    markers=True,
                    color_discrete_map={gov_a: "#38BDF8", gov_b: "#FACC15"},
                    title=f"<b>{lbl_chart_hr}</b>"
                )
                fig_comp_hr.update_layout(**DARK_LAYOUT, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                fig_comp_hr.update_xaxes(tickmode="linear", tick0=0, dtick=2)
                st.plotly_chart(fig_comp_hr, use_container_width=True)

        # Comparative Chart (Row 2: Typologies Breakdown)
        if "accident_type" in source_gov_df.columns:
            top_types = source_gov_df["accident_type"].value_counts().head(6).index.tolist()
            type_rows = []
            for typ in top_types:
                ta = (df_a["accident_type"] == typ).sum()
                tb = (df_b["accident_type"] == typ).sum()
                type_rows.append({"Collision Type": typ, "Governorate": gov_a, "Count": ta})
                type_rows.append({"Collision Type": typ, "Governorate": gov_b, "Count": tb})
            df_typ_chart = pd.DataFrame(type_rows)
            lbl_chart_typ = t.get("p4_chart_type", "مقارنة أنواع الحوادث الأكثر تكراراً" if is_rtl else "Collision Typology Comparison")
            fig_comp_typ = px.bar(
                df_typ_chart,
                x="Collision Type",
                y="Count",
                color="Governorate",
                barmode="group",
                color_discrete_map={gov_a: "#2563EB", gov_b: "#FACC15"},
                title=f"<b>{lbl_chart_typ}</b>"
            )
            fig_comp_typ.update_layout(**DARK_LAYOUT, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
            st.plotly_chart(fig_comp_typ, use_container_width=True)
    else:
        st.info("At least two governorates are required in the dataset to perform comparison.")

# =========================================================================
# PAGE 5: DRIVER ANALYSIS
# =========================================================================
elif selected_page_key == "page_5":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p5_header']}</h1>
            <p>{t['p5_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(Visualizer.plot_age_distribution_box(df_filtered), use_container_width=True)
    with col2:
        if "driver_gender" in df_filtered.columns:
            gender_counts = df_filtered["driver_gender"].value_counts().reset_index()
            gender_counts.columns = ["Gender", "Count"]
            fig_gen = px.pie(
                gender_counts, names="Gender", values="Count", hole=0.55,
                title=f"<b>{t['p5_gender']}</b>",
                color_discrete_sequence=["#38BDF8", "#FACC15"]
            )
            fig_gen.update_layout(**DARK_LAYOUT)
            st.plotly_chart(fig_gen, use_container_width=True)

    st.markdown("<div style='margin-top: 1.2rem;'></div>", unsafe_allow_html=True)
    st.plotly_chart(Visualizer.plot_driver_errors_bar(df_filtered), use_container_width=True)

# =========================================================================
# PAGE 6: ROAD & WEATHER ANALYSIS
# =========================================================================
elif selected_page_key == "page_6":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p6_header']}</h1>
            <p>{t['p6_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1.2, 0.8])
    with col1:
        st.plotly_chart(Visualizer.plot_weather_road_heatmap(df_filtered), use_container_width=True)
    with col2:
        light_col = "lighting_conditions" if "lighting_conditions" in df_filtered.columns else ("lighting" if "lighting" in df_filtered.columns else None)
        if light_col:
            light_counts = df_filtered[light_col].value_counts().reset_index()
            light_counts.columns = ["Lighting Condition", "Count"]
            fig_light = px.bar(
                light_counts, x="Count", y="Lighting Condition", orientation="h",
                title=f"<b>{t['p6_lighting']}</b>",
                color="Count", color_continuous_scale=["#1E293B", "#38BDF8", "#FACC15"]
            )
            fig_light.update_layout(**DARK_LAYOUT, coloraxis_showscale=False, yaxis_title=None)
            st.plotly_chart(fig_light, use_container_width=True)

# =========================================================================
# PAGE 7: MACHINE LEARNING CENTER
# =========================================================================
elif selected_page_key == "page_7":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p7_header']}</h1>
            <p>{t['p7_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # If user uploaded a new file or session has trained metrics, use session state
    file_key = uploaded_file.name if uploaded_file else "default"
    
    if "current_file_key" not in st.session_state or st.session_state["current_file_key"] != file_key:
        st.session_state["current_file_key"] = file_key
        with st.spinner("Training ML models on current active data..."):
            try:
                train_res = MLPipeline.train_and_evaluate_all(df_full)
                st.session_state["ml_metrics"] = MLPipeline.load_metrics()
            except Exception as e:
                st.session_state["ml_metrics"] = MLPipeline.load_metrics()

    if st.button(t["p7_retrain"], use_container_width=True):
        with st.spinner("Retraining scikit-learn models..."):
            try:
                # Use a different random seed on manual retrain to demonstrate dynamic variance
                new_seed = int(np.random.randint(10, 9999))
                MLPipeline.train_and_evaluate_all(df_full, random_state=new_seed)
                st.session_state["ml_metrics"] = MLPipeline.load_metrics()
                st.success(f"Models retrained dynamically! (Random State Seed: {new_seed})")
                st.rerun()
            except Exception as e:
                st.error(f"Error training models: {str(e)}")

    metrics = st.session_state.get("ml_metrics") or MLPipeline.load_metrics()
    if not metrics:
        with st.spinner("Initializing models..."):
            try:
                MLPipeline.train_and_evaluate_all(df_full)
                metrics = MLPipeline.load_metrics()
                st.session_state["ml_metrics"] = metrics
            except Exception as e:
                st.error(f"Could not initialize ML models: {str(e)}")

    st.markdown(f"### {t['p7_bench']}")
    comp_df = pd.DataFrame(metrics["comparison"])
    st.dataframe(comp_df, use_container_width=True)

    selected_model_name = st.selectbox(t["p7_select"], list(metrics["results"].keys()), index=0)
    model_info = metrics["results"][selected_model_name]

    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
    render_kpi(m_c1, t["p7_acc"], f"{model_info['test_accuracy']:.2%}", "Holdout evaluation", badge="Accuracy", badge_type="blue")
    render_kpi(m_c2, t["p7_macro_f1"], f"{model_info['macro_f1']:.4f}", "Balanced evaluation", badge="Macro F1", badge_type="yellow")
    render_kpi(m_c3, t["p7_weighted_f1"], f"{model_info['weighted_f1']:.4f}", "Sample weighted", badge="Weighted", badge_type="white")
    render_kpi(m_c4, t["p7_prec"], f"{model_info['macro_precision']:.4f}", "Reliability score", badge="Precision", badge_type="blue")

    st.markdown("<div style='margin-top: 1.4rem;'></div>", unsafe_allow_html=True)

    cm_col, fi_col = st.columns([1, 1])
    with cm_col:
        cm_data = np.array(model_info["confusion_matrix"])
        classes = metrics["classes"]
        fig_cm = px.imshow(
            cm_data,
            x=classes,
            y=classes,
            text_auto=True,
            title=f"<b>{t['p7_cm']}: {selected_model_name}</b>",
            color_continuous_scale=["#0F172A", "#1E293B", "#2563EB", "#38BDF8", "#FACC15"]
        )
        fig_cm.update_layout(
            **DARK_LAYOUT,
            xaxis_title="Predicted Severity",
            yaxis_title="Actual Recorded Severity"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with fi_col:
        fi = model_info.get("feature_importance")
        if fi:
            fi_df = pd.DataFrame(fi).head(10).sort_values(by="importance", ascending=True)
            fig_fi = px.bar(
                fi_df, x="importance", y="feature", orientation="h",
                title=f"<b>{t['p7_fi']} ({selected_model_name})</b>",
                color="importance", color_continuous_scale=["#1E293B", "#38BDF8", "#FACC15"]
            )
            fig_fi.update_layout(**DARK_LAYOUT, coloraxis_showscale=False, yaxis_title=None)
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            clf_df = pd.DataFrame(model_info["classification_report"]).transpose()
            st.dataframe(clf_df.style.format("{:.3f}"), use_container_width=True)

    # ----------------- LIVE INTERACTIVE PREDICTOR SECTION -----------------
    st.markdown("<div style='margin-top: 1.8rem;'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="jti-chart-box" style="border-left: 4px solid #FACC15;">
        <h3 style="color: #F8FAFC; margin: 0 0 0.3rem 0;">{t['p7_calc_title']}</h3>
        <p style="color: #94A3B8; font-size: 0.9rem; margin: 0;">{t['p7_calc_desc']}</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("severity_prediction_form"):
        pred_c1, pred_c2, pred_c3 = st.columns(3)
        
        with pred_c1:
            inp_gov = st.selectbox("Governorate / المحافظة", list(config.JORDAN_GOVERNORATES.keys()), index=0)
            inp_type = st.selectbox("Accident Type / نوع الحادث", ["Collision", "Run over", "Off-Road"], index=0)
            inp_age = st.slider("Driver Age / عمر السائق", min_value=18, max_value=85, value=28)

        with pred_c2:
            inp_veh = st.selectbox("Vehicle Type / نوع المركبة", ["Passenger Car", "Pickup", "Truck", "Motorcycle", "Bus"], index=0)
            inp_weather = st.selectbox("Weather / حالة الطقس", ["Clear", "Rainy", "Fog"], index=1)
            inp_hour = st.slider("Hour of Day / ساعة الحادث", min_value=0, max_value=23, value=21)

        with pred_c3:
            inp_road = st.selectbox("Road Surface / حالة الطريق", ["Dry", "Wet", "Slippery"], index=1)
            inp_light = st.selectbox("Lighting / مستوى الإنارة", ["Daylight", "Night", "Dusk"], index=1)
            inp_error = st.selectbox("Driver Action / خطأ السائق", [
                "Tailgating / Not Leaving Safe Distance",
                "Distracted Driving / Mobile Phone",
                "Exceeding Speed Limit",
                "Sudden Lane Change Without Signaling",
                "Failing to Yield Right of Way",
                "Fatigue / Drowsiness"
            ], index=2)

        submit_pred = st.form_submit_button(t["p7_calc_btn"], use_container_width=True)

    if submit_pred:
        scenario_data = {
            "governorate": inp_gov,
            "accident_type": inp_type,
            "driver_age": inp_age,
            "vehicle_type": inp_veh,
            "weather_conditions": inp_weather,
            "weather_condition": inp_weather,
            "road_condition": inp_road,
            "road_surface": inp_road,
            "lighting_conditions": inp_light,
            "lighting": inp_light,
            "driver_error": inp_error,
            "accident_hour": inp_hour,
            "is_weekend": 1 if inp_hour in [4, 5] else 0,
            "num_vehicles": 2 if inp_type == "Collision" else 1
        }
        try:
            pred_res = MLPipeline.predict_single(scenario_data)
            pred_val = pred_res["prediction"]
            conf = pred_res["confidence"]

            # Color badge by severity
            color_badge = config.SEVERITY_COLORS.get(pred_val, "#FACC15")

            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1E293B, #0F172A); border: 2px solid {color_badge}; border-radius: 12px; padding: 1.2rem; margin-top: 1rem; box-shadow: 0 4px 20px rgba(0,0,0,0.35);">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <div>
                        <span style="color: #94A3B8; font-size: 0.85rem; text-transform: uppercase; font-weight: 700;">{t['p7_res_title']}</span>
                        <h2 style="color: {color_badge}; margin: 0.2rem 0; font-size: 1.8rem; font-weight: 800;">{pred_val}</h2>
                    </div>
                    <div style="text-align: right;">
                        <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 700;">{t['p7_res_conf']}</span>
                        <h2 style="color: #38BDF8; margin: 0.2rem 0; font-size: 1.8rem; font-weight: 800;">{conf}%</h2>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Show distribution bar
            if pred_res.get("probabilities"):
                st.markdown(f"<p style='color: #94A3B8; font-size: 0.85rem; margin-top: 0.8rem; font-weight: 600;'>{t['p7_res_probs']}</p>", unsafe_allow_html=True)
                prob_df = pd.DataFrame(list(pred_res["probabilities"].items()), columns=["Severity", "Probability (%)"])
                fig_prob = px.bar(
                    prob_df, x="Severity", y="Probability (%)",
                    color="Severity", color_discrete_map=config.SEVERITY_COLORS,
                    text="Probability (%)"
                )
                fig_prob.update_traces(texttemplate="%{text}%", textposition="outside")
                fig_prob.update_layout(**DARK_LAYOUT, height=280, showlegend=False, yaxis_range=[0, 105])
                st.plotly_chart(fig_prob, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction Error: {str(e)}")

# =========================================================================
# PAGE 8: REPORTS & EXPORT
# =========================================================================
elif selected_page_key == "page_8":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['p8_header']}</h1>
            <p>{t['p8_desc']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(f"### {t['p8_pdf_title']}")
        st.write(t["p8_pdf_desc"])

        if st.button(t["p8_pdf_btn"], use_container_width=True):
            with st.spinner("Compiling ReportLab PDF document..."):
                metrics = MLPipeline.load_metrics()
                pdf_path = ReportGenerator.generate_pdf_report(df_filtered, kpis, metrics)
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()

                st.download_button(
                    label=t["p8_pdf_ready"],
                    data=pdf_bytes,
                    file_name=pdf_path.name,
                    mime="application/pdf",
                    use_container_width=True
                )
                st.success(t["p8_pdf_success"])

    with col2:
        st.markdown(f"### {t['p8_csv_title']}")
        st.write(t["p8_csv_desc"])
        csv_data = df_filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=t["p8_csv_btn"],
            data=csv_data,
            file_name=f"JTI_filtered_data_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")
        st.markdown(f"### {t['p8_audit']}")
        st.json(audit_rep)

# =========================================================================
# PAGE 9: DATA DICTIONARY & FIELD GUIDE (دليل وتفسير تصنيفات البيانات)
# =========================================================================
elif selected_page_key == "page_dict":
    st.markdown(f"""
    <div class="jti-header-banner {rtl_class}">
        <div>
            <h1>{t['page_dict']}</h1>
            <p>التفسير الأكاديمي والمعياري الشامل لكافة المتغيرات والتصنيفات الواردة في ملف الحوادث (Excel / CSV) حسب المعايير المرورية في الأردن.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    dict_items = [
        {
            "col": "Accident_Date (تاريخ الحادث)",
            "type": "تاريخ زمني (Temporal YYYY-MM-DD)",
            "values": "2018-01-03 إلى 2024-12-31",
            "desc": "تاريخ وقوع الحادث المروري. يُستخدم لاستخراج الشهر، اليوم، والموسم (شتاء، ربيع، صيف، خريف) لتحديد التغيرات الموسمية وتأثير العطلات الأسبوعية في الأردن (الجمعة والسبت)."
        },
        {
            "col": "Accident_Type (نوع الحادث)",
            "type": "تصنيفي أسمي (Nominal Categorical)",
            "values": "Collision (صدم) · Run over (دهس) · Off-Road (تدهور / خروج عن الطريق)",
            "desc": "الآلية الفيزيائية لوقوع الحادث: (صدم مركبة بأخرى أو بجسم ثابت، دهس مشاة، أو تدهور وانقلاب المركبة). حوادث الدهس والتدهور تكون عادة بمركبة واحدة وغالباً ما ينتج عنها إصابات أشد."
        },
        {
            "col": "Accident_Severity (شدة الحادث - المتغير المستهدف)",
            "type": "تصنيفي ترتيبي (Ordinal Categorical - Target)",
            "values": "Simple Injuries (بسيطة) · Medium Injuries (متوسطة) · Severe Injuries (بليغة) · Fatal (وفاة)",
            "desc": "المتغير المستهدف في نماذج التعلم الآلي. يصنف الأثر البشري والجسدي للحادث حسب السجلات الرسمية لإدارة السير، حيث تم تدريب النماذج على توقع هذا التصنيف دون تسريب بيانات ما بعد الحادث."
        },
        {
            "col": "Governorate (المحافظة)",
            "type": "جغرافي مكاني (Spatial)",
            "values": "Amman, Zarqa, Irbid, Balqa, Aqaba, Karak, Madaba, Jerash, Mafraq, Tafilah, Ajloun, Ma'an",
            "desc": "المحافظة الأردنية التي وقع ضمن نطاقها الجغرافي الحادث. تم ربط كل محافظة بمركز ثقلها الجغرافي (Latitude / Longitude) لتمثيلها على خريطة الأردن التفاعلية."
        },
        {
            "col": "City (المدينة / المنطقة)",
            "type": "جغرافي إداري (Administrative)",
            "values": "عمان، الزرقاء، إربد، السلط، بصيرا، عين الباشا، سحاب، القادسية، إلخ",
            "desc": "المدينة أو البلدية الفرعية التابعة للمحافظة لتحديد بؤر الحوادث الحضرية مقابل حوادث الطرق الخارجية السريعة."
        },
        {
            "col": "Latitude & Longitude (إحداثيات GPS)",
            "type": "إحداثيات عددية (Numerical Float)",
            "values": "خط العرض: [29.2 - 33.3] · خط الطول: [34.9 - 39.2]",
            "desc": "الإحداثيات الجغرافية الدقيقة للموقع على الخريطة. في حال خلو السجل منها يقوم النظام بربطها آلياً بإحداثيات مركز المحافظة المعتمدة لتظهر الخريطة دائماً."
        },
        {
            "col": "Driver_Age (عمر السائق)",
            "type": "عددي مستمر (Continuous Numerical)",
            "values": "18 إلى 78 سنة (المتوسط: 35 سنة)",
            "desc": "عمر السائق وقت الحادث. أظهرت التحليلات أن الفئة العمرية الشابة (أقل من 28 سنة) وكبار السن (>60) أكثر عرضة للشدة البليغة بسبب السرعة أو ضعف الاستجابة."
        },
        {
            "col": "Vehicle_Type (نوع المركبة)",
            "type": "تصنيفي (Categorical)",
            "values": "Passenger Car (ركوب صغيرة) · Pickup (بكب) · Truck (شاحنة/تريلا) · Motorcycle (دراجة) · Bus (حافلة)",
            "desc": "تصنيف المركبة المشتركة في الحادث، حيث ترتبط الشاحنات بحوادث أشد خطورة بسبب الكتلة والسرعة، بينما ترتبط الدراجات بنسب إصابات أعلى للسائقين."
        },
        {
            "col": "Road_Condition (حالة وسطح الطريق)",
            "type": "بيئي / احتكاك (Environmental Surface)",
            "values": "Dry (جاف) · Wet (مبتل) · Slippery (زلق)",
            "desc": "معامل احتكاك وتماسك الإسفلت. الطرق المبتلة (Wet) والزلجة تضاعف مسافة التوقف المطلوبة للمركبة مما يرفع احتمال الصدم المتتابع والتدهور."
        },
        {
            "col": "Weather_Condition (حالة الطقس)",
            "type": "ظروف جوية (Atmospheric Condition)",
            "values": "Clear (صافي) · Rainy (ماطر) · Fog (ضباب / انعدام رؤية)",
            "desc": "حالة الغلاف الجوي أثناء وقوع الحادث. يؤثر المطر على انزلاق الإطارات بينما يؤثر الضباب على مسافة الرؤية الأفقية للسائق."
        },
        {
            "col": "Lighting (مستوى الإنارة)",
            "type": "ظروف بصرية (Visual Infrastructure)",
            "values": "Daylight (نهار) · Night (ليل) · Dusk (غسق / شروق)",
            "desc": "مستوى الإضاءة المحيطة. ترتفع شدة الحوادث ليلاً على الطرق غير المضاءة أو ذات الإنارة المعطلة بسبب تأخر زمن رد فعل السائقين."
        }
    ]

    for item in dict_items:
        st.markdown(f"""
        <div class="jti-stat-card" style="margin-bottom: 1rem; border-left: 4px solid #38BDF8; padding: 1.1rem 1.4rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <h3 style="color: #F8FAFC; margin: 0; font-size: 1.15rem; font-weight: 700;">{item['col']}</h3>
                <span class="jti-badge" style="font-size: 0.75rem;">{item['type']}</span>
            </div>
            <div style="margin: 0.5rem 0; font-size: 0.85rem; color: #FACC15; font-weight: 600;">
                <b>القيم والتصنيفات المسجلة:</b> {item['values']}
            </div>
            <p style="color: #94A3B8; font-size: 0.9rem; line-height: 1.6; margin: 0.3rem 0 0 0;">
                {item['desc']}
            </p>
        </div>
        """, unsafe_allow_html=True)
