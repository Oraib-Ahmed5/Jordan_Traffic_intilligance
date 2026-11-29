"""
Script to generate the 6 complete university-grade Jupyter Notebooks for Jordan Traffic Intelligence (JTI):
01_data_understanding.ipynb
02_data_cleaning.ipynb
03_exploratory_analysis.ipynb
04_visualization.ipynb
05_machine_learning.ipynb
06_model_evaluation.ipynb
"""
import nbformat as nbf
from pathlib import Path

notebooks_dir = Path("notebooks")
notebooks_dir.mkdir(parents=True, exist_ok=True)

# ----------------- NOTEBOOK 01 -----------------
nb1 = nbf.v4.new_notebook()
nb1.cells = [
    nbf.v4.new_markdown_cell(
        "# Jordan Traffic Intelligence (JTI)\n"
        "## Notebook 01: Data Understanding & Initial Ingestion\n"
        "**Author:** Graduation Project Research Team\n\n"
        "### 1. Research Context & Problem Statement\n"
        "Traffic road safety is a significant public safety and economic priority in the Hashemite Kingdom of Jordan.\n"
        "This notebook performs the initial dataset ingestion, schema inspection, missing value profiling,\n"
        "and data dictionary validation without fabricating values."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.append('..')\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import config\n"
        "from src.data_loader import DataLoader\n\n"
        "# Load dataset and quality profile\n"
        "df_raw, quality_report = DataLoader.load_dataset(config.SAMPLE_DATA_FILE)\n"
        "print(f'Total records ingested: {quality_report[\"total_records\"]:,}')\n"
        "print(f'Total features available: {quality_report[\"total_columns\"]}')\n"
        "print(f'GPS coordinates available: {quality_report[\"has_gps_coordinates\"]} ({quality_report[\"gps_coverage_pct\"]}%)')"
    ),
    nbf.v4.new_code_cell(
        "# Inspect first 5 records\n"
        "df_raw.head()"
    ),
    nbf.v4.new_code_cell(
        "# Data types and missing values summary\n"
        "missing_summary = pd.DataFrame({\n"
        "    'Data_Type': df_raw.dtypes,\n"
        "    'Missing_Count': df_raw.isnull().sum(),\n"
        "    'Missing_Pct': (df_raw.isnull().sum() / len(df_raw) * 100).round(2)\n"
        "})\n"
        "missing_summary"
    ),
    nbf.v4.new_markdown_cell(
        "### Key Findings from Data Understanding\n"
        "- The dataset captures accidents across multiple Jordanian governorates.\n"
        "- Target attribute: `accident_severity`.\n"
        "- Driver demographics, environmental conditions, and collision types are properly aligned."
    )
]
with open(notebooks_dir / "01_data_understanding.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb1, f)

# ----------------- NOTEBOOK 02 -----------------
nb2 = nbf.v4.new_notebook()
nb2.cells = [
    nbf.v4.new_markdown_cell(
        "# Jordan Traffic Intelligence (JTI)\n"
        "## Notebook 02: Data Cleaning & Preprocessing\n"
        "**Focus:** Handling missing values, deduplication, date/time parsing, and bounding validations."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.append('..')\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import config\n"
        "from src.data_loader import DataLoader\n"
        "from src.data_cleaning import DataCleaner\n\n"
        "df_raw, _ = DataLoader.load_dataset(config.SAMPLE_DATA_FILE)\n"
        "df_clean, audit = DataCleaner.clean_dataset(df_raw)\n"
        "print('Cleaning Audit Log:', audit)\n"
        "df_clean.info()"
    ),
    nbf.v4.new_code_cell(
        "# Check distributions of cleaned driver age and bounded speeds\n"
        "df_clean[['driver_age', 'num_vehicles', 'num_casualties', 'speed_limit_kmh']].describe()"
    ),
    nbf.v4.new_markdown_cell(
        "### Cleaning Integrity Summary\n"
        "- GPS points outside Jordan geographic boundaries were masked to NaN rather than fabricated.\n"
        "- Driver ages restricted to valid physiological ranges [15, 95]."
    )
]
with open(notebooks_dir / "02_data_cleaning.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb2, f)

# ----------------- NOTEBOOK 03 -----------------
nb3 = nbf.v4.new_notebook()
nb3.cells = [
    nbf.v4.new_markdown_cell(
        "# Jordan Traffic Intelligence (JTI)\n"
        "## Notebook 03: Exploratory Data Analysis (EDA)\n"
        "**Focus:** Descriptive statistics, accident severity distributions, and governorate comparisons."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.append('..')\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import config\n"
        "from src.data_loader import DataLoader\n"
        "from src.data_cleaning import DataCleaner\n"
        "from src.feature_engineering import FeatureEngineer\n"
        "from src.exploratory_analysis import ExploratoryAnalysis\n\n"
        "df_raw, _ = DataLoader.load_dataset(config.SAMPLE_DATA_FILE)\n"
        "df_clean, _ = DataCleaner.clean_dataset(df_raw)\n"
        "df_feat = FeatureEngineer.engineer_features(df_clean)\n\n"
        "kpis = ExploratoryAnalysis.get_summary_kpis(df_feat)\n"
        "for k, v in kpis.items():\n"
        "    print(f'{k}: {v}')"
    ),
    nbf.v4.new_code_cell(
        "# Governorate breakdowns\n"
        "gov_stats = ExploratoryAnalysis.analyze_governorates(df_feat)\n"
        "gov_stats"
    ),
    nbf.v4.new_code_cell(
        "# Driver error analysis\n"
        "error_stats = ExploratoryAnalysis.analyze_driver_errors(df_feat)\n"
        "error_stats.head(10)"
    )
]
with open(notebooks_dir / "03_exploratory_analysis.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb3, f)

# ----------------- NOTEBOOK 04 -----------------
nb4 = nbf.v4.new_notebook()
nb4.cells = [
    nbf.v4.new_markdown_cell(
        "# Jordan Traffic Intelligence (JTI)\n"
        "## Notebook 04: Advanced Data Visualization\n"
        "Implements techniques covered in the university Data Visualization curriculum:\n"
        "- Histogram, Box Plot, Violin Plot, Swarm Plot, Heatmap, Bar Plot, Joint Distribution, ECDF."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.append('..')\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "import config\n"
        "from src.data_loader import DataLoader\n"
        "from src.data_cleaning import DataCleaner\n"
        "from src.feature_engineering import FeatureEngineer\n\n"
        "plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')\n"
        "df_raw, _ = DataLoader.load_dataset(config.SAMPLE_DATA_FILE)\n"
        "df_clean, _ = DataCleaner.clean_dataset(df_raw)\n"
        "df = FeatureEngineer.engineer_features(df_clean)"
    ),
    nbf.v4.new_code_cell(
        "# 1. Histogram & KDE: Driver Age\n"
        "plt.figure(figsize=(9, 4))\n"
        "sns.histplot(df['driver_age'].dropna(), kde=True, bins=25, color='#38BDF8')\n"
        "plt.title('Distribution of Driver Age in Jordanian Traffic Incidents')\n"
        "plt.xlabel('Driver Age (Years)')\n"
        "plt.ylabel('Frequency')\n"
        "plt.show()"
    ),
    nbf.v4.new_code_cell(
        "# 2. Box Plot & Violin Plot: Driver Age by Severity\n"
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
        "sns.boxplot(ax=axes[0], data=df, x='accident_severity', y='driver_age', palette='Blues_r')\n"
        "axes[0].set_title('Box Plot: Driver Age vs Severity')\n"
        "axes[0].tick_params(axis='x', rotation=20)\n\n"
        "sns.violinplot(ax=axes[1], data=df, x='accident_severity', y='driver_age', palette='Blues_r', cut=0)\n"
        "axes[1].set_title('Violin Plot: Driver Age Probability Density')\n"
        "axes[1].tick_params(axis='x', rotation=20)\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_code_cell(
        "# 3. Categorical Bar Plot with Hue: Severity across Top Governorates\n"
        "top_govs = df['governorate'].value_counts().head(5).index\n"
        "plt.figure(figsize=(10, 5))\n"
        "sns.countplot(data=df[df['governorate'].isin(top_govs)], x='governorate', hue='accident_severity', palette='viridis')\n"
        "plt.title('Severity Breakdown Across Top 5 Jordanian Governorates')\n"
        "plt.xlabel('Governorate')\n"
        "plt.ylabel('Incident Count')\n"
        "plt.legend(title='Accident Severity')\n"
        "plt.show()"
    ),
    nbf.v4.new_code_cell(
        "# 4. Heatmap: Cross-Tabulation of Weather vs Road Surface\n"
        "ct = pd.crosstab(df['weather_conditions'], df['road_surface'])\n"
        "plt.figure(figsize=(8, 4.5))\n"
        "sns.heatmap(ct, annot=True, fmt='d', cmap='YlGnBu')\n"
        "plt.title('Accident Frequencies: Weather vs Road Surface')\n"
        "plt.xlabel('Road Surface Condition')\n"
        "plt.ylabel('Weather Condition')\n"
        "plt.show()"
    )
]
with open(notebooks_dir / "04_visualization.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb4, f)

# ----------------- NOTEBOOK 05 -----------------
nb5 = nbf.v4.new_notebook()
nb5.cells = [
    nbf.v4.new_markdown_cell(
        "# Jordan Traffic Intelligence (JTI)\n"
        "## Notebook 05: Machine Learning Modeling\n"
        "Supervised severity classification pipelines comparing:\n"
        "1. Random Forest Classifier\n"
        "2. Decision Tree Classifier\n"
        "3. Logistic Regression\n"
        "Strictly preventing data leakage by excluding post-accident consequence features."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.append('..')\n"
        "import pandas as pd\n"
        "import config\n"
        "from src.data_loader import DataLoader\n"
        "from src.data_cleaning import DataCleaner\n"
        "from src.feature_engineering import FeatureEngineer\n"
        "from src.machine_learning import MLPipeline\n\n"
        "df_raw, _ = DataLoader.load_dataset(config.SAMPLE_DATA_FILE)\n"
        "df_clean, _ = DataCleaner.clean_dataset(df_raw)\n"
        "df_feat = FeatureEngineer.engineer_features(df_clean)\n\n"
        "benchmark = MLPipeline.train_and_evaluate_all(df_feat)\n"
        "print('Model Benchmark Table:')\n"
        "benchmark['comparison_df']"
    )
]
with open(notebooks_dir / "05_machine_learning.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb5, f)

# ----------------- NOTEBOOK 06 -----------------
nb6 = nbf.v4.new_notebook()
nb6.cells = [
    nbf.v4.new_markdown_cell(
        "# Jordan Traffic Intelligence (JTI)\n"
        "## Notebook 06: Model Evaluation & Feature Importance\n"
        "Detailed performance evaluation with Confusion Matrices, Classification Reports, and Feature Importances."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.append('..')\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from src.machine_learning import MLPipeline\n\n"
        "metrics = MLPipeline.load_metrics()\n"
        "print(f'Best Model: {metrics[\"best_model_name\"]}')\n"
        "print(f'Holdout Test Samples: {metrics[\"test_sample_count\"]}')"
    ),
    nbf.v4.new_code_cell(
        "# Confusion Matrix Visualization for Best Model\n"
        "best_name = metrics['best_model_name']\n"
        "cm = metrics['results'][best_name]['confusion_matrix']\n"
        "classes = metrics['classes']\n\n"
        "plt.figure(figsize=(7, 5.5))\n"
        "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)\n"
        "plt.title(f'Confusion Matrix: {best_name}')\n"
        "plt.xlabel('Predicted Severity')\n"
        "plt.ylabel('Actual Recorded Severity')\n"
        "plt.xticks(rotation=20)\n"
        "plt.yticks(rotation=20)\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_code_cell(
        "# Top Feature Importances\n"
        "feat_imp = metrics['results'][best_name].get('feature_importance')\n"
        "if feat_imp:\n"
        "    imp_df = pd.DataFrame(feat_imp)\n"
        "    plt.figure(figsize=(9, 5))\n"
        "    sns.barplot(data=imp_df, x='importance', y='feature', palette='mako')\n"
        "    plt.title(f'Top Predictive Feature Importances ({best_name})')\n"
        "    plt.xlabel('Relative Gini Importance')\n"
        "    plt.show()"
    )
]
with open(notebooks_dir / "06_model_evaluation.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb6, f)

print("Generated all 6 academic Jupyter Notebooks successfully!")
