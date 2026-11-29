# 🚦 Jordan Traffic Intelligence (JTI)

### Smart Traffic Accident Data Analysis & Visualization System

**Jordan Traffic Intelligence (JTI)** is a Python-based data analytics project designed to analyze traffic accident data in Jordan using Data Analytics, Data Visualization, and Machine Learning techniques.

The system transforms raw traffic accident datasets into meaningful insights through data cleaning, statistical analysis, interactive visualizations, and accident severity classification.

---

## 📌 Project Overview

Road traffic accidents are an important public safety concern. Understanding accident patterns and contributing factors can help identify high-risk conditions and support better road safety decisions.

Jordan Traffic Intelligence aims to analyze historical traffic accident records in Jordan and provide an interactive platform for exploring accident trends, geographical distributions, driver characteristics, and road conditions.

## 🎯 Project Objectives

- Analyze traffic accident patterns across Jordan.
- Identify the governorates with the highest accident counts.
- Discover the most common accident times and days.
- Analyze accident types and severity levels.
- Explore relationships between weather, lighting, and road conditions.
- Examine driver characteristics and driving errors.
- Apply Machine Learning to classify accident severity.
- Present analytical results through interactive dashboards.

## 📊 Dataset

**Dataset Name:** JO-TAD – Jordan Traffic Accidents Dataset

**Dataset Information:**
- Total Records: 73,095 accident records.
- Data Year: 2018.
- Covered Months: January, June, and September.

**Dataset Features:**
- Accident Type and Severity
- Driver Age
- Vehicle Type
- Weather Conditions
- Lighting Conditions
- Road Conditions
- Road Surface
- Driver Errors
- Driving Speed
- City
- Number of Vehicles Involved

*Note: Actual column names and available features depend on the uploaded dataset.*

## ⚙️ System Features

### 1. Data Upload
- Upload CSV and Excel files.
- Automatically load datasets using Pandas.
- Preview uploaded records.
- Display dataset dimensions and column information.

### 2. Data Cleaning
- Detect missing values.
- Identify duplicate records.
- Validate data types.
- Handle invalid values.
- Prepare datasets for analysis.

### 3. Data Analysis
- Accident distribution by governorate.
- Accident severity analysis.
- Accident types and frequencies.
- Driver age analysis.
- Weather and road condition analysis.
- Temporal accident patterns.

### 4. Data Visualization

The project uses different visualization techniques:

| Visualization | Purpose |
|---|---|
| Histogram | Driver age distribution |
| Scatter Plot | Relationships between numerical variables |
| Box Plot | Comparing driver ages by accident severity |
| Heatmap | Correlation analysis |
| Bar Plot | Accident counts by governorate |
| ECDF | Cumulative distribution analysis |

Additional visualization features include Hue-based categorical coloring.

### 5. Machine Learning

The system includes a Machine Learning component for accident severity classification.

**Proposed Algorithms:**
- Decision Tree
- Random Forest
- Logistic Regression

**Model Evaluation Metrics:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 6. Interactive Dashboard

The dashboard provides an interactive interface with the following sections:

| Section | Description |
|---|---|
| Overview | General accident statistics |
| Accident Analysis | Accident types and severity |
| Time Analysis | Accidents by days and hours |
| Geographic Analysis | Accident distribution by location |
| Driver Analysis | Driver characteristics and errors |
| Road Conditions | Weather, lighting, and road analysis |
| Machine Learning | Model training and predictions |
| Reports | Export analytical results |

### 7. Reports & Export
- Export processed data as CSV.
- Generate analytical summaries.
- Present visualization results.
- Export model evaluation results.

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Data exploration and experimentation |

## 📂 Project Structure

```text
Jordan-Traffic-Intelligence/
│
├── app.py
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── traffic_analysis.ipynb
│
├── modules/
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── data_analysis.py
│   ├── visualization.py
│   ├── machine_learning.py
│   └── reports.py
│
├── assets/
│   └── images/
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Jordan-Traffic-Intelligence.git
```

### 2. Navigate to the Project Directory

```bash
cd Jordan-Traffic-Intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 📦 Requirements

Example dependencies:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
streamlit
openpyxl
```

## 📈 Expected Outcomes

The project aims to provide:

- Better understanding of traffic accident patterns in Jordan.
- Identification of frequently affected locations.
- Insights into accident severity and associated factors.
- Interactive exploration of accident data.
- Machine Learning-based accident severity classification.
- Exportable analytical reports.

## ⚠️ Important Notes

- Analytical results depend on the quality and completeness of the uploaded dataset.
- Missing geographical coordinates may limit map visualization.
- Correlation does not necessarily imply causation.
- Machine Learning predictions are analytical estimates, not guaranteed outcomes.
- The dataset covers selected months of 2018 and should not be treated as a complete representation of all traffic accidents in Jordan.

## 🔮 Future Improvements

- Integrate additional years of Jordanian traffic accident data.
- Add interactive geographical accident maps.
- Improve Machine Learning model performance.
- Introduce more advanced predictive analytics.
- Support additional data formats.
- Develop a bilingual Arabic and English interface.

## 👩‍💻 Project Information

**Project Name:** Jordan Traffic Intelligence (JTI)

**Category:** Data Analytics & Machine Learning

**Programming Language:** Python

**Interface:** Streamlit

**Dataset:** JO-TAD – Jordan Traffic Accidents Dataset

---

### Turning Traffic Data into Intelligent Insights.

*Jordan Traffic Intelligence – Understanding Accidents, Improving Road Safety.*
