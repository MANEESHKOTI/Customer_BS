# Customer Segmentation and Lifetime Value Prediction

## Overview
Welcome to the Customer Segmentation and Lifetime Value Prediction project. In the modern business landscape, adopting a one-size-fits-all approach to marketing is increasingly ineffective. This project immerses you in an end-to-end data science workflow designed to analyze a company's customer base and deliver targeted marketing insights. 

We utilize a blend of data engineering, unsupervised machine learning (K-Means clustering), supervised machine learning (Linear Regression), statistical hypothesis testing (ANOVA), and interactive data visualization (Streamlit) to transform raw transactional data into actionable business intelligence.

## Business Problem
Companies collect vast amounts of demographic and transactional data. However, raw data does not automatically translate into business value. This project solves the problem of identifying distinct customer personas based on their purchasing behavior (Recency, Frequency, Monetary - RFM) and predicting their future lifetime value. This enables marketing teams to transition from generic campaigns to highly personalized, data-driven strategies that maximize return on investment.

## Repository Structure
```
project-root/
├── data/
│   ├── raw/                 # Generated raw datasets (demographics.csv, transactions.csv)
│   └── processed/           # Cleaned and merged analytical base table (abt.csv)
├── notebooks/
│   └── customer_analysis.ipynb # Primary exploratory and modeling notebook
├── src/
│   └── generate_data.py     # Script to synthesize the initial dataset
├── app.py                   # Streamlit dashboard entry point
├── requirements.txt         # Pinned Python dependencies
├── report.md                # Executive summary of business findings
└── README.md                # Project documentation and setup guide
```

## Setup Instructions

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your system.

### 2. Establish Virtual Environment
To ensure reproducibility, create and activate a Python virtual environment:

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 4. Generate Synthetic Data
Execute the data generation script. This script synthesizes messy, real-world e-commerce data containing deliberate missing values and statistical outliers:
```bash
python src/generate_data.py
```
This will populate the `data/raw/` directory with `demographics.csv` and `transactions.csv`.

### 5. Run the Analytical Notebook
Launch Jupyter Lab or Jupyter Notebook to execute the primary analytical workflow. The notebook handles EDA, data cleaning, RFM engineering, K-Means clustering, Linear Regression modeling, and ANOVA testing.
```bash
jupyter notebook notebooks/customer_analysis.ipynb
```
*Note: Make sure you execute all cells in the notebook. This step creates the `data/processed/abt.csv` file which is required for the dashboard.*

### 6. Launch the Streamlit Dashboard
Once the notebook has generated the processed Analytical Base Table (`abt.csv`), you can launch the interactive web application to explore the findings:
```bash
streamlit run app.py
```
The dashboard will open automatically in your default web browser.
