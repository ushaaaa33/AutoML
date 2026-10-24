# Automated Data Science System

An **Automated Data Science System (ADSS)** that automates common data science and machine learning workflows, from dataset ingestion and profiling to model training, evaluation, explainability, and final reporting.

The system is designed to **reduce repetitive manual work while keeping important decisions transparent and reviewable by the developer**.

---

##  Overview

Data science projects often require repetitive tasks such as:

* Inspecting datasets
* Handling missing and duplicate data
* Detecting outliers
* Performing exploratory data analysis
* Identifying the target and problem type
* Engineering features
* Processing textual data
* Selecting and training machine learning models
* Hyperparameter tuning
* Evaluating models
* Explaining model predictions
* Generating a final report

The Automated Data Science System brings these steps together into a sequential, modular pipeline.

> **Goal:** Automate routine data science tasks without replacing human judgment.

When a decision is uncertain, such as selecting the target column, the system asks the developer for confirmation instead of silently making a potentially incorrect decision.

---

## System Workflow

```text
Dataset
   │
   ▼
Data Ingestion
   │
   ▼
Data Profiling
   │
   ▼
Data Cleaning
   │
   ▼
Exploratory Data Analysis
   │
   ▼
Problem & Target Identification
   │
   ▼
Feature Engineering
   │
   ▼
Text / NLP Processing
   │
   ▼
Model Selection & Training
   │
   ▼
Hyperparameter Optimization
   │
   ▼
Model Evaluation
   │
   ▼
Explainability
   │
   ▼
Final Report
```

Each stage produces both processed data and information about the decisions made during that stage.

---

##  Key Features

###  1. Data Ingestion

Supports:

* CSV
* Excel
* JSON

The system validates incoming files, handles common encoding issues, checks for empty or unreadable files, and records basic dataset information such as:

* Number of rows
* Number of columns
* File type
* Memory usage
* Dataset preview

---

###  2. Data Profiling

Automatically analyzes the structure and quality of the dataset.

It identifies:

* Numeric columns
* Categorical columns
* Date/time columns
* Free-text columns
* Missing values
* Duplicate rows
* Possible ID columns
* Constant or near-constant columns
* Candidate target columns

A data-quality summary is generated before cleaning begins.

---

###  3. Data Cleaning

The system identifies and provides recommendations for:

* Missing values
* Duplicate rows
* Outliers
* Columns with excessive missing data

Suggested imputation methods include:

* **Mean** for numerical data
* **Median** for numerical data
* **Mode** for categorical data

The system does not automatically modify the target column.

Before applying important changes, recommendations are presented to the developer for review.

---

###  4. Exploratory Data Analysis

Automatically generates suitable visualizations, including:

* Bar charts
* Histograms
* Scatter plots
* Box plots
* Correlation heatmaps
* Line charts

For classification problems, the system also checks class balance and flags significant imbalance.

---

