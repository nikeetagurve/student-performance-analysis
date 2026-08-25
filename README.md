# ◈ Student Performance AI

An interactive machine learning application for analyzing student performance, predicting final grades, and classifying students as Pass or Fail.

## 🚀 Live Demo

### [▶️ Open Student Performance AI](https://studentperformanceanalysis-18.streamlit.app)

> Interactive ML application for student performance analysis, grade prediction, and Pass/Fail classification.
---

## 📌 Overview

Student Performance AI is a Python and Streamlit-based machine learning application designed to explore student academic data and make predictions using supervised learning.

The application combines:

- Exploratory Data Analysis (EDA)
- Data preprocessing
- Feature scaling
- Linear Regression
- Logistic Regression
- Model evaluation
- Interactive student prediction

The application uses the UCI Student Performance dataset and focuses on five features for the prediction models:

- Absences
- First-period grade (G1)
- Second-period grade (G2)
- Study time
- Previous failures

---

## ✨ Features

### 1. Overview

Provides a high-level view of the dataset including:

- Dataset size
- R² score
- Model accuracy
- Dataset pass rate
- Dataset preview
- Descriptive statistics

![Overview](screenshots/overview.png)

---

### 2. Exploratory Data Analysis

The EDA section provides visual analysis of student performance through:

- Grade distributions
- Final grade vs previous failures
- G2 vs final grade
- Correlation heatmap
- Study time vs final performance
- Pairwise relationships between important numerical features

![EDA](screenshots/eda.png)

---

### 3. Machine Learning Models

Two supervised learning models are implemented.

#### Linear Regression

Used to predict the student's final numerical grade (G3).

Evaluation metrics:

- R² Score
- RMSE

#### Logistic Regression

Used to classify students into:

- Pass — G3 ≥ 10
- Fail — G3 < 10

Evaluation includes:

- Accuracy
- Confusion Matrix
- Classification Report

![Models](screenshots/models.png)

---

### 4. Live Prediction

The application provides an interactive prediction interface.

Users can enter:

- First-period grade
- Second-period grade
- Study time
- Previous failures
- Absences

The system then predicts:

**Final Grade / 20**

and

**Pass / Fail**

![Live Prediction](screenshots/prediction.png)

---

## 🧠 Machine Learning Pipeline

```text
Student Dataset
       ↓
Data Cleaning
       ↓
Feature Selection
       ↓
StandardScaler
       ↓
Train / Test Split
       ↓
 ┌─────────────────────┐
 │                     │
 ▼                     ▼
Linear Regression   Logistic Regression
 │                     │
 ▼                     ▼
Final Grade          Pass / Fail