# Task 3: Linear Regression - House Price Prediction

## Overview
This project implements **Linear Regression** to predict house prices using a dataset of housing features. Both **simple and multiple linear regression** techniques are demonstrated. The project covers data preprocessing, model training, evaluation, and visualization of results.

---

## Project Structure

Task3_Linear_Regression/
│
├── data/
│ └── house_prices.csv # Dataset used for training
│
├── scripts/
│ └── main.py # Python script for preprocessing, training, evaluation, and visualization
│
├── models/
│ └── linear_model.pkl # Trained Linear Regression model saved using joblib
│
├── reports/
│ └── plots/
│ └── actual_vs_predicted.png # Plot comparing actual vs predicted prices
│
└── README.md # This file

---

## Dataset
The dataset contains 545 entries with the following features:

- Numeric Features: `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
- Categorical Features: `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`, `furnishingstatus`
- Target: `price`

No missing values are present in the dataset.

---

## How to Run

1. Clone this repository:

```bash
git clone <your-repo-url>
cd Task3_Linear_Regression
