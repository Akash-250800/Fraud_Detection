# Credit Card Fraud Detection using Machine Learning Algorithms

## Project Overview
This project implements a machine learning framework for detecting fraudulent transactions in credit card payment systems[cite: 7]. The pipeline addresses the severe class imbalance problem using **SMOTE (Synthetic Minority Over-sampling Technique)** and compares three distinct classification models: **Decision Tree**, **Random Forest**, and a **Deep Neural Network**[cite: 7].

## Dataset Information
* **Source:** [Kaggle Credit Card Fraud Detection Dataset (Machine Learning Group - ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)[cite: 7]
* **Total Transactions:** 284,807 raw records; 283,726 unique transactions after deduplication.
* **Class Distribution:** 283,253 legitimate transactions (99.833%) vs. 473 fraudulent transactions (0.167%).
* **Features:** 30 input features including 28 PCA-transformed numerical features (`V1`–`V28`), `scaled_time`, and `scaled_amount`.
* **Target:** `Class` (0 = Legitimate, 1 = Fraudulent).

## Repository Structure
```text
Fraud Detection/
├── venv/                      # Virtual environment (ignored by Git)
├── creditcard.csv             # Kaggle dataset (ignored by Git)
├── fraud_detection.ipynb      # Complete pipeline (EDA, Preprocessing, Models, Evaluation)
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation
