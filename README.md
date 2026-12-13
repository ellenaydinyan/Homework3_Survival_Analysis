# Homework 3 | Survival Analysis

Churn analysis of 1,000 telecom subscribers using parametric Accelerated Failure Time (AFT) models.

## What is inside
- `Homework3_Survival_Analysis.ipynb` – full code, results and the report
- `survival_analysis.py` – the same code as a Python script
- `telco.csv` – dataset
- `survival_curves.png`, `clv_segments.png` – saved plots
- `requirements.txt` – Python packages

## Steps
1. Fit Weibull, Log-Normal and Log-Logistic AFT models and compare them (AIC, BIC, log-likelihood, concordance)
2. Plot the survival curves of all models on one plot
3. Choose Log-Normal and keep only significant features
4. Calculate CLV for each customer and compare it across segments
5. Estimate the annual retention budget and write the report

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Homework3_Survival_Analysis.ipynb
```
