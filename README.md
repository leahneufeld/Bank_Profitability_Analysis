# Bank_Profitability_Analysis
Statistical analysis of U.S. bank profitability using multiple linear regression and XGBoost in R.
# The Risk–Return Relationship in U.S. Banking

## Project Overview

This project investigates how credit risk, capitalization, and bank size are associated with the profitability of U.S. banks, measured by return on assets (ROA). Multiple linear regression and Extreme Gradient Boosting (XGBoost) are compared to evaluate their predictive performance.

## Dataset

- **Source:** Federal Deposit Insurance Corporation (FDIC)
- **Reporting period:** Fourth quarter of 2025
- **Original observations:** 4,347 U.S. banks
- **Final sample:** 4,338 U.S. banks

### Variables

| Variable | Description |
|---|---|
| ROA | Return on assets (%) |
| Credit risk | Noncurrent loan ratio (%) |
| Capitalization | Equity-to-assets ratio (%) |
| Bank size | Natural logarithm of total assets |

## Methodology

- Data cleaning and preparation
- Descriptive statistics and exploratory data analysis
- 80/20 training and testing split
- Multiple linear regression
- Hypothesis testing and regression diagnostics
- 95% prediction interval
- XGBoost regression
- Five-fold cross-validation and early stopping
- Model performance evaluation
- Variable importance analysis
- Multicollinearity and influential observation analysis

## Key Results

| Model | Test RMSE | Test MAE |
|---|---:|---:|
| Multiple Linear Regression | 2.7353 | 0.7422 |
| XGBoost | 2.6314 | 0.6805 |

XGBoost demonstrated better predictive performance on the testing dataset, reducing RMSE by approximately 3.8% and MAE by 8.3%.

Capitalization was identified as the most important predictor in the XGBoost model. Multiple linear regression indicated that credit risk was negatively associated with profitability, while capitalization and bank size were positively associated with profitability, holding the other predictors constant.

Since the dataset is observational, these findings represent associations rather than causal relationships.

## Technologies and Skills

- R
- XGBoost
- Statistical modelling
- Machine learning
- Financial data analysis
- Data visualization
- Predictive analytics
- Model validation

## How to Run

1. Download the R script and dataset.
2. Install the required R packages: `xgboost` and `car`.
3. Open the R script in RStudio.
4. Run the script and select the CSV dataset when prompted.

## Data Source

[FDIC BankFind Suite](https://banks.data.fdic.gov/bankfind-suite/historical)

## Author

Leah Neufeld

Statistics Major | Minor in Business and Management

Brock University
