# ESG Credit Risk Prediction System

## Overview

This project is a machine learning-based system that evaluates companies' likelihood of obtaining credit based on ESG (Environmental, Social, Governance) scores.

The system combines predictive modeling, explainability techniques, and AI-assisted analysis to provide both quantitative predictions and qualitative insights.

---

## Key Features

* **Credit Risk Classification**

  * Predicts the likelihood of a company obtaining credit
  * Outputs: **High / Medium / Low**

* **Custom-Trained ML Model**

  * Built using survey-based ESG data
  * Includes preprocessing and feature handling

* **Model Explainability (SHAP)**

  * Generates SHAP-based visualizations
  * Explains how each feature impacts predictions

* **AI-Powered ESG Analysis**

  * Interprets SHAP outputs
  * Provides actionable recommendations
  * Simulates an ESG auditor perspective (e.g., improvement suggestions, strengths)

---

## Project Structure

* `classification.ipynb`
  Model training, experimentation, and evaluation

* `main.py`
  Backend logic for prediction and output generation

* `artifacts/`
  Saved model files and intermediate outputs

* `outputs/`
  Generated SHAP visualizations and results

* `data/`
  Input datasets (if included)

---

## Tech Stack

* **Python**
* **XGBoost** (or relevant ML algorithm)
* **SHAP** (Explainability)
* **Pandas / NumPy**
* **AI Integration** (LLM-based interpretation layer)

---

## How It Works

1. ESG survey data is provided as input
2. The trained ML model predicts credit eligibility level
3. SHAP values are computed to explain the prediction
4. Visual explanations are generated
5. AI analyzes SHAP outputs and produces ESG-focused insights and recommendations

---

## Example Output

* Prediction: **Medium Credit Eligibility**
* SHAP Visualization: Feature impact graph
* AI Insight:

  * Strengths: Governance transparency is strong
  * Weaknesses: Environmental metrics are below industry average
  * Recommendation: Improve sustainability reporting and emissions tracking

---

## Use Cases

* Financial institutions evaluating ESG-based credit risk
* ESG consultants and auditors
* Companies seeking to improve ESG performance
* Decision-support systems for sustainability-focused investments

---

## Notes

* The model training process is implemented in `classification.ipynb`
* Backend logic and execution flow are handled in `main.py`
* The system is designed to be extendable into an API-based architecture

---

## Frontend Repository
https://github.com/seymakenar/esg-credit-risk-ai-frontend
