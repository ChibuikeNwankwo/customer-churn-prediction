# 🎯 Customer Churn Prediction System

An AI-powered churn prediction system using **Logistic Regression with optimized threshold** to identify at-risk customers and enable proactive retention strategies.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

## 📊 Project Overview

This project predicts customer churn for a telecom company using machine learning. The system analyzes customer demographics, account information, and service usage patterns to identify customers likely to churn, enabling targeted retention campaigns.

### Key Features
- **Optimized Logistic Regression** model with 71% recall (catches 7 out of 10 churners)
- **Threshold optimization** (0.40) balancing recall and precision for business needs
- **SMOTE** for handling class imbalance (26.5% churn rate)
- **Interactive dashboard** with risk calculator and ROI simulator
- **3-tier risk scoring** (High/Medium/Low) for prioritized interventions

## 🎯 Business Problem

Telecom companies face significant revenue loss from customer churn:
- **26.5% annual churn rate** costing millions in lost revenue
- **Reactive retention** fails to identify at-risk customers in time
- **Wasted marketing spend** on customers who aren't at risk
- **No data-driven framework** for prioritizing retention efforts

## 💡 Solution

A comprehensive churn prediction system that:
1. **Predicts churn probability** for each customer (0-100%)
2. **Identifies 71% of churners** before they leave (with 54% precision)
3. **Enables targeted campaigns** through 3-tier risk scoring
4. **Calculates ROI** to justify retention investments
5. **Provides actionable recommendations** based on risk level

## 📈 Results

### Model Performance

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **ROC-AUC** | 0.838 | Excellent discrimination (0.8+ is good) |
| **Recall** | 71.1% | Catches 7 out of 10 churners |
| **Precision** | 54.0% | 54% of predictions are correct |
| **F1 Score** | 0.614 | Strong balance of precision and recall |
| **Threshold** | 0.40 | Optimized for business needs |
| **Overfitting** | 6% | Minimal (stable, production-ready) |

### Confusion Matrix

```
                     Predicted

                    No Churn  | Churn
       ─────────────────────────────────
Actual|    No    |   854      |  181
      |  Churn   |   108      |  266
```

- **266 True Positives:** Correctly identified churners (71% recall)
- **108 False Negatives:** Missed churners (29% miss rate)
- **181 False Positives:** False alarms (manageable for campaigns)
- **854 True Negatives:** Correctly identified non-churners

### Business Impact

**Assumptions:**
- 1,409 test customers, 374 actual churners
- Average customer lifetime value: $1,000/year
- Retention campaign cost: $100/customer
- Campaign success rate: 50%

**Results:**
- **Customers targeted:** 447 (266 churners + 181 false positives)
- **Churners saved:** 133 (50% success rate on 266 identified)
- **Campaign cost:** $44,700
- **Revenue retained:** $133,000
- **Net benefit:** $88,300
- **ROI:** 198%

**Cost savings:** $88K annually vs no model approach

## 🛠️ Methodology

### 1. Data Preparation

**Dataset:** Telco Customer Churn (7,043 customers, 20+ features)

**Features Used:**
- **Demographics:** Gender, senior citizen status, partner, dependents
- **Account Info:** Tenure, contract type, payment method, paperless billing
- **Services:** Phone service, internet service, online security, tech support, streaming
- **Charges:** Monthly charges, total charges

**Feature Engineering:**
- `AvgMonthlyCharges` = Total charges / (Tenure + 1)
- `ChargeToTenureRatio` = Monthly charges / (Tenure + 1)
- `ServiceCount` = Total number of services subscribed
- `TenureGroup` = Categorical tenure bins (numeric encoded)

**Preprocessing:**
- Label encoding for categorical variables (tree-compatible)
- One-hot encoding for Logistic Regression (optional path)
- Handled missing values in TotalCharges (new customers)
- Removed customerID (not predictive)

### 2. Class Imbalance Handling

**SMOTE (Synthetic Minority Over-sampling Technique):**
- Original distribution: 73.5% no churn, 26.5% churn
- After SMOTE: 50/50 balanced training set
- Applied only to training data (prevents data leakage)

**Why SMOTE?**
- Prevents model bias toward majority class
- Improves recall (catching churners)
- Better than simple oversampling (no exact duplicates)

### 3. Model Training

**Algorithm:** Logistic Regression

**Why Logistic Regression?**
- ✅ **Interpretable:** Coefficients show feature impact
- ✅ **Fast training:** Suitable for real-time predictions
- ✅ **Probabilistic output:** Enables threshold tuning
- ✅ **Stable:** Low overfitting (6% gap)
- ✅ **Production-ready:** Easy to deploy and maintain

**Configuration:**
```python
LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced',  # Additional imbalance handling
    C=1.0  # Regularization strength
)
```

**Alternatives Tested:**
- Random Forest: Good recall (68%) but higher overfitting (9.7%)
- XGBoost: High overfitting (18%) despite regularization

### 4. Threshold Optimization

**Default threshold (0.5):**
- Recall: 59.6%, Precision: 59.8%, F1: 0.597

**Optimized threshold (0.40):**
- Recall: 71.1% (+11.5%), Precision: 54.0% (-5.8%), F1: 0.614 (+1.7%)

**Why 0.40?**
- Business prioritizes catching churners (high recall)
- 54% precision is acceptable (false alarms manageable)
- Maximizes F1 score (best balance)
- Cost-effective (false positives cheaper than missed churners)

**Threshold Decision Framework:**
```
High Risk:   Probability >= 0.60  (VIP retention)
Medium Risk: Probability 0.40-0.60 (Standard campaigns)
Low Risk:    Probability < 0.40   (Monitor only)
```

## 🗂️ Dataset

**Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Details:**
- 7,043 customers from a telecom company
- 21 features (demographics, services, charges)
- Binary target: Churn (Yes/No)
- Imbalanced: 26.5% churn rate

**Train-Test Split:** 80/20 stratified by churn status

## 📁 Project Structure

```
customer-churn-prediction/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── notebook.ipynb         # Model training & evaluation
├── churn_prediction_dashboard.py         # Interactive Streamlit dashboard
│
├── data/
│   └── Customer-Churn.csv                # Raw dataset (not included - download separately)
│
├── models/
│   ├── churn_model_logistic_regression.pkl
│   ├── churn_scaler.pkl
│   └── feature_names.pkl
│
├── outputs/
│   ├── test_predictions.csv
│   ├── model_comparison.csv
│   └── feature_importance.csv
│
└── visualizations/
    └── churn_model_performance.png
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- 4GB+ RAM recommended

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/ChibuikeNwankwo/customer-churn-prediction.git
cd customer-churn-prediction
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download the dataset**
- Download Telco Customer Churn from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Rename to `Customer-Churn.csv` and place in `data/` folder

### Usage

#### Step 1: Train the Model
```bash
run the notebook
```
**Output:** Trained model, predictions, performance metrics, visualizations

**Runtime:** ~2-3 minutes

#### Step 2: Launch Interactive Dashboard
```bash
streamlit run churn_prediction_dashboard.py
```
**Opens:** Local web app at `http://localhost:8501`

## 📊 Dashboard Features

### 📊 Tab 1: Model Performance
- **Key Metrics:** ROC-AUC, Recall, Precision, F1, Optimized Threshold
- **Confusion Matrix:** Interactive heatmap with detailed breakdown
- **ROC Curve:** Shows model discrimination ability (AUC=0.838)
- **Precision-Recall Curve:** Tradeoff visualization
- **Feature Importance:** Top 15 predictive features
- **Threshold Sensitivity:** How different thresholds affect performance

### 🔮 Tab 2: Churn Risk Calculator
- **Input Form:** Enter customer demographics, account info, services
- **Real-time Prediction:** Churn probability (0-100%)
- **Risk Level:** High/Medium/Low classification
- **Gauge Chart:** Visual risk score indicator
- **Recommendations:** Tailored retention actions by risk level:
  - **High Risk:** VIP retention, personal outreach, 20-30% discount
  - **Medium Risk:** Standard campaigns, 10-15% discount
  - **Low Risk:** Monitor only, no immediate action

### 💰 Tab 3: Business Impact Simulator
- **Input Parameters:** Customer base, churn rate, LTV, retention costs
- **Adjustable Threshold:** See how threshold affects ROI
- **ROI Calculator:** Campaign cost vs revenue retained
- **Cost-Benefit Analysis:** Visual breakdown (bar charts)
- **Scenario Comparison:** No model vs with model vs optimized
- **Key Insights:** Performance summary and business impact

## 🎓 Key Learnings

1. **Threshold optimization is crucial** - Moving from 0.5 to 0.4 improved recall by 11.5% with minimal precision loss
2. **Simple models can outperform complex ones** - Logistic Regression beat Random Forest and XGBoost due to lower overfitting
3. **Class imbalance requires multiple strategies** - SMOTE + class weights + threshold tuning together achieved best results
4. **Feature engineering matters** - Derived features (ServiceCount, ChargeToTenureRatio) were highly predictive
5. **Business context drives decisions** - 71% recall chosen over 60% recall with higher precision based on cost-benefit analysis

## 🔮 Future Enhancements

- Add survival analysis to predict time-to-churn
- Implement SHAP values for individual prediction explanations
- Build automated campaign trigger system
- Add A/B testing framework to measure retention campaign effectiveness
- Incorporate customer support ticket data (complaints, calls)
- Real-time prediction API with FastAPI
- Monthly model retraining pipeline
- Customer segmentation for personalized retention strategies

## 📊 Top Predictive Features

Based on Logistic Regression coefficients:

1. **Contract_Month-to-month** - Strong churn indicator (no commitment)
2. **Tenure** - Longer tenure = lower churn (loyalty builds over time)
3. **TotalCharges** - Higher spend = lower churn (more invested)
4. **InternetService_Fiber optic** - Higher churn (likely due to premium pricing)
5. **OnlineSecurity_No** - Weak value perception increases churn
6. **TechSupport_No** - Lack of support drives frustration
7. **PaymentMethod_Electronic check** - Associated with higher churn
8. **PaperlessBilling_Yes** - Slightly higher churn (less engagement)
9. **MonthlyCharges** - Higher bills = higher churn
10. **ServiceCount** - More services = lower churn (higher switching cost)

## 📦 Dependencies

Core libraries:
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `scikit-learn` - Machine learning (Logistic Regression, metrics, preprocessing)
- `imbalanced-learn` - SMOTE for class imbalance
- `streamlit` - Interactive dashboard
- `plotly` - Interactive visualizations
- `joblib` - Model serialization

See `requirements.txt` for complete list with versions.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Chibuike Nwankwo (KrisAnalytics)**
- Fiverr: [@KrisAnalytics](https://www.fiverr.com/krisanalytics)
- Specialization: Predictive Analytics, Customer Retention, Churn Modeling
- Github: [Chibuike Nwankwo](https://github.com/ChibuikeNwankwo)
- Email: chibuikenwankwo55@gmail.com
## 🙏 Acknowledgments

- Dataset: [IBM Sample Data Sets (via Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- SMOTE Implementation: imbalanced-learn library
- Dashboard Framework: Streamlit

---

**⭐ If you find this project useful, please consider starring the repository!**

## 📚 Additional Resources

- [Churn Prediction Best Practices](https://towardsdatascience.com/customer-churn-prediction-a-comprehensive-guide-c7e6f8e7f3a8)
- [Threshold Optimization Techniques](https://machinelearningmastery.com/threshold-moving-for-imbalanced-classification/)
- [SMOTE Documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)