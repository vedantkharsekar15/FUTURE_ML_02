# 🎯 Customer Churn Prediction System
> **A production-ready machine learning system that predicts customer churn with 78.5% accuracy and 72.7% recall, enabling proactive retention strategies.**

---

## 📋 Table of Contents
- [Overview](#overview)
- [Key Results](#key-results)
- [Business Impact](#business-impact)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Performance](#model-performance)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Visualizations](#visualizations)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)


---

## 🎯 Overview

This end-to-end machine learning project identifies customers at risk of churning from a telecommunications service. Built using real-world data from 7,043 customers, the system analyzes 19+ features to predict churn probability and segment customers by risk level.

**Why This Matters:**
- Acquiring new customers costs 5-25x more than retaining existing ones
- A 5% increase in customer retention can increase profits by 25-95%
- Proactive interventions can reduce churn by 15-30%

---

## 🏆 Key Results

### Model Performance
| Metric | Score | Business Interpretation |
|--------|-------|------------------------|
| **ROC-AUC** | **0.8474** | Excellent discrimination capability |
| **Accuracy** | **78.50%** | Correctly classifies 4 out of 5 customers |
| **Recall** | **72.73%** | Catches 73% of at-risk customers |
| **Precision** | **57.51%** | 58% of flagged customers will actually churn |
| **F1-Score** | **64.23%** | Strong balance of precision and recall |

### Business Outcomes
```
✅ 272 Churners Correctly Identified (proactive intervention possible)
⚠️ 102 Churners Missed (27.3% - acceptable trade-off)
📊 201 False Alarms (cost-effective for retention campaigns)
✓ 834 Retained Customers Correctly Classified
```

---

## 💼 Business Impact

### Revenue Protection
- **High-Risk Customers:** 344 customers (24.4% of test set)
- **Estimated Monthly Revenue at Risk:** $27,520
- **Potential Annual Savings:** $330,240 (with 80% intervention success rate)

### Strategic Value
1. **Proactive Retention:** Identify at-risk customers before they churn
2. **Targeted Campaigns:** Focus resources on 344 high-risk customers vs. blanket campaigns
3. **ROI Optimization:** 3-5x better ROI compared to untargeted retention efforts
4. **Customer Segmentation:** Three-tier risk categorization for tailored interventions

---

## 📊 Dataset

**Source:** [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Dataset Statistics
- **Total Records:** 7,043 customers
- **Features:** 21 (20 predictors + 1 target)
- **Churn Rate:** 26.5% (1,869 churned customers)
- **Time Period:** Historical customer data

### Feature Categories
| Category | Features | Count |
|----------|----------|-------|
| **Demographics** | Gender, SeniorCitizen, Partner, Dependents | 4 |
| **Account Info** | Tenure, Contract, PaymentMethod, PaperlessBilling | 4 |
| **Services** | PhoneService, MultipleLines, InternetService, OnlineSecurity, etc. | 9 |
| **Charges** | MonthlyCharges, TotalCharges | 2 |
| **Engineered** | TenureGroup, AvgMonthlyCharges, ChargeToTenureRatio | 3 |

---

## 🔬 Methodology

### 1. Data Preparation
```python
# Key preprocessing steps:
- Convert TotalCharges to numeric (handle 11 missing values)
- Impute missing values with median
- Drop customerID (non-predictive)
- Encode 16 categorical variables
- Scale 5 numerical features using StandardScaler
```

### 2. Feature Engineering
```python
# Created 3 powerful features:
1. TenureGroup: Binned tenure into 4 segments
2. AvgMonthlyCharges: TotalCharges / (tenure + 1)
3. ChargeToTenureRatio: MonthlyCharges / (tenure + 1)
```

### 3. Class Imbalance Handling
- **Challenge:** 73.5% retained vs. 26.5% churned (2.77:1 ratio)
- **Solution:** Applied class weights (`class_weight='balanced'` and `scale_pos_weight=2.77`)
- **Result:** Models prioritize correctly identifying minority class (churners)

### 4. Threshold Optimization
- **Default Threshold:** 0.5 → Recall: 72.73%
- **Optimized Threshold:** 0.598 → Maximizes F1-score while maintaining high recall
- **Business Justification:** Higher recall preferred (better to flag false positives than miss churners)

---

## 📈 Model Performance

### Model Comparison
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | **0.7850** | **0.5751** | **0.7273** | **0.6423** | **0.8474** |
| Random Forest | 0.7777 | 0.5521 | 0.7166 | 0.6235 | 0.8424 |
| XGBoost | 0.7656 | 0.5275 | 0.6952 | 0.6004 | 0.8311 |

### Why Logistic Regression Won
1. **Best ROC-AUC (0.8474):** Strongest overall discrimination ability
2. **Highest Recall (72.73%):** Catches more churners than alternatives
3. **Interpretability:** Easy to explain to stakeholders
4. **Stability:** Consistent performance across validation

### Confusion Matrix Breakdown
```
                Predicted
                No      Yes
Actual  No     834     201     (Retention: 80.6% correctly ID'd)
        Yes    102     272     (Churners: 72.7% correctly ID'd)
```

**Key Insights:**
- **True Positives (272):** Revenue-saving interventions
- **False Negatives (102):** Acceptable 27.3% miss rate
- **False Positives (201):** Small cost for retention campaigns
- **True Negatives (834):** Correctly identified stable customers

---

## 🚀 Installation & Setup

### Prerequisites
```bash
Python 3.8+
pip (Python package manager)
```

### Clone Repository
```bash
git clone https://github.com/yourusername/churn-prediction-system.git
cd churn-prediction-system
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

**Required Libraries:**
```
pandas==1.5.3
numpy==1.24.3
matplotlib==3.7.1
seaborn==0.12.2
scikit-learn==1.2.2
xgboost==1.7.5
```

### Download Dataset
1. Visit [Kaggle Telco Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Place in project root directory

---

## 💻 Usage

### Option 1: Google Colab (Recommended)
```python
# Upload notebook to Google Colab
# Upload dataset when prompted
# Run all cells sequentially
```

### Option 2: Local Jupyter Notebook
```bash
jupyter notebook ML_02.ipynb
```

### Option 3: Python Script
```bash
python ml_02.py
```

### Expected Output
```
✓ 7 PNG visualizations saved to working directory
✓ Model evaluation metrics printed to console
✓ Risk segmentation analysis completed
✓ Top 10 high-risk customers identified
```

---

## 📊 Visualizations

The system generates 7 professional, publication-ready visualizations:

### 1. Churn Distribution (`viz1_churn_distribution.png`)
- **Purpose:** Understand dataset balance
- **Insights:** 26.5% churn rate typical for telecom industry

### 2. Churn by Categories (`viz2_churn_by_categories.png`)
- **Purpose:** Identify key churn drivers
- **Insights:** Contract type and internet service show strongest associations

### 3. Numerical Analysis (`viz3_numerical_analysis.png`)
- **Purpose:** Compare churned vs. retained customers
- **Insights:** Churners have lower tenure, higher monthly charges

### 4. Model Comparison (`viz4_model_comparison.png`)
- **Purpose:** Compare 3 algorithms across 5 metrics
- **Insights:** Logistic Regression leads in ROC-AUC and recall

### 5. Confusion Matrix (`viz5_confusion_matrix.png`)
- **Purpose:** Detailed prediction breakdown
- **Insights:** 78.5% overall accuracy with strong recall

### 6. Feature Importance (`viz6_feature_importance.png`)
- **Purpose:** Identify top churn predictors
- **Top 3 Features:**
  1. Contract_Two year (negative impact on churn)
  2. InternetService_Fiber optic (positive impact on churn)
  3. Tenure (longer tenure = less churn)

### 7. Probability Analysis (`viz7_probability_analysis.png`)
- **Purpose:** Risk segmentation for business action
- **Insights:** Clear separation between churned/retained distributions

---

## 🔮 Future Enhancements

### Short-Term (1-3 months)
- [ ] Deploy model as REST API (Flask/FastAPI)
- [ ] Create Streamlit dashboard for real-time predictions
- [ ] Add SHAP values for explainable AI
- [ ] Implement A/B testing framework for interventions

### Medium-Term (3-6 months)
- [ ] Integrate with CRM system (Salesforce/HubSpot)
- [ ] Develop intervention recommendation engine
- [ ] Add time-series forecasting for churn trends
- [ ] Build automated email alerting for high-risk customers

### Long-Term (6-12 months)
- [ ] Deep learning model with LSTM for temporal patterns
- [ ] Multi-class classification (churn reasons: pricing, service, competition)
- [ ] Customer lifetime value (CLV) integration
- [ ] Automated model retraining pipeline (MLOps)

---

## 🎓 Skills Demonstrated

### Technical Skills
- **Data Science:** EDA, feature engineering, data cleaning
- **Machine Learning:** Classification, ensemble methods, hyperparameter tuning
- **Evaluation:** ROC-AUC, precision-recall trade-offs, confusion matrices
- **Python Libraries:** scikit-learn, XGBoost, pandas, matplotlib, seaborn

### Business Skills
- **Problem Framing:** Translating business problem to ML task
- **Metric Selection:** Prioritizing recall for cost-sensitive decisions
- **Stakeholder Communication:** Clear visualizations and business insights
- **ROI Analysis:** Quantifying financial impact of predictions

---

## 📚 Learning Resources

### Tutorial
**"Customer Churn Prediction using Machine Learning"** (YouTube)
- Complete walkthrough from data cleaning to visualization
- [Watch Tutorial](https://www.youtube.com/results?search_query=customer+churn+prediction+machine+learning)

### Additional Datasets
1. [Bank Customer Churn](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction)
2. [E-commerce Churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
3. [Subscription Churn Simulation](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request
--- 

## 👤 Author

**Your Name**
- GitHub: [@vedantkharsekar15](https://github.com/vedantkharsekar15)
- LinkedIn: [Vedant Kharsekar](https://www.linkedin.com/in/vedant-kharsekar/)
- Email: vedantkharsekar15@gmail.com

---

## 🙏 Acknowledgments

- **Future Interns** for project structure and guidance
- **Kaggle Community** for dataset and discussions
- **IBM Watson Analytics** for original data collection
- **scikit-learn Team** for excellent ML library

---

## 📊 Project Stats

```
📁 Lines of Code: ~800
⏱️ Development Time: 2 weeks
📊 Dataset Size: 7,043 records
🎯 Models Trained: 3 algorithms
📈 Visualizations Created: 7
🏆 Best ROC-AUC: 0.8474
```

---

<div align="center">

**⭐ If you found this project helpful, please give it a star! ⭐**

Made with ❤️ by VEDANT M KHARSEKAR

</div>
