Customer Churn Prediction System

A machine learning-driven decision support system designed to identify customers at risk of churn and enable targeted retention strategies that can reduce revenue loss.

---

Business Objective

Customer churn directly impacts revenue. Acquiring new customers is significantly more expensive than retaining existing ones.

This system helps businesses:

* Detect high-risk customers early
* Prioritize retention efforts efficiently
* Reduce unnecessary outreach costs
* Improve customer lifetime value (CLV)

By focusing on high-risk segments, businesses can optimize retention spending and protect recurring revenue streams.

---

Key Capabilities

* Real-time churn prediction
* Risk classification (Low / Medium / High)
* Feature importance insights
* Business-driven recommendations
* Interactive web application

---

Model Overview

* Algorithm: Random Forest Classifier
* Threshold: 0.30 (optimized for recall)
* Accuracy: ~76%
* Objective: Improve churn detection

---

Business Impact

* Proactive retention strategy
* Reduced customer churn
* Lower operational cost
* Better targeting of offers
* Protection of recurring revenue

---

Technology Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Matplotlib
* Joblib

---

Project Structure

Churn-Prediction/
│
├── app.py
├── model.pkl
├── columns.pkl
├── scaler.pkl
│
├── src/
│   └── model.py
│
├── data/
├── requirements.txt
├── README.md
└── .gitignore

---

Run Locally

1. Install dependencies
   pip install -r requirements.txt

2. Run application
   streamlit run app.py

---

Example Output

* Churn Probability: 0.36
* Risk Level: Medium Risk
* Key Drivers: Tenure, Charges, Contract

---

How It Works

1. User inputs customer data
2. Model calculates churn probability
3. Risk level is assigned
4. Key drivers are identified
5. Business recommendations are generated

---

Key Strengths

* End-to-end ML pipeline
* Business-focused tuning
* Explainable predictions
* Real-time decision system

---

Author

Pradeep Loganathan
Aspiring Data Scientist

---