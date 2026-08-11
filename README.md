# 🏦 Loan Eligibility Predictor

A Machine Learning web application built with **Streamlit** that predicts whether a customer is eligible for a loan based on financial and demographic information.

The application supports both **single customer predictions (JSON input)** and **bulk predictions (CSV upload)** using a trained machine learning pipeline that performs preprocessing and prediction in one step.

---

# 📸 Project Preview

> **https://github.com/saifsamad14/LOAN_prediction/blob/main/Image.png**

<p align="center">
  <img src="images/app-preview.png" alt="Loan Eligibility Predictor" width="900"/>
</p>

---

# 🚀 Features

- Predict loan eligibility using a trained ML model
- Batch prediction using CSV files
- Single customer prediction using JSON input
- Automatic preprocessing through a saved Scikit-learn Pipeline
- Probability score (when supported by the model)
- Interactive Streamlit dashboard
- Clean and responsive UI
- Displays prediction results in an easy-to-read table
- Supports uploaded pipeline files (.pkl/.joblib)

---

# 🛠 Tech Stack

### Programming Language
- Python 3.x

### Libraries
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

### Machine Learning
- Scikit-learn Pipeline
- Data Preprocessing
- Classification Model

---

# 📂 Project Structure

```text
Loan-Eligibility-Predictor/
│
├── app.py                          # Streamlit application
├── loan_eligibility_pipeline.pkl   # Trained ML pipeline
├── loan_eligibility_model_notebook.ipynb
├── requirements.txt
├── README.md
│
├── images/
│   └── app-preview.png
│
└── dataset/
    └── loan_data.csv
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/Loan-Eligibility-Predictor.git
```

Navigate into the project folder

```bash
cd Loan-Eligibility-Predictor
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

# 📊 How It Works

1. Launch the Streamlit application.
2. Upload a trained machine learning pipeline (.pkl) if one is not already available.
3. Choose one of the following:
   - Upload a CSV file containing multiple customer records.
   - Paste a JSON object representing a single customer.
4. Click **Run Prediction**.
5. View:
   - Eligibility prediction
   - Probability score (if available)
   - Prediction summary

---

# 📁 Input Formats

## CSV Input

Upload a CSV file containing customer information with the same feature names used during training.

Example:

| annual_income | loan_amount | dti | home_ownership | grade |
|---------------|------------|-----|----------------|-------|
| 65000 | 10000 | 15.2 | RENT | B |

---

## JSON Input

```json
{
  "address_state": "PA",
  "application_type": "Individual",
  "emp_length": "5",
  "grade": "B",
  "home_ownership": "RENT",
  "purpose": "debt_consolidation",
  "term": "36 months",
  "verification_status": "Verified",
  "annual_income": 60000,
  "dti": 18.5,
  "installment": 350,
  "int_rate": 12.5,
  "loan_amount": 8000,
  "total_acc": 8,
  "total_payment": 9000
}
```

---

# 🧠 Machine Learning Pipeline

The trained pipeline includes:

- Missing value handling
- Categorical encoding
- Feature preprocessing
- Model inference

Using a complete pipeline ensures the application can accept raw input data without requiring manual preprocessing.

---

# 📈 Output

The application returns:

- Loan Eligibility Prediction
- Eligible / Not Eligible Label
- Prediction Probability (if available)

---

# 💡 Future Improvements

- Model comparison dashboard
- SHAP explainability
- Feature importance visualization
- Authentication system
- Database integration
- Model retraining interface
- Cloud deployment
- REST API support

---

# 📦 Requirements

```
streamlit
pandas
numpy
scikit-learn
joblib
```

Or install using

```bash
pip install -r requirements.txt
```

---

# 📷 Additional Screenshots

You can add more screenshots here.

### Home Page

<p align="center">
<img src="images/home.png" width="900">
</p>

### Prediction Results

<p align="center">
<img src="images/results.png" width="900">
</p>

---

# 👨‍💻 Author

**Syed Saif Samad**

- GitHub: https://github.com/saifsamad14
- Portfolio: https://saifsamad14.github.io/Portfolio/
- LinkedIn: https://www.linkedin.com/in/saif-samad-2b4a6a256/

---

# ⭐ If you found this project useful...

Please consider giving this repository a **Star ⭐** on GitHub.
