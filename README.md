# Customer Churn Prediction

A Machine Learning web application that predicts whether a customer is likely to churn based on customer demographics, usage behavior, support interactions, payment delays, subscription details, and spending information.

The trained Random Forest model is integrated with a Flask web application and deployed on Render for online predictions.

## 🚀 Live Demo

**Live Application:**  
https://customer-churn-prediction-2-bor2.onrender.com

## 📂 GitHub Repository

**Source Code:**  
https://github.com/sayalivadya1654-cell/customer-churn-prediction

---

## 📌 Project Overview

Customer churn prediction helps businesses identify customers who are likely to stop using their services.

In this project, a Random Forest Classifier is trained on customer-related data and integrated into a Flask application. Users can enter customer information through a web interface, and the application predicts whether the customer is likely to churn.

### Workflow

```text
Customer Input
      ↓
Data Preprocessing
      ↓
Random Forest Model
      ↓
Churn Prediction
      ↓
Churn Probability
      ↓
Result on Web Interface
```

---

## 🎯 Features

- Predicts customer churn using Machine Learning
- Random Forest Classification model
- Handles categorical customer information
- Provides churn probability
- Interactive Flask web interface
- Trained model saved using Pickle
- REST-based prediction endpoint
- Deployed online using Render
- Production server using Gunicorn

---

## 🧠 Machine Learning

### Algorithm Used

**Random Forest Classifier**

The model was tuned to reduce model complexity and improve generalization.

### Model Configuration

```python
RandomForestClassifier(
    random_state=42,
    n_estimators=100,
    max_depth=5,
    min_samples_split=15,
    min_samples_leaf=8,
    max_features='sqrt'
)
```

### Input Features

The model uses the following customer features:

- Age
- Gender
- Tenure
- Usage Frequency
- Support Calls
- Payment Delay
- Subscription Type
- Contract Length
- Total Spend
- Last Interaction

### Target

```text
Churn
```

The model predicts whether the customer is likely to churn.

---

## 🔄 Data Preprocessing

The categorical features were converted into numerical values using `LabelEncoder`.

Categorical columns include:

- Gender
- Subscription Type
- Contract Length

The `CustomerID` column was removed because it does not contribute useful predictive information.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Operations |
| Scikit-learn | Machine Learning |
| Random Forest | Classification |
| LabelEncoder | Categorical Encoding |
| Pickle | Model Serialization |
| Flask | Web Application |
| Gunicorn | Production Server |
| Render | Deployment |
| Git & GitHub | Version Control |

---

## 📁 Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── random.pkl
├── requirements.txt
├── README.md
└── practise_ml.ipynb
```

### File Description

**`app.py`**  
Contains the Flask application, web interface, input handling, model loading, and prediction logic.

**`random.pkl`**  
Contains the trained Random Forest Machine Learning model.

**`requirements.txt`**  
Contains the Python dependencies required to run the project.

**`practise_ml.ipynb`**  
Contains the Machine Learning development and experimentation code.

**`README.md`**  
Project documentation.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/sayalivadya1654-cell/customer-churn-prediction.git
```

### 2. Navigate to the project

```bash
cd customer-churn-prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

### Windows

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application Locally

Run:

```bash
python app.py
```

The application will start locally.

Open:

```text
http://127.0.0.1:5000
```

in your browser.

---

## 🌐 Deployment

The application is deployed using **Render**.

### Production Server

The application uses Gunicorn:

```bash
gunicorn app:app
```

### Live Application

https://customer-churn-prediction-2-bor2.onrender.com

---

## 📊 Prediction

The application accepts customer information and returns:

```text
Prediction: Churn / No Churn
Probability: XX.X%
```

This allows users to quickly understand the likelihood of customer churn.

---

## 💡 Key Learning Outcomes

Through this project, I worked on:

- Data preprocessing
- Categorical feature encoding
- Machine Learning model training
- Random Forest classification
- Hyperparameter tuning
- Model evaluation
- Model serialization using Pickle
- Flask application development
- Integrating an ML model with a web application
- Production deployment using Gunicorn
- Deploying a Machine Learning application on Render

---

## 🔮 Future Improvements

- Add additional classification algorithms for comparison
- Improve model evaluation with cross-validation
- Add feature importance visualization
- Add customer churn analytics dashboard
- Improve model monitoring
- Add automated retraining pipeline

---

## 👩‍💻 Author

**Sayali Vaidya**

GitHub:  
https://github.com/sayalivadya1654-cell

LinkedIn:  
https://www.linkedin.com/in/sayali-vaidya-369a6b279/

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.
