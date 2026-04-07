# 🚨 AI-Powered Intrusion Detection System

### Using the UNSW-NB15 Dataset

---

## 🧠 Overview

This project builds a machine learning-based **Intrusion Detection System (IDS)** capable of identifying and classifying network traffic into multiple attack categories.

Using the UNSW-NB15 dataset, the system analyzes network features and predicts whether traffic is **normal or malicious**, along with the **type of attack**.

The project focuses on building a **robust, end-to-end pipeline** — from preprocessing to model deployment via an interactive dashboard.

---

## 🎯 Problem Statement

Modern networks face a wide range of cyber threats, and traditional rule-based systems often fail to detect new or evolving attacks.

This project addresses:

* Detection of malicious network activity
* Classification of multiple attack types
* Minimizing **false negatives** (missed attacks), which are critical in cybersecurity

---

## ⚙️ Features

* 🔍 Multi-class attack classification (DoS, Exploits, Reconnaissance, etc.)
* 🤖 Multiple ML models:

  * Logistic Regression (baseline)
  * Random Forest
  * XGBoost
* 📊 Model comparison using:

  * Precision
  * Recall
  * F1-score
* ⚖️ Class imbalance handling (SMOTE)
* 📈 Feature importance analysis
* 🧪 Clean preprocessing pipeline (no data leakage)
* 🖥️ Interactive Streamlit dashboard for real-time predictions

---

## 🏗️ Project Structure

```
unsw_ids_project/
│
├── data/
│   ├── raw/
│   ├── processed/
│
├── models/
│
├── reports/
│   ├── metrics.csv
│   ├── plots/
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── models.py
│   ├── visualize.py
│   ├── utils.py
│
├── dashboard/
│   ├── app.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## 🧪 Machine Learning Pipeline

### 1. Data Preprocessing

* Handling missing values
* Encoding categorical features (One-Hot Encoding)
* Feature scaling (StandardScaler)
* Removing highly correlated features
* Handling class imbalance using SMOTE

---

### 2. Model Training

Three models were trained and compared:

| Model               | Purpose                         |
| ------------------- | ------------------------------- |
| Logistic Regression | Baseline                        |
| Random Forest       | Strong ensemble model           |
| XGBoost             | High-performance boosting model |

---

### 3. Evaluation Metrics

Instead of relying only on accuracy, the system uses:

* **Precision**
* **Recall** ⚠️ (critical for detecting attacks)
* **F1-score** ⭐ (main metric)
* Confusion Matrix

> In cybersecurity, missing an attack (false negative) is far more dangerous than a false alarm.

---

### 4. Model Selection

The best model is selected based on **weighted F1-score**, ensuring balanced performance across all classes.

---

## 📊 Results

* Comparative analysis of all models
* Visualization of performance metrics
* Identification of most important network features

*(Add your actual results and screenshots here)*

---

## 🖥️ Streamlit Dashboard

An interactive dashboard allows users to:

* Upload network traffic data (CSV)
* Run real-time predictions
* Visualize attack distribution
* Understand model outputs
  <img width="1860" height="820" alt="image" src="https://github.com/user-attachments/assets/775d8999-c212-4345-b816-4afce7b84e62" />
  <img width="1832" height="848" alt="image" src="https://github.com/user-attachments/assets/09644d16-b12d-4971-bf34-e5681c34c4c1" />



### Run Dashboard:

```bash
streamlit run dashboard/app.py
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/unsw-intrusion-detection-system.git
cd unsw-intrusion-detection-system
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Run the pipeline

```bash
python main.py
```

---

### 4. Launch dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📂 Dataset

This project uses the **UNSW-NB15 dataset**, a modern benchmark dataset for network intrusion detection.

* Contains real and synthetic network traffic
* Includes multiple attack categories
* Designed for evaluating IDS systems

*https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15*

---

## 🧠 Key Insights

* Ensemble models (Random Forest, XGBoost) outperform linear models
* Class imbalance significantly impacts detection performance
* Certain attack types are harder to detect than others
* Feature importance reveals critical network indicators for intrusion detection

---

## 🔮 Future Improvements

* Real-time network traffic integration
* Deep learning models (LSTM, ANN)
* Deployment as a web service
* Integration with IoT-based monitoring systems

---

## 👨‍💻 Author

Vidhu Vinod

---

## ⭐ Final Note

This project goes beyond basic classification by building a **complete intrusion detection pipeline**, focusing on **real-world applicability, robustness, and interpretability**.
