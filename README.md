# 🏦 Bank Customer Churn Predictor

**Live Demo:** [Click here to view the working web app!](https://bank-churn-predictor-m2y68qym2gv3jax7mfexah.streamlit.app/)

## 📖 Overview

The **Bank Customer Churn Predictor** is a Machine Learning web application built with Streamlit. It uses an Artificial Neural Network (ANN) trained on bank customer data to evaluate the probability of a customer leaving the bank (churning).

By inputting customer demographics, account information, and banking relationship metrics, the app provides real-time risk assessment to help financial institutions proactively engage with at-risk customers.

## ✨ Features

* **Interactive UI:** Clean, intuitive interface divided into logical sections (Demographics, Account Info, Bank Relationship).
* **Real-time Inference:** Instantly predicts churn probability using a pre-trained Deep Learning model.
* **Risk Alerts:** Color-coded visual alerts indicating whether a customer is considered "High Risk" or "Secure".
* **Data Preprocessing:** Automatically handles One-Hot Encoding and Standard Scaling behind the scenes to match the training environment perfectly.

## 🛠️ Technology Stack

* **Frontend/UI:** [Streamlit](https://streamlit.io/)
* **Machine Learning:** TensorFlow/Keras (ANN architecture)
* **Data Preprocessing:** Scikit-Learn (`StandardScaler`, `OneHotEncoder`, `LabelEncoder`)
* **Data Manipulation:** Pandas, NumPy
* **Deployment:** Streamlit Community Cloud

## 📂 Project Structure

To run this application, the following files are required in the root directory:

* `app.py` — The main Streamlit application script.
* `requirements.txt` — The list of Python dependencies required to run the app.
* `model2.h5` — The compiled and trained TensorFlow/Keras Neural Network model.
* `scaler.pkl` — The saved Scikit-Learn StandardScaler used to normalize numerical features.
* `geo_encoder.pkl` — The saved encoder for transforming categorical Geography data.
* `gender_encoder.pkl` — The saved encoder for transforming categorical Gender data.

## 💻 How to Run Locally

If you want to run this project on your own machine, follow these steps:

**1. Clone the repository**

```bash
git clone https://github.com/yourusername/bank-churn-predictor.git
cd bank-churn-predictor
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit app**

```bash
streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`.

## 🚀 Deployment Notes

This application is deployed on Streamlit Community Cloud.

* **Important:** The environment runs on Python 3.11.
* To conserve server memory and prevent build failures, the deployment uses `tensorflow-cpu` and restricts `numpy` to versions `<2.0.0` to maintain compatibility with Keras.
