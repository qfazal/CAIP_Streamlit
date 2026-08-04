import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier as kNN

# Page Configuration
st.set_page_config(
    page_title="Diabetes Prediction App", page_icon="🩺", layout="wide"
)

st.title("🩺 Diabetes Prediction App using Streamlit")
st.write(
    "This application uses Machine Learning (**K-Nearest Neighbors**) to predict whether a patient has diabetes based on diagnostic measurements[cite: 1]."
)


# Load Data Function with Caching
@st.cache_data
def load_data():
  # Using a public URL or expecting 'diabetes.csv' in the same directory
  url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
  column_names = [
      "Pregnancies",
      "Glucose",
      "BloodPressure",
      "SkinThickness",
      "Insulin",
      "BMI",
      "DiabetesPedigreeFunction",
      "Age",
      "Outcome",
  ]
  try:
    ds = pd.read_csv(url, names=column_names)
  except Exception:
    # Fallback to local file if uploaded
    ds = pd.read_csv("diabetes.csv", names=column_names)
  return ds


ds = load_data()

# Sidebar for Navigation / Info
st.sidebar.header("Dataset Overview")
if st.sidebar.checkbox("Show Raw Data"):
  st.subheader("Raw Data Preview")
  st.dataframe(ds.head())

# Data preprocessing and Model Training
X = ds.drop("Outcome", axis=1)
Y = ds.iloc[:, -1]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Train KNN Model
knn_model = kNN()
knn_model.fit(X_train, Y_train)

Y_pred = knn_model.predict(X_test)
acc = accuracy_score(Y_test, Y_pred)

st.sidebar.subheader("Model Performance")
st.sidebar.write(f"**KNN Accuracy:** {acc * 100:.2f}%")

# Main Panel: User Inputs for Prediction
st.subheader("🔍 Enter Patient Parameters for Prediction")

col1, col2, col3 = st.columns(3)

with col1:
  pregnancies = st.number_input(
      "Pregnancies",
      min_value=0,
      max_value=20,
      value=1,
      step=1,
      help="Number of times pregnant",
  )
  glucose = st.number_input(
      "Glucose Level",
      min_value=0,
      max_value=300,
      value=100,
      step=1,
      help="Plasma glucose concentration a 2 hours in an oral glucose tolerance test",
  )
  blood_pressure = st.number_input(
      "Blood Pressure (mm Hg)",
      min_value=0,
      max_value=200,
      value=70,
      step=1,
      help="Diastolic blood pressure",
  )

with col2:
  skin_thickness = st.number_input(
      "Skin Thickness (mm)",
      min_value=0,
      max_value=100,
      value=20,
      step=1,
      help="Triceps skin fold thickness",
  )
  insulin = st.number_input(
      "Insulin Level (mu U/ml)",
      min_value=0,
      max_value=900,
      value=79,
      step=1,
      help="2-Hour serum insulin",
  )
  bmi = st.number_input(
      "BMI",
      min_value=0.0,
      max_value=70.0,
      value=25.0,
      step=0.1,
      help="Body mass index (weight in kg/(height in m)^2)",
  )

with col3:
  dpf = st.number_input(
      "Diabetes Pedigree Function",
      min_value=0.0,
      max_value=3.0,
      value=0.5,
      step=0.01,
      help="Diabetes pedigree function",
  )
  age = st.number_input(
      "Age (years)",
      min_value=1,
      max_value=120,
      value=30,
      step=1,
      help="Age in years",
  )

# Prediction Button
if st.button("Predict Diabetes Outcome", type="primary"):
  input_data = np.array(
      [[
          pregnancies,
          glucose,
          blood_pressure,
          skin_thickness,
          insulin,
      ]
      + [bmi, dpf, age]]
  )
  prediction = knn_model.predict(input_data)
  prediction_proba = knn_model.predict_proba(input_data)

  st.markdown("---")
  st.subheader("Prediction Result")
  if prediction[0] == 1:
    st.error(
        "⚠️ **The model predicts that the patient is LIKELY to have"
        " diabetes.**"
    )
  else:
    st.success(
        "✅ **The model predicts that the patient is UNLIKELY to have"
        " diabetes.**"
    )

  st.write(
      f"**Prediction Confidence:**"
      f" {max(prediction_proba[0]) * 100:.2f}%"
  )

# Visualizing Confusion Matrix
with st.expander("📊 View Model Evaluation (Confusion Matrix)"):
  fig, ax = plt.subplots(figsize=(5, 4))
  cm = confusion_matrix(Y_test, Y_pred)
  sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
  ax.set_xlabel("Predicted Label")
  ax.set_ylabel("True Label")
  ax.set_title("Confusion Matrix")
  st.pyplot(fig)