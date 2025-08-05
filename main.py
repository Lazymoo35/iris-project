import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    layout="centered",
    page_title="Iris Classification",
    page_icon=":cactus:"
)

# Load Model
model = joblib.load("model.joblib")

# Get Prediction
def prediction(data:pd.DataFrame, model):
    """Get Prediction
    
    Args:
        data (pd.DataFrame): datafram
        model (_type_): model classifier
    """
    pred = model.predict(data)
    pred_proba = model.predict_proba(data)
    map_label = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    pred_label = map(lambda x: map_label[x], list(pred))

    return {
        "prediction": pred,
        "probability": pred_proba,
        "pred_label": list(pred_label)
    }

st.title("Iris Classification")
st.write("Input the information below to classify the iris flower species.")

# Set Columns
sepal_info, petal_info = st.columns(2, gap="medium")

# Sepal Input
sepal_info.subheader("Sepal Information")
sepal_length = sepal_info.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=0.0)
sepal_width = sepal_info.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=0.0)

# Petal Input
petal_info.subheader("Sepal Information")
petal_length = petal_info.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=0.0)
petal_width = petal_info.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.0)

# Create Predict Button
predict = st.button("Predict", use_container_width=True)

if predict: # Menampilkan df jika tombol "predit" ditekan
    df = pd.DataFrame(
        np.array([[sepal_length, sepal_width, petal_length, petal_width]]),
        columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    )
    st.write(df)

    # Prediction
    result = prediction(df, model)

    label = result["pred_label"][0]
    pred = result["prediction"][0]
    prob = result["probability"][0][pred]

    st.write(f"Your Iris species is {prob:.0%} likely to be **{label}**.")