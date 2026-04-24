import streamlit as st
import requests
import time

def call_api(payload):
    for i in range(10):
        try:
            return requests.post(
                "http://fastapi:8000/predict",
                json=payload,
                timeout=3
            )
        except requests.exceptions.RequestException:
            time.sleep(2)

    return None

st.title("Titanic Survival Predictor")

age = st.slider("Age", 0, 100, 25)
pclass = st.selectbox("Class", ["First", "Second", "Third"])
alone = st.selectbox("Alone", [0, 1])

if st.button("Predict"):
    response = call_api({
        "age": age,
        "pclass": pclass,
        "alone": alone
    })

    if response is None:
        st.error("FastAPI is not available")
    elif response.status_code != 200:
        st.error(f"API error: {response.text}")
    else:
        st.write(response.json())