import os, json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import tensorflow as tf

warnings.filterwarnings("ignore")
print("Loading Zomato Bangalore App...")

def _load_nn():
    from tensorflow.keras.models import load_model
    return load_model("neural_network_model.h5")

@st.cache_resource
def load_artifacts():
    preprocessors = joblib.load("preprocessors.joblib") 
    best_clf = joblib.load("best_classical_model.pkl") if os.path.exists("best_classical_model.pkl") else None
    nn_model_exists = os.path.exists("neural_network_model.h5")
    choices = json.load(open("cat_choices.json", encoding="utf-8")) if os.path.exists("cat_choices.json") else {}
    sample = pd.read_csv("sample_zomato.csv") if os.path.exists("sample_zomato.csv") else None
    return preprocessors, best_clf, nn_model_exists, choices, sample

def preprocess_input(df_input: pd.DataFrame, preprocessors: dict) -> pd.DataFrame:
    encoder = preprocessors["encoder"]
    scaler = preprocessors["scaler"]
    features = preprocessors["features"]
    num_cols = preprocessors["num_cols"]

    df_in = df_input[features].copy()
    X_enc = encoder.transform(df_in) if encoder is not None else df_in.copy()
    if num_cols:
        X_enc[num_cols] = scaler.transform(X_enc[num_cols])
    return X_enc

# Clean 'rate' column for plotting
def clean_rate(val):
    if pd.isna(val):
        return None
    val = str(val).strip()
    if val in ["NEW", "-", "nan"]:
        return None
    if "/" in val:
        val = val.split("/")[0]
    try:
        return float(val)
    except:
        return None

# ----------------- EDA PAGE -----------------
def eda_page(df):
    st.title("📊 Zomato Bangalore Data Analysis")
    st.caption("Exploratory Data Analysis answering key business questions.")

    # Clean data before plotting
    if 'rate' in df.columns:
        df['rate'] = df['rate'].apply(clean_rate)
    if 'approx_cost' in df.columns:
        df['approx_cost'] = pd.to_numeric(df['approx_cost'], errors='coerce')

    # 1. Top Locations by Restaurant Count
    st.subheader("1. Which locations in Bengaluru have the most restaurants?")
    if 'location' in df.columns:
        top_locations = df['location'].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(10,5))
        sns.barplot(x=top_locations.values, y=top_locations.index, palette="viridis", ax=ax)
        ax.set_title("Top 10 Locations by Number of Restaurants")
        ax.set_xlabel("Number of Restaurants")
        st.pyplot(fig)

    # 2. Average Rating by Location
    st.subheader("2. Which location has the highest average rating?")
    if 'location' in df.columns and 'rate' in df.columns:
        avg_rating_location = df.groupby('location')['rate'].mean().dropna().sort_values(ascending=False).head(10)
        st.write(avg_rating_location)

    # 3. Most Common Cuisines
    if 'cuisines' in df.columns:
        st.subheader("3. Which cuisines are the most common?")
        top_cuisines = df['cuisines'].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(10,5))
        sns.barplot(x=top_cuisines.values, y=top_cuisines.index, palette="magma", ax=ax)
        ax.set_title("Top 10 Most Common Cuisines")
        st.pyplot(fig)

    # 4. Online Order Availability
    if 'online_order' in df.columns:
        st.subheader("4. What percentage of restaurants offer online ordering?")
        online_order_counts = df['online_order'].value_counts(normalize=True) * 100
        st.write(online_order_counts)

    # 5. Ratings by Online Order
    if 'online_order' in df.columns and 'rate' in df.columns:
        st.subheader("5. How do ratings compare between restaurants with and without online ordering?")
        fig, ax = plt.subplots()
        sns.boxplot(x='online_order', y='rate', data=df, ax=ax)
        ax.set_title("Ratings by Online Order Availability")
        st.pyplot(fig)

    # 6. Table Booking Availability
    if 'book_table' in df.columns:
        st.subheader("6. What percentage of restaurants allow table booking?")
        table_booking_counts = df['book_table'].value_counts(normalize=True) * 100
        st.write(table_booking_counts)

    # 7. Restaurant Types
    if 'rest_type' in df.columns:
        st.subheader("7. What are the most common restaurant types?")
        top_rest_types = df['rest_type'].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(10,5))
        sns.barplot(x=top_rest_types.values, y=top_rest_types.index, palette="coolwarm", ax=ax)
        ax.set_title("Top 10 Restaurant Types")
        st.pyplot(fig)

    # 8. Cost Distribution
    if 'approx_cost' in df.columns:
        st.subheader("8. What is the distribution of approximate costs for two people?")
        fig, ax = plt.subplots(figsize=(8,5))
        sns.histplot(df['approx_cost'].dropna(), bins=20, kde=True, ax=ax)
        ax.set_title("Distribution of Approximate Cost for Two People")
        st.pyplot(fig)

    # 9. Cost vs Rating
    if 'approx_cost' in df.columns and 'rate' in df.columns:
        st.subheader("9. Is there a correlation between cost and rating?")
        fig, ax = plt.subplots()
        sns.scatterplot(x='approx_cost', y='rate', data=df, ax=ax)
        ax.set_title("Cost vs Rating")
        st.pyplot(fig)

    # 10. Votes vs Rating
    if 'votes' in df.columns and 'rate' in df.columns:
        st.subheader("10. Is there a relationship between votes and ratings?")
        fig, ax = plt.subplots()
        sns.scatterplot(x='votes', y='rate', data=df, ax=ax)
        ax.set_title("Votes vs Rating")
        st.pyplot(fig)

# ----------------- PREDICTION PAGE -----------------
def prediction_page():
    st.title("🍽️ Zomato Bangalore — Prediction App")
    st.caption("Predict whether a restaurant is liked based on its features.")

    preprocessors, best_clf, nn_model_exists, choices, sample = load_artifacts()
    features = preprocessors["features"]

    def pick_default(col, fallback="Other"):
        if col in choices and choices[col]:
            return choices[col][0]
        if sample is not None and col in sample.columns and sample[col].dropna().size > 0:
            return sample[col].dropna().iloc[0]
        return fallback

    st.subheader("Enter Restaurant Details")
    c1, c2 = st.columns(2)
    with c1:
        approx_cost = st.number_input("Approx Cost (for two)", min_value=50, max_value=10000, value=500, step=50)
        online_order = st.selectbox("Online Order", ["Yes", "No"], index=0)
        rest_type_top = st.selectbox("Restaurant Type", options=choices.get("rest_type_top", []) or [pick_default("rest_type_top")])
    with c2:
        votes = st.number_input("Votes", min_value=0, max_value=20000, value=250, step=10)
        book_table = st.selectbox("Book Table", ["Yes", "No"], index=1)
        cuisine_main_top = st.selectbox("Main Cuisine", options=choices.get("cuisine_main_top", []) or [pick_default("cuisine_main_top")])
    location_top = st.selectbox("Location", options=choices.get("location_top", []) or [pick_default("location_top")])

    input_row = {
        "approx_cost": approx_cost,
        "votes": votes,
        "online_order": 1 if online_order == "Yes" else 0,
        "book_table": 1 if book_table == "Yes" else 0,
        "rest_type_top": rest_type_top,
        "cuisine_main_top": cuisine_main_top,
        "location_top": location_top
    }
    input_df = pd.DataFrame([input_row])

    if st.button("Predict", type="primary"):
        try:
            X_enc = preprocess_input(input_df, preprocessors)
            st.subheader("Results")
            if best_clf is not None:
                pred = best_clf.predict(X_enc)[0]
                if hasattr(best_clf, "predict_proba"):
                    proba = float(best_clf.predict_proba(X_enc)[:, 1][0])
                else:
                    proba = float(getattr(best_clf, "decision_function")(X_enc))
                st.write(f"**Classical Model:** {'Liked ✅' if pred==1 else 'Not Liked ❌'}  |  Probability: {proba:.3f}")
            else:
                st.warning("No best_classical_model.pkl found")

            use_nn = st.checkbox("Neural Network", value=False, help="TensorFlow Model")
            if use_nn:
                if nn_model_exists:
                    nn = _load_nn()
                    nn_proba = float(nn.predict(X_enc).ravel()[0])
                    nn_pred = 1 if nn_proba >= 0.5 else 0
                    st.write(f"**Neural Network:** {'Liked ✅' if nn_pred==1 else 'Not Liked ❌'}  |  Probability: {nn_proba:.3f}")
                else:
                    st.warning("No neural_network_model.h5 found")

        except Exception as e:
            st.error(f"Error during prediction: {e}")


import streamlit as st
import pandas as pd

# Title
st.title("Zomato Bangalore Restaurants - Sample Data Viewer")

# Load sample data
@st.cache_data
def load_sample():
    df = pd.read_csv("sample_zomato.csv", encoding='utf-8')
    return df

# Call function
sample_df = load_sample()

# Show the data
st.subheader("Sample Data")
st.write(sample_df.head(20))  # Show first 20 rows

# Show basic info
st.subheader("Dataset Info")
st.write(f"Number of rows: {sample_df.shape[0]}")
st.write(f"Number of columns: {sample_df.shape[1]}")

# ----------------- MAIN -----------------
def main():
    st.set_page_config(page_title="Zomato Bangalore App", page_icon="🍽️", layout="wide")
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Prediction", "Analysis"])

    _, _, _, _, sample = load_artifacts()

    if page == "Prediction":
        prediction_page()
    elif page == "Analysis":
        if sample is not None:
            eda_page(sample.copy())  
        else:
            st.error("Sample data not found for analysis.")

if __name__ == "__main__":
    main()
