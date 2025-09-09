# streamlit_app.py
import streamlit as st
import joblib
import pandas as pd

# -------------------------
# Load trained model & scaler
# -------------------------
model = joblib.load("best_smote_random_forest_model.pkl")
scaler = joblib.load("scaler_model.pkl")

# -------------------------
# Streamlit UI
# -------------------------
st.title("🔧 Machine Failure Prediction App")
st.write("This app predicts whether a machine will **Fail** or **Not Fail** based on the input parameters provided.")

# Sidebar for user input
st.sidebar.header("Enter Machine Parameters")

# -------------------------
# Collect user inputs
# -------------------------
def user_input_features():
    air_temp = st.sidebar.number_input("Air Temperature [K]", min_value=250.0, max_value=500.0, value=300.0)
    process_temp = st.sidebar.number_input("Process Temperature [K]", min_value=250.0, max_value=500.0, value=310.0)
    rotational_speed = st.sidebar.number_input("Rotational Speed [rpm]", min_value=0.0, max_value=3000.0, value=1500.0)
    torque = st.sidebar.number_input("Torque [Nm]", min_value=0.0, max_value=100.0, value=20.0)
    tool_wear = st.sidebar.number_input("Tool Wear [min]", min_value=0.0, max_value=300.0, value=50.0)
    
    machine_type = st.sidebar.selectbox("Machine Type", ["L", "M", "H"])

    # Create DataFrame before dummy encoding
    data = {
        "Air_Temperature_K": air_temp,
        "Process_Temperature_K": process_temp,
        "Rotational_Speed_rpm": rotational_speed,
        "Torque_Nm": torque,
        "Tool_Wear_min": tool_wear,
        "Machine_Type": machine_type
    }

    df = pd.DataFrame([data])

    # Apply get_dummies to match training-time encoding
    df = pd.get_dummies(df, columns=["Machine_Type"])

    # Ensure all required columns are present (add missing with 0)
    for col in scaler.feature_names_in_:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns to match scaler
    df = df[scaler.feature_names_in_]

    return df


# Get user inputs
input_df = user_input_features()

# -------------------------
# Display the user inputs
# -------------------------
st.subheader("User Input Data (Processed)")
st.write(input_df)

# -------------------------
# Prediction
# -------------------------
if st.button("🔍 Predict Machine Status"):
    try:
        # Scale the input
        scaled_input = scaler.transform(input_df)

        # Make prediction
        prediction = model.predict(scaled_input)[0]
        prediction_proba = model.predict_proba(scaled_input)[0]

        # Display the result
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f"⚠️ **Machine Status: FAILURE**")
            st.write(f"Probability of Failure: **{prediction_proba[1]:.2%}**")
        else:
            st.success(f"✅ **Machine Status: NO FAILURE**")
            st.write(f"Probability of No Failure: **{prediction_proba[0]:.2%}**")

        # Show probability breakdown
        st.write("### Prediction Probabilities")
        st.json({
            "No Failure": round(prediction_proba[0], 4),
            "Failure": round(prediction_proba[1], 4)
        })
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")

# Footer
st.write("---")
st.caption("Built with Streamlit and Random Forest Model")


