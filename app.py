import streamlit as st
import pandas as pd
import joblib

from io import BytesIO

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Energy Predictor",
    page_icon="⚡",
    layout="wide"
)


# ==========================================
# PROFESSIONAL LIGHT DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F8FC;
}

[data-testid="stHeader"] {
    background-color: #F5F8FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #17365D !important;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E2E8F0;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #EAF1FA;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("⚡ Smart Energy")

st.sidebar.caption("Consumption Prediction System")

st.sidebar.divider()

st.sidebar.subheader("Navigation")

menu = st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Energy Analysis",
        "Prediction",
        "Model Performance",
        "PDF Reports"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Project Information")

st.sidebar.write("**Project:** Smart Energy Predictor")
st.sidebar.write("**Algorithm:** Random Forest")
st.sidebar.write("**Dataset:** Household Power Consumption")
st.sidebar.write("**Platform:** Streamlit")

st.sidebar.divider()

st.sidebar.caption("AI & Data Science Project")
st.sidebar.caption("Version 1.0")


# ==========================================
# LOAD MODEL AND DATASET
# ==========================================

model = joblib.load("models/energy_model.pkl")

df = pd.read_csv("dataset/daily_energy_data.csv")

df["Date"] = pd.to_datetime(df["Date"])

latest = df.iloc[-1]

next_date = latest["Date"] + pd.Timedelta(days=1)


# ==========================================
# NEXT DAY PREDICTION
# ==========================================

input_data = pd.DataFrame([{
    "Day": next_date.day,
    "Month": next_date.month,
    "DayOfWeek": next_date.day_of_week,
    "DayOfYear": next_date.day_of_year,
    "Previous_Day": latest["Energy_kWh"],
    "Previous_Week": df.iloc[-8]["Energy_kWh"]
}])

prediction = model.predict(input_data)[0]


# ==========================================
# DASHBOARD OVERVIEW
# ==========================================

if menu == "Dashboard Overview":

    st.title("⚡ Smart Energy Consumption Predictor")

    st.write(
        "AI-Based Electricity Consumption "
        "Prediction and Energy Analysis System"
    )

    st.divider()

    # Key Metrics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Days",
            len(df)
        )

    with col2:
        st.metric(
            "Average Daily Consumption",
            f"{df['Energy_kWh'].mean():.2f} kWh"
        )

    with col3:
        st.metric(
            "Next Day Prediction",
            f"{prediction:.2f} kWh"
        )

    st.divider()

    # Daily Consumption Chart

    st.subheader("Daily Energy Consumption")

    chart_data = df.tail(30).set_index("Date")

    st.line_chart(
        chart_data["Energy_kWh"]
    )

    # Prediction Details

    st.subheader("Electricity Consumption Prediction")

    st.write("Prediction Date:", next_date.date())

    st.success(
        f"Predicted Energy Consumption: {prediction:.2f} kWh"
    )

    st.caption(
        "Prediction is based on historical household electricity data."
    )


# ==========================================
# ENERGY ANALYSIS
# ==========================================

elif menu == "Energy Analysis":

    st.title("⚡ Energy Analysis")

    # High Energy Consumption Detection

    st.subheader("⚠️ High Energy Consumption Analysis")

    average_usage = df["Energy_kWh"].mean()

    std_usage = df["Energy_kWh"].std()

    threshold = average_usage + std_usage

    high_usage = df[df["Energy_kWh"] > threshold]

    st.metric(
        "High Consumption Days",
        len(high_usage)
    )

    st.write(
        f"High Consumption Threshold: {threshold:.2f} kWh"
    )

    st.write("Recent High Consumption Records")

    st.dataframe(
        high_usage.tail(10),
        use_container_width=True
    )

    st.divider()

    # Energy Saving Recommendations

    st.subheader("💡 Energy Saving Recommendations")

    st.write("1. Switch off electrical appliances when not in use.")

    st.write("2. Use energy-efficient LED lights.")

    st.write("3. Avoid unnecessary electricity usage.")

    st.write("4. Monitor daily electricity consumption.")

    st.write("5. Use energy-efficient appliances.")


# ==========================================
# INTERACTIVE PREDICTION
# ==========================================

elif menu == "Prediction":

    st.title("🔮 Interactive Energy Prediction")

    st.write(
        "Enter the details to predict electricity consumption."
    )

    selected_date = st.date_input(
        "Select Prediction Date",
        value=next_date.date()
    )

    previous_day = st.number_input(
        "Previous Day Energy Consumption (kWh)",
        min_value=0.0,
        value=float(latest["Energy_kWh"])
    )

    previous_week = st.number_input(
        "Previous Week Energy Consumption (kWh)",
        min_value=0.0,
        value=float(df.iloc[-8]["Energy_kWh"])
    )

    if st.button("Predict Energy Consumption"):

        prediction_input = pd.DataFrame([{
            "Day": selected_date.day,
            "Month": selected_date.month,
            "DayOfWeek": selected_date.weekday(),
            "DayOfYear": selected_date.timetuple().tm_yday,
            "Previous_Day": previous_day,
            "Previous_Week": previous_week
        }])

        result = model.predict(prediction_input)[0]

        st.success(
            f"Predicted Energy Consumption: {result:.2f} kWh"
        )

        # Generate PDF Report

        buffer = BytesIO()

        pdf = SimpleDocTemplate(buffer)

        styles = getSampleStyleSheet()

        elements = []

        title = Paragraph(
            "Smart Energy Consumption Report",
            styles["Title"]
        )

        elements.append(title)

        elements.append(Spacer(1, 25))

        report_data = [
            ["Details", "Values"],
            ["Prediction Date", str(selected_date)],
            ["Previous Day Usage", f"{previous_day:.2f} kWh"],
            ["Previous Week Usage", f"{previous_week:.2f} kWh"],
            ["Predicted Consumption", f"{result:.2f} kWh"]
        ]

        table = Table(report_data)

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 1, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 10),
            ("ALIGN", (0, 0), (-1, -1), "CENTER")
        ]))

        elements.append(table)

        elements.append(Spacer(1, 25))

        elements.append(
            Paragraph(
                "Note: This is an estimated prediction based on historical electricity data.",
                styles["Normal"]
            )
        )

        pdf.build(elements)

        pdf_data = buffer.getvalue()

        buffer.close()

        # Save PDF in Streamlit Session

        st.session_state["energy_pdf"] = pdf_data

        st.session_state["energy_pdf_date"] = str(selected_date)

        st.session_state["energy_prediction"] = result

        st.info(
            "Your PDF report has been generated. "
            "Open PDF Reports from the sidebar to download it."
        )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif menu == "Model Performance":

    st.title("📊 Machine Learning Model Performance")

    features = [
        "Day",
        "Month",
        "DayOfWeek",
        "DayOfYear",
        "Previous_Day",
        "Previous_Week"
    ]

    X = df[features]

    y = df["Energy_kWh"]

    # Chronological Split

    split_index = int(len(df) * 0.8)

    X_test = X.iloc[split_index:]

    y_test = y.iloc[split_index:]

    # Model Predictions

    y_pred = model.predict(X_test)

    # Evaluation Metrics

    mae = mean_absolute_error(y_test, y_pred)

    rmse = mean_squared_error(
        y_test, y_pred
    ) ** 0.5

    r2 = r2_score(y_test, y_pred)

    # Display Metrics

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")

    col2.metric("RMSE", f"{rmse:.2f}")

    col3.metric("R² Score", f"{r2:.2f}")

    st.divider()

    # Actual vs Predicted Chart

    st.subheader("Actual vs Predicted Energy Consumption")

    comparison = pd.DataFrame({
        "Actual": y_test.tail(30).values,
        "Predicted": y_pred[-30:]
    })

    st.line_chart(comparison)

    st.caption(
        "Comparison of actual and predicted daily energy consumption."
    )


# ==========================================
# PDF REPORTS
# ==========================================

elif menu == "PDF Reports":

    st.title("📄 Energy Consumption PDF Reports")

    st.write(
        "Download your generated electricity consumption prediction report."
    )

    st.divider()

    if "energy_pdf" in st.session_state:

        st.success("PDF Report is ready for download.")

        st.write(
            "Prediction Date:",
            st.session_state["energy_pdf_date"]
        )

        st.write(
            "Predicted Consumption:",
            f"{st.session_state['energy_prediction']:.2f} kWh"
        )

        st.download_button(
            label="📄 Download PDF Report",
            data=st.session_state["energy_pdf"],
            file_name="Energy_Consumption_Report.pdf",
            mime="application/pdf"
        )

    else:

        st.info(
            "No PDF report is available yet. "
            "Go to the Prediction page and generate a prediction first."
        )