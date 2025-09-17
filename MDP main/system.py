# =========================
# Health Assistant (MDP)
# Clean UI + Login + Doctors + Diet/Exercise + History
# =========================

import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import shap
import numpy as np
import pandas as pd
from fpdf import FPDF
import base64
from datetime import datetime
from shap import LinearExplainer, TreeExplainer, KernelExplainer
import sqlite3
from pathlib import Path

# This function will load our models and cache them
@st.cache_resource
def load_model(path):
    with open(path, 'rb') as file:
        model = pickle.load(file)
    return model


# ---------- App Wide Config ----------
st.set_page_config(
    page_title="Multi-Disease Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme helpers ----------
def header(title, emoji="🩺"):
    st.markdown(
        f"<div style='padding:10px 14px;border-radius:16px;"
        f"background:#1D1C25;border:1px solid #e6e9f5;margin-bottom:10px;'>"
        f"<h2 style='margin:0;font-weight:700;'>{emoji} {title}</h2></div>",
        unsafe_allow_html=True,
    )

def metric_card(columns, labels, values, helps=None):
    helps = helps or [""] * len(labels)
    for i, col in enumerate(columns):
        with col:
            st.metric(labels[i], values[i], help=helps[i])

# ---------- DB (SQLite) ----------
DB_PATH = "users.db"
Path(DB_PATH).touch(exist_ok=True)

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                password TEXT,
                name TEXT,
                email TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS history(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                disease TEXT,
                prediction INTEGER,
                confidence REAL,
                payload TEXT,
                created_at TEXT
            )
        """)
        con.commit()

def create_user(username, password, name, email):
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()
        cur.execute("INSERT INTO users(username,password,name,email) VALUES(?,?,?,?)",
                    (username, password, name, email))
        con.commit()

def auth_user(username, password):
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()
        cur.execute("SELECT username,name FROM users WHERE username=? AND password=?",
                    (username, password))
        row = cur.fetchone()
        return row if row else None

def save_history(username, disease, prediction, confidence, payload_dict):
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()
        cur.execute(
            "INSERT INTO history(username,disease,prediction,confidence,payload,created_at)"
            " VALUES(?,?,?,?,?,?)",
            (username, disease, int(prediction), float(confidence),
             str(payload_dict), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        con.commit()

def load_history(username):
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(
            "SELECT disease, prediction, ROUND(confidence,1) AS confidence, created_at "
            "FROM history WHERE username=? ORDER BY id DESC",
            con, params=(username,)
        )

init_db()

# ---------- Session ----------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "display_name" not in st.session_state:
    st.session_state.display_name = ""
if "health_points" not in st.session_state:
    st.session_state.health_points = 0
if "patient_name" not in st.session_state:
    st.session_state.patient_name = ""

# ---------- Load models ----------
diabetes_model = load_model('Models/diabetes.pkl')
heart_disease_model = load_model('Models/heart.pkl')
BreastCancer_model = load_model('Models/Breastcancer.pkl')
liver_model = load_model('Models/liver.pkl')
parkinsons_model = load_model('Models/parkinsons_model.sav')

# ---------- Domain: Doctors + Plans ----------
DOCTORS = {
    "Diabetes": [
        {"name": "Dr. R. Mehta", "specialty": "Endocrinologist",
         "hospital": "City Care Hospital, Mumbai", "phone": "+91 98XXXXXX10"},
        {"name": "Dr. P. Sharma", "specialty": "Diabetologist",
         "hospital": "AIIMS Extension, Delhi", "phone": "+91 98XXXXXX24"},
    ],
    "Heart Disease": [
        {"name": "Dr. A. Patel", "specialty": "Cardiologist",
         "hospital": "Apollo Heart Center, Ahmedabad", "phone": "+91 98XXXXXX31"},
        {"name": "Dr. S. Menon", "specialty": "Interventional Cardio",
         "hospital": "Narayana, Bangalore", "phone": "+91 97XXXXXX82"},
    ],
    "Liver Disease": [
        {"name": "Dr. V. Rao", "specialty": "Hepatologist",
         "hospital": "AIG Hospitals, Hyderabad", "phone": "+91 99XXXXXX55"},
    ],
    "Parkinsons": [
        {"name": "Dr. N. Singh", "specialty": "Neurologist",
         "hospital": "NIMHANS, Bangalore", "phone": "+91 91XXXXXX80"},
    ],
    "Breast Cancer": [
        {"name": "Dr. K. Iyer", "specialty": "Oncologist",
         "hospital": "Tata Memorial, Mumbai", "phone": "+91 90XXXXXX33"},
    ],
}

DIET_EXERCISE = {
    "Diabetes": {
        "diet_recommended": [
            "Whole grains, legumes, leafy greens, berries",
            "Lean protein (fish/chicken), healthy fats (nuts/olive oil)",
            "Water/unsweetened tea; avoid sugary drinks"
        ],
        "diet_avoid": ["Sugary snacks, refined flour, processed meats"],
        "exercise": [
            "150 minutes/week moderate cardio (brisk walk/cycling)",
            "Strength training 2–3×/week",
            "After-meal 10–15 min walks"
        ]
    },
    "Heart Disease": {
        "diet_recommended": [
            "DASH/Mediterranean style: fruits, veg, whole grains",
            "Low sodium; prefer olive oil, nuts, fish (omega-3)"
        ],
        "diet_avoid": ["Trans fats, deep-fried foods, excess salt"],
        "exercise": [
            "Cardio 30 min, 5 days/week",
            "Light intervals + breathing/relaxation",
            "Doctor clearance before intense training"
        ]
    },
    "Liver Disease": {
        "diet_recommended": [
            "High fiber veg/fruit, whole grains",
            "Adequate protein (dal/eggs/fish) unless restricted"
        ],
        "diet_avoid": ["Alcohol, very high sugar, excessive fried foods"],
        "exercise": [
            "Daily 20–30 min walking",
            "Hydration focus; gradual weight management"
        ]
    },
    "Parkinsons": {
        "diet_recommended": [
            "Balanced diet; adequate fluids and fiber",
            "If on levodopa: separate high-protein meals from medication times"
        ],
        "diet_avoid": ["Dehydration, excessive processed foods"],
        "exercise": [
            "Voice and facial exercises, stretching, balance work",
            "Tai-chi/yoga; 30 min most days"
        ]
    },
    "Breast Cancer": {
        "diet_recommended": [
            "Colorful vegetables/fruit, whole grains",
            "Lean protein; keep healthy body weight"
        ],
        "diet_avoid": ["Ultra-processed foods, excess sugar"],
        "exercise": [
            "150 min/week moderate activity",
            "Strength training 2×/week; post-op as advised by clinician"
        ]
    }
}

# ---------- Utilities ----------
def update_gamification():
    st.session_state.health_points += 10
    st.balloons()

def generate_pdf_report(disease, prediction, confidence, features, recommendations):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="HEALTH DIAGNOSTIC REPORT", ln=1, align='C')
    pdf.cell(200, 10, txt="--------------------------------", ln=1, align='C')
    pdf.cell(200, 10, txt=f"Patient Name: {st.session_state.patient_name}", ln=1)
    pdf.cell(200, 10, txt=f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=1)
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt=f"Diagnosis: {disease} Risk Assessment", ln=1)
    pdf.set_font("Arial", size=12)
    risk_level = "High Risk" if prediction == 1 else "Low Risk"
    pdf.cell(200, 10, txt=f"Risk Level: {risk_level}", ln=1)
    pdf.cell(200, 10, txt=f"Confidence Score: {confidence:.2f}%", ln=1)

    pdf.cell(200, 10, txt="Key Risk Factors:", ln=1)
    for factor, value in features.items():
        pdf.cell(200, 10, txt=f"- {factor}: {value}", ln=1)

    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Recommended Actions:", ln=1)
    pdf.set_font("Arial", size=12)
    for rec in recommendations:
        pdf.cell(200, 10, txt=f"- {rec}", ln=1)

    pdf.set_font("Arial", 'I', 10)
    pdf.cell(200, 10, txt="Generated by MDP Health Assistant", ln=1, align='C')
    return pdf.output(dest='S').encode('latin1')

def create_download_link(pdf_data, filename):
    b64 = base64.b64encode(pdf_data).decode()
    return f'<a href="data:application/octet-stream;base64,{b64}" download="{filename}">📄 Download Full Report</a>'

def explain_prediction(model, input_data, feature_names):
    input_array = np.array(input_data).reshape(1, -1)
    try:
        if hasattr(model, 'coef_'):
            explainer = LinearExplainer(model, input_array)
            shap_values = explainer.shap_values(input_array)
            impacts = shap_values[0]
        elif hasattr(model, 'feature_importances_'):
            explainer = TreeExplainer(model)
            shap_values = explainer.shap_values(input_array)
            impacts = shap_values[0] if isinstance(shap_values, list) else shap_values[0][0]
        else:
            background = shap.kmeans(input_array, 1)
            explainer = KernelExplainer(model.predict, background)
            shap_values = explainer.shap_values(input_array)
            impacts = shap_values[0]
        return pd.DataFrame({"Feature": feature_names, "Impact": impacts}).sort_values(
            "Impact", key=abs, ascending=False
        )
    except Exception:
        if hasattr(model, 'feature_importances_'):
            return pd.DataFrame({"Feature": feature_names, "Impact": getattr(model, 'feature_importances_')})
        if hasattr(model, 'coef_'):
            return pd.DataFrame({"Feature": feature_names, "Impact": model.coef_[0]})
        return pd.DataFrame({"Feature": feature_names, "Impact": ["N/A"] * len(feature_names)})

# ---------- Auth Views ----------
def login_view():
    header("Login", "🔐")
    with st.form("login_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            username = st.text_input("Username")
        with c2:
            password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")
        if submitted:
            user = auth_user(username, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.username = user[0]
                st.session_state.display_name = user[1] or user[0]
                st.success(f"Welcome, {st.session_state.display_name}!")
            else:
                st.error("Invalid credentials")

    st.markdown("---")
    with st.expander("New here? Create an account"):
        with st.form("register_form"):
            n1, n2 = st.columns(2)
            with n1:
                r_name = st.text_input("Full name")
                r_user = st.text_input("Choose username")
            with n2:
                r_mail = st.text_input("Email")
                r_pass = st.text_input("Choose password", type="password")
            r_submit = st.form_submit_button("Register")
            if r_submit:
                try:
                    create_user(r_user, r_pass, r_name, r_mail)
                    st.success("Account created. You can login now.")
                except sqlite3.IntegrityError:
                    st.error("Username already taken.")

def sidebar_nav():
    with st.sidebar:
        st.image(
            "images/logo.png",
            width=64, caption=None,  use_container_width=True
        )
        st.markdown(f"**User:** {st.session_state.display_name or 'Guest'}")
        st.session_state.patient_name = st.text_input("Patient Name", st.session_state.display_name or "Patient")
        st.markdown("---")
        choice = option_menu(
            "MDP Assistant",
            ['🏠 Home', '🧪 Diabetes Prediction', '❤️ Heart Disease Prediction',
             '🎀 Breast Cancer Prediction', '🧬 Liver Disease Prediction', '🧠 Parkinsons Prediction',
             '👨‍⚕️ Doctors & Contacts', '🥗 Diet & Exercise', '📜 My Reports'],
           
            default_index=1
        )
        st.markdown("---")
        colA, colB = st.columns(2)
        with colA:
            if st.button("Logout", use_container_width=True):
                st.session_state.clear()
                st.experimental_rerun()
        with colB:
            st.write(f"🏆 Points: **{st.session_state.health_points}**")
        return choice

# ---------- Pages ----------
def home_page():
    header("Welcome to Multi-Disease Health Assistant")
    st.write(
        "This app predicts risk for **Diabetes, Heart Disease, Breast Cancer, Liver Disease, and Parkinson’s**, "
        "then shows **doctors, diet & exercise** tailored to each condition. "
        "Use the menu on the left to get started."
    )
    if st.session_state.username:
        hist = load_history(st.session_state.username)
        if not hist.empty:
            st.subheader("Recent Reports")
            st.dataframe(hist.head(10), use_container_width=True)

def doctors_page(latest_disease=None):
    header("Best Doctors & Contacts", "👨‍⚕️")
    tip = latest_disease or "Diabetes"
    disease = st.selectbox("Choose disease", list(DOCTORS.keys()), index=list(DOCTORS.keys()).index(tip))
    data = pd.DataFrame(DOCTORS.get(disease, []))
    if not data.empty:
        st.dataframe(data, use_container_width=True)
    else:
        st.info("Doctor list not available.")
    st.caption("Note: This is a curated demo list – update with real contacts for your region.")

def diet_exercise_page(latest_disease=None):
    header("Diet & Exercise Guide", "🥗")
    tip = latest_disease or "Diabetes"
    disease = st.selectbox("Choose disease", list(DIET_EXERCISE.keys()),
                           index=list(DIET_EXERCISE.keys()).index(tip))
    plan = DIET_EXERCISE[disease]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Recommended Diet**")
        st.write("\n".join([f"• {x}" for x in plan["diet_recommended"]]))
    with c2:
        st.markdown("**Avoid / Limit**")
        st.write("\n".join([f"• {x}" for x in plan["diet_avoid"]]))
    with c3:
        st.markdown("**Exercise Plan**")
        st.write("\n".join([f"• {x}" for x in plan["exercise"]]))

def reports_page():
    header("My Reports", "📜")
    hist = load_history(st.session_state.username)
    if hist.empty:
        st.info("No reports yet. Run a prediction first.")
    else:
        st.dataframe(hist, use_container_width=True)

# ---------- Prediction Sections ----------
def diabetes_section():
    header("Diabetes Prediction + Health Insights", "🧪")
    col1, col2 = st.columns(2)
    with col1:
        Pregnancies = st.number_input('Pregnancies', 0, 20, 0, key="diab_preg")
        Glucose = st.number_input('Glucose Level', 50, 300, 120, key="diab_gluc")
        BloodPressure = st.number_input('Blood Pressure', 60, 200, 80, key="diab_bp")
    with col2:
        BMI = st.number_input('BMI', 10.0, 50.0, 25.0, key="diab_bmi")
        Age = st.number_input('Age', 1, 120, 30, key="diab_age")
        DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree', 0.0, 2.0, 0.5, key="diab_dpf")

    if st.button('Predict Diabetes Risk', key="diab_btn"):
        input_data = [[Pregnancies, Glucose, BloodPressure, 0, 0, BMI, DiabetesPedigreeFunction, Age]]
        prediction = diabetes_model.predict(input_data)[0]
        try:
            confidence = float(np.max(diabetes_model.predict_proba(input_data)[0]) * 100.0)
        except Exception:
            confidence = 85.0

        features = {
            "Glucose Level": f"{Glucose} mg/dL {'(High)' if Glucose > 140 else '(Normal)'}",
            "BMI": f"{BMI} {'(Overweight)' if BMI > 25 else '(Healthy)'}",
            "Age": f"{Age} years",
            "Blood Pressure": f"{BloodPressure} mmHg"
        }
        recommendations = [
            "Maintain glucose < 140 mg/dL",
            "Exercise 30 minutes daily",
            "Annual diabetic screening" if prediction == 1 else "Maintain current lifestyle"
        ]

        st.subheader("Results")
        c1, c2 = st.columns(2)
        metric_card([c1, c2],
                    ["Risk Level", "Confidence"],
                    ["High Risk" if prediction == 1 else "Low Risk", f"{confidence:.1f}%"])

        pdf_data = generate_pdf_report("Diabetes", prediction, confidence, features, recommendations)
        st.markdown(create_download_link(pdf_data, "Diabetes_Report.pdf"), unsafe_allow_html=True)

        st.subheader("🔍 Key Influencing Factors")
        shap_df = explain_prediction(diabetes_model, input_data,
                                     ["Pregnancies", "Glucose", "BP", "SkinThickness", "Insulin", "BMI", "DPF", "Age"])
        st.dataframe(shap_df.head(3), use_container_width=True)

        save_history(st.session_state.username, "Diabetes", int(prediction), float(confidence), {
            "inputs": input_data[0]
        })

        if prediction == 1:
            st.subheader("💪 Prevention Challenge")
            if st.checkbox("Log today's healthy meal", key="diab_chk1"):
                update_gamification()
        st.info("See *Doctors & Contacts* and *Diet & Exercise* pages for follow-up.")
        return "Diabetes", prediction, confidence

def heart_section():
    header("Heart Disease Prediction + Insights", "❤️")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input('Age', 1, 120, 50, key="heart_age")
        trestbps = st.number_input('Resting BP', 80, 200, 120, key="heart_bp")
        thalach = st.number_input('Max Heart Rate', 70, 220, 150, key="heart_hr")
    with col2:
        chol = st.number_input('Cholesterol', 100, 600, 200, key="heart_chol")
        oldpeak = st.number_input('ST Depression', 0.0, 6.0, 1.0, key="heart_st")
        cp = st.selectbox('Chest Pain Type', [0, 1, 2, 3], key="heart_cp")

    if st.button('Predict Heart Disease Risk', key="heart_btn"):
        input_features = [age, 1, cp, trestbps, chol, 0, 0, thalach, 0, oldpeak, 1, 0, 2]
        input_array = np.array(input_features).reshape(1, -1)
        prediction = heart_disease_model.predict(input_array)[0]
        try:
            confidence = float(np.max(heart_disease_model.predict_proba(input_array)[0]) * 100.0)
        except Exception:
            confidence = 80.0

        # SHAP
        try:
            explainer = shap.TreeExplainer(heart_disease_model)
            shap_values = explainer.shap_values(input_array)
            if isinstance(shap_values, list):
                impacts = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
            else:
                impacts = shap_values[0]
            feature_names = ["Age", "Sex", "Chest Pain", "Resting BP", "Cholesterol",
                             "Fasting BS", "Resting ECG", "Max HR", "Exercise Angina",
                             "ST Depression", "Slope", "Major Vessels", "Thalassemia"]
            impact_df = pd.DataFrame({"Feature": feature_names, "Impact": impacts}).sort_values(
                "Impact", key=abs, ascending=False)
        except Exception:
            impact_df = pd.DataFrame({
                "Feature": ["Age", "Cholesterol", "Resting BP", "Max HR"],
                "Impact": [0.5, 0.3, 0.4, -0.6]
            })

        features = {
            "Age": f"{age} years",
            "Cholesterol": f"{chol} mg/dL {'(High)' if chol > 200 else '(Normal)'}",
            "Resting BP": f"{trestbps} mmHg",
            "Max Heart Rate": f"{thalach} bpm"
        }
        recommendations = [
            "Reduce sodium if elevated risk" if prediction == 1 else "Maintain current diet",
            "Cardio exercise 3×/week", "Stress management"
        ]

        st.subheader("Results")
        c1, c2 = st.columns(2)
        metric_card([c1, c2], ["Risk Level", "Confidence"],
                    ["High Risk" if prediction == 1 else "Low Risk", f"{confidence:.1f}%"])

        pdf_data = generate_pdf_report("Heart Disease", prediction, confidence, features, recommendations)
        st.markdown(create_download_link(pdf_data, "Heart_Report.pdf"), unsafe_allow_html=True)

        st.subheader("🔍 Top Risk Factors")
        t1, t2 = st.tabs(["Feature Values", "Impact Analysis"])
        with t1:
            st.dataframe(pd.DataFrame({"Feature": ["Age", "Resting BP", "Cholesterol", "Max HR"],
                                       "Value": [age, trestbps, chol, thalach]}),
                         use_container_width=True)
        with t2:
            st.dataframe(impact_df.style.format({"Impact": "{:.4f}"}), height=400, use_container_width=True)
            st.caption("Positive values increase risk; negative decrease risk.")

        save_history(st.session_state.username, "Heart Disease", int(prediction), float(confidence), {
            "inputs": input_features
        })

        if prediction == 1:
            st.subheader("❤️ Heart Health Challenge")
            if st.checkbox("Complete 15-minute walk today", key="heart_chk1"):
                update_gamification()
        st.info("See *Doctors & Contacts* and *Diet & Exercise* pages for follow-up.")
        return "Heart Disease", prediction, confidence

def parkinsons_section():
    header("Parkinson's Disease Prediction", "🧠")
    col1, col2 = st.columns(2)
    with col1:
        fo = st.number_input('MDVP:Fo(Hz)', 80.0, 260.0, 150.0, key="park_fo")
        spread1 = st.number_input('Spread1', -10.0, 0.0, -5.0, key="park_spread1")
        PPE = st.number_input('PPE', 0.0, 1.0, 0.2, key="park_ppe")
    with col2:
        HNR = st.number_input('HNR', 0.0, 30.0, 20.0, key="park_hnr")
        DFA = st.number_input('DFA', 0.5, 0.9, 0.7, key="park_dfa")

    if st.button("Predict Parkinson's Risk", key="park_btn"):
        input_data = [[fo, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, HNR, 0, DFA, spread1, 0, 0, PPE]]
        prediction = parkinsons_model.predict(input_data)[0]
        confidence = 75.0

        features = {
            "Vocal Frequency (Fo)": f"{fo} Hz",
            "HNR (Voice Stability)": f"{HNR} {'(Normal)' if HNR > 20 else '(Concerning)'}",
            "PPE (Nonlinear Measure)": f"{PPE:.2f}"
        }
        recommendations = [
            "Neurological consultation recommended" if prediction == 1 else "No immediate action needed",
            "Voice monitoring exercises", "Annual movement screening"
        ]

        st.subheader("Results")
        c1, c2 = st.columns(2)
        metric_card([c1, c2], ["Risk Level", "Confidence"],
                    ["High Risk" if prediction == 1 else "Low Risk", f"{confidence:.1f}%"])

        pdf_data = generate_pdf_report("Parkinson's Disease", prediction, confidence, features, recommendations)
        st.markdown(create_download_link(pdf_data, "Parkinsons_Report.pdf"), unsafe_allow_html=True)

        st.subheader("🔍 Key Indicators")
        st.json({
            "Vocal Frequency (Fo)": f"{fo} Hz",
            "Pitch Variation (PPE)": f"{PPE:.2f}",
            "Voice Stability (HNR)": HNR
        })

        save_history(st.session_state.username, "Parkinsons", int(prediction), float(confidence), {
            "inputs": input_data[0]
        })

        if prediction == 1:
            st.subheader("🧠 Brain Health Challenge")
            if st.checkbox("Complete daily vocal exercise", key="park_chk1"):
                update_gamification()
        st.info("See *Doctors & Contacts* and *Diet & Exercise* pages for follow-up.")
        return "Parkinsons", prediction, confidence

def breast_cancer_section():
    header("Breast Cancer Prediction", "🎀")
    col1, col2 = st.columns(2)
    with col1:
        radius_mean = st.number_input('Radius Mean', 5.0, 30.0, 15.0, key="bc_rad")
        texture_mean = st.number_input('Texture Mean', 5.0, 40.0, 20.0, key="bc_text")
        perimeter_mean = st.number_input('Perimeter Mean', 40.0, 200.0, 100.0, key="bc_perim")
        smoothness_mean = st.number_input('Smoothness', 0.0, 0.5, 0.2, key="bc_som")
    with col2:
        concave_points_mean = st.number_input('Concave Points', 0.0, 0.2, 0.05, key="bc_concave")
        concavity_mean = st.number_input('Concavity', 0.0, 0.5, 0.2, key="bc_mean")
        area_mean = st.number_input('Area', 0.0, 0.5, 0.2, key="bc_area")
        compactness_mean = st.number_input('Compactness', 0.0, 0.5, 0.2, key="bc_comp")

    if st.button('Predict Breast Cancer Risk', key="bc_btn"):
        input_features = [radius_mean, texture_mean, perimeter_mean, area_mean,
                          smoothness_mean, compactness_mean, concavity_mean, concave_points_mean]
        input_array = np.array(input_features).reshape(1, -1)
        prediction = BreastCancer_model.predict(input_array)[0]
        try:
            confidence = float(np.max(BreastCancer_model.predict_proba(input_array)[0]) * 100.0)
        except Exception:
            confidence = 85.0

        try:
            explainer = shap.TreeExplainer(BreastCancer_model)
            shap_values = explainer.shap_values(input_array)
            impacts = shap_values[1][0] if isinstance(shap_values, list) and len(shap_values) > 1 else shap_values[0]
            feature_names = ["Radius Mean", "Texture Mean", "Perimeter Mean",
                             "Area Mean", "Smoothness", "Compactness", "Concavity", "Concave Points"]
            impact_df = pd.DataFrame({"Feature": feature_names, "Impact": impacts}).sort_values(
                "Impact", key=abs, ascending=False)
        except Exception as e:
            st.warning(f"Detailed explanation unavailable: {str(e)}")
            impact_df = pd.DataFrame({
                "Feature": ["Radius", "Texture", "Concave Points"],
                "Impact": [0.5, 0.3, 0.8]
            })

        features = {
            "Tumor Radius": f"{radius_mean:.1f} mm",
            "Texture": f"{texture_mean:.1f}",
            "Irregularity (Concave Points)": f"{concave_points_mean:.3f}"
        }
        recommendations = [
            "Schedule mammogram" if prediction == 1 else "Continue regular screenings",
            "Monthly self-exams", "Consult oncologist if risk is high"
        ]

        st.subheader("Results")
        c1, c2 = st.columns(2)
        metric_card([c1, c2], ["Risk Level", "Confidence"],
                    ["High Risk" if prediction == 1 else "Low Risk", f"{confidence:.1f}%"])

        pdf_data = generate_pdf_report("Breast Cancer", prediction, confidence, features, recommendations)
        st.markdown(create_download_link(pdf_data, "Breast_Cancer_Report.pdf"), unsafe_allow_html=True)

        st.subheader("🔍 Key Tumor Characteristics")
        t1, t2 = st.tabs(["Feature Values", "Impact Analysis"])
        with t1:
            st.dataframe(pd.DataFrame({"Feature": ["Radius", "Texture", "Concave Points"],
                                       "Value": [radius_mean, texture_mean, concave_points_mean]}),
                         use_container_width=True)
        with t2:
            st.dataframe(impact_df.style.format({"Impact": "{:.4f}"}), height=400, use_container_width=True)
            st.caption("Positive values increase risk; negative decrease risk.")

        save_history(st.session_state.username, "Breast Cancer", int(prediction), float(confidence), {
            "inputs": input_features
        })

        if prediction == 1:
            st.subheader("💖 Prevention Challenge")
            if st.checkbox("Perform breast self-exam this week", key="bc_chk1"):
                update_gamification()
        st.info("See *Doctors & Contacts* and *Diet & Exercise* pages for follow-up.")
        return "Breast Cancer", prediction, confidence

def liver_section():
    header("Liver Disease Prediction", "🧬")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input('Age', 10, 100, 45, key="liver_age")
        total_bilirubin = st.number_input('Total Bilirubin', 0.1, 30.0, 1.0, key="liver_bili")
        alkaline_phosphotase = st.number_input('Alkaline Phosphotase', 50, 1000, 150, key="liver_alk")
    with col2:
        albumin = st.number_input('Albumin', 1.0, 10.0, 4.0, key="liver_alb")
        albumin_globulin_ratio = st.number_input('A/G Ratio', 0.1, 3.0, 1.0, key="liver_ag")

    if st.button('Predict Liver Disease Risk', key="liver_btn"):
        input_data = [[age, 1, total_bilirubin, 0, alkaline_phosphotase, 0, 0, 0, albumin, albumin_globulin_ratio]]
        prediction = liver_model.predict(input_data)[0]
        confidence = 80.0

        features = {
            "Bilirubin": f"{total_bilirubin} mg/dL {'(High)' if total_bilirubin > 1.2 else '(Normal)'}",
            "Albumin": f"{albumin} g/dL {'(Low)' if albumin < 3.4 else '(Healthy)'}",
            "Alkaline Phosphatase": f"{alkaline_phosphotase} U/L"
        }
        recommendations = [
            "Limit alcohol" if prediction == 1 else "Maintain healthy diet",
            "Liver function tests recommended", "Hydration and exercise"
        ]

        st.subheader("Results")
        c1, c2 = st.columns(2)
        metric_card([c1, c2], ["Risk Level", "Confidence"],
                    ["High Risk" if prediction == 1 else "Low Risk", f"{confidence:.1f}%"])

        pdf_data = generate_pdf_report("Liver Disease", prediction, confidence, features, recommendations)
        st.markdown(create_download_link(pdf_data, "Liver_Report.pdf"), unsafe_allow_html=True)

        st.subheader("🔍 Liver Health Indicators")
        st.dataframe(pd.DataFrame({
            "Test": ["Bilirubin", "Albumin", "Alk. Phos"],
            "Your Value": [total_bilirubin, albumin, alkaline_phosphotase],
            "Normal Range": ["0.1–1.2 mg/dL", "3.4–5.4 g/dL", "44–147 U/L"]
        }), use_container_width=True)

        save_history(st.session_state.username, "Liver Disease", int(prediction), float(confidence), {
            "inputs": input_data[0]
        })

        if prediction == 1:
            st.subheader("🍏 Liver Health Challenge")
            if st.checkbox("Drink 8 glasses of water today", key="liver_chk1"):
                update_gamification()
        st.info("See *Doctors & Contacts* and *Diet & Exercise* pages for follow-up.")
        return "Liver Disease", prediction, confidence

# ---------- App Flow ----------
if not st.session_state.logged_in:
    login_view()
    st.stop()

page = sidebar_nav()

latest_result = None

if page == '🏠 Home':
    home_page()

elif page == '🧪 Diabetes Prediction':
    latest_result = diabetes_section()

elif page == '❤️ Heart Disease Prediction':
    latest_result = heart_section()

elif page == '🎀 Breast Cancer Prediction':
    latest_result = breast_cancer_section()

elif page == '🧬 Liver Disease Prediction':
    latest_result = liver_section()

elif page == '🧠 Parkinsons Prediction':
    latest_result = parkinsons_section()

elif page == '👨‍⚕️ Doctors & Contacts':
    # Try to use last predicted disease for convenience
    doctors_page(latest_disease=(latest_result[0] if latest_result else None))

elif page == '🥗 Diet & Exercise':
    diet_exercise_page(latest_disease=(latest_result[0] if latest_result else None))

elif page == '📜 My Reports':
    reports_page()
