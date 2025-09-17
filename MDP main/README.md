🩺 Multi-Disease Prediction Health Assistant
📖 Overview

This project is an AI-powered Multi-Disease Prediction System built with Machine Learning models and an interactive Streamlit web app.
It predicts the risk of 5 diseases:

🧪 Diabetes

❤️ Heart Disease

🎀 Breast Cancer

🧬 Liver Disease

🧠 Parkinson’s Disease

Along with predictions, it provides:

📊 Confidence scores & SHAP-based explanations

👨‍⚕️ Doctor recommendations

🥗 Diet & Exercise guidelines

📜 Downloadable PDF health reports

🔐 User login & history tracking (SQLite database)

📂 Project Structure
├── collab notebook/          # Jupyter notebooks for each disease model training
│   ├── Diabetes_Prediction.ipynb
│   ├── Heart_Disease_Prediction.ipynb
│   ├── Breastcancer.ipynb
│   ├── Liver_Disease_Prediction.ipynb
│   ├── Kidney_Disease_Prediction.ipynb
│   ├── datasets (.csv, .data)
│
├── Models/                   # Trained ML models (Pickle/SAV files)
│   ├── diabetes.pkl
│   ├── heart.pkl
│   ├── Breastcancer.pkl
│   ├── liver.pkl
│   ├── kidney.pkl
│   ├── parkinsons_model.sav
│
├── images/                   # App assets
│   ├── logo.png
│
├── system.py                 # Main Streamlit application
├── requirements.txt          # Python dependencies
├── users.db                  # SQLite database (user accounts + reports)
├── README.md                 # Project documentation

⚙️ Installation

Clone the repository

git clone https://github.com/your-username/multi-disease-prediction.git
cd multi-disease-prediction


Create virtual environment

python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows)


Install dependencies

pip install -r requirements.txt

🚀 Running the App
streamlit run system.py


The app will open in your browser at http://localhost:8501/

Login/Register to start using the system.

📊 Datasets Used

Diabetes → PIMA Indians Diabetes Dataset

Heart Disease → UCI Cleveland Heart Dataset

Breast Cancer → Wisconsin Breast Cancer Dataset

Liver Disease → Indian Liver Patient Dataset

Parkinson’s → UCI Parkinson’s Dataset

🤖 Machine Learning Models

Each disease has its own trained model:

Logistic Regression / Random Forest / SVM (based on dataset performance)

Models saved in .pkl / .sav files

SHAP used for explainability

🖥️ Features in Web App

✔️ User Authentication – Login/Signup with SQLite
✔️ Disease Risk Prediction with confidence score
✔️ Explainability – SHAP-based factor importance
✔️ Doctors & Hospitals suggestions
✔️ Diet & Exercise recommendations
✔️ Gamification – Earn points for healthy activities
✔️ PDF Reports – Downloadable personalized health reports
✔️ History Tracking – View past predictions

📈 Sample Workflow

User logs in

Selects a disease module

Enters medical input values

Model predicts risk → Confidence score shown

User gets:

Report (PDF download)

Diet & exercise recommendations

Doctor contacts

Report stored in history for future reference

🔮 Future Improvements

🧑‍⚕️ Integration with real hospital APIs

📱 Mobile-friendly interface

📡 Cloud deployment (Heroku / AWS)

🧬 Add more diseases

🤝 Multi-language support

🙌 Acknowledgments

Datasets: UCI Machine Learning Repository

Libraries: Streamlit, Scikit-learn, SHAP, Pandas, NumPy





