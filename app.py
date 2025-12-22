import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ---------------- CONFIG ----------------
st.set_page_config("Predictive Maintenance", layout="wide")
st.title("🔧 Predictive Maintenance – Fault Prediction Dashboard")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload Dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df = df.sort_values('Datetime').reset_index(drop=True)

    # ---------------- FUTURE FAULT ----------------
    lead_time = 5
    df['Future_Fault'] = 0
    fault_indices = df.index[df['Fault_Diagnosis'] == 1]
    for idx in fault_indices:
        df.loc[max(idx-lead_time, 0):idx-1, 'Future_Fault'] = 1

    X = df.drop(columns=['Datetime', 'Fault_Diagnosis', 'Future_Fault'])
    y = df['Future_Fault']

    split = int(0.8 * len(df))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------- MODELS ----------------
    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    knn = KNeighborsClassifier(n_neighbors=5)
    svm = SVC(kernel='rbf', probability=True)

    lr.fit(X_train_scaled, y_train)
    rf.fit(X_train, y_train)
    knn.fit(X_train_scaled, y_train)
    svm.fit(X_train_scaled, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(rf, "models/random_forest.pkl")

    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    roc_auc = auc(*roc_curve(y_test, rf_probs)[:2])

    # ---------------- KPI CARDS ----------------
    st.markdown("### 📊 Key Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records", len(df))
    k2.metric("Fault Rate", f"{y.mean()*100:.2f}%")
    k3.metric("RF Accuracy", f"{accuracy_score(y_test, rf_preds):.2f}")
    k4.metric("ROC-AUC", f"{roc_auc:.2f}")

    # ---------------- TABS ----------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Data Overview",
        "🤖 Model Performance",
        "📊 Evaluation",
        "🔮 Live Prediction"
    ])

    # ---------------- TAB 1 ----------------
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(4,3))
            sns.countplot(x='Future_Fault', data=df, ax=ax)
            st.pyplot(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(5,4))
            sns.heatmap(X.corr(), cmap='coolwarm', ax=ax)
            st.pyplot(fig)

    # ---------------- TAB 2 ----------------
    with tab2:
        models_acc = {
            "Logistic": accuracy_score(y_test, lr.predict(X_test_scaled)),
            "Random Forest": accuracy_score(y_test, rf_preds),
            "KNN": accuracy_score(y_test, knn.predict(X_test_scaled)),
            "SVM": accuracy_score(y_test, svm.predict(X_test_scaled))
        }

        col1, col2 = st.columns([1,2])
        col1.table(pd.DataFrame.from_dict(models_acc, orient='index', columns=["Accuracy"]))

        fig, ax = plt.subplots(figsize=(5,3))
        ax.bar(models_acc.keys(), models_acc.values())
        st.pyplot(fig)

    # ---------------- TAB 3 ----------------
    with tab3:
        c1, c2 = st.columns(2)

        with c1:
            cm = confusion_matrix(y_test, rf_preds)
            fig, ax = plt.subplots(figsize=(4,3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            st.pyplot(fig)

        with c2:
            fpr, tpr, _ = roc_curve(y_test, rf_probs)
            fig, ax = plt.subplots(figsize=(4,3))
            ax.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
            ax.plot([0,1],[0,1],'--')
            ax.legend()
            st.pyplot(fig)

        with st.expander("📄 Classification Report"):
            st.text(classification_report(y_test, rf_preds))

    # ---------------- TAB 4 ----------------
    with tab4:
        st.markdown("### 🔮 Predict Future Fault (Single Record)")
        user_input = {}

        for col in X.columns:
            user_input[col] = st.number_input(col, float(X[col].mean()))

        if st.button("Predict Fault"):
            input_df = pd.DataFrame([user_input])
            prediction = rf.predict(input_df)[0]

            if prediction == 1:
                st.error("⚠️ Future Fault Likely")
            else:
                st.success("✅ No Fault Predicted")
