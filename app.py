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

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Predictive Maintenance", layout="wide")
st.title("🔧 Predictive Maintenance – Fault Prediction Dashboard")

# ---------------- LOAD DATA (CACHED) ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/IndFD-PM-DT-dataset.csv")
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    return df.sort_values('Datetime').reset_index(drop=True)

df = load_data()

# ---------------- CREATE TARGET ----------------
lead_time = 5
df['Future_Fault'] = 0
fault_indices = df.index[df['Fault_Diagnosis'] == 1]

for idx in fault_indices:
    df.loc[max(idx - lead_time, 0):idx - 1, 'Future_Fault'] = 1

# ---------------- FEATURES ----------------
X = df.drop(columns=['Datetime', 'Fault_Diagnosis', 'Future_Fault'])
y = df['Future_Fault']

split = int(0.8 * len(df))
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- LOAD / TRAIN MODEL (CACHED) ----------------
@st.cache_resource
def train_model():
    rf = RandomForestClassifier(n_estimators=150, random_state=42)
    rf.fit(X_train, y_train)
    return rf

rf = train_model()

# ---------------- KPIs ----------------
rf_preds = rf.predict(X_test)
rf_probs = rf.predict_proba(X_test)[:, 1]
roc_auc = auc(*roc_curve(y_test, rf_probs)[:2])

k1, k2, k3, k4 = st.columns(4)
k1.metric("Records", len(df))
k2.metric("Fault Rate", f"{y.mean()*100:.2f}%")
k3.metric("RF Accuracy", f"{accuracy_score(y_test, rf_preds):.2f}")
k4.metric("ROC-AUC", f"{roc_auc:.2f}")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📊 Data", "🤖 Model", "🔮 Prediction"])

# ---------------- TAB 1 ----------------
with tab1:
    r1c1, r1c2, r1c3 = st.columns(3)

    # Fault distribution
    with r1c1:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.countplot(x='Future_Fault', data=df, ax=ax)
        ax.set_title("Future Fault")
        st.pyplot(fig)

    # Fault over time
    with r1c2:
        temp = df.resample('D', on='Datetime')['Future_Fault'].mean()
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        temp.plot(ax=ax)
        ax.set_title("Fault Rate Over Time")
        st.pyplot(fig)

    # Sensor distribution
    with r1c3:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.boxplot(data=X.iloc[:, :5], ax=ax)
        ax.set_title("Sensor Distribution")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        st.pyplot(fig)

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(X.corr(), cmap='coolwarm', ax=ax)
    ax.set_title("Sensor Correlation")
    st.pyplot(fig)


# ---------------- TAB 2 ----------------
with tab2:
    c1, c2 = st.columns(2)

    # Accuracy bar
    with c1:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(models_acc.keys(), models_acc.values())
        ax.set_title("Model Accuracy")
        ax.set_ylim(0, 1)
        st.pyplot(fig)

    # Prediction probability
    with c2:
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.histplot(rf_probs, bins=20, kde=True, ax=ax)
        ax.set_title("Prediction Probability")
        st.pyplot(fig)


# ---------------- TAB 3 ----------------
with tab3:
    r1, r2, r3 = st.columns(3)

    # Confusion matrix
    with r1:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)

    # ROC curve
    with r2:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        ax.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
        ax.plot([0,1], [0,1], '--')
        ax.legend(fontsize=8)
        ax.set_title("ROC Curve")
        st.pyplot(fig)

    # Feature importance
    with r3:
        fi = pd.DataFrame({
            "Feature": X.columns,
            "Importance": rf.feature_importances_
        }).sort_values("Importance", ascending=False).head(7)

        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.barplot(x="Importance", y="Feature", data=fi, ax=ax)
        ax.set_title("Top Features")
        st.pyplot(fig)

