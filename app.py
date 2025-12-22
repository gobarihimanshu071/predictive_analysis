import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Predictive Maintenance", layout="wide")
st.title("🔧 Predictive Maintenance – Fault Prediction Dashboard")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/IndFD-PM-DT-dataset.csv")
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    return df.sort_values("Datetime").reset_index(drop=True)

df = load_data()

# ---------------- CREATE FUTURE FAULT ----------------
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

# ---------------- TRAIN MODELS ----------------
@st.cache_resource
def train_models():
    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=150, random_state=42)
    knn = KNeighborsClassifier(n_neighbors=5)
    svm = SVC(kernel="rbf", probability=True)

    lr.fit(X_train_scaled, y_train)
    rf.fit(X_train, y_train)
    knn.fit(X_train_scaled, y_train)
    svm.fit(X_train_scaled, y_train)

    return lr, rf, knn, svm

lr, rf, knn, svm = train_models()

# ---------------- PREDICTIONS ----------------
lr_preds = lr.predict(X_test_scaled)
rf_preds = rf.predict(X_test)
knn_preds = knn.predict(X_test_scaled)
svm_preds = svm.predict(X_test_scaled)

rf_probs = rf.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, rf_probs)
roc_auc = auc(fpr, tpr)

# ---------------- MODEL ACCURACY ----------------
models_acc = {
    "Logistic": accuracy_score(y_test, lr_preds),
    "Random Forest": accuracy_score(y_test, rf_preds),
    "KNN": accuracy_score(y_test, knn_preds),
    "SVM": accuracy_score(y_test, svm_preds)
}

# ---------------- KPI CARDS ----------------
st.markdown("### 📊 Key Metrics")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Records", len(df))
k2.metric("Fault Rate", f"{y.mean()*100:.2f}%")
k3.metric("Best Accuracy", f"{max(models_acc.values()):.2f}")
k4.metric("ROC-AUC (RF)", f"{roc_auc:.2f}")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📈 Data Overview", "🤖 Model Performance", "📊 Evaluation"])

# =====================================================
# TAB 1 – DATA OVERVIEW
# =====================================================
with tab1:
    r1c1, r1c2, r1c3 = st.columns(3)

    with r1c1:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.countplot(x='Future_Fault', data=df, ax=ax)
        ax.set_title("Future Fault")
        st.pyplot(fig)

    with r1c2:
        temp = df.resample("D", on="Datetime")['Future_Fault'].mean()
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        temp.plot(ax=ax)
        ax.set_title("Fault Rate Over Time")
        st.pyplot(fig)

    with r1c3:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.boxplot(data=X.iloc[:, :5], ax=ax)
        ax.set_title("Sensor Distribution")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(X.corr(), cmap="coolwarm", ax=ax)
    ax.set_title("Sensor Correlation")
    st.pyplot(fig)

# =====================================================
# TAB 2 – MODEL PERFORMANCE
# =====================================================
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Accuracy Table**")
        st.table(pd.DataFrame.from_dict(models_acc, orient="index", columns=["Accuracy"]))

    with c2:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(models_acc.keys(), models_acc.values())
        ax.set_ylim(0, 1)
        ax.set_title("Model Accuracy")
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(4, 3))
    sns.histplot(rf_probs, bins=20, kde=True, ax=ax)
    ax.set_title("Prediction Probability (RF)")
    st.pyplot(fig)

# =====================================================
# TAB 3 – EVALUATION
# =====================================================
with tab3:
    r1, r2, r3 = st.columns(3)

    with r1:
        cm = confusion_matrix(y_test, rf_preds)
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)

    with r2:
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        ax.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
        ax.plot([0,1], [0,1], '--')
        ax.legend(fontsize=8)
        ax.set_title("ROC Curve")
        st.pyplot(fig)

    with r3:
        fi = pd.DataFrame({
            "Feature": X.columns,
            "Importance": rf.feature_importances_
        }).sort_values("Importance", ascending=False).head(7)

        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        sns.barplot(x="Importance", y="Feature", data=fi, ax=ax)
        ax.set_title("Top Features")
        st.pyplot(fig)

    with st.expander("📄 Classification Report (Random Forest)"):
        st.text(classification_report(y_test, rf_preds))
