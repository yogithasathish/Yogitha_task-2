import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

st.title("🍷 Wine Quality Prediction Dashboard")
st.write(
    "Predict wine quality using Machine Learning models and chemical properties."
)

st.sidebar.title("🍷 About Project")
st.sidebar.info("""
**Classifier Models:** Utilizing Random Forest, Stochastic Gradient Descent, and Support Vector Classifier (SVC) for wine quality prediction.

**Chemical Qualities:** Analyzing features like density and acidity as predictors for wine quality.

**Data Analysis Libraries:** Employing Pandas for data manipulation and Numpy for array operations.

**Data Visualization:** Using Seaborn and Matplotlib for visualizing patterns and insights in the dataset.
""")

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("dataset/winequality-red.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# =====================================================
# MACHINE LEARNING PREPARATION
# =====================================================

df_ml = df.copy()

# Convert to binary classification
df_ml["quality"] = df_ml["quality"].apply(
    lambda x: 1 if x >= 7 else 0
)

X = df_ml.drop("quality", axis=1)
y = df_ml["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# RANDOM FOREST
# =====================================================

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(
    y_test,
    rf_pred
)

# =====================================================
# SGD
# =====================================================

sgd = SGDClassifier(
    random_state=42
)

sgd.fit(X_train, y_train)

sgd_pred = sgd.predict(X_test)

sgd_acc = accuracy_score(
    y_test,
    sgd_pred
)

# =====================================================
# SVC
# =====================================================

svc = SVC()

svc.fit(X_train, y_train)

svc_pred = svc.predict(X_test)

svc_acc = accuracy_score(
    y_test,
    svc_pred
)

# =====================================================
# RESULTS
# =====================================================

results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "SGD Classifier",
        "Support Vector Classifier"
    ],
    "Accuracy": [
        rf_acc,
        sgd_acc,
        svc_acc
    ]
})

best_model = results.loc[
    results["Accuracy"].idxmax(),
    "Model"
]

cm = confusion_matrix(
    y_test,
    rf_pred
)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3 = st.tabs([
    "📊 Data Overview",
    "📈 Visual Analysis",
    "🤖 Model Performance"
])

# =====================================================
# DATA OVERVIEW
# =====================================================

with tab1:

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.dataframe(df.head())

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

# =====================================================
# VISUAL ANALYSIS
# =====================================================

with tab2:

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Wine Quality Distribution")

        fig1, ax1 = plt.subplots(figsize=(5,3))
        sns.countplot(x="quality", data=df, ax=ax1)
        st.pyplot(fig1, width="content")

    with col2:

        st.subheader("Quality Proportion")

        quality_counts = df["quality"].value_counts()

        fig_pie = px.pie(
            values=quality_counts.values,
            names=quality_counts.index,
            hole=0.4
        )

        st.plotly_chart(fig_pie, width="content")

    st.subheader("Alcohol vs Wine Quality")

    fig2, ax2 = plt.subplots(figsize=(6,3))

    sns.boxplot(
        x="quality",
        y="alcohol",
        data=df,
        ax=ax2
    )

    st.pyplot(fig2, width="content")

    st.subheader("Alcohol vs Density")

    fig3 = px.scatter(
        df,
        x="alcohol",
        y="density",
        color="quality"
    )

    st.plotly_chart(fig3, width="content")

    st.subheader("Correlation Heatmap")

    fig4, ax4 = plt.subplots(figsize=(8,5))

    sns.heatmap(
        df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        annot_kws={"size":7},
        ax=ax4
    )

    st.pyplot(fig4, width="content")

# =====================================================
# MODEL PERFORMANCE
# =====================================================

with tab3:

    st.subheader("Model Accuracy Comparison")

    st.dataframe(results)

    fig5 = px.bar(
        results,
        x="Model",
        y="Accuracy",
        text="Accuracy"
    )

    st.plotly_chart(fig5, width="content")

    st.success(
        f"🏆 Best Performing Model: {best_model}"
    )

    st.subheader("Confusion Matrix")

    fig6, ax6 = plt.subplots(figsize=(4,3))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax6
    )

    st.pyplot(fig6, width="content")

    st.subheader("Feature Importance")

    st.dataframe(importance)

    fig7 = px.bar(
        importance.head(10),
        x="Importance",
        y="Feature",
        orientation="h"
    )

    st.plotly_chart(fig7, width="content")

    st.subheader("Classification Report")

    st.text(
        classification_report(
            y_test,
            rf_pred
        )
    )

# =====================================================
# PDF REPORT GENERATION
# =====================================================

def create_pdf_report():
    from fpdf import FPDF
    import tempfile
    import os
    
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.cell(0, 10, "Wine Quality Prediction Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(10)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save matplotlib figures
        fig1.savefig(os.path.join(tmpdir, "fig1.png"))
        fig2.savefig(os.path.join(tmpdir, "fig2.png"))
        fig4.savefig(os.path.join(tmpdir, "fig4.png"))
        fig6.savefig(os.path.join(tmpdir, "fig6.png"))
        
        # Save plotly figures
        fig_pie.write_image(os.path.join(tmpdir, "fig_pie.png"))
        fig3.write_image(os.path.join(tmpdir, "fig3.png"))
        fig5.write_image(os.path.join(tmpdir, "fig5.png"))
        fig7.write_image(os.path.join(tmpdir, "fig7.png"))
        
        # Add to PDF
        pdf.set_font("helvetica", "B", 12)
        
        pdf.cell(0, 10, "Wine Quality Distribution", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig1.png"), w=100)
        pdf.ln(5)
        
        pdf.cell(0, 10, "Quality Proportion", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig_pie.png"), w=100)
        pdf.ln(5)
        
        pdf.add_page()
        pdf.cell(0, 10, "Alcohol vs Wine Quality", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig2.png"), w=120)
        pdf.ln(5)
        
        pdf.cell(0, 10, "Alcohol vs Density", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig3.png"), w=120)
        pdf.ln(5)
        
        pdf.add_page()
        pdf.cell(0, 10, "Correlation Heatmap", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig4.png"), w=150)
        pdf.ln(5)
        
        pdf.add_page()
        pdf.cell(0, 10, "Model Accuracy Comparison", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig5.png"), w=150)
        pdf.ln(5)
        
        pdf.cell(0, 10, "Confusion Matrix", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig6.png"), w=100)
        pdf.ln(5)
        
        pdf.add_page()
        pdf.cell(0, 10, "Feature Importance", new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join(tmpdir, "fig7.png"), w=150)
        
        pdf_bytes = bytes(pdf.output())
    return pdf_bytes

st.markdown("---")
st.header("📄 Download Report")

if "pdf_data" not in st.session_state:
    st.session_state.pdf_data = None

if st.button("Generate PDF Report"):
    with st.spinner("Generating PDF... This may take a few seconds."):
        st.session_state.pdf_data = create_pdf_report()
        
if st.session_state.pdf_data is not None:
    st.download_button(
        label="📥 Download PDF Now",
        data=st.session_state.pdf_data,
        file_name="Wine_Quality_Report.pdf",
        mime="application/pdf"
    )
