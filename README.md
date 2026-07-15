# 🍷 Wine Quality Prediction Dashboard

An interactive dashboard to predict wine quality using machine learning models based on chemical properties.

## Features

- **Data Overview**: View the dataset snapshot, including missing values and statistical summaries.
- **Visual Analysis**: Analyze wine quality distributions, proportions, and relationships between chemical properties (like alcohol vs. density). Includes a correlation heatmap.
- **Model Performance**: Trains and evaluates three classifiers:
  - Random Forest
  - Stochastic Gradient Descent (SGD)
  - Support Vector Classifier (SVC)
  
  Visualizes accuracy comparisons, confusion matrix, and feature importance.
- **PDF Report Generation**: Automatically generate and download a comprehensive PDF report summarizing the visual analysis and model performance.

## Setup & Installation

1. Ensure the dataset is present at `dataset/winequality-red.csv`.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Technologies Used
- **Streamlit**: For the dashboard interface.
- **Scikit-Learn**: For machine learning modeling and preprocessing.
- **Pandas**: For data handling.
- **Matplotlib, Seaborn, Plotly**: For exploratory data analysis and visualization.
- **FPDF & Kaleido**: For exporting charts and compiling the final PDF report.
