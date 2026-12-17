# Data Handling, Visualization & Model Training App

A Streamlit app for exploratory data analysis: upload a dataset, clean and preprocess it, visualize it, and train baseline models — without writing code.

## Features
- Upload **CSV, Excel, or JSON**; preview data
- Cleaning: drop columns, convert types, filter rows, remove outliers, encode categoricals
- Preprocessing: normalization / standardization
- Analysis: correlation analysis, feature extraction
- Visualizations: histogram, box, scatter, line, pie, violin, bar, KDE, pair plots; download plots as PNG/JPEG
- Download processed data
- Model training: Logistic Regression, Decision Tree, Random Forest, SVM, KNN; simple neural network, 1D CNN, LSTM — with accuracy/precision/recall/F1 and confusion matrix

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then upload your own CSV/Excel/JSON. **Sample data:** any tabular file with a target column works for classification; no dataset is bundled, and uploaded files are processed in-session only. Do not upload sensitive/personal data to a public deployment.

## Tech
Python, Streamlit, Pandas, Matplotlib, Seaborn, scikit-learn, TensorFlow/Keras.
