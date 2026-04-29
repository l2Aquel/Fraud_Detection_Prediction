# Fraud_Detection_Prediction

## 1. Project Title / Headline  
An end-to-end Machine Learning pipeline that detects fraudulent financial transactions based on transaction behavior, deployed as an interactive Streamlit web application.

## 2. Short Description / Purpose  
This project converts raw transaction data into a fraud detection system capable of identifying suspicious activities in real time. By analyzing transaction type, amount, and account balance changes, the model predicts whether a transaction is fraudulent. The solution is deployed as a user-friendly Streamlit app, enabling quick decision-making without requiring technical expertise.

## 3. Tech Stack  
- **Python** - Core programming language for data processing and modeling
- **Pandas/Numpy** - Data preprocessing and manipulation
- **Matplotlib & Seaborn** – Exploratory visualizations
- **Scikit-learn** – Machine learning pipeline and model training
- **Joblib** – Model serialization (fraud_detection_pipeline.pkl)
- **Streamlit** – Interactive web application for predictions
- **File Format** – `.ipynb` ,`.py`,`.pkl` and `.csv`

## 4. Data Source  
- Source: [Kaggle – Fraud Detection Dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset)
- Volume:  6.3+ million transactions with 11 features
- Target Variable: isFraud (0 = Not Fraud, 1 = Fraud)
- Feature Variables: type, amount, oldbalanceOrg, newbalanceOrig,	oldbalanceDest, newbalanceDest
  
## 5. Features / Highlights
### Data Preprocessing
- Feature Selection
    - Removed: step, nameOrig, nameDest, isFlaggedFraud
    - Kept: type, amount, balance features
- Encoding: OneHotEncoder for transaction type
- Scaling: StandardScaler for numerical features
- Train-Test Split: 70-30 split with stratification
- Imbalanced Handling: Used class_weight="balanced"

### EDA Highlights
- Fraud by Type: TRANSFER and CASH_OUT show highest fraud rates
- Amount Distribution: Most transactions are small with some outliers
- Balance Changes: Significant balance changes can indicate fraud
- Temporal Patterns: Fraud distribution across time steps analyzed

### Model Training 
- Logistic Regression with preprocessing pipeline
  - class_weight="balanced" - Handles imbalanced data
  - max_iter=1000 - Convergence iterations
  - Serialized as fraud_detection_pipeline.pkl for deployment

### Streamlit Web App
Users input employee details via the UI and click Press the button for salary prediction to receive an instant salary estimate.
```python
pip install streamlit joblib scikit-learn numpy
streamlit run app.py
```

## 6. ML Code Highlights
- Feature Selection & Train-Test Split
```python
df_model = df.drop(["nameOrig","nameDest","isFlaggedFraud"],axis=1)
y = df_model['isFraud']
X = df_model.drop('isFraud',axis=1)
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,stratify=y)
```

- Model Training & Evaluation
```python
preprocessor = ColumnTransformer(
    transformers= [
        ("num",StandardScaler(),numerical),
        ("cat",OneHotEncoder(drop="first"),categorical)
    ],
    remainder="drop"
)
pipeline = Pipeline([
    ("prep",preprocessor),
    ("clf",LogisticRegression(class_weight="balanced",max_iter=1000))
])
pipeline.fit(X_train,y_train)
y_pred = pipeline.predict(X_test)
print(classification_report(y_test,y_pred))
pipeline.score(X_test,y_test) * 100
```

- Saving & Loading the Model
```python
import joblib
joblib.dump(pipeline,"fraud_detection_pipeline.pkl")     # Save
model = joblib.load("fraud_detection_pipeline.pkl")   # Load in Streamlit
```

## 7. Business Impact & Insights
- Transaction type is a strong fraud indicator
- TRANSFER and CASH_OUT have higher fraud risk
- Imbalanced data requires special handling with balanced class weights
- Model achieves good precision and recall on test set

## 8. Screenshots / Demos  
![https://github.com/l2Aquel/Employee_Salary_Prediction_ML/blob/main/streamlit_preview_1.png](streamlit_preview_1.png)
![https://github.com/l2Aquel/Employee_Salary_Prediction_ML/blob/main/streamlit_preview_2.png](streamlit_preview_2.png)
