# 🤖 ML AutoPilot – Machine Learning Automation Dashboard

An interactive **Machine Learning Automation Platform** built using Python and Streamlit. ML AutoPilot simplifies the end-to-end machine learning workflow, allowing users to upload datasets, explore data, clean and preprocess features, train machine learning models, optimize model performance, and download results — all through a user-friendly dashboard.

---

## 🚀 Project Overview

Building a machine learning model typically involves multiple steps, including data analysis, preprocessing, model selection, training, evaluation, and optimization.

**ML AutoPilot** brings these steps together in one interactive application, making machine learning workflows easier, faster, and more accessible.

Users can upload their own CSV datasets and perform machine learning tasks without manually writing separate scripts for every stage.

## ✨ Key Features

### 1. Dataset Upload
- Upload datasets in CSV format.
- Display dataset dimensions.
- Preview uploaded records.

### 2. Exploratory Data Analysis (EDA)
- Dataset statistics and summary.
- Missing-value analysis.
- Numerical feature distribution.
- Categorical feature distribution.
- Feature correlation heatmap.

### 3. Data Cleaning
- Identify duplicate records.
- Remove duplicate rows.
- Remove completely empty columns.
- Exclude unnecessary unnamed columns.

### 4. Data Preprocessing
- Automatic numerical and categorical feature identification.
- Missing-value imputation.
- Standard scaling for numerical features.
- One-Hot Encoding for categorical features.

### 5. Train-Test Split
- Configure the test dataset percentage.
- Split data into training and testing datasets.
- Support stratified splitting for classification where appropriate.

### 6. Model Selection and Training

**Classification Algorithms**
- Random Forest Classifier
- Decision Tree Classifier
- Logistic Regression

**Regression Algorithms**
- Random Forest Regressor
- Decision Tree Regressor
- Linear Regression

### 7. Model Optimization
- Hyperparameter tuning using GridSearchCV.
- Cross-validation.
- Best parameter selection.
- Best cross-validation score.

### 8. Model Evaluation
**Classification Metrics**
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

**Regression Metrics**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 9. Export and Download
- Download model performance metrics as CSV.
- Download actual vs predicted results as CSV.
- Download the trained model as a PKL file.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive dashboard |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Plotly | Interactive visualizations |
| Matplotlib | Confusion matrix visualization |
| Joblib | Model serialization |

---

## 📂 Project Structure

```text
ML_Automation_Project/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data.csv
│
├── saved_models/
│
└── reports/
```

*Note: `data.csv`, `saved_models/`, and `reports/` are optional project resources. The dashboard accepts user-uploaded CSV files.*

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/ML-AutoPilot.git
```

### Step 2: Navigate to the Project Directory

```bash
cd ML-AutoPilot
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 📦 Requirements

Create a `requirements.txt` file with:

```text
streamlit
pandas
numpy
plotly
matplotlib
scikit-learn
joblib
```

---

## 🔄 Machine Learning Workflow

```text
        Upload Dataset
              |
              v
      Data Exploration
              |
              v
        Data Cleaning
              |
              v
        Preprocessing
              |
              v
        Train-Test Split
              |
              v
        Model Selection
              |
              v
         Model Training
              |
              v
       Model Optimization
          (GridSearchCV)
              |
              v
       Model Evaluation
              |
              v
       Export & Download
```

---

## 📊 Dashboard Screenshots

Add your actual application screenshots here after running the dashboard.

Suggested screenshots:

1. Dashboard Home Page
2. Dataset Upload and Preview
3. Exploratory Data Analysis
4. Data Cleaning and Preprocessing
5. Model Selection and Training
6. Model Optimization
7. Model Evaluation and Confusion Matrix
8. Export and Download Options

Example Markdown:

```markdown
<img width="3830" height="1805" alt="image" src="https://github.com/user-attachments/assets/b9a85423-d8b2-4ba7-8ca4-660653239f75" />

<img width="3590" height="1685" alt="image" src="https://github.com/user-attachments/assets/2e099b80-f6f7-4b96-b4b4-43e897fac68c" />

<img width="3555" height="1367" alt="image" src="https://github.com/user-attachments/assets/d27ae445-d01d-4bd4-b6ee-d75ad1e85b08" />

<img width="3530" height="950" alt="image" src="https://github.com/user-attachments/assets/b49a00b3-1472-405a-bcb6-2850667161c9" />

<img width="3670" height="1652" alt="image" src="https://github.com/user-attachments/assets/1112a823-a3d6-49a6-9b77-dc54ab30ae2a" />

<img width="3672" height="882" alt="image" src="https://github.com/user-attachments/assets/6fdf4912-49ee-49b8-ba3f-ae5bbaae34f8" />

http://172.30.17.10:8501/#confusion-matrix

<img width="3425" height="1287" alt="image" src="https://github.com/user-attachments/assets/9433a357-4650-4dfd-81ad-3d931f072444" />


---

## 🎯 Project Objectives

- Automate the machine learning workflow.
- Simplify dataset exploration and preprocessing.
- Provide multiple machine learning algorithms.
- Improve model performance through hyperparameter tuning.
- Evaluate models using appropriate performance metrics.
- Make trained models and reports downloadable.
- Provide an interactive and beginner-friendly ML platform.

---

## 🔮 Future Enhancements

- Automated machine learning and algorithm comparison.
- Feature importance visualization.
- Advanced model explainability using SHAP.
- Support for additional machine learning algorithms.
- Prediction interface for new input data.
- Experiment tracking using MLflow.
- Cloud deployment and public access.

---

## 🌐 Deployment

The application can be deployed using **Streamlit Community Cloud**.

Deployment platform: https://mlautomation-project-3cjnackshqfxz7vqpmz39k.streamlit.app/

After deployment, users can access the dashboard through a public Streamlit application URL.

---

## 👩‍💻 Author

**Thota Naga Vedasree**

Machine Learning | Python | Data Science | Streamlit

GitHub: https://github.com/nagavedasreethota012-lgtm/ML_Automation-Project/tree/main

LinkedIn: www.linkedin.com/in/naga-vedasree-thota-056388279
---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.

**ML AutoPilot – Automating the Journey from Data to Machine Learning Predictions!** 🚀
