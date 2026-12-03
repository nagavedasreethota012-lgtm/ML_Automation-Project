
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import joblib
import io
import hashlib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide"
)


# ==================================================
# SESSION STATE
# ==================================================

default_values = {
    "df": None,
    "clean_df": None,
    "upload_signature": None,
    "best_model": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "task_type": None,
    "target": None,
    "algorithm": None,
    "best_params": None,
    "best_cv_score": None,
    "cv_folds_used": None,
    "training_info": None
}

for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f7ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171d30, #202943);
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #101c55;
}

.subtitle {
    color: #33458c;
    font-size: 17px;
}

.banner {
    background: linear-gradient(100deg, #dce7ff, #c3d1ff);
    padding: 25px;
    border-radius: 15px;
    margin: 15px 0;
}

.banner h2 {
    color: #2811a5;
}

.banner p {
    color: #18265d;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #dce3f5;
}

div.stButton > button {
    background: linear-gradient(90deg, #2463eb, #7755ef);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: bold;
    padding: 8px 20px;
}

h2, h3 {
    color: #111d50;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown(
    "<h1 style='text-align:center;'>🤖 ML AutoPilot</h1>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='text-align:center;'>Automate • Explore • Predict</p>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

steps = [
    "1. Upload Dataset",
    "2. EDA",
    "3. Data Cleaning",
    "4. Preprocessing",
    "5. Train-Test Split",
    "6. Model Selection",
    "7. Model Optimization",
    "8. Results & Download"
]

for step in steps:
    st.sidebar.markdown(f"✔️ {step}")

st.sidebar.markdown("---")

st.sidebar.info(
    "💡 Smart Tip\n\n"
    "Use cross-validation for reliable model evaluation."
)


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">📊 Machine Learning Automation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Build, Train and Optimize your ML Model with Ease!'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="banner">
    <h2>🚀 From Data to Prediction in Just a Few Clicks!</h2>
    <p>Upload your dataset and let's build the best model together.</p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def reset_model_state():

    keys = [
        "best_model",
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "task_type",
        "target",
        "algorithm",
        "best_params",
        "best_cv_score",
        "cv_folds_used",
        "training_info"
    ]

    for key in keys:
        st.session_state[key] = None


def prepare_dataset(data):

    result = data.copy()

    result = result.dropna(axis=1, how="all")
    result = result.drop_duplicates()

    unnamed_cols = [
        col for col in result.columns
        if str(col).strip().lower().startswith("unnamed:")
    ]

    result = result.drop(
        columns=unnamed_cols,
        errors="ignore"
    )

    return result


def build_pipeline(X, algorithm):

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numeric_cols:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm)
    ])


def evaluate_trained_model(model, X_test, y_test, task_type):

    predictions = model.predict(X_test)

    results_df = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": predictions
    })

    metrics = {}
    cm = None

    if task_type == "classification":

        metrics["Accuracy"] = accuracy_score(
            y_test, predictions
        )

        metrics["Precision"] = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        metrics["Recall"] = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        metrics["F1 Score"] = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        cm = confusion_matrix(
            y_test,
            predictions
        )

    else:

        metrics["MAE"] = mean_absolute_error(
            y_test, predictions
        )

        metrics["RMSE"] = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        if len(y_test) > 1:
            metrics["R2 Score"] = r2_score(
                y_test, predictions
            )

    return metrics, results_df, cm


def get_parameter_grid(algorithm_name):

    if algorithm_name in [
        "Random Forest Classifier",
        "Random Forest Regressor"
    ]:

        return {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10],
            "model__min_samples_split": [2, 5]
        }

    if algorithm_name in [
        "Decision Tree Classifier",
        "Decision Tree Regressor"
    ]:

        return {
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5]
        }

    if algorithm_name == "Logistic Regression":

        return {
            "model__C": [0.1, 1, 10]
        }

    if algorithm_name == "Linear Regression":

        return {
            "model__fit_intercept": [True, False]
        }

    return {}


# ==================================================
# 1. DATASET UPLOAD
# ==================================================

st.markdown("---")
st.subheader("🗄️ Upload Your Dataset")

upload_col, status_col = st.columns([1.2, 1])

with upload_col:

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            file_bytes = uploaded_file.getvalue()

            current_signature = hashlib.sha256(
                file_bytes
            ).hexdigest()

            if (
                st.session_state["upload_signature"]
                != current_signature
            ):

                new_df = pd.read_csv(
                    io.BytesIO(file_bytes)
                )

                st.session_state["df"] = new_df
                st.session_state["clean_df"] = None
                st.session_state["upload_signature"] = (
                    current_signature
                )

                reset_model_state()

                st.success(
                    "Dataset uploaded successfully!"
                )

            else:

                st.success(
                    "Dataset is already loaded!"
                )

        except Exception as error:

            st.error(
                f"CSV Reading Error: {error}"
            )


df = st.session_state["df"]

with status_col:

    if df is not None:

        st.success("✅ Dataset Loaded Successfully!")

        st.write("Rows:", df.shape[0])
        st.write("Columns:", df.shape[1])

    else:

        st.info("Please upload a CSV dataset.")


if df is not None:

    # ==================================================
    # 2. DATA OVERVIEW
    # ==================================================

    st.markdown("---")
    st.subheader("📊 Data Overview")

    tab1, tab2, tab3 = st.tabs([
        "Preview",
        "Statistics",
        "Missing Values"
    ])

    with tab1:

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    with tab2:

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

    with tab3:

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            missing_df,
            use_container_width=True
        )


    # ==================================================
    # 3. EXPLORATORY DATA ANALYSIS
    # ==================================================

    st.markdown("---")
    st.subheader("📈 Exploratory Data Analysis")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        if numeric_columns:

            selected_num = st.selectbox(
                "Select Numerical Column",
                numeric_columns
            )

            fig = px.histogram(
                df,
                x=selected_num,
                title=f"{selected_num} Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with chart2:

        if categorical_columns:

            selected_cat = st.selectbox(
                "Select Categorical Column",
                categorical_columns
            )

            counts = (
                df[selected_cat]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            counts.columns = [selected_cat, "Count"]

            fig = px.pie(
                counts,
                names=selected_cat,
                values="Count",
                title=f"{selected_cat} Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    if len(numeric_columns) >= 2:

        st.markdown("**Correlation Heatmap**")

        corr = df[numeric_columns].corr()

        fig = px.imshow(
            corr,
            text_auto=True,
            title="Feature Correlation",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # ==================================================
    # 4. DATA CLEANING
    # ==================================================

    st.markdown("---")
    st.subheader("🧹 Data Cleaning")

    clean_col1, clean_col2 = st.columns(2)

    clean_col1.metric(
        "Duplicate Rows",
        int(df.duplicated().sum())
    )

    clean_col2.metric(
        "Total Missing Values",
        int(df.isnull().sum().sum())
    )

    if st.button("🧹 Clean Dataset"):

        st.session_state["clean_df"] = prepare_dataset(df)

        reset_model_state()

        st.success("Dataset cleaning completed!")

    if st.session_state["clean_df"] is not None:

        df_work = st.session_state["clean_df"]

    else:

        df_work = prepare_dataset(df)

    st.write(
        f"Working Dataset: {df_work.shape[0]} rows × "
        f"{df_work.shape[1]} columns"
    )

    removed_cols = [
        col for col in df.columns
        if col not in df_work.columns
    ]

    if removed_cols:

        st.info(
            "Excluded empty/unnamed columns: "
            + ", ".join(map(str, removed_cols))
        )


    # ==================================================
    # 5. PREPROCESSING
    # ==================================================

    st.markdown("---")
    st.subheader("⚙️ Preprocessing")

    if len(df_work.columns) < 2:

        st.warning(
            "Dataset must contain at least two usable columns."
        )

    else:

        preferred_targets = [
            "diagnosis",
            "target",
            "class",
            "label"
        ]

        target_index = len(df_work.columns) - 1

        for preferred in preferred_targets:

            matches = [
                i for i, col in enumerate(df_work.columns)
                if str(col).strip().lower() == preferred
            ]

            if matches:
                target_index = matches[0]
                break

        target = st.selectbox(
            "Select Target Column",
            df_work.columns.tolist(),
            index=target_index
        )

        task_type = st.selectbox(
            "Select ML Task",
            ["classification", "regression"],
            key="selected_task_type"
        )

        test_size = st.slider(
            "Test Data Percentage",
            min_value=10,
            max_value=40,
            value=20
        )

        st.info(
            "Numerical features: Median Imputation + Scaling\n\n"
            "Categorical features: Most Frequent Imputation + "
            "One-Hot Encoding"
        )

        target_missing = int(
            df_work[target].isnull().sum()
        )

        st.write("Selected Target:", target)
        st.write("Target Missing Values:", target_missing)

        if target_missing == len(df_work):

            st.error(
                "Selected target column is completely empty. "
                "Please select a valid target column."
            )

        elif target_missing > 0:

            st.warning(
                f"{target_missing} rows have missing target values. "
                "These rows will be excluded from model training."
            )

        else:

            st.success("Target column has no missing values.")


        # ==================================================
        # 6. MODEL SELECTION
        # ==================================================

        st.markdown("---")
        st.subheader("🤖 Model Selection")

        if task_type == "classification":

            algorithms = {
                "Random Forest Classifier": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                ),
                "Decision Tree Classifier": DecisionTreeClassifier(
                    random_state=42
                ),
                "Logistic Regression": LogisticRegression(
                    max_iter=2000
                )
            }

        else:

            algorithms = {
                "Random Forest Regressor": RandomForestRegressor(
                    n_estimators=100,
                    random_state=42
                ),
                "Decision Tree Regressor": DecisionTreeRegressor(
                    random_state=42
                ),
                "Linear Regression": LinearRegression()
            }

        algorithm_name = st.selectbox(
            "Choose Algorithm",
            list(algorithms.keys())
        )


        # ==================================================
        # TRAIN MODEL
        # ==================================================

        if st.button("🚀 Train Model"):

            reset_model_state()

            try:

                valid_rows = df_work[target].notna()

                training_df = df_work.loc[
                    valid_rows
                ].copy()

                X = training_df.drop(
                    columns=[target]
                )

                y = training_df[target]

                X = X.dropna(
                    axis=1,
                    how="all"
                )

                id_columns = [
                    col for col in X.columns
                    if str(col).strip().lower() in [
                        "id", "index", "unnamed: 0"
                    ]
                ]

                X = X.drop(
                    columns=id_columns,
                    errors="ignore"
                )

                if target_missing > 0:

                    st.warning(
                        f"Excluded {target_missing} rows "
                        "with missing target values."
                    )

                if len(X) < 5:

                    raise ValueError(
                        "Not enough valid rows for training."
                    )

                if X.shape[1] == 0:

                    raise ValueError(
                        "No usable feature columns available."
                    )

                if task_type == "classification":

                    if y.nunique() < 2:

                        raise ValueError(
                            "Classification requires at least "
                            "two target classes."
                        )

                    class_counts = y.value_counts()

                    stratify_value = None

                    test_count = int(
                        np.ceil(len(y) * test_size / 100)
                    )

                    train_count = len(y) - test_count

                    if (
                        class_counts.min() >= 2
                        and test_count >= y.nunique()
                        and train_count >= y.nunique()
                    ):

                        stratify_value = y

                else:

                    stratify_value = None

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=test_size / 100,
                    random_state=42,
                    stratify=stratify_value
                )

                pipeline = build_pipeline(
                    X_train,
                    algorithms[algorithm_name]
                )

                with st.spinner("Training model..."):

                    pipeline.fit(
                        X_train,
                        y_train
                    )

                st.session_state["best_model"] = pipeline
                st.session_state["X_train"] = X_train
                st.session_state["X_test"] = X_test
                st.session_state["y_train"] = y_train
                st.session_state["y_test"] = y_test
                st.session_state["task_type"] = task_type
                st.session_state["target"] = target
                st.session_state["algorithm"] = algorithm_name
                st.session_state["best_params"] = None
                st.session_state["best_cv_score"] = None
                st.session_state["cv_folds_used"] = None

                st.session_state["training_info"] = {
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "features": X.shape[1]
                }

                st.success(
                    "✅ Model Training Completed Successfully!"
                )

                st.write("Training rows:", len(X_train))
                st.write("Testing rows:", len(X_test))

            except Exception as error:

                st.error(f"Training Error: {error}")


        # ==================================================
        # 7. MODEL OPTIMIZATION
        # ==================================================

        st.markdown("---")
        st.subheader("🚀 Model Optimization")

        cv_folds = st.slider(
            "Cross Validation Folds",
            min_value=2,
            max_value=5,
            value=3,
            key="optimization_cv_folds"
        )

        trained_model = st.session_state["best_model"]

        if trained_model is not None:

            st.success(
                f"Ready to optimize: {st.session_state['algorithm']}"
            )

            if st.button("✨ Run Optimization"):

                try:

                    model = st.session_state["best_model"]

                    saved_algorithm = st.session_state["algorithm"]
                    saved_task = st.session_state["task_type"]

                    X_train = st.session_state["X_train"]
                    y_train = st.session_state["y_train"]

                    param_grid = get_parameter_grid(
                        saved_algorithm
                    )

                    if not param_grid:

                        raise ValueError(
                            "No optimization parameters available."
                        )

                    if saved_task == "classification":

                        min_class_count = int(
                            y_train.value_counts().min()
                        )

                        actual_cv = min(
                            cv_folds,
                            min_class_count
                        )

                    else:

                        actual_cv = min(
                            cv_folds,
                            len(y_train)
                        )

                    if actual_cv < 2:

                        raise ValueError(
                            "Not enough samples for cross-validation."
                        )

                    scoring = (
                        "accuracy"
                        if saved_task == "classification"
                        else "r2"
                    )

                    with st.spinner(
                        "Running GridSearchCV optimization..."
                    ):

                        search = GridSearchCV(
                            estimator=model,
                            param_grid=param_grid,
                            cv=actual_cv,
                            scoring=scoring,
                            n_jobs=-1,
                            error_score="raise"
                        )

                        search.fit(
                            X_train,
                            y_train
                        )

                    st.session_state["best_model"] = (
                        search.best_estimator_
                    )

                    st.session_state["best_params"] = (
                        search.best_params_
                    )

                    st.session_state["best_cv_score"] = (
                        search.best_score_
                    )

                    st.session_state["cv_folds_used"] = actual_cv

                    st.success(
                        "✅ Model Optimization Completed!"
                    )

                except Exception as error:

                    st.error(
                        f"Optimization Error: {error}"
                    )

        else:

            st.info(
                "Train your model first to enable optimization."
            )


        # ==================================================
        # 8. RESULTS & DOWNLOAD
        # ==================================================

        st.markdown("---")
        st.subheader("🏆 Results & Download")

        model = st.session_state["best_model"]

        if model is not None:

            try:

                X_test = st.session_state["X_test"]
                y_test = st.session_state["y_test"]

                saved_task = st.session_state["task_type"]

                metrics, results_df, cm = evaluate_trained_model(
                    model,
                    X_test,
                    y_test,
                    saved_task
                )

                st.success(
                    "🎉 Model Evaluation Completed!"
                )

                info = st.session_state["training_info"]

                info_col1, info_col2, info_col3 = st.columns(3)

                info_col1.metric(
                    "Training Rows",
                    info["train_rows"]
                )

                info_col2.metric(
                    "Testing Rows",
                    info["test_rows"]
                )

                info_col3.metric(
                    "Features",
                    info["features"]
                )

                st.markdown("### 📊 Model Performance")

                metric_cols = st.columns(len(metrics))

                for col, (metric_name, value) in zip(
                    metric_cols,
                    metrics.items()
                ):

                    col.metric(
                        metric_name,
                        f"{value:.4f}"
                    )

                if st.session_state["best_cv_score"] is not None:

                    st.metric(
                        "Best Cross Validation Score",
                        f"{st.session_state['best_cv_score']:.4f}"
                    )

                    st.write(
                        "CV Folds Used:",
                        st.session_state["cv_folds_used"]
                    )

                st.markdown("### Actual vs Predicted")

                with st.expander(
                    "📋 View Actual vs Predicted Results",
                    expanded=True
                ):

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                if saved_task == "classification" and cm is not None:

                    st.markdown("### Confusion Matrix")

                    fig, ax = plt.subplots()

                    ConfusionMatrixDisplay(
                        confusion_matrix=cm
                    ).plot(ax=ax)

                    st.pyplot(fig)

                    plt.close(fig)

                with st.expander(
                    "⚙️ View Model Parameters"
                ):

                    st.json(model.get_params())

                if st.session_state["best_params"] is not None:

                    with st.expander(
                        "✨ View Optimized Parameters",
                        expanded=True
                    ):

                        st.json(
                            st.session_state["best_params"]
                        )

                # ------------------------------------------
                # EXPORT REPORTS
                # ------------------------------------------

                st.markdown("---")
                st.markdown("### 📥 Export Your Results")

                metrics_df = pd.DataFrame({
                    "Metric": list(metrics.keys()),
                    "Value": list(metrics.values())
                })

                metrics_csv = metrics_df.to_csv(
                    index=False
                ).encode("utf-8")

                predictions_csv = results_df.to_csv(
                    index=False
                ).encode("utf-8")

                model_buffer = io.BytesIO()

                joblib.dump(
                    model,
                    model_buffer
                )

                model_buffer.seek(0)

                download_col1, download_col2, download_col3 = (
                    st.columns(3)
                )

                with download_col1:

                    st.download_button(
                        label="⬇️ Metrics Report",
                        data=metrics_csv,
                        file_name="model_metrics.csv",
                        mime="text/csv",
                        key="download_metrics"
                    )

                with download_col2:

                    st.download_button(
                        label="⬇️ Predictions CSV",
                        data=predictions_csv,
                        file_name="predictions.csv",
                        mime="text/csv",
                        key="download_predictions"
                    )

                with download_col3:

                    st.download_button(
                        label="⬇️ Download Model",
                        data=model_buffer.getvalue(),
                        file_name="best_model.pkl",
                        mime="application/octet-stream",
                        key="download_model"
                    )

            except Exception as error:

                st.error(
                    f"Evaluation Error: {error}"
                )

        else:

            st.info(
                "Train your model to view performance results here."
            )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    "<center>🤖 ML AutoPilot | Machine Learning Automation Platform</center>",
    unsafe_allow_html=True
)
