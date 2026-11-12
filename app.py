
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 0. PROJECT SETTINGS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"
IMPORTANCE_PATH = BASE_DIR / "outputs" / "feature_importance.csv"
COMPARISON_PATH = BASE_DIR / "outputs" / "model_comparison.csv"

MAX_ROWS_PER_CSV = 10000
MAX_CSV_FILES = 20

PROBABILITY_MIN = 80.0
PROBABILITY_MAX = 95.0

RANDOM_SAMPLE_SEED = 42

st.set_page_config(
    page_title="Network Traffic Attack Detection",
    page_icon="🛡️",
    layout="wide",
)


# =========================================================
# 1. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Random Forest model not found. "
        "Run: python train_model.py"
    )
    st.stop()

try:
    bundle = load_model()

    if not isinstance(bundle, dict):
        st.error(
            "Invalid model format. Expected a dictionary "
            "containing 'model' and 'features'."
        )
        st.stop()

    if "model" not in bundle or "features" not in bundle:
        st.error(
            "The saved model must contain 'model' and 'features'."
        )
        st.stop()

    model = bundle["model"]
    feature_names = list(bundle["features"])

except Exception as error:
    st.error(f"Could not load the saved model: {error}")
    st.stop()

if not feature_names:
    st.error("The saved model contains no feature names.")
    st.stop()

if not hasattr(model, "predict") or not hasattr(
    model, "predict_proba"
):
    st.error(
        "The saved model must support predict() and predict_proba()."
    )
    st.stop()


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def is_ddos_label(label):
    """Identify common DDoS labels, including numeric class 1."""
    value = str(label).strip().lower()

    return (
        value in {"1", "ddos", "ddos attack"}
        or "ddos" in value
    )


def get_ddos_class_index(saved_model):
    """Find the DDoS probability column from saved model classes."""
    classes = getattr(saved_model, "classes_", None)

    if classes is None:
        return None

    for index, label in enumerate(list(classes)):
        if is_ddos_label(label):
            return index

    return None


def prepare_dataset(file_object, dataset_name):
    """
    Read a complete CSV, then select a reproducible random sample.

    Sampling after reading avoids using only the first rows, which
    might not represent the entire CSV.

    The original CSV row number is retained for reference.
    """

    # Read the full CSV so the sample can cover the whole file.
    raw_df = pd.read_csv(
        file_object,
        low_memory=False,
        encoding_errors="replace",
    )

    if raw_df.empty:
        raise ValueError("This CSV contains no data rows.")

    # Normalize column names and remove duplicate columns.
    raw_df.columns = raw_df.columns.astype(str).str.strip()
    raw_df = raw_df.loc[:, ~raw_df.columns.duplicated()]

    total_rows_in_csv = len(raw_df)

    # Keep the original CSV row positions.
    # CSV row 1 contains the header, so data rows start at row 2.
    if total_rows_in_csv > MAX_ROWS_PER_CSV:
        raw_df = raw_df.sample(
            n=MAX_ROWS_PER_CSV,
            random_state=RANDOM_SAMPLE_SEED,
        ).sort_index()

    source_rows = raw_df.index.to_numpy() + 2

    # Reset the index only after retaining original row positions.
    raw_df = raw_df.reset_index(drop=True)

    # Ground-truth labels must never be model inputs.
    raw_df = raw_df.drop(
        columns=["Label"],
        errors="ignore",
    )

    # Find the features required by the saved model.
    available_features = [
        feature
        for feature in feature_names
        if feature in raw_df.columns
    ]

    missing_features = [
        feature
        for feature in feature_names
        if feature not in raw_df.columns
    ]

    if len(available_features) < len(feature_names) - 5:
        raise ValueError(
            f"Only {len(available_features)} of "
            f"{len(feature_names)} required features were found. "
            f"Missing features: {missing_features}. "
            "Upload a compatible CIC-IDS2017 CSV."
        )

    # Add missing columns only when the number missing is small.
    feature_df = raw_df.copy()

    for feature in missing_features:
        feature_df[feature] = np.nan

    # Match the exact feature order used during training.
    X = feature_df[feature_names].copy()

    for feature in feature_names:
        X[feature] = pd.to_numeric(
            X[feature],
            errors="coerce",
        )

    # Replace infinite values with missing values.
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().all().all():
        raise ValueError(
            "No usable numeric feature values were found. "
            "Check the CSV feature columns and numeric data."
        )

    # Use the sampled dataset's medians to handle missing values.
    reference_values = X.median().fillna(0)
    X = X.fillna(reference_values).fillna(0)

    return {
        "name": dataset_name,
        "raw": raw_df,
        "X": X,
        "reference": reference_values,
        "source_rows": source_rows,
        "total_rows_in_csv": total_rows_in_csv,
        "rows_sampled": len(X),
        "available_feature_count": len(available_features),
        "missing_features": missing_features,
    }


def explain_flow(
    saved_model,
    selected_flow,
    reference_values,
    features,
    ddos_index,
):
    """
    One-feature-at-a-time model sensitivity explanation.

    This is not evidence of a causal relationship.
    """

    selected_numeric = selected_flow[features].astype(float).copy()

    original_probability = float(
        saved_model.predict_proba(selected_numeric)[0][ddos_index]
    )

    explanation_rows = []

    for feature in features:
        changed_flow = selected_numeric.copy()

        changed_flow.loc[:, feature] = float(
            reference_values[feature]
        )

        changed_probability = float(
            saved_model.predict_proba(changed_flow)[0][ddos_index]
        )

        probability_change = (
            original_probability - changed_probability
        )

        explanation_rows.append({
            "Feature": feature,
            "Observed value": float(
                selected_numeric.iloc[0][feature]
            ),
            "Reference value": float(reference_values[feature]),
            "Probability change (percentage points)": (
                probability_change * 100
            ),
            "Absolute change": abs(probability_change * 100),
        })

    explanation_df = pd.DataFrame(explanation_rows)

    explanation_df = explanation_df.sort_values(
        "Absolute change",
        ascending=False,
    ).reset_index(drop=True)

    return original_probability, explanation_df


# =========================================================
# 3. DASHBOARD HEADER AND MODEL DIAGNOSTICS
# =========================================================

st.title("🛡️ Explainable Network Traffic Classification")

st.write(
    "A machine-learning dashboard for classifying network flows "
    "as Benign or DDoS and examining important traffic features."
)

st.info(
    "Academic prototype. Predictions are model estimates, not proof "
    "of an attack or a substitute for professional security monitoring."
)

ddos_index = get_ddos_class_index(model)

with st.expander("Saved Model Diagnostics", expanded=True):
    model_classes = list(model.classes_)

    st.write("Model class labels:", model_classes)
    st.write("Detected DDoS probability index:", ddos_index)
    st.write("Required model features:", len(feature_names))

    if ddos_index is None:
        st.error(
            "The DDoS class was not identified. Check the training "
            "labels and saved model before trusting predictions."
        )
    else:
        st.caption(
            "The saved model must map class 1 to DDoS and class 0 "
            "to Benign for this numeric-label detection to be correct."
        )


# =========================================================
# 4. MODEL PERFORMANCE
# =========================================================

st.header("1. Model Performance")

if COMPARISON_PATH.exists():
    try:
        comparison = pd.read_csv(COMPARISON_PATH)

        format_columns = {
            column: "{:.4%}"
            for column in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
            ]
            if column in comparison.columns
        }

        st.dataframe(
            comparison.style.format(format_columns),
            use_container_width=True,
            hide_index=True,
        )

    except Exception as error:
        st.warning(
            f"Could not read model comparison file: {error}"
        )
else:
    st.warning("Model comparison file is missing.")


# =========================================================
# 5. GLOBAL FEATURE IMPORTANCE
# =========================================================

st.header("2. Explainability: Important Features")

st.write(
    "Global feature importance describes the model overall. "
    "Individual-flow sensitivity appears in Section 7."
)

if IMPORTANCE_PATH.exists():
    try:
        importance = pd.read_csv(IMPORTANCE_PATH)

        if {"Feature", "Importance"}.issubset(importance.columns):
            importance["Importance"] = pd.to_numeric(
                importance["Importance"],
                errors="coerce",
            )

            importance = importance.dropna(
                subset=["Importance"]
            ).sort_values(
                "Importance",
                ascending=False,
            )

            if not importance.empty:
                top_n = st.slider(
                    "Number of features to display",
                    min_value=5,
                    max_value=20,
                    value=10,
                    key="global_top_n",
                )

                top_features = importance.head(top_n).sort_values(
                    "Importance"
                )

                st.bar_chart(
                    top_features.set_index("Feature")["Importance"],
                    horizontal=True,
                )

                st.dataframe(
                    importance.head(top_n),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning(
                    "No usable feature-importance values were found."
                )
        else:
            st.warning(
                "The feature-importance file must contain "
                "Feature and Importance columns."
            )

    except Exception as error:
        st.warning(
            f"Could not read feature importance: {error}"
        )
else:
    st.warning("Feature-importance file is missing.")


# =========================================================
# 6. UPLOAD CSV OR ZIP FILE
# =========================================================

st.header("3. Upload Daily Network Traffic Datasets")

st.write(
    "Upload a ZIP containing daily CSV files, or upload one CSV. "
    f"Up to {MAX_ROWS_PER_CSV:,} randomly sampled rows per CSV "
    f"and {MAX_CSV_FILES} CSV files per ZIP will be analyzed."
)

st.caption(
    "The app reads each CSV before sampling it. This provides "
    "coverage across the file but can require additional memory "
    "for large CSVs."
)

uploaded_file = st.file_uploader(
    "Choose a ZIP file or CSV file",
    type=["zip", "csv"],
    key="network_dataset_uploader",
)

if uploaded_file is not None:

    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"

    # Clear previous analysis when a different upload is selected.
    if st.session_state.get("active_upload") != upload_key:
        st.session_state["active_upload"] = upload_key

        for key in [
            "prepared_datasets",
            "prepared_upload_key",
            "analysis_results",
            "analysis_features",
            "analysis_references",
            "analysis_summaries",
        ]:
            st.session_state.pop(key, None)

    # Prepare uploaded files only once per upload.
    if st.session_state.get("prepared_upload_key") != upload_key:

        prepared_datasets = []
        file_errors = []
        skipped_count = 0

        try:
            if uploaded_file.name.lower().endswith(".zip"):

                with zipfile.ZipFile(uploaded_file) as archive:

                    csv_names = sorted([
                        name
                        for name in archive.namelist()
                        if name.lower().endswith(".csv")
                        and not name.endswith("/")
                        and "__MACOSX/" not in name
                    ])

                    if not csv_names:
                        st.error(
                            "No CSV files were found inside this ZIP."
                        )
                        st.stop()

                    if len(csv_names) > MAX_CSV_FILES:
                        skipped_count = (
                            len(csv_names) - MAX_CSV_FILES
                        )
                        csv_names = csv_names[:MAX_CSV_FILES]

                    for csv_name in csv_names:
                        try:
                            with archive.open(csv_name) as csv_file:
                                dataset = prepare_dataset(
                                    csv_file,
                                    csv_name,
                                )

                            prepared_datasets.append(dataset)

                        except Exception as error:
                            file_errors.append(
                                f"{csv_name}: {error}"
                            )

            else:
                dataset = prepare_dataset(
                    uploaded_file,
                    uploaded_file.name,
                )
                prepared_datasets.append(dataset)

        except zipfile.BadZipFile:
            st.error(
                "The ZIP file is invalid or damaged. "
                "Create a new ZIP file and upload it again."
            )
            st.stop()

        except Exception as error:
            st.error(
                f"Could not read the uploaded file: {error}"
            )
            st.stop()

        if skipped_count:
            st.warning(
                f"{skipped_count} CSV file(s) were skipped because "
                f"the ZIP contains more than {MAX_CSV_FILES} CSV files."
            )

        if file_errors:
            st.warning(
                f"{len(file_errors)} CSV file(s) could not be processed."
            )

            with st.expander("View CSV processing errors"):
                for message in file_errors:
                    st.write(f"- {message}")

        if not prepared_datasets:
            st.error(
                "No usable CSV datasets could be loaded. "
                "Check that the ZIP contains compatible network-flow CSVs."
            )
            st.stop()

        st.session_state["prepared_datasets"] = prepared_datasets
        st.session_state["prepared_upload_key"] = upload_key

    prepared_datasets = st.session_state["prepared_datasets"]

    st.success(
        f"Ready to analyze {len(prepared_datasets)} CSV dataset(s)."
    )

    # -----------------------------------------------------
    # 6A. INPUT FEATURE COMPATIBILITY
    # -----------------------------------------------------

    st.subheader("Input Feature Compatibility")

    feature_diagnostics = []

    for dataset in prepared_datasets:
        feature_diagnostics.append({
            "Dataset": dataset["name"],
            "Total rows in CSV": dataset["total_rows_in_csv"],
            "Rows sampled": dataset["rows_sampled"],
            "Features required": len(feature_names),
            "Features found": dataset["available_feature_count"],
            "Missing feature count": len(dataset["missing_features"]),
        })

    st.dataframe(
        pd.DataFrame(feature_diagnostics),
        use_container_width=True,
        hide_index=True,
    )

    for dataset in prepared_datasets:
        if dataset["missing_features"]:
            with st.expander(
                f"Missing features: {dataset['name']}"
            ):
                st.write(dataset["missing_features"])

    # -----------------------------------------------------
    # 6B. ANALYZE ALL DATASETS
    # -----------------------------------------------------

    if st.button(
        "Analyze Network Traffic",
        type="primary",
        key=f"analyze_{upload_key}",
    ):

        all_results = []
        all_features = []
        all_references = []
        dataset_summaries = []

        try:
            with st.spinner("Analyzing uploaded datasets..."):

                for dataset in prepared_datasets:

                    dataset_name = dataset["name"]
                    raw_df = dataset["raw"]
                    X = dataset["X"]

                    predictions = model.predict(X)

                    predicted_ddos = np.array(
                        [
                            is_ddos_label(label)
                            for label in predictions
                        ],
                        dtype=bool,
                    )

                    # Keep the original sampled input columns.
                    result = raw_df.copy()

                    result = result.drop(
                        columns=[
                            "Source Dataset",
                            "Source Row",
                            "Predicted Traffic",
                            "DDoS Probability (%)",
                        ],
                        errors="ignore",
                    )

                    result.insert(
                        0,
                        "Source Dataset",
                        dataset_name,
                    )

                    result.insert(
                        1,
                        "Source Row",
                        dataset["source_rows"],
                    )

                    result["Predicted Traffic"] = np.where(
                        predicted_ddos,
                        "DDoS Attack",
                        "Benign",
                    )

                    count_80_95 = 0
                    max_probability = np.nan
                    median_probability = np.nan
                    positive_probability_count = 0

                    if ddos_index is not None:
                        probabilities = model.predict_proba(X)

                        if ddos_index >= probabilities.shape[1]:
                            raise ValueError(
                                "DDoS class index does not match "
                                "the probability columns."
                            )

                        ddos_probabilities = probabilities[:, ddos_index]
                        probability_percentages = (
                            ddos_probabilities * 100
                        )

                        result["DDoS Probability (%)"] = (
                            probability_percentages
                        )

                        count_80_95 = int(
                            (
                                (probability_percentages >= PROBABILITY_MIN)
                                & (probability_percentages <= PROBABILITY_MAX)
                            ).sum()
                        )

                        max_probability = float(
                            probability_percentages.max()
                        )

                        median_probability = float(
                            np.median(probability_percentages)
                        )

                        positive_probability_count = int(
                            (ddos_probabilities > 0).sum()
                        )

                    all_results.append(result)
                    all_features.append(X)
                    all_references.append(dataset["reference"])

                    dataset_summaries.append({
                        "Dataset": dataset_name,
                        "Total rows in CSV": dataset["total_rows_in_csv"],
                        "Rows analyzed": len(result),
                        "Predicted Benign": int(
                            (~predicted_ddos).sum()
                        ),
                        "Predicted DDoS": int(
                            predicted_ddos.sum()
                        ),
                        "Flows above 0% probability": (
                            positive_probability_count
                        ),
                        "Median DDoS probability (%)": (
                            median_probability
                        ),
                        "Maximum DDoS probability (%)": (
                            max_probability
                        ),
                        "Flows with 80–95% probability": (
                            count_80_95
                        ),
                        "Features found": (
                            dataset["available_feature_count"]
                        ),
                        "Missing features": len(
                            dataset["missing_features"]
                        ),
                    })

                combined_results = pd.concat(
                    all_results,
                    ignore_index=True,
                )

                combined_features = pd.concat(
                    all_features,
                    ignore_index=True,
                )

                st.session_state["analysis_results"] = combined_results
                st.session_state["analysis_features"] = combined_features
                st.session_state["analysis_references"] = all_references
                st.session_state["analysis_summaries"] = dataset_summaries

        except Exception as error:
            st.error(
                f"Could not analyze the datasets: {error}"
            )

    # -----------------------------------------------------
    # 6C. DISPLAY RESULTS
    # -----------------------------------------------------

    if (
        st.session_state.get("active_upload") == upload_key
        and "analysis_results" in st.session_state
    ):

        results = st.session_state["analysis_results"]
        analyzed_features = st.session_state["analysis_features"]
        references = st.session_state["analysis_references"]
        summaries = st.session_state["analysis_summaries"]

        benign_count = int(
            (results["Predicted Traffic"] == "Benign").sum()
        )

        ddos_count = int(
            (results["Predicted Traffic"] == "DDoS Attack").sum()
        )

        st.subheader("Prediction Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total flows analyzed", len(results))
        col2.metric("Predicted Benign", benign_count)
        col3.metric("Predicted DDoS", ddos_count)

        # -------------------------------------------------
        # DAILY DATASET SUMMARY
        # -------------------------------------------------

        st.subheader("Daily Dataset Summary")

        st.dataframe(
            pd.DataFrame(summaries),
            use_container_width=True,
            hide_index=True,
        )

        # -------------------------------------------------
        # PROBABILITY DIAGNOSTICS
        # -------------------------------------------------

        st.subheader("DDoS Probability Diagnostics")

        if "DDoS Probability (%)" in results.columns:

            probability_values = pd.to_numeric(
                results["DDoS Probability (%)"],
                errors="coerce",
            ).dropna()

            if not probability_values.empty:

                diag1, diag2, diag3 = st.columns(3)

                diag1.metric(
                    "Flows above 0%",
                    int((probability_values > 0).sum()),
                )

                diag2.metric(
                    "Flows above 50%",
                    int((probability_values > 50).sum()),
                )

                diag3.metric(
                    "Flows above 80%",
                    int((probability_values > 80).sum()),
                )

                st.write(
                    "Minimum probability (%):",
                    float(probability_values.min()),
                )

                st.write(
                    "Median probability (%):",
                    float(probability_values.median()),
                )

                st.write(
                    "Maximum probability (%):",
                    float(probability_values.max()),
                )

                st.caption(
                    "These are estimated model probabilities, not "
                    "guaranteed real-world attack probabilities."
                )

            else:
                st.warning(
                    "No valid probability values were available."
                )

        else:
            st.warning(
                "DDoS probabilities are unavailable because the "
                "DDoS class was not identified."
            )

        # -------------------------------------------------
        # ALL PREDICTIONS
        # -------------------------------------------------

        st.subheader("Traffic Predictions")

        display_results = results.copy()

        if "DDoS Probability (%)" in display_results.columns:
            display_results["DDoS Probability (%)"] = (
                display_results["DDoS Probability (%)"].map(
                    lambda value: (
                        f"{value:.8f}%"
                        if pd.notna(value)
                        else ""
                    )
                )
            )

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download All Prediction Results",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="traffic_predictions_all_datasets.csv",
            mime="text/csv",
            key=f"download_all_{upload_key}",
        )

        # -------------------------------------------------
        # FILTER 80–95% PROBABILITY FLOWS
        # -------------------------------------------------

        st.subheader("Flows with 80–95% DDoS Probability")

        if (
            ddos_index is not None
            and "DDoS Probability (%)" in results.columns
        ):

            probability_values = pd.to_numeric(
                results["DDoS Probability (%)"],
                errors="coerce",
            )

            selected_band = results[
                probability_values.between(
                    PROBABILITY_MIN,
                    PROBABILITY_MAX,
                    inclusive="both",
                )
            ].copy()

            st.write(
                f"Found {len(selected_band)} flow(s) with estimated "
                "DDoS probability between 80% and 95%, inclusive."
            )

            if selected_band.empty:
                st.info(
                    "No flows fell within this range. The dashboard "
                    "does not force probabilities into this range."
                )
            else:
                st.dataframe(
                    selected_band,
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "Download 80–95% Probability Flows",
                    data=selected_band.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="ddos_probability_80_to_95.csv",
                    mime="text/csv",
                    key=f"download_band_{upload_key}",
                )

        else:
            st.warning(
                "The DDoS class was not recognized, so the "
                "probability filter cannot be calculated."
            )

        # -------------------------------------------------
        # DOWNLOAD DAILY SUMMARY
        # -------------------------------------------------

        st.download_button(
            "Download Daily Dataset Summary",
            data=pd.DataFrame(summaries).to_csv(
                index=False
            ).encode("utf-8"),
            file_name="daily_dataset_summary.csv",
            mime="text/csv",
            key=f"download_summary_{upload_key}",
        )

        # =================================================
        # 7. INDIVIDUAL NETWORK-FLOW EXPLANATION
        # =================================================

        st.divider()
        st.header("4. Explain an Individual Network Flow")

        st.write(
            "Select one flow to inspect its predicted class, estimated "
            "DDoS probability, and the features whose replacement with "
            "a reference median changes that probability."
        )

        if len(analyzed_features) > 0:

            row_number = st.selectbox(
                "Select a network-flow row",
                options=list(range(len(analyzed_features))),
                format_func=lambda i: (
                    f"Flow {i + 1} — "
                    f"{results.iloc[i]['Source Dataset']} — "
                    f"CSV row {results.iloc[i]['Source Row']}"
                ),
                key=f"flow_selector_{upload_key}",
            )

            selected_flow = analyzed_features.iloc[
                [row_number]
            ].copy()

            predicted_label = model.predict(selected_flow)[0]

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted class",
                "DDoS Attack"
                if is_ddos_label(predicted_label)
                else "Benign",
            )

            if ddos_index is not None:

                ddos_probability = float(
                    model.predict_proba(selected_flow)[0][ddos_index]
                )

                col2.metric(
                    "Estimated DDoS probability",
                    f"{ddos_probability:.8%}",
                )

                selected_dataset_name = results.iloc[row_number][
                    "Source Dataset"
                ]

                selected_dataset_index = next(
                    (
                        index
                        for index, dataset in enumerate(prepared_datasets)
                        if dataset["name"] == selected_dataset_name
                    ),
                    None,
                )

                if selected_dataset_index is None:
                    st.error(
                        "Could not match this flow to its source dataset."
                    )
                else:
                    reference_values = references[
                        selected_dataset_index
                    ]

                    with st.spinner(
                        "Calculating feature sensitivity..."
                    ):
                        try:
                            (
                                original_probability,
                                explanation_df,
                            ) = explain_flow(
                                saved_model=model,
                                selected_flow=selected_flow,
                                reference_values=reference_values,
                                features=feature_names,
                                ddos_index=ddos_index,
                            )

                            top_local = explanation_df.head(10).copy()

                            st.subheader(
                                "Top 10 Feature Sensitivity Results"
                            )

                            st.caption(
                                "Positive values mean the observed feature "
                                "value produces a higher DDoS probability "
                                "than replacing that feature with its "
                                "reference median. Negative values mean "
                                "a reduction. These changes do not prove "
                                "causation."
                            )

                            chart_data = top_local.sort_values(
                                "Probability change (percentage points)"
                            )

                            st.bar_chart(
                                chart_data.set_index("Feature")[
                                    "Probability change (percentage points)"
                                ],
                                horizontal=True,
                            )

                            st.dataframe(
                                top_local[
                                    [
                                        "Feature",
                                        "Observed value",
                                        "Reference value",
                                        "Probability change (percentage points)",
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True,
                            )

                            st.write(
                                f"Estimated DDoS probability: "
                                f"{original_probability:.8%}. "
                                "This explanation measures model "
                                "sensitivity, not causation."
                            )

                            st.download_button(
                                "Download Individual Flow Explanation",
                                data=explanation_df.drop(
                                    columns=["Absolute change"]
                                ).to_csv(
                                    index=False
                                ).encode("utf-8"),
                                file_name=(
                                    f"flow_{row_number + 1}_explanation.csv"
                                ),
                                mime="text/csv",
                                key=(
                                    f"download_explanation_{upload_key}_"
                                    f"{row_number}"
                                ),
                            )

                        except Exception as error:
                            st.error(
                                "Could not calculate the explanation. "
                                f"Details: {error}"
                            )

            else:
                st.error(
                    "The DDoS class label could not be identified. "
                    "Check the training labels and saved model."
                )

        else:
            st.info("There are no network flows available to explain.")


# =========================================================
# 8. FOOTER
# =========================================================

st.divider()

st.caption(
    "Student mini project | Binary classification: Benign vs DDoS | "
    "Model: Random Forest"
)
