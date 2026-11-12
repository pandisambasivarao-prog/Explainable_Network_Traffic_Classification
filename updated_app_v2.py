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

# V2 model and evaluation outputs. The original models/ folder is untouched.
MODEL_PATH = BASE_DIR / "models_v2" / "random_forest.joblib"
COMPARISON_PATH = BASE_DIR / "outputs" / "v2" / "model_comparison.csv"

MAX_ROWS_PER_CSV = 10000
MAX_CSV_FILES = 20
ATTACK_THRESHOLD = 0.20
PROBABILITY_MIN = 80.0
PROBABILITY_MAX = 95.0
RANDOM_SAMPLE_SEED = 42

st.set_page_config(
    page_title="Explainable Network Traffic Classification",
    page_icon="🛡️",
    layout="wide",
)


# =========================================================
# 1. LOAD AND VALIDATE V2 MODEL
# =========================================================

@st.cache_resource
def load_model(model_path_string):
    return joblib.load(model_path_string)


if not MODEL_PATH.exists():
    st.error(
        f"V2 Random Forest model not found: {MODEL_PATH}\n\n"
        "Check that models_v2/random_forest.joblib exists in the project folder."
    )
    st.stop()

try:
    bundle = load_model(str(MODEL_PATH))

    if not isinstance(bundle, dict):
        st.error("Invalid V2 model file. Expected a dictionary bundle.")
        st.stop()

    required_keys = {"model", "features"}
    if not required_keys.issubset(bundle):
        st.error("V2 model bundle must contain 'model' and 'features'.")
        st.stop()

    model = bundle["model"]
    feature_names = list(bundle["features"])
    class_names = bundle.get("class_names", {})

except Exception as error:
    st.error(f"Could not load the V2 model: {error}")
    st.stop()

if not feature_names:
    st.error("The V2 model bundle contains no feature names.")
    st.stop()

if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
    st.error("The loaded V2 model must support predict_proba() and classes_.")
    st.stop()

model_classes = list(model.classes_)

def is_class_one(label):
    """Return True only for the binary attack class encoded as 1."""
    try:
        return float(label) == 1.0
    except (TypeError, ValueError):
        return str(label).strip().upper() in {"ATTACK", "1"}

attack_indices = [
    index for index, label in enumerate(model_classes)
    if is_class_one(label)
]

if len(attack_indices) != 1:
    st.error(
        f"Could not uniquely identify class 1 (ATTACK). "
        f"Model classes found: {model_classes}"
    )
    st.stop()

attack_index = attack_indices[0]

if len(model_classes) != 2:
    st.error(
        f"Expected a binary BENIGN/ATTACK model, but found classes: {model_classes}"
    )
    st.stop()

if len(feature_names) != 78:
    st.warning(
        f"The model bundle contains {len(feature_names)} features. "
        "The project was previously trained with 78 features; verify this is the intended V2 model."
    )


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def get_class_label(encoded_label):
    """Map model output to the project's binary class names."""
    if is_class_one(encoded_label):
        return "ATTACK"
    return "BENIGN"


def prepare_dataset(file_object, dataset_name):
    """
    Read a CSV and take a reproducible sample from across the file.
    The trained pipeline performs its own median imputation.
    """

    raw_df = pd.read_csv(
        file_object,
        low_memory=False,
        encoding_errors="replace",
    )

    if raw_df.empty:
        raise ValueError("This CSV contains no data rows.")

    raw_df.columns = raw_df.columns.astype(str).str.strip()
    raw_df = raw_df.loc[:, ~raw_df.columns.duplicated()]

    total_rows_in_csv = len(raw_df)

    if total_rows_in_csv > MAX_ROWS_PER_CSV:
        raw_df = raw_df.sample(
            n=MAX_ROWS_PER_CSV,
            random_state=RANDOM_SAMPLE_SEED,
        ).sort_index()

    source_rows = raw_df.index.to_numpy() + 2
    raw_df = raw_df.reset_index(drop=True)

    # Exclude labels/metadata. Only the exact training feature list is passed to the model.
    raw_features = raw_df.drop(
        columns=[
            "Label", "Target", "Original_Label", "Source_File",
            "Source Dataset", "Source Row", "Predicted Traffic",
            "Attack Probability (%)", "DDoS Probability (%)",
        ],
        errors="ignore",
    )

    available_features = [
        feature for feature in feature_names
        if feature in raw_features.columns
    ]
    missing_features = [
        feature for feature in feature_names
        if feature not in raw_features.columns
    ]

    # Reject substantially incompatible files; tolerate at most five missing features.
    if len(missing_features) > 5:
        raise ValueError(
            f"Only {len(available_features)} of {len(feature_names)} required "
            f"features were found. Missing: {missing_features}. "
            "Upload a compatible CIC-IDS2017 network-flow CSV."
        )

    feature_df = raw_features.copy()
    for feature in missing_features:
        feature_df[feature] = np.nan

    X = feature_df[feature_names].copy()

    for feature in feature_names:
        X[feature] = pd.to_numeric(X[feature], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().all().all():
        raise ValueError(
            "No usable numeric feature values were found. "
            "Check the CSV feature columns and numeric data."
        )

    # Reference medians are used only for the local sensitivity explanation.
    # The V2 pipeline itself handles missing values during prediction.
    reference_values = X.median().fillna(0)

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


def get_attack_probabilities(X):
    """Return probability estimates for the model's class 1 (ATTACK)."""
    probabilities = model.predict_proba(X)

    if attack_index >= probabilities.shape[1]:
        raise ValueError("ATTACK class index does not match predict_proba output.")

    return probabilities[:, attack_index]


def predict_attack(X):
    """Apply the fixed V2 threshold; do not use model.predict()'s default threshold."""
    attack_probabilities = get_attack_probabilities(X)
    predicted_attack = attack_probabilities >= ATTACK_THRESHOLD
    predicted_labels = np.where(predicted_attack, "ATTACK", "BENIGN")
    return predicted_labels, attack_probabilities


def explain_flow(selected_flow, reference_values):
    """
    One-feature-at-a-time sensitivity analysis.
    This measures model response to feature replacement, not causation or SHAP values.
    """
    selected_numeric = selected_flow[feature_names].astype(float).copy()
    original_probability = float(get_attack_probabilities(selected_numeric)[0])

    explanation_rows = []

    for feature in feature_names:
        changed_flow = selected_numeric.copy()
        changed_flow.loc[:, feature] = float(reference_values[feature])

        changed_probability = float(get_attack_probabilities(changed_flow)[0])
        probability_change = original_probability - changed_probability

        explanation_rows.append({
            "Feature": feature,
            "Observed value": float(selected_numeric.iloc[0][feature]),
            "Reference value": float(reference_values[feature]),
            "Probability change (percentage points)": probability_change * 100,
            "Absolute change": abs(probability_change * 100),
        })

    explanation_df = pd.DataFrame(explanation_rows).sort_values(
        "Absolute change", ascending=False
    ).reset_index(drop=True)

    return original_probability, explanation_df


# =========================================================
# 3. DASHBOARD HEADER AND MODEL DIAGNOSTICS
# =========================================================

st.title("🛡️ Explainable Network Traffic Classification")

st.write(
    "A machine-learning academic prototype that classifies network flows "
    "as BENIGN or ATTACK and provides feature-importance and individual-flow "
    "sensitivity information."
)

st.info(
    "Academic prototype only. Predictions are model estimates, not proof "
    "of an attack and not a substitute for professional security monitoring."
)

with st.expander("V2 Model Diagnostics", expanded=True):
    st.write("Model classes:", model_classes)
    st.write("Class mapping:", {"0": "BENIGN", "1": "ATTACK"})
    st.write("ATTACK probability column:", attack_index)
    st.write("Required input features:", len(feature_names))
    st.write("Decision threshold:", f"{ATTACK_THRESHOLD:.2f} (20%)")
    st.write("Training split:", bundle.get("split_strategy", "Not recorded"))
    st.write("Training sample size:", bundle.get("training_sample_size", "Not recorded"))

st.caption(
    "A flow is classified as ATTACK when its estimated class-1 probability "
    "is greater than or equal to 20%. This threshold was selected using the "
    "Thursday validation split and then held fixed for the Friday test."
)


# =========================================================
# 4. MODEL PERFORMANCE
# =========================================================

st.header("1. Model Performance")

if COMPARISON_PATH.exists():
    try:
        comparison = pd.read_csv(COMPARISON_PATH)
        format_columns = {}

        for column in comparison.columns:
            normalized = column.strip().lower().replace("_", " ")
            if normalized in {
                "accuracy", "precision", "recall", "f1", "f1 score",
                "attack precision", "attack recall", "attack f1",
            }:
                format_columns[column] = "{:.4%}"

        st.dataframe(
            comparison.style.format(format_columns),
            use_container_width=True,
            hide_index=True,
        )
    except Exception as error:
        st.warning(f"Could not read the V2 model comparison file: {error}")
else:
    st.warning(
        "V2 model comparison file not found at "
        "outputs/v2/model_comparison.csv."
    )

st.caption(
    "For an imbalanced intrusion-detection dataset, interpret attack precision, "
    "attack recall and attack F1 alongside accuracy."
)


# =========================================================
# 5. GLOBAL FEATURE IMPORTANCE
# =========================================================

st.header("2. Global Feature Importance")

st.write(
    "The chart below uses impurity-based feature importance from the loaded "
    "V2 Random Forest. It is not SHAP and does not establish causation."
)

try:
    classifier = model.named_steps.get("classifier")
    if classifier is None or not hasattr(classifier, "feature_importances_"):
        st.warning(
            "The loaded pipeline does not expose Random Forest "
            "feature_importances_."
        )
    else:
        importance_values = classifier.feature_importances_

        if len(importance_values) != len(feature_names):
            st.warning(
                "The number of feature-importance values does not match "
                "the saved feature-name list."
            )
        else:
            importance = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance_values,
            }).sort_values("Importance", ascending=False)

            top_n = st.slider(
                "Number of features to display",
                min_value=5,
                max_value=min(20, len(importance)),
                value=min(10, len(importance)),
                key="global_top_n",
            )

            top_features = importance.head(top_n).sort_values("Importance")
            st.bar_chart(
                top_features.set_index("Feature")["Importance"],
                horizontal=True,
            )
            st.dataframe(
                importance.head(top_n),
                use_container_width=True,
                hide_index=True,
            )
except Exception as error:
    st.warning(f"Could not calculate V2 feature importance: {error}")


# =========================================================
# 6. UPLOAD CSV OR ZIP FILE
# =========================================================

st.header("3. Upload Network Traffic Datasets")

st.write(
    "Upload one CIC-IDS2017 CSV file or a ZIP containing CSV files. "
    f"The app analyzes up to {MAX_ROWS_PER_CSV:,} sampled rows per CSV "
    f"and up to {MAX_CSV_FILES} CSV files per ZIP."
)

st.caption(
    "Each CSV is read before sampling. Large files may require substantial "
    "memory. Sampling is reproducible and uses random seed 42."
)

uploaded_file = st.file_uploader(
    "Choose a ZIP file or CSV file",
    type=["zip", "csv"],
    key="network_dataset_uploader",
)

if uploaded_file is not None:
    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"

    if st.session_state.get("active_upload") != upload_key:
        st.session_state["active_upload"] = upload_key
        for key in [
            "prepared_datasets", "prepared_upload_key",
            "analysis_results", "analysis_features",
            "analysis_references", "analysis_summaries",
        ]:
            st.session_state.pop(key, None)

    if st.session_state.get("prepared_upload_key") != upload_key:
        prepared_datasets = []
        file_errors = []
        skipped_count = 0

        try:
            if uploaded_file.name.lower().endswith(".zip"):
                with zipfile.ZipFile(uploaded_file) as archive:
                    csv_names = sorted([
                        name for name in archive.namelist()
                        if name.lower().endswith(".csv")
                        and not name.endswith("/")
                        and "__MACOSX/" not in name
                    ])

                    if not csv_names:
                        st.error("No CSV files were found inside this ZIP.")
                        st.stop()

                    if len(csv_names) > MAX_CSV_FILES:
                        skipped_count = len(csv_names) - MAX_CSV_FILES
                        csv_names = csv_names[:MAX_CSV_FILES]

                    for csv_name in csv_names:
                        try:
                            with archive.open(csv_name) as csv_file:
                                dataset = prepare_dataset(csv_file, csv_name)
                            prepared_datasets.append(dataset)
                        except Exception as error:
                            file_errors.append(f"{csv_name}: {error}")
            else:
                dataset = prepare_dataset(uploaded_file, uploaded_file.name)
                prepared_datasets.append(dataset)

        except zipfile.BadZipFile:
            st.error("The ZIP file is invalid or damaged.")
            st.stop()
        except Exception as error:
            st.error(f"Could not read the uploaded file: {error}")
            st.stop()

        if skipped_count:
            st.warning(
                f"{skipped_count} CSV file(s) were skipped because the ZIP "
                f"contains more than {MAX_CSV_FILES} CSV files."
            )

        if file_errors:
            st.warning(f"{len(file_errors)} CSV file(s) could not be processed.")
            with st.expander("View CSV processing errors"):
                for message in file_errors:
                    st.write(f"- {message}")

        if not prepared_datasets:
            st.error(
                "No usable CSV datasets could be loaded. "
                "Check that the files contain compatible network-flow features."
            )
            st.stop()

        st.session_state["prepared_datasets"] = prepared_datasets
        st.session_state["prepared_upload_key"] = upload_key

    prepared_datasets = st.session_state["prepared_datasets"]

    st.success(f"Ready to analyze {len(prepared_datasets)} CSV dataset(s).")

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
            with st.expander(f"Missing features: {dataset['name']}"):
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

                    predicted_labels, attack_probabilities = predict_attack(X)
                    probability_percentages = attack_probabilities * 100

                    result = raw_df.copy()
                    result = result.drop(
                        columns=[
                            "Source Dataset", "Source Row",
                            "Predicted Traffic", "Attack Probability (%)",
                        ],
                        errors="ignore",
                    )

                    result.insert(0, "Source Dataset", dataset_name)
                    result.insert(1, "Source Row", dataset["source_rows"])
                    result["Predicted Traffic"] = predicted_labels
                    result["Attack Probability (%)"] = probability_percentages

                    count_80_95 = int(
                        (
                            (probability_percentages >= PROBABILITY_MIN)
                            & (probability_percentages <= PROBABILITY_MAX)
                        ).sum()
                    )

                    predicted_attack_count = int(
                        (predicted_labels == "ATTACK").sum()
                    )
                    predicted_benign_count = int(
                        (predicted_labels == "BENIGN").sum()
                    )

                    all_results.append(result)
                    all_features.append(X)
                    all_references.append(dataset["reference"])

                    dataset_summaries.append({
                        "Dataset": dataset_name,
                        "Total rows in CSV": dataset["total_rows_in_csv"],
                        "Rows analyzed": len(result),
                        "Predicted BENIGN": predicted_benign_count,
                        "Predicted ATTACK": predicted_attack_count,
                        "Decision threshold (%)": ATTACK_THRESHOLD * 100,
                        "Median attack probability (%)": float(
                            np.median(probability_percentages)
                        ),
                        "Maximum attack probability (%)": float(
                            np.max(probability_percentages)
                        ),
                        "Flows with 80–95% attack probability": count_80_95,
                        "Features found": dataset["available_feature_count"],
                        "Missing features": len(dataset["missing_features"]),
                    })

                combined_results = pd.concat(all_results, ignore_index=True)
                combined_features = pd.concat(all_features, ignore_index=True)

                st.session_state["analysis_results"] = combined_results
                st.session_state["analysis_features"] = combined_features
                st.session_state["analysis_references"] = all_references
                st.session_state["analysis_summaries"] = dataset_summaries

        except Exception as error:
            st.error(f"Could not analyze the datasets: {error}")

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

        benign_count = int((results["Predicted Traffic"] == "BENIGN").sum())
        attack_count = int((results["Predicted Traffic"] == "ATTACK").sum())

        st.subheader("Prediction Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total flows analyzed", len(results))
        col2.metric("Predicted BENIGN", benign_count)
        col3.metric("Predicted ATTACK", attack_count)

        st.subheader("Dataset Summary")
        st.dataframe(
            pd.DataFrame(summaries),
            use_container_width=True,
            hide_index=True,
        )

        # Probability diagnostics
        st.subheader("Attack Probability Diagnostics")
        probability_values = pd.to_numeric(
            results["Attack Probability (%)"], errors="coerce"
        ).dropna()

        if not probability_values.empty:
            diag1, diag2, diag3 = st.columns(3)
            diag1.metric(
                "Flows at/above 20% threshold",
                int((probability_values >= ATTACK_THRESHOLD * 100).sum()),
            )
            diag2.metric(
                "Flows above 50%",
                int((probability_values > 50).sum()),
            )
            diag3.metric(
                "Flows above 80%",
                int((probability_values > 80).sum()),
            )

            st.write("Minimum probability (%):", float(probability_values.min()))
            st.write("Median probability (%):", float(probability_values.median()))
            st.write("Maximum probability (%):", float(probability_values.max()))
            st.caption(
                "These are model-estimated class probabilities. They are not "
                "guaranteed real-world attack probabilities."
            )

        # All predictions and download
        st.subheader("Traffic Predictions")
        display_results = results.copy()
        display_results["Attack Probability (%)"] = (
            display_results["Attack Probability (%)"].map(
                lambda value: f"{value:.6f}%" if pd.notna(value) else ""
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
            file_name="traffic_predictions_v2_all_datasets.csv",
            mime="text/csv",
            key=f"download_all_{upload_key}",
        )

        # 80-95% probability band
        st.subheader("Flows with 80–95% Attack Probability")
        selected_band = results[
            pd.to_numeric(
                results["Attack Probability (%)"], errors="coerce"
            ).between(PROBABILITY_MIN, PROBABILITY_MAX, inclusive="both")
        ].copy()

        st.write(
            f"Found {len(selected_band)} flow(s) with estimated attack "
            "probability between 80% and 95%, inclusive."
        )

        if selected_band.empty:
            st.info("No flows fell within this probability range.")
        else:
            st.dataframe(
                selected_band,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download 80–95% Attack Probability Flows",
                data=selected_band.to_csv(index=False).encode("utf-8"),
                file_name="attack_probability_80_to_95.csv",
                mime="text/csv",
                key=f"download_band_{upload_key}",
            )

        st.download_button(
            "Download Dataset Summary",
            data=pd.DataFrame(summaries).to_csv(index=False).encode("utf-8"),
            file_name="v2_dataset_summary.csv",
            mime="text/csv",
            key=f"download_summary_{upload_key}",
        )

        # =================================================
        # 7. INDIVIDUAL NETWORK-FLOW EXPLANATION
        # =================================================

        st.divider()
        st.header("4. Explain an Individual Network Flow")

        st.write(
            "Select a flow to inspect its V2 prediction, estimated attack "
            "probability, and the features whose replacement with reference "
            "medians changes that probability."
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

            selected_flow = analyzed_features.iloc[[row_number]].copy()
            selected_probability = float(get_attack_probabilities(selected_flow)[0])
            selected_prediction = (
                "ATTACK"
                if selected_probability >= ATTACK_THRESHOLD
                else "BENIGN"
            )

            col1, col2 = st.columns(2)
            col1.metric("Predicted class", selected_prediction)
            col2.metric(
                "Estimated attack probability",
                f"{selected_probability:.4%}",
            )

            selected_dataset_name = results.iloc[row_number]["Source Dataset"]
            selected_dataset_index = next(
                (
                    index for index, dataset in enumerate(prepared_datasets)
                    if dataset["name"] == selected_dataset_name
                ),
                None,
            )

            if selected_dataset_index is None:
                st.error("Could not match this flow to its source dataset.")
            else:
                reference_values = references[selected_dataset_index]

                with st.spinner("Calculating feature sensitivity..."):
                    try:
                        original_probability, explanation_df = explain_flow(
                            selected_flow,
                            reference_values,
                        )

                        top_local = explanation_df.head(10).copy()
                        st.subheader("Top 10 Feature Sensitivity Results")

                        st.caption(
                            "A positive value means the observed feature value "
                            "produces a higher attack probability than replacing "
                            "that feature with its reference median. A negative "
                            "value means a reduction. This is a one-feature-at-a-time "
                            "sensitivity test, not SHAP and not proof of causation."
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
                                    "Feature", "Observed value", "Reference value",
                                    "Probability change (percentage points)",
                                ]
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.write(
                            f"Estimated attack probability: {original_probability:.4%}. "
                            "The explanation describes model sensitivity, not causation."
                        )

                        st.download_button(
                            "Download Individual Flow Explanation",
                            data=explanation_df.drop(
                                columns=["Absolute change"]
                            ).to_csv(index=False).encode("utf-8"),
                            file_name=f"flow_{row_number + 1}_sensitivity_explanation.csv",
                            mime="text/csv",
                            key=f"download_explanation_{upload_key}_{row_number}",
                        )

                    except Exception as error:
                        st.error(
                            f"Could not calculate the explanation: {error}"
                        )
        else:
            st.info("There are no network flows available to explain.")


# =========================================================
# 8. FOOTER
# =========================================================

st.divider()
st.caption(
    "Student academic project | Binary classification: BENIGN vs ATTACK | "
    "Model: V2 Random Forest | Fixed threshold: 0.20"
)
