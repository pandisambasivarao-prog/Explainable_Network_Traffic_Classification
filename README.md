Explainable Network Traffic Classification for Cyber Attack Detection

Project Information

Student Name: PANDI SAMBASIVA RAO
Roll Number: Y26MC20051
Course: Master of Computer Applications (MCA)
University: Acharya Nagarjuna University
Department: Computer Science and Engineering

1. Project Overview

This project focuses on classifying network traffic as BENIGN or ATTACK using machine learning techniques.

It uses the CIC-IDS2017 dataset to train and evaluate machine learning models. The project also provides explainability through global feature importance and individual-flow sensitivity analysis.

A Streamlit application is developed to upload network traffic files, generate predictions and display results.

2. Dataset

The project uses the CIC-IDS2017 dataset.

- Total records: 2,830,743
- Total features: 78
- BENIGN records: 2,273,097
- ATTACK records: 557,646
- Dataset files: 8 CSV files

The dataset is divided based on capture days:

- Monday to Wednesday: Training
- Thursday: Validation
- Friday: Final Testing

A balanced sample of 200,000 records was used for model training, containing 100,000 BENIGN and 100,000 ATTACK records.

3. Machine Learning Algorithms

Three machine learning algorithms were compared:

1. Decision Tree
2. Random Forest
3. Logistic Regression

The Random Forest model was further evaluated using different classification thresholds.

The selected threshold was 0.20, based on the highest F1-score among nine tested thresholds on Thursday validation data.

4. Model Evaluation

The final Random Forest evaluation was performed on Friday test data.

Metric| Result
Accuracy| 73.86%
Attack Precision| 98.11%
Attack Recall| 37.09%
Attack F1-score| 53.83%

Important Observation: The model achieved high attack precision but detected only about 37% of actual attacks. Therefore, further improvements are required.

5. Explainability

The project provides two explanation methods:

- Global Feature Importance: Identifies important features used by the Random Forest model.
- Individual-Flow Sensitivity Analysis: Observes changes in attack probability when one feature is replaced with the median value from the uploaded sampled CSV.

This sensitivity method is not SHAP, LIME or a causal explanation.

6. Streamlit Application

The application provides the following features:

- CSV and ZIP file upload
- Data validation and preprocessing
- BENIGN or ATTACK prediction
- Attack probability display
- Global feature importance
- Individual-flow sensitivity analysis
- Downloadable prediction results

The application uses the saved V2 Random Forest model and a fixed threshold of 0.20.

7. Project Structure

Explainable_Network_Traffic_Classification/
│
├── data/
├── models/
├── models_v2/
├── outputs/
├── streamlit/
│
├── updated_app_v2.py
├── train_models_v2.py
├── prepare_dataset.py
├── requirements.txt
└── README.md

8. Software Requirements

- Python 3
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Matplotlib

9. Installation

Install the required Python libraries:

pip install -r requirements.txt

10. Run the Application

Run the following command from the project directory:

streamlit run updated_app_v2.py

The Streamlit application will open in a web browser.

Note: The saved model file must be available at the expected project path.

11. Limitations

- The current system performs binary classification only.
- PortScan detection performance is very low.
- Bot attacks were not detected in the final test.
- The system works with uploaded files and does not capture live network traffic.
- The application does not block or prevent cyber attacks.
- Further testing and improvements are required.

12. Future Enhancements

- Multi-class attack classification
- Improved detection of minority attack categories
- Evaluation of additional machine learning models
- SHAP and LIME explainability methods
- Testing with additional datasets
- Real-time network traffic monitoring
- More comprehensive application testing

13. Conclusion

This project demonstrates a machine learning-based approach to network traffic classification using the CIC-IDS2017 dataset.

It compares three machine learning algorithms, evaluates a Random Forest model and provides explainability through feature importance and sensitivity analysis.

The Streamlit application demonstrates a file-based academic prototype for network traffic classification.

14. Dataset Reference

CIC-IDS2017 Dataset:

https://www.unb.ca/cic/datasets/ids-2017.html

---

Project Title: Explainable Network Traffic Classification for Cyber Attack Detection
Developed by: PANDI SAMBASIVA RAO
Roll Number: Y26MC20051
