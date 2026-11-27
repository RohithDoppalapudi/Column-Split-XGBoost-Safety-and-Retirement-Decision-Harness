

\# Column-Split XGBoost Safety and Retirement Decision Harness for Banking



\## Project Overview



This project develops a machine learning research prototype for credit card default prediction using XGBoost.



It compares a baseline XGBoost model with feature-group-based column-split models and an ensemble. The framework also includes SHAP-based explainability, threshold analysis, technical safety validation, a prediction decision harness, and model lifecycle evaluation.



The project is intended for research and decision support. It is not a deployed banking system or an autonomous lending decision-maker.



\## Objectives



\- Develop a baseline XGBoost classification model.

\- Train separate models using different feature groups.

\- Compare individual column-split models and their ensemble.

\- Explain model predictions using SHAP.

\- Analyze classification thresholds and their impact on precision and recall.

\- Validate basic technical safety conditions.

\- Demonstrate model lifecycle evaluation and human review.



\## Dataset



UCI Default of Credit Card Clients Dataset



Source: https://archive.ics.uci.edu/dataset/350/default%2Bcredit%2Bcard%2Bclients



The cleaned dataset contains 29,965 records and 24 columns, including 23 input features and the target variable `DEFAULT`.



\## Methodology



1\. Data preprocessing and exploratory data analysis.

2\. Baseline XGBoost model training.

3\. Feature-group-based column-split model training.

4\. Column-split ensemble evaluation.

5\. Model comparison using classification metrics.

6\. SHAP-based explainability.

7\. Threshold selection using validation data.

8\. Technical safety validation.

9\. Prediction through the decision harness.

10\. Model lifecycle recommendation with human review.



\## Feature Groups



\### Customer Profile

\- Credit limit

\- Sex

\- Education

\- Marital status

\- Age



\### Repayment Status

\- Repayment status variables



\### Financial History

\- Bill amount variables

\- Previous payment amount variables



\## Evaluation Metrics



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- ROC-AUC

\- Confusion matrix



\## Key Results



The baseline XGBoost model achieved:



| Metric | Score |

|---|---:|

| Accuracy | 0.8213 |

| Precision | 0.6778 |

| Recall | 0.3665 |

| F1-score | 0.4758 |

| ROC-AUC | 0.7767 |



The column-split ensemble achieved an F1-score of 0.2184 and recall of 0.1282 at a threshold of 0.50.



Threshold analysis selected 0.25 using validation data. On the test set, the tuned decision policy achieved:



| Metric | Score |

|---|---:|

| Precision | 0.4916 |

| Recall | 0.5950 |

| F1-score | 0.5384 |

| ROC-AUC | 0.7767 |



The lower threshold improved recall and F1-score while reducing precision.



\## Explainability



SHAP was used to analyze the baseline model's feature contributions.



The most influential features by mean absolute SHAP value included:



\- PAY\_0

\- LIMIT\_BAL

\- BILL\_AMT1

\- PAY\_2

\- PAY\_AMT1



SHAP values describe model behavior and should not be interpreted as proof of causation.



\## Model Lifecycle



The lifecycle module compares the baseline decision threshold with the tuned threshold policy.



The current recommendation is:



\*\*PROMOTE FOR FURTHER VALIDATION\*\*



This is not an automatic deployment or model retirement decision. Human review and additional validation are required.



\## Project Structure



```text

Banking\_XGBoost\_Capstone/

├── data/

│   ├── raw/

│   └── processed/

├── models/

├── notebooks/

├── outputs/

│   ├── figures/

│   └── results/

├── src/

├── tests/

├── requirements.txt

├── requirements-lock.txt

└── README.md

```



\## Installation



Create and activate a virtual environment:



```bash

python -m venv venv

venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Running the Project



Run the Python scripts from the project root in the appropriate order:



1\. `python src\\preprocess.py`

2\. `python src\\eda.py`

3\. `python src\\baseline\_model.py`

4\. `python src\\column\_split\_model.py`

5\. `python src\\column\_split\_ensemble.py`

6\. `python src\\model\_comparison.py`

7\. `python src\\shap\_explainability.py`

8\. `python src\\safety\_validation.py`

9\. `python src\\threshold\_analysis.py`

10\. `python src\\decision\_harness.py`

11\. `python src\\model\_lifecycle.py`



Run automated tests:



```bash

python -m unittest discover -s tests -v

```



\## Limitations



\- This is a research prototype, not a production banking system.

\- The column-split approach uses separate feature-group models and probability averaging. It does not implement formal privacy-preserving vertical federated learning.

\- The current lifecycle evaluation compares decision policies rather than independently trained model architectures.

\- Technical safety checks do not establish fairness, regulatory compliance, or complete model safety.

\- Model outputs require human interpretation and review.



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- XGBoost

\- SHAP

\- Matplotlib

\- Seaborn



