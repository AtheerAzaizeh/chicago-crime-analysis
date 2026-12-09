# Chicago Crime Data Analysis — Arrest Prediction

Data cleaning, exploratory analysis and machine learning on the City of Chicago crime dataset, predicting whether a reported incident ended in an arrest.

## Dataset

The data comes from the [Chicago Data Portal — Crimes, 2001 to Present](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2), extracted from the Chicago Police Department's CLEAR system. The analysis used **485,853 records with 22 columns**: incident type (IUCR, primary type, description), location (block, beat, district, ward, community area, coordinates), date, and whether the incident was domestic and whether it led to an arrest.

The CSV file is not stored in this repository. Download it from the portal and save it next to the notebook as `raw_dataset.csv`.

## Pipeline

1. **Cleaning.** Found and handled missing values, removed outliers in the numeric features with the IQR method, normalized data types (text, booleans, integers, floats) and dropped duplicate rows. The dataset went from 485,853 to **417,585 rows**.
2. **Encoding.** Converted categorical features to numbers with label encoding.
3. **Exploration.** Plotted the distribution of every numeric feature, a correlation heatmap and scatter plots of the most interesting relationships.
4. **Modeling.** Split the data 80/20 (334,068 training rows, 83,517 test rows) and trained four classifiers to predict `Arrest`.
5. **Interpretation.** Ranked the features with a Random Forest feature-importance analysis.

## Results

Test-set results; precision, recall and F1 are for the "arrest" class.

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 77.3% | 62.8% | 37.6% | 47.0% |
| Naive Bayes | 79.0% | 65.8% | 45.0% | 53.4% |
| Random Forest | 85.0% | 79.8% | 59.1% | 67.9% |
| **Gradient Boosting** | **86.7%** | **91.2%** | 55.8% | **69.3%** |

**Findings**

- Non-linear models clearly beat the linear baseline. Logistic Regression missed most arrests (37.6% recall).
- Gradient Boosting was the most accurate and the most precise: when it predicts an arrest, it is right 91% of the time.
- Crime type matters most. In a Random Forest, the IUCR code alone carries about 46% of the feature importance; the six location fields follow at about 8–9% each, and district adds about 1%.
- Arrests are the minority class, so recall stays lower than precision for every model.

![Feature importance for arrest prediction (Random Forest)](images/feature_importance.png)

![Gradient Boosting confusion matrix on the test set](images/confusion_matrix_gradient_boosting.png)

The confusion matrix shows the trade-off: of 22,416 incidents that ended in an arrest, the model found 12,517, and it raised only 1,212 false alarms among 61,101 incidents without one.

## Files

| File | Contents |
| --- | --- |
| `Analysis.ipynb` | The full notebook with code, outputs and charts |
| `Analysis_Report.pdf` | Written report: dataset description, cleaning steps, analysis and models |
| `requirements.txt` | Python packages needed to run the notebook |
| `images/` | Charts exported from the notebook |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Analysis.ipynb
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter

## Author

**Atheer Azaizeh** · [github.com/AtheerAzaizeh](https://github.com/AtheerAzaizeh)
