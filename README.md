# Weather Condition Classification using SVM and the Open-Meteo API

An SVM classifier with an RBF kernel that labels hourly weather conditions in Delhi as **Warm** (temperature of 25°C or above) or **Cool** (below 25°C), using meteorological data fetched from the Open-Meteo API.

## Objective

Build and evaluate a non-linear SVM classification model that predicts weather class from humidity, surface pressure, and wind speed.

## Data Source

- **API:** [Open-Meteo](https://open-meteo.com/), Historical Archive API
- **Location:** Delhi, India (latitude 28.61, longitude 77.23)
- **Variables retrieved:** `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `wind_speed_10m` (hourly)
- **Date range / number of records:** `<fill in>`
- **Target variable:** `Weather_Class`, derived from temperature (Warm = 1 if at least 25°C, Cool = 0 otherwise)
- **Features:** relative humidity, surface pressure, wind speed

## Methodology

### 1. Data Collection and Understanding
Fetched historical hourly observations from the API with `requests` and defined the target `Weather_Class` from temperature.

### 2. Preprocessing
- Dropped the non-predictive `time` column.
- Encoded the target (Warm = 1, Cool = 0).
- Split into 80% training and 20% testing sets using stratified sampling.
- Standardized features with `StandardScaler`, because the RBF kernel is distance-based and sensitive to feature scale.

### 3. Model Development
Trained an `SVC` with an RBF kernel on the standardized training features.

### 4. Evaluation
Accuracy, precision, recall, F1-score, and a confusion matrix heatmap.

## Results

| Metric | Score |
|---|---|
| Accuracy | 98.86% |
| Precision | 99.15% |
| Recall | 98.98% |
| F1-score | 0.9906 |

<!-- Add your confusion matrix: ![Confusion Matrix](./confusion_matrix.png) -->

## Key Takeaways

- The model separates warm and cool hours very well using only humidity, pressure, and wind speed.
- **Feature scaling matters for SVM.** Without standardization, features with large numeric ranges (such as pressure) would dominate the RBF kernel's distance calculation and skew the decision boundary.
- The RBF kernel lets the SVM fit a non-linear decision boundary.

## Limitations

- **Single city and period:** the model was trained on one location and time range, so it may not transfer to other climates or seasons.
- **Time-series data with a random split:** consecutive hourly readings are strongly correlated, so a random train/test split can place near-identical neighboring hours in both sets and inflate the scores. A chronological split would give a more realistic estimate.
- **Scalability:** SVM training cost grows quickly with dataset size.
- **Hyperparameters:** `C` and `gamma` were not tuned.

## Future Work

- Use a time-based train/test split and compare against the random split.
- Tune `C` and `gamma` with cross-validated grid search.
- Compare against Logistic Regression and Random Forest.
- Extend to multiple cities and seasons to test generalization.

## Tech Stack

Python, requests, pandas, NumPy, scikit-learn, Matplotlib, Seaborn

## How to Run

```bash
git clone <repository-url>
cd <repository-folder>
pip install requests pandas numpy scikit-learn matplotlib seaborn
jupyter notebook
```

The notebook fetches data live from the Open-Meteo API, so an internet connection is required.
