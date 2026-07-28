# 🌦️ Weather Prediction in Australia using Machine Learning

## 📌 Project Overview

This project predicts whether it will rain tomorrow in Australia using Machine Learning classification algorithms. The dataset is preprocessed by handling missing values, removing outliers, converting categorical features into numerical values, and selecting the most important features before training multiple machine learning models.

The project compares the performance of four different classification algorithms based on their prediction accuracy and execution time.

## 🎯 Objective

The main objective of this project is to build a machine learning model that predicts the probability of rainfall for the next day using historical weather data.

---

## 📂 Dataset

**Dataset:** Weather in Australia Dataset

The dataset contains daily weather observations from various locations across Australia.

### Features Used

* Rainfall
* Humidity3pm
* RainToday
* RainTomorrow (Target Variable)

Several unnecessary columns and columns containing a large number of missing values were removed during preprocessing.

---

## 🛠 Technologies Used

* Python 3
* NumPy
* Pandas
* SciPy
* Scikit-learn

---

## 📚 Python Libraries

```python
numpy
pandas
scipy
scikit-learn
```

Install all dependencies using:

```bash
pip install numpy pandas scipy scikit-learn
```

---

## ⚙️ Machine Learning Workflow

### 1. Data Loading

* Load the Weather Australia CSV dataset using Pandas.

### 2. Data Cleaning

* Remove unnecessary columns:

  * Date
  * Location
  * Evaporation
  * Sunshine
  * Cloud9am
  * Cloud3pm
* Remove rows containing missing values.

### 3. Outlier Removal

* Calculate Z-score for numerical features.
* Remove observations having Z-score greater than 3.

### 4. Data Transformation

* Convert:

| Original | Converted |
| -------- | --------- |
| Yes      | 1         |
| No       | 0         |

for

* RainToday
* RainTomorrow

### 5. Feature Encoding

Categorical variables are converted into numerical values using **One-Hot Encoding (pd.get_dummies())**.

### 6. Feature Scaling

Normalize all features using **MinMaxScaler**.

### 7. Feature Selection

The Chi-Square statistical test (`SelectKBest`) is used to identify the most important features.

Top selected features include:

* Humidity3pm
* Rainfall
* RainToday

### 8. Model Training

The dataset is divided into:

* 75% Training Data
* 25% Testing Data

---

## 🤖 Machine Learning Algorithms Used

### Logistic Regression

A statistical classification algorithm used for binary prediction problems.

---

### Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to improve prediction accuracy.

---

### Decision Tree Classifier

A tree-based supervised learning algorithm used for classification.

---

### Support Vector Machine (SVM)

A supervised learning algorithm that classifies data by finding the optimal separating hyperplane.

---

## 📊 Performance Evaluation

Each model is evaluated using:

* Accuracy Score
* Execution Time

The following metrics are displayed after execution:

* Logistic Regression Accuracy
* Random Forest Accuracy
* Decision Tree Accuracy
* Support Vector Machine Accuracy
* Time Taken by Each Model

---

## 📁 Project Structure

```
Weather-Prediction/
│
├── Weather-Prediction.py
├── weatherAUS.csv
├── README.md
```
## ▶️ How to Run

Clone the repository:

```bash
git clone https://github.com/your-username/Weather-Prediction.git
```

Navigate to the project folder:

```bash
cd Weather-Prediction
```

Install dependencies:

```bash
pip install -r numpy pandas scipy scikit-learn
```

Run the program:

```bash
python Weather-Prediction.py
```

---

## 📈 Sample Output

```
Size of weather data frame: (145460, 23)

Top Selected Features:
Humidity3pm
Rainfall
RainToday

Accuracy of Logistic Regression: 0.xx

Accuracy of Random Forest: 0.xx

Accuracy of Decision Tree: 0.xx

Accuracy of Support Vector Machine: 0.xx

Execution Time:
...
```

---

## 🚀 Future Improvements

* Hyperparameter tuning
* Cross-validation
* Feature engineering
* Grid Search Optimization
* XGBoost Classifier
* LightGBM Classifier
* CatBoost Classifier
* Interactive prediction dashboard using Streamlit
* Model deployment using Flask or FastAPI

---

## 💡 Key Concepts Covered

* Data Cleaning
* Missing Value Handling
* Outlier Detection
* Feature Engineering
* One-Hot Encoding
* Feature Scaling
* Feature Selection
* Classification Algorithms
* Model Evaluation
* Accuracy Measurement
⭐ If you found this project useful, consider giving it a Star on GitHub!
