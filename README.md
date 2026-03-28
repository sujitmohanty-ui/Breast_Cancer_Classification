# 🧬 Breast Cancer Classification using Machine Learning

## 📌 Overview

This project focuses on building a **Breast Cancer Classification model** using Machine Learning techniques. The goal is to predict whether a tumor is **benign (non-cancerous)** or **malignant (cancerous)** based on various medical features.

The model is trained on a well-known dataset and demonstrates how data preprocessing, visualization, and classification algorithms work together to solve a real-world healthcare problem.

---

## 📊 Dataset

* The dataset used is the **Breast Cancer Wisconsin Dataset**.
* It contains features computed from digitized images of breast mass.
* Each instance is labeled as:

  * **0 → Malignant**
  * **1 → Benign**

### Features include:

* Radius
* Texture
* Perimeter
* Area
* Smoothness
* Compactness
* Symmetry
* Fractal dimension

---

## ⚙️ Technologies Used

* **Python**
* **Pandas** – Data manipulation
* **NumPy** – Numerical operations
* **Matplotlib / Plotly** – Data visualization
* **Scikit-learn** – Machine learning models

---

## 🔄 Workflow

### 1. Data Loading

* Dataset is loaded using `sklearn.datasets`.
* Converted into a Pandas DataFrame for easier handling.

### 2. Data Preprocessing

* Checking for missing values
* Feature scaling (if applied)
* Splitting data into:

  * Training set
  * Testing set

### 3. Exploratory Data Analysis (EDA)

* Visualizations to understand:

  * Feature distribution
  * Correlation between features
  * Class balance

### 4. Model Building

Common algorithms used:

* Logistic Regression
* Decision Tree
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)

### 5. Model Evaluation

* Accuracy score
* Confusion Matrix
* Precision, Recall, F1-score

---

## 📈 Results

* The model achieves high accuracy in classifying tumors.
* Helps in early detection of breast cancer, which is crucial in medical diagnosis.

---

## 🧪 Example Code Snippet

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
```

---

## 🚀 How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/your-username/breast-cancer-classification.git
```

2. Navigate to the project folder:

```bash
cd breast-cancer-classification
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the notebook:

```bash
jupyter notebook Breast_Cancer_Classification.ipynb
```

---

## 📌 Applications

* Early detection of breast cancer
* Medical diagnosis support systems
* Healthcare analytics

---

## ⚠️ Limitations

* Model performance depends on dataset quality
* Not a substitute for professional medical diagnosis
* Requires proper feature scaling and tuning

---

## 🔮 Future Improvements

* Use Deep Learning models (ANN, CNN)
* Hyperparameter tuning for better accuracy
* Deploy as a web application
* Use larger and more diverse datasets

---

## 📚 References

* Scikit-learn Documentation
* Breast Cancer Wisconsin Dataset
* Machine Learning Tutorials

---

## 👨‍💻 Author

**Sujit Mohanty**

---

## ⭐ Acknowledgment

If you found this project helpful, feel free to ⭐ the repository!

---
