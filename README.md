# 🎓 Student Status Prediction with LightGBM

This project predicts the academic status of university students using machine learning.  
The model classifies students into three categories:

- Dropout
- Enrolled
- Graduate

The goal of this project is to analyze student-related features and predict their academic outcome using a gradient boosting model.

---

# 📊 Model Performance

The trained model achieved strong validation performance:

- **Accuracy:** ~0.83  
- **Log Loss:** ~0.43  

These results indicate good class separation and generalization ability.

---

# 🧠 Model

The project uses **LightGBM (Light Gradient Boosting Machine)**, a fast and efficient gradient boosting framework designed for high performance on structured datasets.

Advantages of LightGBM:

- Efficient handling of categorical variables
- Fast training time
- High performance on tabular data
- Low memory usage

The model was trained using **early stopping with a validation split** to reduce overfitting.

---

# 🗂 Dataset

The dataset contains multiple features describing students and their academic background.

Example features include:

- Marital status
- Application mode
- Application order
- Course
- Daytime / Evening attendance
- Previous qualification
- Previous qualification grade
- Mother's qualification
- Nationality
- Curricular units information

The dataset contains **38 input features** used to predict student status.

Target classes:

| Label | Meaning |
|------|------|
| 0 | Dropout |
| 1 | Enrolled |
| 2 | Graduate |

---

# ⚙️ Data Preparation

The target variable was converted into numerical labels.

```python
target = "Target"

y = train_df[target].map({
    "Dropout": 0,
    "Enrolled": 1,
    "Graduate": 2
})
```

Input features were prepared by removing the ID and target columns.

```python
X = train_df.drop(columns=["id", target])
X_test = test_df.drop(columns=["id"])
```

---

# 🔮 Prediction Mapping

After model prediction, labels were converted back to readable classes.

```python
inv_map = {0: "Dropout", 1: "Enrolled", 2: "Graduate"}

sub = sample_df.copy()
sub["Target"] = pd.Series(pred.argmax(axis=1)).map(inv_map).values
sub.to_csv("submission.csv", index=False)
```

---

# 📁 Project Structure

```
Student Status Prediction with LightGBM
│
├── student-status-prediction-with-lightgbm.ipynb
├── submission.csv
├── lgbm_model.txt
├── meta.json
├── app.py
```

---

# 🚀 How to Run

Clone the repository:

```bash
git clone https://github.com/yourusername/student-status-prediction-lightgbm.git
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn lightgbm
```

Run the notebook:

```bash
student-status-prediction-with-lightgbm.ipynb
```

---

# 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Kaggle
