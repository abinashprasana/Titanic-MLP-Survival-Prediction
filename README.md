<p align="center">
  <img src="https://img.icons8.com/color/96/000000/titanic.png" alt="Titanic Icon"/>
</p>

<h1 align="center">🚢 Titanic Survival Prediction</h1>
<h3 align="center">Multi-Layer Perceptron Neural Network</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge"/>
</p>

<p align="center">
  <a href="#-about">About</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#%EF%B8%8F-architecture">Architecture</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-results">Results</a> •
  <a href="#%EF%B8%8F-dashboard">Dashboard</a>
</p>

---

## 📖 About

On **April 15, 1912**, the RMS Titanic sank after hitting an iceberg. Of **2,224 passengers**, only **710 survived**.

> 💡 **Can we predict who survived based on passenger data?**

This project uses a **Neural Network (MLP)** to learn survival patterns from features like age, gender, and ticket class. The model discovers historical patterns such as the **"women and children first"** policy.

---

## 📁 Project Structure

```
📦 Titanic Survival Prediction
 ┣ 📜 main.py              → ML pipeline (console output + saves plots)
 ┣ 📜 dashboard.py         → Interactive GUI dashboard
 ┣ 📊 Titanic-Dataset.csv  → Dataset (891 passengers)
 ┣ 📋 requirements.txt     → Dependencies
 ┗ 📖 README.md            → You are here
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow

# Option 1: Run console version
python main.py

# Option 2: Run visual dashboard
python dashboard.py
```

---

## 🏗️ Architecture

### System Overview

```
+----------------+      +------------------+      +----------------+      +----------------+
|     INPUT      |      |  PREPROCESSING   |      |     MODEL      |      |    OUTPUT      |
|                | ---> |                  | ---> |                | ---> |                |
|   CSV File     |      |  - Clean Data    |      |  - Train       |      |  - Metrics     |
|   891 rows     |      |  - Encode        |      |  - Validate    |      |  - Plots       |
|   12 cols      |      |  - Balance       |      |  - Predict     |      |  - Report      |
+----------------+      +------------------+      +----------------+      +----------------+
```

### Neural Network

```
+=====================================================================+
|                      MULTI-LAYER PERCEPTRON                         |
+=====================================================================+
|                                                                     |
|    +-------------------------------------------------------+        |
|    |  INPUT LAYER (8 features)                             |        |
|    |  Pclass, Sex, Age, SibSp, Parch, Fare, Embarked_Q/S   |        |
|    +----------------------------+--------------------------+        |
|                                 |                                   |
|                                 v                                   |
|    +-------------------------------------------------------+        |
|    |  HIDDEN LAYER 1 - 32 neurons (ReLU)                   |        |
|    |  o o o o o o o o o o o o o o o o o o o o o o o o o o  |        |
|    +----------------------------+--------------------------+        |
|                                 |                                   |
|                                 v                                   |
|    +-------------------------------------------------------+        |
|    |  HIDDEN LAYER 2 - 16 neurons (ReLU)                   |        |
|    |          o o o o o o o o o o o o o o o o              |        |
|    +----------------------------+--------------------------+        |
|                                 |                                   |
|                                 v                                   |
|    +-------------------------------------------------------+        |
|    |  OUTPUT LAYER - 1 neuron (Sigmoid)                    |        |
|    |                          (*)                          |        |
|    |                  Probability (0 to 1)                 |        |
|    |            > 0.5 = Survived  |  < 0.5 = Died          |        |
|    +-------------------------------------------------------+        |
|                                                                     |
+=====================================================================+
```

### Training Parameters

| Parameter | Value |
|-----------|-------|
| Epochs | 30 |
| Batch Size | 16 |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Train/Test Split | 80% / 20% |

---

## 📊 Dataset

**Source:** [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic) • **891 passengers** • **12 features**

### Features Used

| Feature | Description | Type |
|---------|-------------|------|
| `Pclass` | Ticket class (1st, 2nd, 3rd) | Categorical |
| `Sex` | Gender | Binary |
| `Age` | Age in years | Numeric |
| `SibSp` | Siblings/Spouses aboard | Numeric |
| `Parch` | Parents/Children aboard | Numeric |
| `Fare` | Ticket price | Numeric |
| `Embarked` | Port (C=Cherbourg, Q=Queenstown, S=Southampton) | Categorical |

### Data Preprocessing

| Issue | Solution |
|-------|----------|
| Missing Age (177 values) | Filled with median (28 years) |
| Missing Embarked (2 values) | Filled with mode (Southampton) |
| Imbalanced classes | Undersampled to 342 each |
| Categorical features | One-hot encoded |
| Different scales | StandardScaler normalization |

---

## 📈 Results

### Model Performance

| Metric | Score | Description |
|--------|-------|-------------|
| 🎯 **Accuracy** | 75% | Overall correct predictions |
| 🔍 **Precision** | 76% | Correct "survived" predictions |
| 📡 **Recall** | 74% | Actual survivors found |
| ⚖️ **F1 Score** | 0.75 | Balance of precision & recall |
| 📊 **AUC-ROC** | 0.82 | Discrimination ability |

From the saved run on 137 test passengers (`confusion_matrix.png` and `roc_curve.png`). A new run can differ slightly.

### Key Insights

| Factor | Survival Rate | Visualization |
|--------|---------------|---------------|
| 👩 **Female** | 74% | `████████████████████████░░░░░░░░` |
| 👨 **Male** | 19% | `████░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| 💎 **1st Class** | 63% | `████████████████████░░░░░░░░░░░░` |
| 🎫 **2nd Class** | 47% | `███████████████░░░░░░░░░░░░░░░░░` |
| 🎟️ **3rd Class** | 24% | `████████░░░░░░░░░░░░░░░░░░░░░░░░` |
| 👶 **Children** | Higher | _Prioritized in evacuation_ |

---

## 🖥️ Dashboard

Run `python dashboard.py` to launch the interactive GUI:

```
+-----------------------------------------------------------------------+
|  TITANIC SURVIVAL PREDICTION DASHBOARD                                |
+-----------------------------------------------------------------------+
|                                                                       |
|   +----------+   +----------+   +----------+   +----------+           |
|   |   75%    |   |   76%    |   |   74%    |   |   0.82   |           |
|   | Accuracy |   |Precision |   |  Recall  |   | AUC-ROC  |           |
|   +----------+   +----------+   +----------+   +----------+           |
|                                                                       |
|   [Confusion Matrix]    [ROC Curve]    [Training History]             |
|                                                                       |
|   Feature Importance  |  Data Exploration  |  Model Explanations      |
|                                                                       |
+-----------------------------------------------------------------------+
```

**Features:**
- 📊 Real-time model training with progress bar
- 📈 Interactive visualizations (Confusion Matrix, ROC Curve, Training History)
- 💡 Explanations for each metric
- 🎨 Dark theme UI
- 🎯 Feature Importance Analysis

---

## 📖 Understanding the Metrics

| Metric | What It Measures | In Simple Terms |
|--------|------------------|-----------------|
| **Accuracy** | Overall correctness | Out of 100 passengers, how many did we predict correctly? |
| **Precision** | Quality of positive predictions | When we say "survived", how often are we right? |
| **Recall** | Coverage of actual positives | Of all survivors, how many did we find? |
| **F1 Score** | Balance of Precision & Recall | A single score combining both (harmonic mean) |
| **AUC-ROC** | Model's discrimination ability | How well can the model distinguish survivors from non-survivors? |

### Confusion Matrix Explained

```
                    PREDICTED
                 |  Died  | Survived |
      -----------+--------+----------+
       Died      |   TN   |    FP    |    TN = Correctly predicted death
ACTUAL           +--------+----------+    FP = Wrongly predicted survival
       Survived  |   FN   |    TP    |    FN = Missed survivors
      -----------+--------+----------+    TP = Correctly predicted survival
```

---

## 📚 References

| Resource | Link |
|----------|------|
| 📊 Dataset | [Kaggle Titanic](https://www.kaggle.com/c/titanic) |
| 🧠 TensorFlow | [tensorflow.org](https://www.tensorflow.org/) |
| 📈 scikit-learn | [scikit-learn.org](https://scikit-learn.org/) |

---

<p align="center">
  <img src="https://img.shields.io/badge/Made%20with-Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Deep%20Learning-Course%20Project-blueviolet?style=for-the-badge"/>
</p>

<p align="center">
  <i>"The ship sank, but our predictions float!"</i> 🚢
</p>
