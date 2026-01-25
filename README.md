<p align="center">
  <img src="https://img.icons8.com/color/96/000000/titanic.png" alt="Titanic Icon"/>
</p>

<h1 align="center">🚢 Titanic Survival Prediction</h1>
<h3 align="center">Using Multi-Layer Perceptron Neural Network</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/scikit--learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Pandas-Latest-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge" alt="Status"/>
</p>

<p align="center">
  <b>A Deep Learning project that predicts passenger survival on the RMS Titanic disaster</b>
</p>

<p align="center">
  <a href="#-about">About</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-results">Results</a>
</p>

---

## 📖 About

On **April 15, 1912**, the RMS Titanic sank after colliding with an iceberg during her maiden voyage. Of the **2,224 passengers and crew**, only **710 survived** — making it one of the deadliest maritime disasters in history.

> 💡 **The Question:** Can we use machine learning to predict who survived based on passenger information?

This project builds a **neural network** that learns patterns from passenger data (age, gender, ticket class, etc.) to predict survival outcomes. The model discovers historical patterns like the **"women and children first"** evacuation policy.

---

## 🎯 Project Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Load and explore the Titanic dataset | ✅ Done |
| 2 | Clean and preprocess the data | ✅ Done |
| 3 | Build an MLP neural network | ✅ Done |
| 4 | Train and evaluate the model | ✅ Done |
| 5 | Visualize results in a dashboard | ✅ Done |

---

## 📁 Project Structure

```
📦 Titanic mlp survival prediction
┣━━ 📜 main.py                    → Main ML pipeline (console output)
┣━━ 📜 dashboard.py               → Visual dashboard (GUI app)
┣━━ 📊 Titanic-Dataset.csv        → Dataset (891 passengers)
┣━━ 📋 requirements.txt           → Python dependencies
┣━━ 📖 README.md                  → Documentation (you're here!)
┃
┗━━ 📂 Generated Files (after running main.py)
    ┣━━ 🖼️ confusion_matrix.png
    ┣━━ 🖼️ roc_curve.png
    ┗━━ 🖼️ training_history.png
```

---

## 🚀 Quick Start

### Prerequisites

```
✅ Python 3.8 or higher
✅ pip (Python package manager)
```

### Installation

```bash
# Step 1: Install required packages
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow

# Step 2: Run the main script
python main.py

# Step 3: Or run the visual dashboard
python dashboard.py
```

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TITANIC SURVIVAL PREDICTION                          │
│                           System Architecture                               │
└─────────────────────────────────────────────────────────────────────────────┘

     ┌──────────┐      ┌──────────────┐      ┌─────────────┐      ┌──────────┐
     │  INPUT   │ ──▶  │ PREPROCESSING │ ──▶  │   MODEL    │ ──▶  │  OUTPUT  │
     │   DATA   │      │    LAYER     │      │   LAYER    │      │  LAYER   │
     └──────────┘      └──────────────┘      └─────────────┘      └──────────┘
          │                   │                    │                   │
          ▼                   ▼                    ▼                   ▼
    ┌──────────┐      ┌──────────────┐      ┌─────────────┐      ┌──────────┐
    │ CSV File │      │ • Clean Data │      │ • Train     │      │ • Metrics│
    │ 891 rows │      │ • Encode     │      │ • Validate  │      │ • Plots  │
    │ 12 cols  │      │ • Scale      │      │ • Predict   │      │ • Report │
    └──────────┘      └──────────────┘      └─────────────┘      └──────────┘
```

### Program Flow Diagram

```
                              ┌─────────────────┐
                              │   START         │
                              └────────┬────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │  Load Dataset   │
                              │ (891 passengers)│
                              └────────┬────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │         DATA PREPROCESSING           │
                    ├──────────────────────────────────────┤
                    │  ┌─────────────────────────────────┐ │
                    │  │ 1. Handle Missing Values        │ │
                    │  │    • Age → fill with median     │ │
                    │  │    • Embarked → fill with mode  │ │
                    │  └─────────────────────────────────┘ │
                    │  ┌─────────────────────────────────┐ │
                    │  │ 2. Encode Categories            │ │
                    │  │    • Sex: male=0, female=1      │ │
                    │  │    • Embarked: one-hot encode   │ │
                    │  └─────────────────────────────────┘ │
                    │  ┌─────────────────────────────────┐ │
                    │  │ 3. Balance Dataset              │ │
                    │  │    • 342 survived               │ │
                    │  │    • 342 not survived           │ │
                    │  └─────────────────────────────────┘ │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │         FEATURE ENGINEERING          │
                    ├──────────────────────────────────────┤
                    │  • Split: 80% train / 20% test       │
                    │  • Scale: StandardScaler (μ=0, σ=1)  │
                    │  • Features: 8 input variables       │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │         NEURAL NETWORK               │
                    ├──────────────────────────────────────┤
                    │                                      │
                    │   INPUT LAYER (8 neurons)            │
                    │          │                           │
                    │          ▼                           │
                    │   HIDDEN LAYER 1 (32 neurons, ReLU)  │
                    │          │                           │
                    │          ▼                           │
                    │   HIDDEN LAYER 2 (16 neurons, ReLU)  │
                    │          │                           │
                    │          ▼                           │
                    │   OUTPUT LAYER (1 neuron, Sigmoid)   │
                    │                                      │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │            TRAINING                  │
                    ├──────────────────────────────────────┤
                    │  • Epochs: 30                        │
                    │  • Batch Size: 16                    │
                    │  • Optimizer: Adam                   │
                    │  • Loss: Binary Crossentropy         │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │           EVALUATION                 │
                    ├──────────────────────────────────────┤
                    │  📊 Accuracy    │  📊 Precision      │
                    │  📊 Recall      │  📊 F1 Score       │
                    │  📊 AUC-ROC     │  📊 Confusion Mat  │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │      END        │
                              └─────────────────┘
```

### Neural Network Architecture

```
                    ┌─────────────────────────────────────────┐
                    │       MULTI-LAYER PERCEPTRON (MLP)      │
                    └─────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────┐
    │                         INPUT LAYER                                 │
    │                        (8 Features)                                 │
    │  ┌───┐ ┌───┐ ┌───┐ ┌───┐ ┌───┐ ┌───┐ ┌───┐ ┌───┐                   │
    │  │ P │ │ S │ │ A │ │ S │ │ P │ │ F │ │ E │ │ E │                   │
    │  │ c │ │ e │ │ g │ │ i │ │ a │ │ a │ │ m │ │ m │                   │
    │  │ l │ │ x │ │ e │ │ b │ │ r │ │ r │ │ b │ │ b │                   │
    │  │ a │ │   │ │   │ │ S │ │ c │ │ e │ │ _ │ │ _ │                   │
    │  │ s │ │   │ │   │ │ p │ │ h │ │   │ │ Q │ │ S │                   │
    │  │ s │ │   │ │   │ │   │ │   │ │   │ │   │ │   │                   │
    │  └─┬─┘ └─┬─┘ └─┬─┘ └─┬─┘ └─┬─┘ └─┬─┘ └─┬─┘ └─┬─┘                   │
    └────┼─────┼─────┼─────┼─────┼─────┼─────┼─────┼──────────────────────┘
         │     │     │     │     │     │     │     │
         └─────┴─────┴─────┼─────┴─────┴─────┴─────┘
                           │
                           ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                     HIDDEN LAYER 1                                  │
    │                    (32 Neurons, ReLU)                               │
    │  ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○   │
    │                                                                     │
    │  🔹 Learns basic patterns (gender, class, age relationships)        │
    └─────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                     HIDDEN LAYER 2                                  │
    │                    (16 Neurons, ReLU)                               │
    │          ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○                            │
    │                                                                     │
    │  🔹 Combines patterns into complex features                         │
    └─────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                      OUTPUT LAYER                                   │
    │                   (1 Neuron, Sigmoid)                               │
    │                          ◉                                          │
    │                          │                                          │
    │                          ▼                                          │
    │                    P(Survived)                                      │
    │                      0 to 1                                         │
    │                                                                     │
    │  🔹 Outputs probability: >0.5 = Survived, <0.5 = Not Survived       │
    └─────────────────────────────────────────────────────────────────────┘
```

### Decision Flow

```
                         ┌─────────────────────┐
                         │  New Passenger Data │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │   Preprocess Data   │
                         │   (Scale Features)  │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │  Feed to Neural     │
                         │     Network         │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │  Get Probability    │
                         │    (0.0 - 1.0)      │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │  Probability > 0.5? │
                         └──────────┬──────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
                    ▼                               ▼
            ┌──────────────┐               ┌──────────────┐
            │     YES      │               │      NO      │
            │  ┌────────┐  │               │  ┌────────┐  │
            │  │SURVIVED│  │               │  │  DIED  │  │
            │  └────────┘  │               │  └────────┘  │
            └──────────────┘               └──────────────┘
```

---

## 📊 The Dataset

### Overview

| Property | Value |
|----------|-------|
| 📁 **Source** | [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic) |
| 📏 **Total Records** | 891 passengers |
| 📋 **Features** | 12 columns |
| ⚖️ **Target Variable** | Survived (0 = No, 1 = Yes) |

### Feature Description

| # | Feature | Type | Description | Example |
|---|---------|------|-------------|---------|
| 1 | `PassengerId` | Integer | Unique passenger ID | 1, 2, 3... |
| 2 | `Survived` | Binary | **Target variable** | 0=Died, 1=Survived |
| 3 | `Pclass` | Category | Ticket class | 1=1st, 2=2nd, 3=3rd |
| 4 | `Name` | String | Full name | "Braund, Mr. Owen" |
| 5 | `Sex` | Category | Gender | male, female |
| 6 | `Age` | Float | Age in years | 22, 38.5, 4... |
| 7 | `SibSp` | Integer | Siblings/Spouses aboard | 0, 1, 2... |
| 8 | `Parch` | Integer | Parents/Children aboard | 0, 1, 2... |
| 9 | `Ticket` | String | Ticket number | "A/5 21171" |
| 10 | `Fare` | Float | Ticket price | 7.25, 71.28... |
| 11 | `Cabin` | String | Cabin number | "C85", NaN... |
| 12 | `Embarked` | Category | Port of boarding | C, Q, S |

### Embarkation Ports 🌍

```
                        ATLANTIC OCEAN

    🇮🇪 Queenstown (Q)          🇬🇧 Southampton (S)
         Ireland                      England
           │                            │
           │         ┌──────────────────┤
           │         │                  │
           └─────────┼──────────────────┘
                     │
                     │   🚢 TITANIC
                     │
                     ▼
              🇫🇷 Cherbourg (C)
                   France
```

### Data Quality Issues ⚠️

| Issue | Count | Solution |
|-------|-------|----------|
| Missing Age | 177 (19.9%) | Fill with median (28 years) |
| Missing Cabin | 687 (77.1%) | Drop column (too many missing) |
| Missing Embarked | 2 (0.2%) | Fill with mode (Southampton) |

---

## ⚙️ How It Works

### Step 1: Data Loading 📥

```python
df = pd.read_csv("Titanic-Dataset.csv")
# 891 rows × 12 columns loaded
```

### Step 2: Data Cleaning 🧹

```
Raw Data                          Clean Data
┌─────────────────────┐           ┌─────────────────────┐
│ Age: 22, NaN, 38... │    ──▶    │ Age: 22, 28, 38...  │
│ Sex: male, female   │    ──▶    │ Sex: 0, 1           │
│ Embarked: S, C, Q   │    ──▶    │ Emb_Q: 0/1, Emb_S:  │
└─────────────────────┘           └─────────────────────┘
```

### Step 3: Data Balancing ⚖️

```
Before Balancing              After Balancing
┌─────────────────┐           ┌─────────────────┐
│ Survived: 342   │           │ Survived: 342   │
│ Died: 549       │    ──▶    │ Died: 342       │
│ Total: 891      │           │ Total: 684      │
└─────────────────┘           └─────────────────┘

Why? Prevents model from just predicting "died" every time!
```

### Step 4: Feature Scaling 📏

```
Original                      Scaled (StandardScaler)
┌─────────────────┐           ┌─────────────────┐
│ Age: 0-80       │           │ Age: -2.3 to 3.1│
│ Fare: 0-512     │    ──▶    │ Fare: -0.8 to 9 │
│ Pclass: 1-3     │           │ Pclass: -1.5 to │
└─────────────────┘           └─────────────────┘

Formula: z = (x - μ) / σ
```

### Step 5: Model Training 🏋️

```
Epoch 1/30  ████░░░░░░░░░░░░░░░░  Loss: 0.68  Acc: 55%
Epoch 10/30 ████████░░░░░░░░░░░░  Loss: 0.45  Acc: 72%
Epoch 20/30 ████████████████░░░░  Loss: 0.38  Acc: 78%
Epoch 30/30 ████████████████████  Loss: 0.35  Acc: 81%
```

### Step 6: Evaluation 📈

```
┌─────────────────────────────────────────────────────┐
│                  CONFUSION MATRIX                   │
├─────────────────────────────────────────────────────┤
│                    │  Predicted NO  │ Predicted YES │
│────────────────────┼────────────────┼───────────────│
│  Actual NO         │      TN ✅     │     FP ❌     │
│  Actual YES        │      FN ❌     │     TP ✅     │
└─────────────────────────────────────────────────────┘

TN = True Negative  (Correctly predicted died)
TP = True Positive  (Correctly predicted survived)
FP = False Positive (Said survived, but died)
FN = False Negative (Said died, but survived)
```

---

## 📈 Results

### Performance Metrics

| Metric | Score | Meaning |
|--------|-------|---------|
| 🎯 **Accuracy** | ~80% | 8 out of 10 predictions correct |
| 🔍 **Precision** | ~78% | When we predict "survived", we're right 78% of time |
| 📡 **Recall** | ~82% | We find 82% of actual survivors |
| ⚖️ **F1 Score** | ~0.80 | Balanced measure of precision & recall |
| 📊 **AUC-ROC** | ~0.85 | Excellent discrimination ability |

### Key Discoveries 🔎

```
┌─────────────────────────────────────────────────────────────────┐
│                    SURVIVAL FACTORS                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  👩 GENDER           │████████████████████████░░░░│ 74% Female  │
│                      │████░░░░░░░░░░░░░░░░░░░░░░░░│ 19% Male    │
│                                                                 │
│  💎 CLASS            │████████████████░░░░░░░░░░░░│ 63% 1st     │
│                      │████████████░░░░░░░░░░░░░░░░│ 47% 2nd     │
│                      │██████░░░░░░░░░░░░░░░░░░░░░░│ 24% 3rd     │
│                                                                 │
│  👶 AGE              │ Children had higher survival rates       │
│                      │ Elderly had lower survival rates         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🖥️ The Dashboard

### What You'll See

```
┌─────────────────────────────────────────────────────────────────────────┐
│  🚢 TITANIC SURVIVAL PREDICTION                                         │
│     Neural Network Analysis Dashboard                                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐           │
│  │  80.2%  │ │  78.4%  │ │  82.1%  │ │  0.80   │ │  0.85   │           │
│  │Accuracy │ │Precision│ │ Recall  │ │F1 Score │ │ AUC-ROC │           │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘ └─────────┘           │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  📊 Data Exploration                                                    │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐   │
│  │  Survival    │ │  By Class    │ │  By Gender   │ │    Age       │   │
│  │  Pie Chart   │ │  Bar Chart   │ │  Bar Chart   │ │  Histogram   │   │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘   │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  📈 Model Performance                                                   │
│  ┌────────────────────────────┐ ┌────────────────────────────┐         │
│  │    Confusion Matrix        │ │       ROC Curve            │         │
│  │    ┌─────┬─────┐           │ │         ╭────────╮         │         │
│  │    │ TN  │ FP  │           │ │       ╭─╯        │         │         │
│  │    ├─────┼─────┤           │ │     ╭─╯          │         │         │
│  │    │ FN  │ TP  │           │ │   ╭─╯     AUC    │         │         │
│  │    └─────┴─────┘           │ │ ╭─╯       0.85   │         │         │
│  └────────────────────────────┘ └────────────────────────────┘         │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  📚 Training Progress                                                   │
│  ┌────────────────────────────┐ ┌────────────────────────────┐         │
│  │ Loss ╲                     │ │ Accuracy      ╱────────    │         │
│  │       ╲____                │ │        ╱─────╱             │         │
│  │            ╲___            │ │   ╱───╱                    │         │
│  │                ────────    │ │ ╱─                         │         │
│  │  0    15    30 Epochs      │ │  0    15    30 Epochs      │         │
│  └────────────────────────────┘ └────────────────────────────┘         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Run the Dashboard

```bash
python dashboard.py
```

---

## 🔧 Configuration

```python
# ============ You can modify these ============

DATA_FILE = "Titanic-Dataset.csv"    # Dataset path
SEED = 42                            # Random seed (reproducibility)
EPOCHS = 30                          # Training iterations
BATCH_SIZE = 16                      # Samples per gradient update
TEST_SPLIT = 0.2                     # 20% for testing
VAL_SPLIT = 0.2                      # 20% for validation
```

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| ❌ `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow` |
| ❌ `FileNotFoundError` | Put CSV file in same folder as script |
| ❌ Dashboard too small | Drag to resize or maximize window |
| ❌ Training very slow | Reduce EPOCHS to 15 |

---

## 📚 What I Learned

```
✅ Data preprocessing (handling missing values, encoding)
✅ Why balancing datasets matters for classification
✅ Neural network architecture design
✅ Training with backpropagation and Adam optimizer
✅ Model evaluation (confusion matrix, ROC, multiple metrics)
✅ Building GUI applications with Tkinter
✅ Data visualization with Matplotlib
```

---

## 📖 References

- 📊 Dataset: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- 🧠 TensorFlow: [tensorflow.org](https://www.tensorflow.org/)
- 📈 scikit-learn: [scikit-learn.org](https://scikit-learn.org/)
- 📚 Keras Guide: [keras.io](https://keras.io/)

---

<p align="center">
  <img src="https://img.shields.io/badge/Made%20with-Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Made%20with-❤️-red?style=for-the-badge"/>
</p>

<p align="center">
  <b>Deep Learning Course Assignment</b><br>
  <i>"The ship may sink, but our predictions float!"</i> 🚢
</p>
