# Titanic Survival Prediction - MLP Neural Network

![Python](https://img.shields.io/badge/Python-3.8+-3776ab?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-ff6f00?style=flat-square&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Latest-f7931e?style=flat-square&logo=scikit-learn&logoColor=white)

A deep learning project that predicts whether a Titanic passenger survived or not using a Multi-Layer Perceptron (MLP) neural network. Built for my Deep Learning course assignment.

---

## What's This Project About?

On April 15, 1912, the Titanic sank after hitting an iceberg. Out of 2224 passengers and crew, only 710 survived. This project tries to answer: **"Given information about a passenger, can we predict if they survived?"**

We use a neural network that looks at features like passenger class, gender, age, etc. to make predictions. The model learns patterns from historical data - for example, it figures out that women and children had higher survival rates (the "women and children first" policy).

---

## Project Files

```
Titanic mlp survival prediction/
|
|-- main.py                 # Console-based ML pipeline
|-- dashboard.py            # Visual dashboard (GUI application)
|-- Titanic-Dataset.csv     # The dataset (891 passengers)
|-- requirements.txt        # Python packages needed
|-- README.md               # You're reading this!
|
|-- (generated after running main.py)
|   |-- confusion_matrix.png
|   |-- roc_curve.png
|   |-- training_history.png
```

---

## Quick Start

### 1. Install Dependencies

Make sure you have Python 3.8+ installed. Then run:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### 2. Run the Program

**Option A: Console Output**
```bash
python main.py
```
This prints everything to the terminal and saves plots as PNG files.

**Option B: Visual Dashboard**
```bash
python dashboard.py
```
This opens a nice GUI window with all the charts and explanations.

---

## The Dataset

We're using the famous [Titanic dataset from Kaggle](https://www.kaggle.com/c/titanic). It has info about 891 passengers.

| Column | What it is | Example |
|--------|-----------|---------|
| PassengerId | Unique ID | 1, 2, 3... |
| Survived | Did they survive? | 0=No, 1=Yes |
| Pclass | Ticket class | 1=First, 2=Second, 3=Third |
| Name | Full name | "Braund, Mr. Owen Harris" |
| Sex | Gender | male/female |
| Age | Age in years | 22, 38, 26... |
| SibSp | Siblings/Spouse aboard | 0, 1, 2... |
| Parch | Parents/Children aboard | 0, 1, 2... |
| Ticket | Ticket number | "A/5 21171" |
| Fare | How much they paid | 7.25, 71.28... |
| Cabin | Cabin number | "C85", "B28"... |
| Embarked | Where they boarded | C=Cherbourg, Q=Queenstown, S=Southampton |

**Note:** The dataset has some missing values - 177 passengers don't have age recorded, and most cabin numbers are missing. Our preprocessing handles this.

---

## How It Works

### Step 1: Data Cleaning

Raw data isn't perfect. Here's what we fix:

- **Missing Ages**: Fill with median age (28 years) - median is better than mean when data is skewed
- **Missing Embarked**: Fill with mode (most common = Southampton)
- **Drop useless columns**: PassengerId, Name, Ticket, Cabin don't help prediction
- **Convert text to numbers**: Male=0, Female=1. Embarked gets one-hot encoded.

### Step 2: Balance the Data

Original data has 549 dead vs 342 survivors. That's unbalanced - a model could just predict "died" every time and still get 62% accuracy!

We undersample the majority class to get equal numbers (342 each). Now the model has to actually learn patterns.

### Step 3: Split & Scale

- **80% training, 20% testing** - we test on data the model never saw
- **StandardScaler** - neural networks work better when features are scaled to mean=0, std=1

### Step 4: Build the Neural Network

```
Input (8 features)
      |
      v
Dense Layer (32 neurons, ReLU activation)
      |
      v
Dense Layer (16 neurons, ReLU activation)
      |
      v
Output Layer (1 neuron, Sigmoid activation) --> probability 0 to 1
```

Why this architecture?
- **32 then 16 neurons**: Starts wider to capture patterns, then narrows down
- **ReLU activation**: Works well, avoids vanishing gradient problem
- **Sigmoid output**: Gives us a probability between 0 and 1

### Step 5: Train

- **30 epochs**: Go through the data 30 times
- **Batch size 16**: Update weights after every 16 samples
- **Adam optimizer**: Adjusts learning rate automatically
- **Binary crossentropy loss**: Standard for yes/no classification

### Step 6: Evaluate

We check multiple metrics because accuracy alone can be misleading:

| Metric | What it tells us |
|--------|-----------------|
| **Accuracy** | Overall % correct |
| **Precision** | When we say "survived", how often are we right? |
| **Recall** | Of all actual survivors, how many did we find? |
| **F1 Score** | Balance between precision and recall |
| **AUC-ROC** | How well can we separate survivors from non-survivors? |

---

## The Dashboard

The dashboard (`dashboard.py`) shows everything in a visual format:

**What you'll see:**

1. **Metrics Panel** - Big numbers showing accuracy, precision, recall, etc.

2. **Metric Explanations** - Plain English descriptions of what each number means

3. **Data Exploration Charts**:
   - Pie chart: Overall survival ratio
   - Bar chart: Survival by class (1st class had 63% survival!)
   - Bar chart: Survival by gender (women: 74%, men: 19%)
   - Histogram: Age distribution

4. **Model Results**:
   - Confusion Matrix: Shows correct vs wrong predictions
   - ROC Curve: Visual of model performance

5. **Training History**:
   - Loss over time (should go down)
   - Accuracy over time (should go up)

6. **Feature Importance**: Which inputs matter most to the model

The dashboard uses Tkinter (built into Python) and Matplotlib, so no extra web frameworks needed.

---

## Results

Typical results you should see:

| Metric | Approximate Value |
|--------|------------------|
| Accuracy | 75-85% |
| Precision | 75-85% |
| Recall | 75-85% |
| F1 Score | 0.75-0.85 |
| AUC-ROC | 0.80-0.90 |

**Key insights the model learns:**
- Gender is huge - women survived at much higher rates
- Class matters - 1st class passengers had better odds
- Fare correlates with survival (probably because higher fare = better cabin location)

---

## Configuration

You can tweak these in `main.py` or `dashboard.py`:

```python
DATA_FILE = "Titanic-Dataset.csv"  # Path to data
SEED = 42                          # Random seed (for reproducibility)
EPOCHS = 30                        # Training iterations
BATCH_SIZE = 16                    # Samples per weight update
TEST_SPLIT = 0.2                   # 20% for testing
VAL_SPLIT = 0.2                    # 20% of training for validation
```

---

## Troubleshooting

**"ModuleNotFoundError: No module named 'tensorflow'"**
```bash
pip install tensorflow
```

**"FileNotFoundError: Titanic-Dataset.csv"**
Make sure the CSV file is in the same folder as the Python scripts.

**Dashboard looks weird/small**
The dashboard tries to maximize the window. If it doesn't work on your system, you can manually resize it.

**Training is slow**
TensorFlow can be slow on some systems. Try reducing EPOCHS to 10-15 for faster results (slightly lower accuracy).

---

## What I Learned

- How to preprocess real-world data (handling missing values, encoding categories)
- Why balancing datasets matters
- How neural networks learn through backpropagation
- The difference between various evaluation metrics
- How to visualize ML results effectively

---

## References

- Dataset: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- TensorFlow docs: https://www.tensorflow.org/
- scikit-learn docs: https://scikit-learn.org/

---

## License

This is a student project for educational purposes. Feel free to use it as reference for your own learning.

---

*Built for Deep Learning Course Assignment*
