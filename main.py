"""
================================================================================
TITANIC SURVIVAL PREDICTION USING MULTI-LAYER PERCEPTRON (MLP)
================================================================================

Project Description:
    This program uses a simple Neural Network (Multi-Layer Perceptron) to predict
    whether a passenger survived the Titanic disaster or not.
    
    The dataset contains information about passengers like their age, gender, 
    ticket class, etc. We use these features to train our model.

Author: Student Assignment
Course: Deep Learning
Dataset: Titanic Dataset (Kaggle)

How to Run:
    1. Make sure you have the required libraries installed:
       pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
    
    2. Place the "Titanic-Dataset.csv" file in the same folder as this script
       OR update the file path in the DATA_PATH variable below.
    
    3. Run the script:
       python titanic_mlp_survival_prediction.py

================================================================================
"""

# ==============================================================================
# STEP 1: IMPORT ALL REQUIRED LIBRARIES
# ==============================================================================

# pandas - for data manipulation and analysis
import pandas as pd

# numpy - for numerical operations
import numpy as np

# matplotlib and seaborn - for creating visualizations/plots
import matplotlib.pyplot as plt
import seaborn as sns

# sklearn - machine learning utilities
from sklearn.model_selection import train_test_split  # to split data into train/test
from sklearn.preprocessing import StandardScaler       # to normalize/scale features
from sklearn.metrics import accuracy_score             # to measure accuracy
from sklearn.metrics import precision_score            # to measure precision
from sklearn.metrics import recall_score               # to measure recall
from sklearn.metrics import f1_score                   # to measure f1 score
from sklearn.metrics import roc_auc_score              # to measure AUC-ROC
from sklearn.metrics import roc_curve                  # to plot ROC curve
from sklearn.metrics import confusion_matrix           # to create confusion matrix

# tensorflow/keras - for building neural network
import tensorflow as tf
from tensorflow import keras

# ==============================================================================
# CONFIGURATION - You can modify these settings
# ==============================================================================

# Path to the dataset file - change this if your file is in a different location
DATA_PATH = "Titanic-Dataset.csv"

# Random seed for reproducibility - using same seed gives same results every time
RANDOM_SEED = 42

# Model hyperparameters
EPOCHS = 30           # number of times to go through entire training data
BATCH_SIZE = 16       # number of samples to process before updating weights
TEST_SIZE = 0.2       # 20% of data used for testing
VALIDATION_SPLIT = 0.2  # 20% of training data used for validation during training


# ==============================================================================
# STEP 2: LOAD AND EXPLORE THE DATA
# ==============================================================================

def load_and_explore_data(file_path):
    """
    Load the Titanic dataset and show basic information about it.
    
    Parameters:
        file_path: path to the CSV file
        
    Returns:
        df: pandas DataFrame containing the data
    """
    print("\n" + "="*60)
    print("LOADING AND EXPLORING DATA")
    print("="*60)
    
    # Load the CSV file into a DataFrame
    df = pd.read_csv(file_path)
    
    # Show first 5 rows of the data
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Show the shape (rows, columns)
    print(f"\nDataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Show all column names
    print(f"\nColumn Names: {df.columns.tolist()}")
    
    # Check for missing values in each column
    print("\nMissing Values in Each Column:")
    print(df.isna().sum())
    
    # Show survival statistics
    print("\nSurvival Distribution:")
    print(df["Survived"].value_counts())
    print("\nSurvival Ratio:")
    print(df["Survived"].value_counts(normalize=True))
    
    return df


# ==============================================================================
# STEP 3: PREPROCESS THE DATA (CLEANING AND PREPARATION)
# ==============================================================================

def preprocess_data(df):
    """
    Clean and prepare the data for the neural network.
    
    Steps:
    1. Select only useful columns
    2. Handle missing values
    3. Convert categorical variables to numbers
    4. Balance the dataset
    
    Parameters:
        df: raw DataFrame
        
    Returns:
        df_balanced: cleaned and balanced DataFrame
    """
    print("\n" + "="*60)
    print("PREPROCESSING DATA")
    print("="*60)
    
    # ------------------------------------
    # Step 3.1: Select useful columns only
    # ------------------------------------
    # We drop columns that don't help with prediction:
    # - PassengerId: just an ID number, no useful info
    # - Name: text data, hard to use directly
    # - Ticket: ticket numbers vary too much
    # - Cabin: too many missing values (687 out of 891)
    
    useful_columns = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    df = df[useful_columns].copy()
    
    print("\nSelected columns:", useful_columns)
    
    # ------------------------------------
    # Step 3.2: Handle missing values
    # ------------------------------------
    # Age: fill missing with median (middle value) - better than mean for skewed data
    age_median = df["Age"].median()
    df["Age"] = df["Age"].fillna(age_median)
    print(f"\nFilled missing Age values with median: {age_median}")
    
    # Embarked: fill missing with mode (most common value)
    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    print(f"Filled missing Embarked values with mode: {embarked_mode}")
    
    # Verify no missing values remain
    print("\nMissing values after filling:")
    print(df.isna().sum())
    
    # ------------------------------------
    # Step 3.3: Convert categorical variables to numbers
    # ------------------------------------
    # Neural networks need numerical input, so we convert text to numbers
    
    # Sex: male=0, female=1
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    print("\nConverted Sex: male=0, female=1")
    
    # Embarked: one-hot encoding (creates separate columns for each port)
    # drop_first=True removes one column to avoid redundancy
    # Original: C, Q, S -> After: Embarked_Q, Embarked_S (C is the baseline)
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)
    print("Applied one-hot encoding to Embarked column")
    
    print("\nData after preprocessing:")
    print(df.head())
    
    # ------------------------------------
    # Step 3.4: Balance the dataset
    # ------------------------------------
    # The original data has more non-survivors than survivors (imbalanced)
    # This can bias the model, so we balance it by undersampling
    
    # Separate survived and not survived
    df_survived = df[df["Survived"] == 1]
    df_not_survived = df[df["Survived"] == 0]
    
    print(f"\nBefore balancing:")
    print(f"  Survived: {len(df_survived)}")
    print(f"  Not Survived: {len(df_not_survived)}")
    
    # Take equal samples from both classes (undersample the larger class)
    n_samples = min(len(df_survived), len(df_not_survived))
    
    df_survived_sample = df_survived.sample(n=n_samples, random_state=RANDOM_SEED)
    df_not_survived_sample = df_not_survived.sample(n=n_samples, random_state=RANDOM_SEED)
    
    # Combine and shuffle
    df_balanced = pd.concat([df_survived_sample, df_not_survived_sample], axis=0)
    df_balanced = df_balanced.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    
    print(f"\nAfter balancing:")
    print(f"  Total samples: {len(df_balanced)}")
    print(f"  Survived: {len(df_balanced[df_balanced['Survived'] == 1])}")
    print(f"  Not Survived: {len(df_balanced[df_balanced['Survived'] == 0])}")
    
    return df_balanced


# ==============================================================================
# STEP 4: PREPARE FEATURES AND TARGET VARIABLES
# ==============================================================================

def prepare_features_and_target(df_balanced):
    """
    Split the data into features (X) and target (y), then split into train/test sets.
    Also apply feature scaling.
    
    Parameters:
        df_balanced: preprocessed DataFrame
        
    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test: prepared data for model
    """
    print("\n" + "="*60)
    print("PREPARING FEATURES AND TARGET")
    print("="*60)
    
    # ------------------------------------
    # Step 4.1: Separate features and target
    # ------------------------------------
    # X = features (input variables) - everything except Survived
    # y = target (what we want to predict) - the Survived column
    
    X = df_balanced.drop("Survived", axis=1)
    y = df_balanced["Survived"]
    
    print(f"\nFeatures (X) shape: {X.shape}")
    print(f"Target (y) shape: {y.shape}")
    print(f"\nFeature columns: {X.columns.tolist()}")
    
    # ------------------------------------
    # Step 4.2: Split into training and testing sets
    # ------------------------------------
    # 80% for training, 20% for testing
    # stratify=y ensures both sets have same proportion of survived/not survived
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y  # maintains class balance in both sets
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # ------------------------------------
    # Step 4.3: Scale the features
    # ------------------------------------
    # Neural networks work better when all features are on similar scale
    # StandardScaler transforms data to have mean=0 and standard deviation=1
    # Formula: z = (x - mean) / std
    
    scaler = StandardScaler()
    
    # fit_transform on training data: calculates mean/std AND transforms
    X_train_scaled = scaler.fit_transform(X_train)
    
    # transform on test data: uses mean/std from training (no data leakage!)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nFeature scaling completed!")
    print(f"Training features mean (should be ~0): {X_train_scaled.mean():.4f}")
    print(f"Training features std (should be ~1): {X_train_scaled.std():.4f}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test


# ==============================================================================
# STEP 5: BUILD THE NEURAL NETWORK MODEL
# ==============================================================================

def build_mlp_model(input_shape):
    """
    Create a Multi-Layer Perceptron (MLP) neural network.
    
    Architecture:
        Input Layer  -> takes in 8 features
        Hidden Layer 1 -> 32 neurons with ReLU activation
        Hidden Layer 2 -> 16 neurons with ReLU activation
        Output Layer -> 1 neuron with Sigmoid activation (for binary classification)
    
    Parameters:
        input_shape: number of input features
        
    Returns:
        model: compiled Keras model
    """
    print("\n" + "="*60)
    print("BUILDING THE NEURAL NETWORK MODEL")
    print("="*60)
    
    # Set random seed for reproducibility
    tf.random.set_seed(RANDOM_SEED)
    
    # Create sequential model (layers stacked one after another)
    model = keras.Sequential([
        # Input layer - specifies the shape of input data
        keras.layers.Input(shape=(input_shape,)),
        
        # First hidden layer - 32 neurons
        # ReLU activation: f(x) = max(0, x) - helps learn non-linear patterns
        keras.layers.Dense(32, activation="relu"),
        
        # Second hidden layer - 16 neurons
        keras.layers.Dense(16, activation="relu"),
        
        # Output layer - 1 neuron
        # Sigmoid activation: outputs probability between 0 and 1
        # Values > 0.5 = Survived, Values < 0.5 = Not Survived
        keras.layers.Dense(1, activation="sigmoid")
    ])
    
    # Compile the model - configure how it will learn
    model.compile(
        optimizer="adam",           # Adam optimizer - adaptive learning rate
        loss="binary_crossentropy", # Loss function for binary classification
        metrics=["accuracy"]        # Track accuracy during training
    )
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    return model


# ==============================================================================
# STEP 6: TRAIN THE MODEL
# ==============================================================================

def train_model(model, X_train_scaled, y_train):
    """
    Train the neural network model.
    
    Parameters:
        model: compiled Keras model
        X_train_scaled: scaled training features
        y_train: training labels
        
    Returns:
        history: training history (loss and accuracy for each epoch)
    """
    print("\n" + "="*60)
    print("TRAINING THE MODEL")
    print("="*60)
    
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Validation Split: {VALIDATION_SPLIT}")
    
    print("\nStarting training...\n")
    
    # Train the model
    # validation_split creates a validation set from training data
    # This helps us monitor if the model is overfitting
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=VALIDATION_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1  # Show progress for each epoch
    )
    
    print("\nTraining completed!")
    
    return history


# ==============================================================================
# STEP 7: EVALUATE THE MODEL
# ==============================================================================

def evaluate_model(model, X_test_scaled, y_test):
    """
    Evaluate the trained model on test data and calculate performance metrics.
    
    Metrics Calculated:
    1. Accuracy: percentage of correct predictions
    2. Precision: of all predicted survived, how many actually survived
    3. Recall: of all actual survivors, how many did we correctly predict
    4. F1 Score: harmonic mean of precision and recall
    5. AUC-ROC: area under the ROC curve (measures discrimination ability)
    
    Parameters:
        model: trained Keras model
        X_test_scaled: scaled test features
        y_test: actual test labels
        
    Returns:
        y_pred: predicted labels
        y_prob: predicted probabilities
        metrics_dict: dictionary containing all metrics
    """
    print("\n" + "="*60)
    print("EVALUATING THE MODEL")
    print("="*60)
    
    # ------------------------------------
    # Step 7.1: Make predictions
    # ------------------------------------
    # Get predicted probabilities (values between 0 and 1)
    y_prob = model.predict(X_test_scaled).ravel()  # ravel() flattens the array
    
    # Convert probabilities to class labels (0 or 1)
    # Threshold: if probability >= 0.5, predict Survived (1)
    y_pred = (y_prob >= 0.5).astype(int)
    
    # ------------------------------------
    # Step 7.2: Calculate metrics
    # ------------------------------------
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_prob)
    
    # Store in dictionary for easy access
    metrics_dict = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "AUC-ROC": auc_roc
    }
    
    # ------------------------------------
    # Step 7.3: Display results
    # ------------------------------------
    print("\n" + "="*40)
    print("MODEL PERFORMANCE METRICS")
    print("="*40)
    print(f"Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"Precision : {precision:.4f}  ({precision*100:.2f}%)")
    print(f"Recall    : {recall:.4f}  ({recall*100:.2f}%)")
    print(f"F1 Score  : {f1:.4f}")
    print(f"AUC-ROC   : {auc_roc:.4f}")
    print("="*40)
    
    # Create a nice table
    print("\nResults Table:")
    results_df = pd.DataFrame({
        "Metric": list(metrics_dict.keys()),
        "Value": [f"{v:.4f}" for v in metrics_dict.values()]
    })
    print(results_df.to_string(index=False))
    
    return y_pred, y_prob, metrics_dict


# ==============================================================================
# STEP 8: VISUALIZE RESULTS
# ==============================================================================

def plot_confusion_matrix(y_test, y_pred):
    """
    Plot the confusion matrix to see correct and incorrect predictions.
    
    The confusion matrix shows:
    - True Negatives (top-left): correctly predicted not survived
    - False Positives (top-right): predicted survived but actually didn't
    - False Negatives (bottom-left): predicted not survived but actually survived
    - True Positives (bottom-right): correctly predicted survived
    """
    print("\nPlotting Confusion Matrix...")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True,          # show numbers in cells
        fmt="d",             # format as integers
        cmap="Blues",        # color scheme
        xticklabels=["Not Survived (0)", "Survived (1)"],
        yticklabels=["Not Survived (0)", "Survived (1)"]
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("Actual Label", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)  # Save the figure
    plt.show()
    
    print("Confusion Matrix saved as 'confusion_matrix.png'")


def plot_roc_curve(y_test, y_prob, auc_roc):
    """
    Plot the ROC (Receiver Operating Characteristic) curve.
    
    The ROC curve shows the trade-off between:
    - True Positive Rate (Sensitivity/Recall): correctly identified survivors
    - False Positive Rate: non-survivors incorrectly classified as survivors
    
    A perfect model has AUC = 1.0, random guessing has AUC = 0.5
    """
    print("\nPlotting ROC Curve...")
    
    # Calculate points for ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="blue", linewidth=2, label=f"ROC Curve (AUC = {auc_roc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Guessing (AUC = 0.5)")
    plt.fill_between(fpr, tpr, alpha=0.3)  # shade the area under curve
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve", fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.show()
    
    print("ROC Curve saved as 'roc_curve.png'")


def plot_training_history(history):
    """
    Plot the training and validation loss over epochs.
    
    This helps us see:
    - If the model is learning (loss decreasing)
    - If the model is overfitting (training loss decreasing but validation loss increasing)
    """
    print("\nPlotting Training History...")
    
    plt.figure(figsize=(10, 4))
    
    # Plot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Training Loss", color="blue")
    plt.plot(history.history["val_loss"], label="Validation Loss", color="orange")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training vs Validation Loss", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="Training Accuracy", color="blue")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", color="orange")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Training vs Validation Accuracy", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()
    
    print("Training History saved as 'training_history.png'")


# ==============================================================================
# MAIN FUNCTION - RUNS THE ENTIRE PIPELINE
# ==============================================================================

def main():
    """
    Main function that runs the complete machine learning pipeline:
    1. Load and explore data
    2. Preprocess data
    3. Prepare features and target
    4. Build the model
    5. Train the model
    6. Evaluate the model
    7. Visualize results
    """
    print("\n" + "="*60)
    print("TITANIC SURVIVAL PREDICTION - MLP MODEL")
    print("="*60)
    
    # Step 1: Load and explore data
    df = load_and_explore_data(DATA_PATH)
    
    # Step 2: Preprocess the data
    df_balanced = preprocess_data(df)
    
    # Step 3: Prepare features and split data
    X_train_scaled, X_test_scaled, y_train, y_test = prepare_features_and_target(df_balanced)
    
    # Step 4: Build the neural network
    model = build_mlp_model(input_shape=X_train_scaled.shape[1])
    
    # Step 5: Train the model
    history = train_model(model, X_train_scaled, y_train)
    
    # Step 6: Evaluate on test data
    y_pred, y_prob, metrics_dict = evaluate_model(model, X_test_scaled, y_test)
    
    # Step 7: Visualize results
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob, metrics_dict["AUC-ROC"])
    plot_training_history(history)
    
    # Final summary
    print("\n" + "="*60)
    print("PROGRAM COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nSummary:")
    print(f"  - Model trained on {len(y_train)} samples")
    print(f"  - Model tested on {len(y_test)} samples")
    print(f"  - Final Test Accuracy: {metrics_dict['Accuracy']*100:.2f}%")
    print(f"  - AUC-ROC Score: {metrics_dict['AUC-ROC']:.4f}")
    print("\nGenerated Files:")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")
    print("  - training_history.png")
    print("\n" + "="*60)


# ==============================================================================
# RUN THE PROGRAM
# ==============================================================================

# This block ensures the main function only runs when script is executed directly
# It won't run if this file is imported as a module into another script
if __name__ == "__main__":
    main()