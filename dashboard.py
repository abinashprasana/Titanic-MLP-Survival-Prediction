"""
Titanic Survival Prediction - Dashboard
----------------------------------------
This dashboard shows the results from our MLP model in a nice visual format.
It runs the same code as main.py but displays everything in a GUI window.

Just run: python dashboard.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, font
import warnings
warnings.filterwarnings('ignore')

# sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# tensorflow/keras
import tensorflow as tf
from tensorflow import keras

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


# ===========================================
# Configuration (same as main.py)
# ===========================================
DATA_FILE = "Titanic-Dataset.csv"
SEED = 42
EPOCHS = 30
BATCH_SIZE = 16
TEST_SPLIT = 0.2
VAL_SPLIT = 0.2


# ===========================================
# Data Processing Functions
# ===========================================

def load_data():
    """Load dataset"""
    return pd.read_csv(DATA_FILE)


def preprocess(df):
    """Clean the data - same as main.py"""
    cols = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    data = df[cols].copy()

    # Fill missing values
    data["Age"] = data["Age"].fillna(data["Age"].median())
    data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

    # Convert to numbers
    data["Sex"] = data["Sex"].map({"male": 0, "female": 1})
    data = pd.get_dummies(data, columns=["Embarked"], drop_first=True)

    return data


def balance_data(df):
    """Balance survivors and non-survivors"""
    survived = df[df["Survived"] == 1]
    not_survived = df[df["Survived"] == 0]

    n = min(len(survived), len(not_survived))

    survived_sample = survived.sample(n=n, random_state=SEED)
    not_survived_sample = not_survived.sample(n=n, random_state=SEED)

    balanced = pd.concat([survived_sample, not_survived_sample])
    balanced = balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)

    return balanced


def prepare_data(df):
    """Split and scale data"""
    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, X.columns.tolist()


def build_model(n_features):
    """Create neural network - same as main.py"""
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_model(model, X_train, y_train, callback=None):
    """Train the model"""
    history = model.fit(
        X_train, y_train,
        validation_split=VAL_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=[callback] if callback else None
    )
    return history


def evaluate(model, X_test, y_test):
    """Get predictions and metrics"""
    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'AUC-ROC': roc_auc_score(y_test, y_prob)
    }

    return y_pred, y_prob, metrics


# ===========================================
# Dashboard GUI Class
# ===========================================

class TitanicDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Titanic Survival Prediction - Dashboard")
        self.root.state('zoomed')  # Maximize window
        self.root.configure(bg='#1a1a2e')

        # Colors
        self.bg_color = '#1a1a2e'
        self.card_color = '#16213e'
        self.accent_color = '#0f3460'
        self.text_color = '#e8e8e8'
        self.highlight_color = '#4fc3f7'

        # Set up styles
        self.setup_styles()

        # Create main container with scrollbar
        self.create_scrollable_frame()

        # Show loading screen first
        self.show_loading()

        # Run the model after window loads
        self.root.after(100, self.run_analysis)

    def setup_styles(self):
        """Configure ttk styles"""
        style = ttk.Style()
        style.theme_use('clam')

        style.configure('Card.TFrame', background=self.card_color)
        style.configure('Main.TFrame', background=self.bg_color)
        style.configure('Title.TLabel', background=self.card_color, foreground=self.highlight_color,
                       font=('Segoe UI', 14, 'bold'))
        style.configure('Text.TLabel', background=self.card_color, foreground=self.text_color,
                       font=('Segoe UI', 10))
        style.configure('Metric.TLabel', background=self.card_color, foreground=self.highlight_color,
                       font=('Segoe UI', 24, 'bold'))
        style.configure('MetricName.TLabel', background=self.card_color, foreground='#888888',
                       font=('Segoe UI', 9))

    def create_scrollable_frame(self):
        """Create scrollable main frame"""
        # Canvas for scrolling
        self.canvas = tk.Canvas(self.root, bg=self.bg_color, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=self.canvas.yview)

        self.main_frame = ttk.Frame(self.canvas, style='Main.TFrame')

        self.canvas_frame = self.canvas.create_window((0, 0), window=self.main_frame, anchor="nw")

        self.canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Bind events
        self.main_frame.bind("<Configure>", self.on_frame_configure)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self.on_mousewheel)

    def on_frame_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_frame, width=event.width)

    def on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")

    def show_loading(self):
        """Show loading message"""
        self.loading_label = tk.Label(
            self.main_frame,
            text="Training Neural Network... Please wait...",
            font=('Segoe UI', 16),
            fg=self.highlight_color,
            bg=self.bg_color
        )
        self.loading_label.pack(pady=50)

        self.progress = ttk.Progressbar(self.main_frame, length=400, mode='indeterminate')
        self.progress.pack(pady=20)
        self.progress.start()

    def run_analysis(self):
        """Run the ML pipeline"""
        try:
            # Load and process data
            self.raw_data = load_data()
            self.clean_data = preprocess(self.raw_data)
            self.balanced_data = balance_data(self.clean_data)

            # Prepare features
            self.X_train, self.X_test, self.y_train, self.y_test, self.features = prepare_data(self.balanced_data)

            # Build and train model
            self.model = build_model(self.X_train.shape[1])
            self.history = train_model(self.model, self.X_train, self.y_train)

            # Evaluate
            self.y_pred, self.y_prob, self.metrics = evaluate(self.model, self.X_test, self.y_test)

            # Remove loading screen
            self.loading_label.destroy()
            self.progress.destroy()

            # Build the dashboard
            self.build_dashboard()

        except FileNotFoundError:
            self.loading_label.config(text=f"Error: Can't find '{DATA_FILE}'\nMake sure it's in the same folder!")
            self.progress.stop()
        except Exception as e:
            self.loading_label.config(text=f"Error: {str(e)}")
            self.progress.stop()

    def create_card(self, parent, title, row, col, rowspan=1, colspan=1):
        """Create a card frame"""
        card = ttk.Frame(parent, style='Card.TFrame', padding=15)
        card.grid(row=row, column=col, rowspan=rowspan, columnspan=colspan,
                 padx=10, pady=10, sticky='nsew')

        if title:
            title_label = ttk.Label(card, text=title, style='Title.TLabel')
            title_label.pack(anchor='w', pady=(0, 10))

        return card

    def build_dashboard(self):
        """Create the full dashboard"""
        # Configure grid
        self.main_frame.columnconfigure(0, weight=1)

        # ========== HEADER ==========
        header = tk.Frame(self.main_frame, bg='#0f3460', height=80)
        header.pack(fill='x', padx=10, pady=10)

        tk.Label(header, text="TITANIC SURVIVAL PREDICTION",
                font=('Segoe UI', 20, 'bold'), fg='white', bg='#0f3460').pack(pady=10)
        tk.Label(header, text="Neural Network Analysis Dashboard",
                font=('Segoe UI', 11), fg='#b8d4e8', bg='#0f3460').pack()

        # ========== METRICS ROW ==========
        self.create_metrics_section()

        # ========== WHAT IS THIS SECTION ==========
        self.create_explanation_section()

        # ========== DATA EXPLORATION ==========
        self.create_data_section()

        # ========== MODEL RESULTS ==========
        self.create_results_section()

        # ========== TRAINING HISTORY ==========
        self.create_training_section()

        # ========== FEATURE IMPORTANCE ==========
        self.create_features_section()

        # ========== FOOTER ==========
        footer = tk.Frame(self.main_frame, bg=self.bg_color)
        footer.pack(fill='x', pady=20)
        tk.Label(footer, text="Deep Learning Course Assignment | Built with Python & TensorFlow",
                font=('Segoe UI', 9), fg='#666666', bg=self.bg_color).pack()

    def create_metrics_section(self):
        """Create the metrics cards"""
        metrics_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        metrics_frame.pack(fill='x', padx=10, pady=10)

        # Configure columns
        for i in range(5):
            metrics_frame.columnconfigure(i, weight=1)

        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']

        for i, name in enumerate(metric_names):
            card = tk.Frame(metrics_frame, bg=self.card_color, padx=20, pady=15)
            card.grid(row=0, column=i, padx=5, pady=5, sticky='nsew')

            value = self.metrics[name]
            if name == 'AUC-ROC':
                value_text = f"{value:.3f}"
            else:
                value_text = f"{value*100:.1f}%"

            tk.Label(card, text=value_text, font=('Segoe UI', 22, 'bold'),
                    fg=self.highlight_color, bg=self.card_color).pack()
            tk.Label(card, text=name, font=('Segoe UI', 9),
                    fg='#888888', bg=self.card_color).pack()

    def create_explanation_section(self):
        """Explain what each metric means"""
        card = tk.Frame(self.main_frame, bg=self.card_color, padx=20, pady=15)
        card.pack(fill='x', padx=15, pady=10)

        tk.Label(card, text="What Do These Numbers Mean?",
                font=('Segoe UI', 14, 'bold'), fg=self.highlight_color, bg=self.card_color).pack(anchor='w')

        explanations = [
            ("Accuracy", "How many predictions were correct overall? Our model got it right about " +
             f"{self.metrics['Accuracy']*100:.0f}% of the time."),
            ("Precision", "When we said someone survived, how often were we right? " +
             f"{self.metrics['Precision']*100:.0f}% of our 'survived' predictions were correct."),
            ("Recall", "Of all the people who actually survived, how many did we catch? " +
             f"We found {self.metrics['Recall']*100:.0f}% of real survivors."),
            ("F1 Score", "This balances precision and recall. It's useful when you care about both."),
            ("AUC-ROC", f"How well can we tell survivors from non-survivors? {self.metrics['AUC-ROC']:.2f} " +
             "(1.0 = perfect, 0.5 = random guess)")
        ]

        for name, desc in explanations:
            frame = tk.Frame(card, bg=self.card_color)
            frame.pack(fill='x', pady=5)
            tk.Label(frame, text=f"• {name}: ", font=('Segoe UI', 10, 'bold'),
                    fg='white', bg=self.card_color).pack(side='left')
            tk.Label(frame, text=desc, font=('Segoe UI', 10),
                    fg='#cccccc', bg=self.card_color, wraplength=900, justify='left').pack(side='left')

    def create_data_section(self):
        """Data exploration charts"""
        title_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        title_frame.pack(fill='x', padx=15, pady=(20, 5))
        tk.Label(title_frame, text="Understanding the Data",
                font=('Segoe UI', 16, 'bold'), fg='white', bg=self.bg_color).pack(anchor='w')
        tk.Label(title_frame, text="Before training, let's see what patterns exist in the Titanic passenger data",
                font=('Segoe UI', 10), fg='#888888', bg=self.bg_color).pack(anchor='w')

        # Charts frame
        charts_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        charts_frame.pack(fill='x', padx=10, pady=10)

        # Create figure with 4 subplots
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.patch.set_facecolor(self.bg_color)

        # 1. Survival pie chart
        survived = self.raw_data['Survived'].sum()
        not_survived = len(self.raw_data) - survived
        axes[0].pie([not_survived, survived], labels=['Did Not Survive', 'Survived'],
                   autopct='%1.1f%%', colors=['#ef5350', '#66bb6a'],
                   textprops={'color': 'white', 'fontsize': 9})
        axes[0].set_title('Overall Survival', color='white', fontsize=11, fontweight='bold')

        # 2. Survival by class
        class_survival = self.raw_data.groupby('Pclass')['Survived'].mean() * 100
        bars = axes[1].bar(['1st Class', '2nd Class', '3rd Class'], class_survival.values,
                          color=['#ffd54f', '#90caf9', '#a5d6a7'])
        axes[1].set_ylabel('Survival Rate (%)', color='white')
        axes[1].set_title('By Ticket Class', color='white', fontsize=11, fontweight='bold')
        axes[1].set_ylim(0, 100)
        for bar, val in zip(bars, class_survival.values):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.0f}%', ha='center', color='white', fontsize=9)

        # 3. Survival by gender
        gender_survival = self.raw_data.groupby('Sex')['Survived'].mean() * 100
        bars = axes[2].bar(['Female', 'Male'], [gender_survival['female'], gender_survival['male']],
                          color=['#f48fb1', '#64b5f6'])
        axes[2].set_ylabel('Survival Rate (%)', color='white')
        axes[2].set_title('By Gender', color='white', fontsize=11, fontweight='bold')
        axes[2].set_ylim(0, 100)
        for bar, val in zip(bars, [gender_survival['female'], gender_survival['male']]):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.0f}%', ha='center', color='white', fontsize=9)

        # 4. Age distribution
        age_survived = self.raw_data[self.raw_data['Survived'] == 1]['Age'].dropna()
        age_not_survived = self.raw_data[self.raw_data['Survived'] == 0]['Age'].dropna()
        axes[3].hist(age_not_survived, bins=20, alpha=0.7, label='Did Not Survive', color='#ef5350')
        axes[3].hist(age_survived, bins=20, alpha=0.7, label='Survived', color='#66bb6a')
        axes[3].set_xlabel('Age', color='white')
        axes[3].set_ylabel('Count', color='white')
        axes[3].set_title('Age Distribution', color='white', fontsize=11, fontweight='bold')
        axes[3].legend(fontsize=8)

        # Style all axes
        for ax in axes:
            ax.set_facecolor(self.card_color)
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('#444444')

        plt.tight_layout()

        # Add to tkinter
        canvas = FigureCanvasTkAgg(fig, master=charts_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='x', padx=5)

        # Key findings
        findings_card = tk.Frame(self.main_frame, bg='#1e4a3d', padx=15, pady=10)
        findings_card.pack(fill='x', padx=15, pady=5)
        tk.Label(findings_card, text="Key Findings:", font=('Segoe UI', 11, 'bold'),
                fg='#66bb6a', bg='#1e4a3d').pack(anchor='w')
        findings = "• Women had 74% survival vs 19% for men (women and children first policy)\n"
        findings += "• 1st class passengers: 63% survival vs 24% for 3rd class\n"
        findings += "• Children had better survival rates than adults"
        tk.Label(findings_card, text=findings, font=('Segoe UI', 10),
                fg='#cccccc', bg='#1e4a3d', justify='left').pack(anchor='w')

    def create_results_section(self):
        """Confusion matrix and ROC curve"""
        title_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        title_frame.pack(fill='x', padx=15, pady=(20, 5))
        tk.Label(title_frame, text="Model Performance",
                font=('Segoe UI', 16, 'bold'), fg='white', bg=self.bg_color).pack(anchor='w')
        tk.Label(title_frame, text="How well does our neural network predict survival?",
                font=('Segoe UI', 10), fg='#888888', bg=self.bg_color).pack(anchor='w')

        results_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        results_frame.pack(fill='x', padx=10, pady=10)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.patch.set_facecolor(self.bg_color)

        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.y_pred)
        im = axes[0].imshow(cm, cmap='Blues')
        axes[0].set_xticks([0, 1])
        axes[0].set_yticks([0, 1])
        axes[0].set_xticklabels(['Predicted:\nNo', 'Predicted:\nYes'], color='white')
        axes[0].set_yticklabels(['Actual:\nNo', 'Actual:\nYes'], color='white')
        axes[0].set_title('Confusion Matrix', color='white', fontsize=12, fontweight='bold', pad=10)

        # Add text annotations
        for i in range(2):
            for j in range(2):
                axes[0].text(j, i, str(cm[i, j]), ha='center', va='center',
                           fontsize=20, fontweight='bold', color='white')

        # ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, self.y_prob)
        axes[1].plot(fpr, tpr, color=self.highlight_color, linewidth=2.5,
                    label=f'Model (AUC = {self.metrics["AUC-ROC"]:.3f})')
        axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Guess')
        axes[1].fill_between(fpr, tpr, alpha=0.2, color=self.highlight_color)
        axes[1].set_xlabel('False Positive Rate', color='white')
        axes[1].set_ylabel('True Positive Rate', color='white')
        axes[1].set_title('ROC Curve', color='white', fontsize=12, fontweight='bold')
        axes[1].legend(loc='lower right', fontsize=9)
        axes[1].set_facecolor(self.card_color)
        axes[1].tick_params(colors='white')
        axes[1].grid(True, alpha=0.2)

        for spine in axes[1].spines.values():
            spine.set_color('#444444')

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=results_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='x', padx=5)

        # Explanations
        exp_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        exp_frame.pack(fill='x', padx=15, pady=5)
        exp_frame.columnconfigure(0, weight=1)
        exp_frame.columnconfigure(1, weight=1)

        # Confusion matrix explanation
        cm_card = tk.Frame(exp_frame, bg=self.card_color, padx=15, pady=10)
        cm_card.grid(row=0, column=0, padx=5, sticky='nsew')
        tk.Label(cm_card, text="Reading the Confusion Matrix:", font=('Segoe UI', 10, 'bold'),
                fg=self.highlight_color, bg=self.card_color).pack(anchor='w')
        cm_text = f"• Top-left ({cm[0,0]}): Correctly predicted 'did not survive'\n"
        cm_text += f"• Bottom-right ({cm[1,1]}): Correctly predicted 'survived'\n"
        cm_text += f"• Top-right ({cm[0,1]}): False alarm (said survived, but didn't)\n"
        cm_text += f"• Bottom-left ({cm[1,0]}): Missed survivors"
        tk.Label(cm_card, text=cm_text, font=('Segoe UI', 9),
                fg='#cccccc', bg=self.card_color, justify='left').pack(anchor='w')

        # ROC explanation
        roc_card = tk.Frame(exp_frame, bg=self.card_color, padx=15, pady=10)
        roc_card.grid(row=0, column=1, padx=5, sticky='nsew')
        tk.Label(roc_card, text="Understanding ROC Curve:", font=('Segoe UI', 10, 'bold'),
                fg=self.highlight_color, bg=self.card_color).pack(anchor='w')
        roc_text = "• The blue curve shows model performance\n"
        roc_text += "• Closer to top-left corner = better model\n"
        roc_text += "• Gray dashed line = random guessing (AUC=0.5)\n"
        roc_text += f"• Our AUC of {self.metrics['AUC-ROC']:.2f} means we're much better than random!"
        tk.Label(roc_card, text=roc_text, font=('Segoe UI', 9),
                fg='#cccccc', bg=self.card_color, justify='left').pack(anchor='w')

    def create_training_section(self):
        """Training history plots"""
        title_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        title_frame.pack(fill='x', padx=15, pady=(20, 5))
        tk.Label(title_frame, text="Training Progress",
                font=('Segoe UI', 16, 'bold'), fg='white', bg=self.bg_color).pack(anchor='w')
        tk.Label(title_frame, text="How the model learned over 30 training rounds (epochs)",
                font=('Segoe UI', 10), fg='#888888', bg=self.bg_color).pack(anchor='w')

        train_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        train_frame.pack(fill='x', padx=10, pady=10)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor(self.bg_color)

        epochs = range(1, len(self.history.history['loss']) + 1)

        # Loss plot
        axes[0].plot(epochs, self.history.history['loss'], color=self.highlight_color,
                    linewidth=2, label='Training Loss')
        axes[0].plot(epochs, self.history.history['val_loss'], color='#ff8a65',
                    linewidth=2, label='Validation Loss')
        axes[0].set_xlabel('Epoch', color='white')
        axes[0].set_ylabel('Loss', color='white')
        axes[0].set_title('Loss Over Time', color='white', fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.2)

        # Accuracy plot
        axes[1].plot(epochs, self.history.history['accuracy'], color=self.highlight_color,
                    linewidth=2, label='Training Accuracy')
        axes[1].plot(epochs, self.history.history['val_accuracy'], color='#ff8a65',
                    linewidth=2, label='Validation Accuracy')
        axes[1].set_xlabel('Epoch', color='white')
        axes[1].set_ylabel('Accuracy', color='white')
        axes[1].set_title('Accuracy Over Time', color='white', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.2)

        for ax in axes:
            ax.set_facecolor(self.card_color)
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('#444444')

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=train_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='x', padx=5)

        # Explanation
        exp_card = tk.Frame(self.main_frame, bg='#4a3d1e', padx=15, pady=10)
        exp_card.pack(fill='x', padx=15, pady=5)
        tk.Label(exp_card, text="What am I looking at?", font=('Segoe UI', 10, 'bold'),
                fg='#ffa726', bg='#4a3d1e').pack(anchor='w')
        exp_text = "• Loss = how wrong the predictions are (lower is better)\n"
        exp_text += "• Accuracy = percentage of correct predictions (higher is better)\n"
        exp_text += "• Blue line = performance on training data\n"
        exp_text += "• Orange line = performance on validation data (unseen during training)\n"
        exp_text += "• If both lines are close, the model is learning well without overfitting"
        tk.Label(exp_card, text=exp_text, font=('Segoe UI', 9),
                fg='#cccccc', bg='#4a3d1e', justify='left').pack(anchor='w')

    def create_features_section(self):
        """Feature importance"""
        title_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        title_frame.pack(fill='x', padx=15, pady=(20, 5))
        tk.Label(title_frame, text="What Did the Model Learn?",
                font=('Segoe UI', 16, 'bold'), fg='white', bg=self.bg_color).pack(anchor='w')
        tk.Label(title_frame, text="Which features were most important for predicting survival",
                font=('Segoe UI', 10), fg='#888888', bg=self.bg_color).pack(anchor='w')

        feat_frame = tk.Frame(self.main_frame, bg=self.bg_color)
        feat_frame.pack(fill='x', padx=10, pady=10)

        # Calculate feature importance from weights
        weights = self.model.layers[0].get_weights()[0]
        importance = np.abs(weights).mean(axis=1)
        importance = importance / importance.sum() * 100

        # Sort
        sorted_idx = np.argsort(importance)
        sorted_features = [self.features[i] for i in sorted_idx]
        sorted_importance = importance[sorted_idx]

        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor(self.bg_color)

        bars = ax.barh(sorted_features, sorted_importance, color=self.highlight_color)
        ax.set_xlabel('Importance (%)', color='white')
        ax.set_title('Feature Importance', color='white', fontsize=12, fontweight='bold')
        ax.set_facecolor(self.card_color)
        ax.tick_params(colors='white')

        for bar, val in zip(bars, sorted_importance):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{val:.1f}%', va='center', color='white', fontsize=9)

        for spine in ax.spines.values():
            spine.set_color('#444444')

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=feat_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='x', padx=5)

        # Summary
        summary_card = tk.Frame(self.main_frame, bg='#1e4a3d', padx=15, pady=10)
        summary_card.pack(fill='x', padx=15, pady=(5, 20))
        tk.Label(summary_card, text="Summary", font=('Segoe UI', 12, 'bold'),
                fg='#66bb6a', bg='#1e4a3d').pack(anchor='w')
        summary = f"Our neural network achieved {self.metrics['Accuracy']*100:.1f}% accuracy on unseen test data.\n"
        summary += f"The model is {((self.metrics['AUC-ROC']-0.5)/0.5)*100:.0f}% better than random guessing.\n"
        summary += "Gender, passenger class, and fare were the most important factors - which makes sense historically!"
        tk.Label(summary_card, text=summary, font=('Segoe UI', 10),
                fg='#cccccc', bg='#1e4a3d', justify='left').pack(anchor='w')


# ===========================================
# Run the dashboard
# ===========================================

if __name__ == "__main__":
    root = tk.Tk()
    app = TitanicDashboard(root)
    root.mainloop()
