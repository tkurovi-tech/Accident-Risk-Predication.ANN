# ================================================================
#   TRAFFIC ACCIDENT INJURY PREDICTION
#   Using Artificial Neural Network (ANN)
#
#   Concepts Used (Week 1 - Week 10):
#   Week 1  - Python, Jupyter
#   Week 2  - Supervised Learning / Classification
#   Week 3  - Multiclass Classification
#   Week 4  - Logistic Regression (baseline comparison)
#   Week 5  - Loss Function (Cross Entropy)
#   Week 6  - Single Layer Feed Forward Network
#   Week 7  - Multi-Layer Feed Forward Network
#   Week 9  - Activation Functions (ReLU, Sigmoid, Softmax)
#   Week 10 - Overfitting & Underfitting Techniques
#
#   Dataset : traffic_accidents.csv (1000 records)
#   Target  : Was anyone injured? YES(1) or NO(0)
#
#   HOW TO RUN
#   ----------
#   pip install scikit-learn pandas numpy matplotlib seaborn
#   python traffic_accident_ANN.py
# ================================================================


# ================================================================
# CELL 1 - IMPORT LIBRARIES
# ================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')       # remove this line in Jupyter
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Week 2,3 - Classification tools
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder

# Week 4 - Logistic Regression (baseline)
from sklearn.linear_model import LogisticRegression

# Week 7 - Multi-Layer Feed Forward Network
from sklearn.neural_network import MLPClassifier

# Evaluation
from sklearn.metrics import (accuracy_score,
                              classification_report,
                              confusion_matrix)

np.random.seed(42)

print("=" * 55)
print("  TRAFFIC ACCIDENT INJURY PREDICTION - ANN")
print("=" * 55)
print("All libraries imported!\n")


# ================================================================
# CELL 2 - LOAD DATASET
# ================================================================

df = pd.read_csv("traffic_accidents.csv")

print(f"Dataset shape : {df.shape}")
print(f"\nFirst 3 rows:")
print(df[['weather_condition', 'lighting_condition',
          'roadway_surface_cond', 'crash_hour',
          'most_severe_injury']].head(3))


# ================================================================
# CELL 3 - PREPROCESSING
# ================================================================

print("\n" + "=" * 55)
print("  PREPROCESSING")
print("=" * 55)

# --- Step 1: Drop columns we don't need ---
# injury count columns directly tell us the answer = data leakage
# crash_date, prim_contributory_cause = not useful
DROP = ['crash_date', 'crash_type', 'prim_contributory_cause',
        'injuries_total', 'injuries_fatal',
        'injuries_incapacitating', 'injuries_non_incapacitating',
        'injuries_reported_not_evident', 'injuries_no_indication']

df.drop(columns=DROP, inplace=True)
print(f"[1] Dropped {len(DROP)} columns. Remaining: {df.shape[1]}")

# --- Step 2: Fill missing values ---
# Replace UNKNOWN text with NaN first
df.replace(['UNKNOWN', 'UNABLE TO DETERMINE', 'NOT APPLICABLE'], np.nan, inplace=True)

for col in df.columns:
    if df[col].isnull().any():
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)

print(f"[2] Missing values after fill: {df.isnull().sum().sum()}")

# --- Step 3: Remove duplicates ---
before = len(df)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"[3] Duplicates removed: {before - len(df)}")

# --- Step 4: Create SIMPLE target (Week 3 - Binary Classification) ---
# Instead of 5 classes, we simplify to:
# 0 = No Injury
# 1 = Injury (any level)
df['target'] = df['most_severe_injury'].apply(
    lambda x: 0 if x == 'NO INDICATION OF INJURY' else 1
)
df.drop(columns=['most_severe_injury'], inplace=True)

injury_count    = (df['target'] == 1).sum()
no_injury_count = (df['target'] == 0).sum()
print(f"\n[4] Target column created:")
print(f"    No Injury (0) : {no_injury_count} ({no_injury_count/len(df)*100:.1f}%)")
print(f"    Injury    (1) : {injury_count}   ({injury_count/len(df)*100:.1f}%)")

# --- Step 5: Encode categorical columns ---
# Week 2 - Label Encoding for text columns
cat_cols = df.select_dtypes(include='object').columns.tolist()
le_dict  = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

print(f"\n[5] Label-encoded {len(cat_cols)} text columns:")
for c in cat_cols:
    print(f"    {c}")

# --- Step 6: Select features and target ---
FEATURES = [c for c in df.columns if c != 'target']
X = df[FEATURES].values
y = df['target'].values

print(f"\n[6] Features : {X.shape[1]}  |  Samples: {X.shape[0]}")

# --- Step 7: Train / Test Split (Week 2) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"[7] Train: {len(X_train)}  |  Test: {len(X_test)}")

# --- Step 8: Normalize features (Week 5 - helps loss converge) ---
# StandardScaler: mean=0, std=1 for every feature
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit on train only
X_test  = scaler.transform(X_test)        # apply same scale to test

print(f"[8] Features normalized with StandardScaler")
print(f"\nPreprocessing done!\n")


# ================================================================
# CELL 4 - EXPLORATORY DATA ANALYSIS (EDA)
# ================================================================

print("=" * 55)
print("  EXPLORATORY DATA ANALYSIS")
print("=" * 55)

df_plot = pd.read_csv("traffic_accidents.csv")   # original for plotting

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Traffic Accident Dataset - EDA", fontsize=15, fontweight='bold')

# 1. Injury vs No Injury
ax = axes[0, 0]
labels  = ['No Injury', 'Injury']
values  = [no_injury_count, injury_count]
colors  = ['#2ecc71', '#e74c3c']
bars    = ax.bar(labels, values, color=colors, width=0.5, edgecolor='white')
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 5, str(val),
            ha='center', fontweight='bold')
ax.set_title('Target: Injury vs No Injury', fontweight='bold')
ax.set_ylabel('Count')
ax.grid(axis='y', alpha=0.3)

# 2. Crashes by hour
ax = axes[0, 1]
hourly = df_plot['crash_hour'].value_counts().sort_index()
ax.plot(hourly.index, hourly.values, color='steelblue',
        linewidth=2, marker='o', ms=4)
ax.fill_between(hourly.index, hourly.values, alpha=0.3, color='steelblue')
ax.set_title('Crashes by Hour of Day', fontweight='bold')
ax.set_xlabel('Hour (0 = midnight)')
ax.set_ylabel('Number of Crashes')
ax.set_xticks(range(0, 24, 2))
ax.grid(True, alpha=0.3)

# 3. Weather condition
ax = axes[0, 2]
wc = df_plot['weather_condition'].value_counts().head(6)
ax.barh(wc.index, wc.values, color='skyblue', edgecolor='white')
ax.set_title('Top Weather Conditions', fontweight='bold')
ax.set_xlabel('Count')
ax.grid(axis='x', alpha=0.3)

# 4. Road surface condition
ax = axes[1, 0]
rc = df_plot['roadway_surface_cond'].value_counts()
ax.pie(rc.values, labels=rc.index, autopct='%1.1f%%',
       colors=plt.cm.Set3.colors[:len(rc)], startangle=90)
ax.set_title('Road Surface Conditions', fontweight='bold')

# 5. Crashes by month
ax = axes[1, 1]
months = ['Jan','Feb','Mar','Apr','May','Jun',
          'Jul','Aug','Sep','Oct','Nov','Dec']
mc = df_plot['crash_month'].value_counts().sort_index()
ax.bar(range(1, 13), mc.reindex(range(1, 13), fill_value=0).values,
       color='mediumpurple', edgecolor='white')
ax.set_xticks(range(1, 13))
ax.set_xticklabels(months, rotation=30, fontsize=8)
ax.set_title('Crashes by Month', fontweight='bold')
ax.set_ylabel('Count')
ax.grid(axis='y', alpha=0.3)

# 6. Lighting condition
ax = axes[1, 2]
lc = df_plot['lighting_condition'].value_counts()
ax.bar(range(len(lc)), lc.values,
       color=plt.cm.tab10.colors[:len(lc)], edgecolor='white')
ax.set_xticks(range(len(lc)))
ax.set_xticklabels(lc.index, rotation=20, ha='right', fontsize=8)
ax.set_title('Lighting Conditions', fontweight='bold')
ax.set_ylabel('Count')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA saved → eda_plots.png\n")


# ================================================================
# CELL 5 - WEEK 4: LOGISTIC REGRESSION (Baseline Model)
# ================================================================

print("=" * 55)
print("  WEEK 4: LOGISTIC REGRESSION (Baseline)")
print("=" * 55)
print("""
  Logistic Regression uses the Sigmoid function:
  sigmoid(z) = 1 / (1 + e^(-z))

  It predicts probability of a class (0 or 1).
  We use it as a BASELINE to compare with ANN.
""")

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)

print(f"  Logistic Regression Accuracy : {lr_acc * 100:.2f}%\n")


# ================================================================
# CELL 6 - WEEK 5: LOSS FUNCTION
# ================================================================

print("=" * 55)
print("  WEEK 5: LOSS FUNCTION")
print("=" * 55)
print("""
  We use BINARY CROSS-ENTROPY loss:

    Loss = -1/N * Σ [ y*log(p) + (1-y)*log(1-p) ]

    y = actual label (0 or 1)
    p = predicted probability
    N = number of samples

  Low loss = model predictions are close to true labels.
  The ANN minimizes this loss during training (backpropagation).
""")


# ================================================================
# CELL 7 - WEEK 6: SINGLE LAYER FEED FORWARD NETWORK
# ================================================================

print("=" * 55)
print("  WEEK 6: SINGLE LAYER FEED FORWARD NETWORK")
print("=" * 55)
print("""
  Architecture:
    Input(14) → Hidden(16, ReLU) → Output(1, Sigmoid)

  This is the simplest neural network with ONE hidden layer.
""")

single_layer = MLPClassifier(
    hidden_layer_sizes = (16,),        # ONE hidden layer, 16 neurons
    activation         = 'relu',       # Week 9 - ReLU activation
    solver             = 'adam',
    max_iter           = 200,
    random_state       = 42
)

single_layer.fit(X_train, y_train)
sl_pred = single_layer.predict(X_test)
sl_acc  = accuracy_score(y_test, sl_pred)

print(f"  Single Layer Network Accuracy : {sl_acc * 100:.2f}%\n")


# ================================================================
# CELL 8 - WEEK 7+9+10: MULTI-LAYER ANN WITH ACTIVATION FUNCTIONS
#                        + OVERFITTING PREVENTION
# ================================================================

print("=" * 55)
print("  WEEK 7: MULTI-LAYER FEED FORWARD NETWORK")
print("  WEEK 9: ACTIVATION FUNCTIONS")
print("  WEEK 10: OVERFITTING PREVENTION TECHNIQUES")
print("=" * 55)
print("""
  Architecture:
    Input(14)
       ↓
    Hidden Layer 1 → 64 neurons  (ReLU)
       ↓
    Hidden Layer 2 → 32 neurons  (ReLU)
       ↓
    Hidden Layer 3 → 16 neurons  (ReLU)
       ↓
    Output Layer   →  1 neuron   (Sigmoid → 0 or 1)

  Activation Functions Used (Week 9):
    ReLU    : f(x) = max(0, x)  → hidden layers
    Sigmoid : f(x) = 1/(1+e^-x) → output layer (binary)

  Overfitting Prevention (Week 10):
    L2 Regularization : alpha = 0.01
    Early Stopping    : stops when val accuracy stops improving
    Train/Test Split  : evaluates on unseen data
""")

ann_model = MLPClassifier(
    hidden_layer_sizes  = (64, 32, 16),  # Week 7  - 3 hidden layers
    activation          = 'relu',         # Week 9  - ReLU activation
    solver              = 'adam',
    alpha               = 0.01,           # Week 10 - L2 Regularization
    learning_rate_init  = 0.001,
    max_iter            = 300,
    early_stopping      = True,           # Week 10 - Early stopping
    validation_fraction = 0.15,
    n_iter_no_change    = 15,
    random_state        = 42,
    verbose             = True
)

print("Training...\n")
ann_model.fit(X_train, y_train)

print(f"\nTraining complete!")
print(f"  Epochs run      : {ann_model.n_iter_}")
print(f"  Best val score  : {ann_model.best_validation_score_*100:.2f}%\n")


# ================================================================
# CELL 9 - EVALUATION & COMPARISON
# ================================================================

print("=" * 55)
print("  MODEL EVALUATION & COMPARISON")
print("=" * 55)

# Predictions
ann_pred    = ann_model.predict(X_test)
ann_acc     = accuracy_score(y_test, ann_pred)
train_acc   = accuracy_score(y_train, ann_model.predict(X_train))

print(f"\n  ┌─────────────────────────────────────────┐")
print(f"  │  MODEL COMPARISON                       │")
print(f"  ├─────────────────────────────────────────┤")
print(f"  │  Logistic Regression  : {lr_acc*100:.2f}%          │")
print(f"  │  Single Layer ANN     : {sl_acc*100:.2f}%          │")
print(f"  │  Multi Layer ANN      : {ann_acc*100:.2f}%          │")
print(f"  └─────────────────────────────────────────┘")

print(f"\n  Train Accuracy : {train_acc*100:.2f}%")
print(f"  Test  Accuracy : {ann_acc*100:.2f}%")

gap = train_acc - ann_acc
if   gap > 0.10: print(f"\n  ⚠  Overfitting detected  (gap = {gap*100:.1f}%)")
elif gap < 0.03: print(f"\n  ✓  Great Fit             (gap = {gap*100:.1f}%)")
else:            print(f"\n  ✓  Good Fit              (gap = {gap*100:.1f}%)")

print(f"\nClassification Report:")
print("-" * 45)
print(classification_report(y_test, ann_pred,
                             target_names=['No Injury', 'Injury']))


# ================================================================
# CELL 10 - PLOTS (Loss Curve, Accuracy, Confusion Matrix)
# ================================================================

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle('ANN Results — Traffic Accident Injury Prediction',
             fontsize=14, fontweight='bold')

# --- Loss Curve (Week 5) ---
ax = axes[0]
ax.plot(ann_model.loss_curve_,
        color='steelblue', linewidth=2, label='Train Loss')
if ann_model.validation_scores_:
    val_loss = [1 - s for s in ann_model.validation_scores_]
    ax.plot(val_loss, color='tomato', linewidth=2,
            linestyle='--', label='Val Loss')
ax.set_title('Loss Curve (Week 5)', fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# --- Model Accuracy Comparison (Week 7) ---
ax = axes[1]
models  = ['Logistic\nRegression\n(Week 4)',
           'Single Layer\nANN\n(Week 6)',
           'Multi Layer\nANN\n(Week 7)']
accs    = [lr_acc * 100, sl_acc * 100, ann_acc * 100]
colors  = ['#95a5a6', '#3498db', '#2ecc71']
bars    = ax.bar(models, accs, color=colors, width=0.5, edgecolor='white')
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3,
            f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)
ax.set_title('Model Comparison (Week 4→6→7)', fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 105)
ax.grid(axis='y', alpha=0.3)

# --- Confusion Matrix ---
ax = axes[2]
cm = confusion_matrix(y_test, ann_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Injury', 'Injury'],
            yticklabels=['No Injury', 'Injury'],
            ax=ax, linewidths=1, annot_kws={'size': 13})
ax.set_title(f'Confusion Matrix\n(Test Acc: {ann_acc*100:.1f}%)',
             fontweight='bold')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('results.png', dpi=150)
plt.show()
print("Results saved → results.png\n")


# ================================================================
# CELL 11 - WEEK 9: ACTIVATION FUNCTIONS EXPLAINED
# ================================================================

print("=" * 55)
print("  WEEK 9: ACTIVATION FUNCTIONS VISUALIZATION")
print("=" * 55)

x = np.linspace(-5, 5, 200)

# Define activation functions
relu    = np.maximum(0, x)
sigmoid = 1 / (1 + np.exp(-x))
tanh    = np.tanh(x)
leaky   = np.where(x > 0, x, 0.1 * x)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle('Activation Functions (Week 9)', fontsize=14, fontweight='bold')

for ax, (name, y_vals, color) in zip(axes, [
    ('ReLU\nf(x) = max(0,x)',         relu,    'steelblue'),
    ('Sigmoid\nf(x) = 1/(1+e^-x)',    sigmoid, 'tomato'),
    ('Tanh\nf(x) = tanh(x)',          tanh,    'seagreen'),
    ('Leaky ReLU\nf(x)=x if x>0',     leaky,   'mediumpurple'),
]):
    ax.plot(x, y_vals, color=color, linewidth=2.5)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_title(name, fontweight='bold', fontsize=10)
    ax.set_xlabel('Input (x)')
    ax.set_ylabel('Output f(x)')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-5, 5)

plt.tight_layout()
plt.savefig('activation_functions.png', dpi=150)
plt.show()
print("Activation functions saved → activation_functions.png\n")


# ================================================================
# CELL 12 - WEEK 10: OVERFITTING vs UNDERFITTING DEMO
# ================================================================

print("=" * 55)
print("  WEEK 10: OVERFITTING & UNDERFITTING DEMO")
print("=" * 55)
print("""
  We train 3 models with different complexity levels:
    Small  model → may UNDERFIT  (too simple)
    Medium model → GOOD FIT
    Large  model → may OVERFIT   (too complex)
""")

experiments = [
    ('Underfit\n(too small)',  (4,),           0.0),
    ('Good Fit\n(balanced)',   (64, 32, 16),   0.01),
    ('Overfit\n(too large)',   (512, 512, 512), 0.0),
]

train_accs, test_accs = [], []

for name, layers, alpha in experiments:
    m = MLPClassifier(hidden_layer_sizes=layers, activation='relu',
                      solver='adam', alpha=alpha,
                      max_iter=300, random_state=42)
    m.fit(X_train, y_train)
    tr = accuracy_score(y_train, m.predict(X_train)) * 100
    te = accuracy_score(y_test,  m.predict(X_test))  * 100
    train_accs.append(tr)
    test_accs.append(te)
    print(f"  {name.replace(chr(10),' '):25s}  Train={tr:.1f}%  Test={te:.1f}%  "
          f"Gap={tr-te:.1f}%")

fig, ax = plt.subplots(figsize=(9, 5))
names = ['Underfit\n(too small)', 'Good Fit\n(balanced)', 'Overfit\n(too large)']
x_pos = np.arange(len(names))
w     = 0.3
ax.bar(x_pos - w/2, train_accs, w, label='Train Acc', color='steelblue',  edgecolor='white')
ax.bar(x_pos + w/2, test_accs,  w, label='Test  Acc', color='tomato',    edgecolor='white')
for i, (tr, te) in enumerate(zip(train_accs, test_accs)):
    ax.text(i - w/2, tr + 0.3, f'{tr:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax.text(i + w/2, te + 0.3, f'{te:.1f}%', ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(names, fontsize=10)
ax.set_title('Week 10: Underfitting vs Good Fit vs Overfitting',
             fontweight='bold', fontsize=12)
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('overfitting_demo.png', dpi=150)
plt.show()
print("\nOverfitting demo saved → overfitting_demo.png\n")


# ================================================================
# CELL 13 - PREDICT ON NEW DATA
# ================================================================

print("=" * 55)
print("  PREDICT ON NEW EXAMPLES")
print("=" * 55)

def predict_injury(sample_dict):
    """
    Predict if a crash will result in injury.
    Pass a dict with the same columns as the dataset.
    """
    row = []
    for feat in FEATURES:
        val = sample_dict.get(feat, 0)
        if feat in le_dict:
            val = str(val).upper()
            cls = le_dict[feat].classes_
            val = le_dict[feat].transform([val])[0] if val in cls \
                  else le_dict[feat].transform([cls[0]])[0]
        row.append(val)

    X_new = scaler.transform([row])
    prob  = ann_model.predict_proba(X_new)[0]
    pred  = ann_model.predict(X_new)[0]

    label = "INJURY" if pred == 1 else "NO INJURY"
    emoji = "🔴" if pred == 1 else "🟢"
    return emoji, label, prob[0]*100, prob[1]*100


# Test examples
examples = [
    {
        'desc'                  : 'Clear day, dry road, traffic signal',
        'traffic_control_device': 'TRAFFIC SIGNAL',
        'weather_condition'     : 'CLEAR',
        'lighting_condition'    : 'DAYLIGHT',
        'first_crash_type'      : 'REAR END',
        'trafficway_type'       : 'FOUR WAY',
        'alignment'             : 'STRAIGHT AND LEVEL',
        'roadway_surface_cond'  : 'DRY',
        'road_defect'           : 'NO DEFECTS',
        'intersection_related_i': 'Y',
        'damage'                : '$501 - $1,500',
        'num_units'             : 2,
        'crash_hour'            : 14,
        'crash_day_of_week'     : 3,
        'crash_month'           : 6,
    },
    {
        'desc'                  : 'Rainy night, no controls, wet road',
        'traffic_control_device': 'NO CONTROLS',
        'weather_condition'     : 'RAIN',
        'lighting_condition'    : 'DARKNESS',
        'first_crash_type'      : 'FIXED OBJECT',
        'trafficway_type'       : 'NOT DIVIDED',
        'alignment'             : 'CURVE ON GRADE',
        'roadway_surface_cond'  : 'WET',
        'road_defect'           : 'WORN SURFACE',
        'intersection_related_i': 'N',
        'damage'                : 'OVER $1,500',
        'num_units'             : 1,
        'crash_hour'            : 2,
        'crash_day_of_week'     : 6,
        'crash_month'           : 1,
    },
]

for ex in examples:
    desc = ex.pop('desc')
    emoji, label, p0, p1 = predict_injury(ex)
    print(f"\n  {emoji}  {desc}")
    print(f"     Prediction     : {label}")
    print(f"     No Injury Prob : {p0:.1f}%")
    print(f"     Injury Prob    : {p1:.1f}%")


# ================================================================
# CELL 14 - FINAL SUMMARY
# ================================================================

print("\n" + "=" * 55)
print("  FINAL SUMMARY")
print("=" * 55)
print(f"""
  Dataset        : traffic_accidents.csv (1000 rows)
  Features Used  : {len(FEATURES)}
  Target         : Injury (1) vs No Injury (0)

  Concepts Applied:
    Week 2  → Supervised Learning / Classification
    Week 3  → Binary Classification (simplified target)
    Week 4  → Logistic Regression baseline
    Week 5  → Binary Cross-Entropy loss function
    Week 6  → Single Layer Network (1 hidden layer)
    Week 7  → Multi-Layer Network  (3 hidden layers)
    Week 9  → ReLU & Sigmoid activation functions
    Week 10 → L2 Regularization + Early Stopping

  Results:
    Logistic Regression : {lr_acc*100:.2f}%
    Single Layer ANN    : {sl_acc*100:.2f}%
    Multi Layer ANN     : {ann_acc*100:.2f}%   ← best

  Saved Files:
    eda_plots.png            ← data exploration
    results.png              ← model comparison + confusion matrix
    activation_functions.png ← Week 9 visualization
    overfitting_demo.png     ← Week 10 visualization
""")
print("=" * 55)
print("  DONE!")
print("=" * 55)
