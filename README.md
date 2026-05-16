# 🚗 Traffic Accident Injury Prediction Using ANN

> Predicts whether a traffic crash will result in **injury or no injury** using an Artificial Neural Network (ANN).

---

## 📌 Project Overview

This project applies Artificial Neural Network concepts to a real-world traffic safety problem. Using **1,000 real crash records** from Chicago, the system predicts whether a crash will result in injury based on weather, road surface, lighting, time of day, and other contextual features.

---

## 🏫 Academic Information

| Detail | Info |
|--------|------|
| **Institution** | SZABIST — Dept. of Robotics & Artificial Intelligence |
| **Subject** | Artificial Neural Networks (ANN) Lab |
| **Instructor** | Sir Hassan Mujtaba |
| **Students** | Tanveer Abbas (23108401) · Adnan Haider (23108285) |

---

## 🎯 Problem Statement

**Binary Classification:**
- `0` → No Indication of Injury
- `1` → Injury (any severity level)

---

## 📂 Project Structure

```
traffic-accident-ANN/
│
├── traffic_accident_ANN.py       ← Full ANN pipeline (main code)
├── traffic_accidents.csv         ← Dataset (1,000 crash records)
├── requirements.txt              ← Required Python libraries
├── eda_plots.png                 ← Exploratory Data Analysis charts
├── results.png                   ← Model comparison + confusion matrix
├── activation_functions.png      ← Week 9 — Activation functions plot
├── overfitting_demo.png          ← Week 10 — Overfitting demo plot
└── README.md                     ← Project documentation
```

---

## 🧠 ANN Architecture

```
Input Layer    →  14 neurons  (one per feature)
      ↓
Hidden Layer 1 →  64 neurons  (ReLU activation)
      ↓
Hidden Layer 2 →  32 neurons  (ReLU activation)
      ↓
Hidden Layer 3 →  16 neurons  (ReLU activation)
      ↓
Output Layer   →   1 neuron   (Sigmoid → 0 or 1)
```

---

## 📚 Course Concepts Applied

| Week | Topic | Applied In |
|------|-------|-----------|
| Week 1 | Python & Jupyter | Library imports, dataset loading |
| Week 2 | Supervised Learning | Full training pipeline |
| Week 3 | Binary Classification | Target: Injury vs No Injury |
| Week 4 | Logistic Regression | Baseline model comparison |
| Week 5 | Loss Function | Binary Cross-Entropy + loss curve |
| Week 6 | Single Layer Network | MLPClassifier (16 neurons) |
| Week 7 | Multi-Layer Network | MLPClassifier (64→32→16) |
| Week 9 | Activation Functions | ReLU, Sigmoid, Tanh, Leaky ReLU |
| Week 10 | Overfitting Techniques | L2 Regularization + Early Stopping |

---

## 📊 Results

| Model | Test Accuracy |
|-------|-------------|
| Logistic Regression (Week 4) | 73.5% |
| Single Layer ANN (Week 6) | 71.5% |
| **Multi-Layer ANN (Week 7)** | **73.5%** |

---

## 🗂️ Dataset

- **Source:** Real traffic accident records — City of Chicago
- **Records:** 1,000 crashes
- **Features:** 14 input features after preprocessing
- **Target:** most_severe_injury → Binary (0 = No Injury, 1 = Injury)

### Features Used

| Feature | Type | Description |
|---------|------|-------------|
| weather_condition | Categorical | Clear, Rain, Fog, Snow |
| lighting_condition | Categorical | Daylight, Darkness, Dawn, Dusk |
| roadway_surface_cond | Categorical | Dry, Wet, Ice, Snow |
| road_defect | Categorical | No Defects, Worn Surface, etc. |
| traffic_control_device | Categorical | Traffic Signal, Stop Sign, etc. |
| first_crash_type | Categorical | Rear End, Fixed Object, etc. |
| trafficway_type | Categorical | Highway, City, Rural |
| alignment | Categorical | Straight, Curve on Grade, etc. |
| intersection_related_i | Categorical | Yes / No |
| damage | Categorical | Under $500, $501-$1500, Over $1500 |
| num_units | Numerical | Number of vehicles involved |
| crash_hour | Numerical | Hour of day (0–23) |
| crash_day_of_week | Numerical | Day of week (1=Sun to 7=Sat) |
| crash_month | Numerical | Month (1–12) |

---

## ⚙️ Preprocessing Steps

1. ✅ Dropped 9 leakage/redundant columns
2. ✅ Replaced UNKNOWN values → filled with mode/median
3. ✅ Removed duplicate rows
4. ✅ Created binary target (Injury vs No Injury)
5. ✅ Label-encoded all categorical columns
6. ✅ Normalized with StandardScaler
7. ✅ 80% Train / 20% Test split (stratified)

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/traffic-accident-ANN.git
cd traffic-accident-ANN
```

### 2. Install libraries
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python traffic_accident_ANN.py
```

---

## 📈 Output Files Generated

| File | Description |
|------|-------------|
| `eda_plots.png` | 6 EDA charts — target, hourly, weather, road, monthly, lighting |
| `results.png` | Loss curve + model comparison + confusion matrix |
| `activation_functions.png` | ReLU, Sigmoid, Tanh, Leaky ReLU visualized |
| `overfitting_demo.png` | Underfit vs Good Fit vs Overfit bar chart |
| `traffic_ann_model.pkl` | Saved trained ANN model |
| `scaler.pkl` | Saved StandardScaler |
| `label_encoders.pkl` | Saved LabelEncoders |

---

## 🛠️ Tools & Libraries

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Programming language |
| scikit-learn | ANN model, preprocessing, metrics |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Charts and visualizations |
| Seaborn | Confusion matrix heatmap |
| Joblib | Saving and loading model files |

---

## 📸 Screenshots

### EDA Analysis
![EDA Plots](eda_plots.png)

### Training Results
![Results](results.png)

### Activation Functions (Week 9)
![Activation Functions](activation_functions.png)

### Overfitting Demo (Week 10)
![Overfitting Demo](overfitting_demo.png)

---

## 📝 License

This project is submitted as an academic assignment for the ANN Lab course at SZABIST.
