# 🎧 Fan Sound Anomaly Detection System (Audio AI)

## 📌 Overview
This project is a **supervised audio-based anomaly detection system** designed to identify abnormal operating conditions in **industrial fans** using sound signals.

The system analyzes short audio recordings of fan operation and predicts whether the sound corresponds to:
- ✅ **Normal operation**
- ⚠️ **Anomalous / faulty operation**

The model is trained using **machine learning (Random Forest)** on extracted audio features and is suitable for **real-world deployment** in predictive maintenance and Industry 4.0 scenarios.

---

## 🎯 Problem Statement
In industrial environments, fans and motors often fail gradually.  
Early detection of abnormal sound patterns can:
- Reduce unplanned downtime
- Prevent catastrophic failures
- Enable condition-based maintenance

Traditional rule-based monitoring struggles with noisy environments.  
This project uses **audio AI** to detect subtle acoustic deviations automatically.

---

## 🧠 Solution Approach

### 🔹 Learning Type
- **Supervised Machine Learning**
- Trained using both **normal** and **anomalous** fan sounds

### 🔹 Model
- **Random Forest Classifier**
- Robust to noise
- Interpretable feature importance
- Performs well on small-to-medium industrial datasets

### 🔹 Dataset
- Based on the **DCASE 2020 Task 2 / MIMII Fan Dataset**
- Includes multiple physical fan units (fan IDs)
- Balanced training:
  - ~1500 normal samples
  - ~1475 anomalous samples

---

## 🎼 Audio Feature Engineering

Each audio file is converted into a **fixed-length feature vector** of **44 features**, suitable for classical ML models.

Extracted features include:
- **MFCCs (Mel-Frequency Cepstral Coefficients)** - 18 coefficients
  - Mean and standard deviation (36 features total)
- **Spectral Centroid** (mean and std)
- **Spectral Bandwidth** (mean and std)
- **Zero-Crossing Rate** (mean and std)
- **RMS Energy** (mean and std)

These features capture:
- Mechanical vibration characteristics
- Motor harmonics
- Bearing irregularities
- Operational instability

---

## 📊 Model Performance

| Metric | Value |
|------|------|
| ROC-AUC | **~0.93** |
| Accuracy | ~0.85 |
| Precision (Anomaly) | ~0.88 |
| Recall (Anomaly) | ~0.81 |

This performance exceeds typical unsupervised baselines and is suitable for **real-world fan monitoring systems**.

---

## 🏗️ System Architecture

Audio File
↓
Feature Extraction (MFCC + Spectral Stats)
↓
Random Forest Model
↓
Anomaly Probability Score
↓
Decision Threshold
↓
Normal / Anomaly Output


---

## 🖥️ Application Usage

The application allows users to:
- Upload a fan sound recording (WAV, mp3)
- Automatically extract audio features
- Run inference using a pre-trained model
- Receive:
  - Anomaly probability score
  - Normal / Anomaly classification

This design supports:
- Desktop applications
- Web applications
- REST APIs
- Edge deployment (e.g., Raspberry Pi)

---

## 📁 Project Structure

fan-anomaly-detection/
│
├── model/
│ ├── fan_random_forest.pkl
│ ├── fan_model_config.pkl
│
├── extract_features.py
├── predict.py
├── app.py
├── README.md


---

## ⚙️ Requirements

- Python 3.8+
- Libraries:
  - numpy
  - librosa
  - scikit-learn
  - joblib
  - matplotlib (optional)
  - streamlit / fastapi (optional for UI)

---

## 🚀 Deployment Notes

- Audio must be:
  - Mono
  - 16 kHz sample rate
  - At least 5 seconds duration
- Feature extraction **must match training exactly**
- Threshold can be tuned based on real-world normal data to reduce false alarms

---

## 🏭 Real-World Use Cases

- Industrial fan health monitoring
- HVAC system diagnostics
- Motor fault detection
- Predictive maintenance platforms
- Smart factory acoustic monitoring

---

## 🔮 Future Improvements

- XGBoost / LightGBM models
- Per-fan ID adaptive thresholds
- Temporal voting across audio windows
- Transformer-based audio models
- Real-time microphone streaming
- Cloud & edge deployment

---

## 📜 Disclaimer
This project is intended for research and industrial prototyping purposes.  
Final deployment decisions should include domain validation and safety review.

---

## 👤 Author
Built as an **Audio AI / Machine Learning project** focused on industrial anomaly detection.

