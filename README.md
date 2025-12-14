# Password Strength Predictor Using Regression on Synthetic Dataset

# Project Overview
Weak passwords remain one of the leading causes of security breaches. This project proposes a **machine learning–based password strength prediction system** using **regression models** trained on a **synthetically generated dataset**.

Unlike traditional rule-based or classification approaches, this project predicts a **continuous password strength score** using regression techniques. To enhance robustness and novelty, **Caesar cipher–based data augmentation** is applied to generate a transformed test dataset and evaluate model generalization.

---

# Objectives
- To generate a synthetic password dataset using Python.
- To extract meaningful numerical features from passwords.
- To augment data using a dynamic Caesar cipher transformation.
- To predict password strength using regression models.
- To compare model performance using statistical evaluation metrics.

---

# Methodology
1. **Synthetic Dataset Generation**
   - Passwords are programmatically generated using Python.
   - Features such as length, character composition, and entropy are computed.

2. **Pre-processing & Feature Extraction**
   - Removal of irrelevant columns (username, raw password text).
   - Extraction of numeric features suitable for regression models.

3. **Data Augmentation**
   - A dynamic Caesar cipher is applied to create a transformed test dataset.

4. **Model Training**
   - Linear Regression
   - Random Forest Regression
   - Gaussian Process Regression

5. **Evaluation**
   - Mean Squared Error (MSE)
   - R² Score
   - Bucket-based accuracy (weak / medium / strong)

---

# Project Structure
Step 1:Initialization
pip install -r requirements.txt
Step 2: Generate Dataset
bash
python train_dataset.py

Step 3: Extract Features
bash
python feature_extract_code.py

Step 4: Train & Evaluate Models
bash
python regression_models.py

(Optional with plots)
bash
python regression_models_with_visuals.py

# Features Used

Password length

Uppercase count

Lowercase count

Digit count

Symbol count

Space count

Shannon entropy

# Models Used
Model	Purpose:
Linear Regression	        - Baseline regression
Random Forest Regression	- Non-linear feature interaction
Gaussian Process            - Regression Probabilistic modeling

# Key Contributions

Use of regression instead of classification for password strength.

Synthetic dataset generation avoids privacy and content issues.

Caesar cipher–based augmentation for robustness testing.

Entropy used as a quantitative strength feature.

# Tools & Technologies

Python

Pandas

NumPy

Scikit-learn

Matplotlib

# License

This project is intended for academic and educational use.


