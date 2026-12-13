import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE

# Sabhi Algorithms Import
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 1. Data Load & Balancing
heart_data = pd.read_csv('datasets/new_heart.csv')
X = heart_data.drop('target', axis=1)
y = heart_data['target']

# SMOTE for Best Accuracy (Paper Technique)
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# 2. Split & Scaling
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
pickle.dump(scaler, open('models/heart_scaler.sav', 'wb'))

print("\n--- Training Started (Individual Outputs) ---\n")

# --- 1. Logistic Regression ---
lr = LogisticRegression()
lr.fit(X_train_scaled, y_train)
print(f"1. Logistic Regression Accuracy: {accuracy_score(y_test, lr.predict(X_test_scaled))*100:.2f}%")
pickle.dump(lr, open('models/heart_logistic.sav', 'wb'))

# --- 2. SVM ---
svm = SVC(probability=True)
svm.fit(X_train_scaled, y_train)
print(f"2. SVM Accuracy: {accuracy_score(y_test, svm.predict(X_test_scaled))*100:.2f}%")
pickle.dump(svm, open('models/heart_svm.sav', 'wb'))

# --- 3. Random Forest ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
print(f"3. Random Forest Accuracy: {accuracy_score(y_test, rf.predict(X_test_scaled))*100:.2f}%")
pickle.dump(rf, open('models/heart_rf.sav', 'wb'))

# --- 4. XGBoost (Paper Best Algo) ---
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train_scaled, y_train)
print(f"4. XGBoost Accuracy: {accuracy_score(y_test, xgb.predict(X_test_scaled))*100:.2f}%")
pickle.dump(xgb, open('models/heart_xgb.sav', 'wb'))

# --- 5. Gradient Boosting ---
gbc = GradientBoostingClassifier()
gbc.fit(X_train_scaled, y_train)
print(f"5. Gradient Boosting Accuracy: {accuracy_score(y_test, gbc.predict(X_test_scaled))*100:.2f}%")
pickle.dump(gbc, open('models/heart_gbc.sav', 'wb'))

# --- 6. AdaBoost ---
ada = AdaBoostClassifier()
ada.fit(X_train_scaled, y_train)
print(f"6. AdaBoost Accuracy: {accuracy_score(y_test, ada.predict(X_test_scaled))*100:.2f}%")
pickle.dump(ada, open('models/heart_adaboost.sav', 'wb'))

# --- 7. Deep Learning (ANN) ---
ann = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])
ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
ann.fit(X_train_scaled, y_train, epochs=100, batch_size=16, verbose=0)
_, ann_acc = ann.evaluate(X_test_scaled, y_test, verbose=0)
print(f"7. Deep Learning (ANN) Accuracy: {ann_acc*100:.2f}%")
ann.save('models/heart_dl_model.h5')

print("\n--- All 7 Models Saved Successfully in 'models' folder! ---")
