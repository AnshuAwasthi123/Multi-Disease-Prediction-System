import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score

# Algos
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC  # Fast version of SVM
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from xgboost import XGBClassifier

# 1. Data Load & Preprocessing
df = pd.read_csv('datasets/diabetes.csv')
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])
df['smoking_history'] = le.fit_transform(df['smoking_history'])

X = df.drop('diabetes', axis=1)
y = df['diabetes']

# Data balance (Thoda sample le rahe hain taaki fast chale agar data bahut bada hai)
if len(df) > 50000:
    df = df.sample(50000, random_state=42)
    X = df.drop('diabetes', axis=1)
    y = df['diabetes']

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
pickle.dump(scaler, open('models/diabetes_scaler.sav', 'wb'))

print("\n--- Training Results (Diabetes) ---")

# --- 1. ANN (Deep Learning) --- Isse pehle rakhte hain
ann = tf.keras.models.Sequential([
    tf.keras.layers.Dense(32, activation='relu', input_shape=(X_train_s.shape[1],)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
ann.fit(X_train_s, y_train, epochs=5, batch_size=64, verbose=0) # Epochs kam kiye fast result ke liye
_, acc = ann.evaluate(X_test_s, y_test, verbose=0)
print(f"1. Deep Learning (ANN) Accuracy: {acc*100:.2f}%")
ann.save('models/diabetes_ann.h5')

# --- 2. Logistic Regression ---
lr = LogisticRegression()
lr.fit(X_train_s, y_train)
print(f"2. Logistic Regression Accuracy: {accuracy_score(y_test, lr.predict(X_test_s))*100:.2f}%")
pickle.dump(lr, open('models/diabetes_logistic.sav', 'wb'))

# --- 3. Fast SVM (LinearSVC) ---
svm = LinearSVC() 
svm.fit(X_train_s, y_train)
print(f"3. SVM (Fast) Accuracy: {accuracy_score(y_test, svm.predict(X_test_s))*100:.2f}%")
pickle.dump(svm, open('models/diabetes_svm.sav', 'wb'))

# --- 4. Random Forest ---
rf = RandomForestClassifier(n_estimators=50) # Trees kam kiye speed ke liye
rf.fit(X_train_s, y_train)
print(f"4. Random Forest Accuracy: {accuracy_score(y_test, rf.predict(X_test_s))*100:.2f}%")
pickle.dump(rf, open('models/diabetes_rf.sav', 'wb'))

# --- 5. XGBoost ---
xgb = XGBClassifier()
xgb.fit(X_train_s, y_train)
print(f"5. XGBoost Accuracy: {accuracy_score(y_test, xgb.predict(X_test_s))*100:.2f}%")
pickle.dump(xgb, open('models/diabetes_xgb.sav', 'wb'))

print("\nAll models trained and saved!")
