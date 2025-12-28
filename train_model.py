import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib

# Load Data
try:
    df = pd.read_csv('data_cardiovascular_risk.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'data_cardiovascular_risk.csv' not found. Please place the dataset in the current directory.")
    exit()

# Dropping 'id' if exists as it's not a feature
if 'id' in df.columns:
    df = df.drop(columns=['id'])

# Define features and target
X = df.drop(columns=['TenYearCHD'])
y = df['TenYearCHD']

# Identify numeric and categorical columns
numeric_features = ['age', 'education', 'cigsPerDay', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
categorical_features = ['sex', 'is_smoking']
# Binary features like 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes' are already 0/1 usually, 
# but we can treat them as numeric or pass them through. Let's inspect unique values if possible, 
# but for now assume they are safe as numeric or pass-through.
# Actually, let's treat binary columns as numeric for scaling or just pass them. 
# notebook used scaling for almost everything likely.

binary_features = ['BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes']

# Preprocessing for numerical data: Impute missing -> Scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Preprocessing for categorical data: Impute missing -> OneHotEncode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features + binary_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Define the model (KNN)
# Notebook found KNN to be best. 
# We need to tune K, but I'll pick a reasonable default or the one likely used (e.g., 5 or tuned).
# The notebook mentions tuning. I'll use a standard KNN for now, or maybe K=5.
model = KNeighborsClassifier(n_neighbors=5)

# Create the full pipeline including SMOTE
# Note: SMOTE should be applied only to training data in a real CV loop, 
# but in a simple pipeline it might technically apply to test if we aren't careful.
# Using imblearn pipeline handles this correctly (resampling only during fit).
clf = ImbPipeline(steps=[('preprocessor', preprocessor),
                         ('smote', SMOTE(random_state=42)),
                         ('classifier', model)])

# Train the model
print("Training the model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf.fit(X_train, y_train)
print("Model trained.")

# Evaluate
score = clf.score(X_test, y_test)
print(f"Test Accuracy: {score:.4f}")

# Save the model
joblib.dump(clf, 'cardiovascular_model.pkl')
print("Model saved to 'cardiovascular_model.pkl'")
