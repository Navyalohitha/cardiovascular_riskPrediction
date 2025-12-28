import joblib
from sklearn.pipeline import Pipeline

# Load the existing training pipeline
try:
    # We rely on the script being in the same directory as the model
    # The original model is an ImbPipeline (preprocessing + SMOTE + KNN)
    full_pipeline = joblib.load('cardiovascular_model.pkl')
    print("Original model loaded.")

    # We need to extract the 'preprocessor' and the 'classifier'
    # and skip the 'smote' step because SMOTE is only needed for training, not prediction.
    # Also, we switch to a standard sklearn Pipeline to avoid needing 'imblearn' in the browser.
    
    preprocessor = full_pipeline.named_steps['preprocessor']
    classifier = full_pipeline.named_steps['classifier']

    # Create a new, standard inference pipeline
    inference_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])

    # Save the optimized model
    joblib.dump(inference_pipeline, 'model_web.pkl')
    print("Optimized inference model saved as 'model_web.pkl'")

except FileNotFoundError:
    print("Error: Could not find 'cardiovascular_model.pkl'. Please run train_model.py first.")
except Exception as e:
    print(f"An error occurred: {e}")
