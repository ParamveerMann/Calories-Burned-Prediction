# src/pred.py
import pickle
import pandas as pd

pipeline = pickle.load(open('models/model.pkl', 'rb'))

FEATURES = ['Gender', 'Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp']

def predict_calories(input_df: pd.DataFrame) -> float:
    input_df = input_df[FEATURES]        
    prediction = pipeline.predict(input_df)  
    return float(prediction[0])
