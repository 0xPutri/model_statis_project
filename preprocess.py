from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import joblib

def preprocess_data(data, target_col, pipeline_path, save_path):
    X = data.drop(columns=[target_col])
    y = data[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, pipeline_path)
    pd.concat([pd.DataFrame(X_scaled, columns=X.columns), y], axis=1).to_csv(save_path, index=False)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)