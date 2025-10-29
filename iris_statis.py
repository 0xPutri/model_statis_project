from preprocess import preprocess_data
from sklearn.datasets import load_iris
import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

iris = load_iris()
data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['target'] = iris.target
input_example = data[0:5]

X_train, X_test, y_train, y_test = preprocess_data(data, 'target', 'data/preprocessor_pipeline.joblib', 'data/data.csv')

mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Latihan Model Statis")

with mlflow.start_run():
    mlflow.autolog()

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    rf = RandomForestClassifier()
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    mlflow.log_params(grid_search.best_params_)

    best_model.fit(X_train, y_train)
    mlflow.sklearn.log_model(best_model, artifact_path="model", input_example=input_example)

    accuracy = best_model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)

print(f"Model selesai dilatih dengan akurasi: {accuracy:.4f}")