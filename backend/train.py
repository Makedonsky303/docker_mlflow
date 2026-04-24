import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn
import os

df = sns.load_dataset('titanic')

features = ['age', 'class', 'alone']
target = 'survived'

X = df[features]
y = df[target]

X['alone'] = X['alone'].astype(int)

numeric_features = ['age', 'alone']
categorical_features = ['class']

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# MLflow setup
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("titanic-exp")

with mlflow.start_run():
    run_id = mlflow.active_run().info.run_id
    print(run_id)

    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds)

    # logging
    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(pipeline, "model")

    # registration
    mlflow.register_model(
        f"runs:/{mlflow.active_run().info.run_id}/model",
        "MyModel"
    )