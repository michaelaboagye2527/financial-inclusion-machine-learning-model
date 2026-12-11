
from pathlib import Path
import mlflow

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# SQLite tracking database
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

# Configure MLflow to use SQLite
tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"

mlflow.set_tracking_uri(tracking_uri)

# Create or select experiment
mlflow.set_experiment(
    "financial-inclusion-bank-account-prediction"
)

print("MLflow tracking URI:", mlflow.get_tracking_uri())
