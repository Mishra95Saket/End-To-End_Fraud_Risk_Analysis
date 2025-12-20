import pandas as pd

def load_data(path: str):
    """Load CSV data."""
    return pd.read_csv(path)
