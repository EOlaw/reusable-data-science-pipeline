import pandas as pd
from pathlib import Path
from src.data_loader import DataLoader

# Create test data
df = pd.DataFrame({
    "age": [25, 30, None, 40],
    "salary": [50000, 60000, 70000, None],
    "city": ["NY", "LA", "NY", None]
})

# Save to CSV
Path("tests/data").mkdir(parents=True, exist_ok=True)
df.to_csv("tests/data/sample.csv", index=False)

# Test loader
loader = DataLoader()
loader.load_csv("tests/data/sample.csv")

print(loader.get_info())
print(loader.get_missing_summary())
print(loader.get_numeric_summary())
print(loader.get_categorical_summary())
print(loader.preview())


