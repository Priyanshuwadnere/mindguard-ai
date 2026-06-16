"""Write a short text summary of the saved best model."""
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "best_model.pkl")
out_path = os.path.join(BASE_DIR, "model_summary.txt")

if os.path.exists(model_path):
    model = joblib.load(model_path)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("=== Model Summary ===\n")
        f.write(f"Model Type: {type(model).__name__}\n\n")
        f.write("=== Model Parameters ===\n")
        if hasattr(model, "get_params"):
            for key, value in model.get_params().items():
                f.write(f"{key}: {value}\n")
        else:
            f.write(str(model))
    print(f"Saved: {out_path}")
else:
    print("Run train.py first — best_model.pkl not found.")
