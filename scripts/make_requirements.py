"""Write requirements.txt with the EXACT versions installed in the current environment.
Run (inside the activated .venv) after everything works:  python scripts/make_requirements.py
"""
import importlib.metadata as md

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "torch", "joblib",
            "fastapi", "uvicorn", "pydantic", "httpx", "httpx2", "rank-bm25", "chromadb"]
lines = []
for p in PACKAGES:
    try:
        lines.append(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        print(f"note: {p} is not installed here, so it is not pinned")
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("requirements.txt written:\n" + "\n".join(lines))
