# Epileptic Seizure Prediction Assignment

This project studies how preprocessing choices, regularization, model complexity, and class imbalance handling affect seizure prediction performance.

## Files

- `seizure_assignment.py` - main Python script with detailed comments.
- `PROJECT_EXPLANATION.md` - study notes explaining the dataset, steps, models, and techniques.
- `requirements.txt` - Python packages needed to run the project.
- `data/` - created automatically when the dataset is downloaded.
- `results/` - created automatically with tables and graphs after running the script.

## How To Run

```powershell
.\.venv\Scripts\python.exe seizure_assignment.py
```

If you are not using the included local virtual environment, install dependencies first:

```powershell
python -m pip install -r requirements.txt
python seizure_assignment.py
```

## Output

The script creates:

- `results/model_results.csv`
- `results/dataset_summary.csv`
- `results/confusion_matrix_best_model.png`
- `results/learning_curve_underfit.png`
- `results/learning_curve_overfit.png`
- `results/regularization_validation_curve.png`
- `results/regularization_coefficients.png`
- `results/pr_curve_best_model.png`

