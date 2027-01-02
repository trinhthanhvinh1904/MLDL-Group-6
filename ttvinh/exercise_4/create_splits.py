from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from expression_cnn import Configuration, ExpressionAnalyzer, PROJECT_DIR
EXERCISE_DIR = Path(__file__).resolve().parent
FOLD_COUNT = 5
def assign_folds(splitter, samples):
    folds = pd.Series(0, index=samples.index)
    for number, (_, test_index) in enumerate(splitter.split(samples, samples["label_index"], samples["subject"])):
        folds.iloc[test_index] = number
    return folds
def main():
    _, samples = ExpressionAnalyzer(Configuration(image_size=32)).load_samples()
    samples["subject_fold"] = assign_folds(StratifiedGroupKFold(FOLD_COUNT, shuffle=True, random_state=42), samples)
    samples["image_fold"] = assign_folds(StratifiedKFold(FOLD_COUNT, shuffle=True, random_state=42), samples)
    baseline = pd.read_csv(PROJECT_DIR / "exercise_3" / "baseline_predictions.csv")
    samples["orange_fold"] = samples["name"].map(baseline.set_index("name")["fold"] - 1).fillna(-1).astype(int)
    assert samples.groupby("subject")["subject_fold"].nunique().max() == 1
    assert set(samples.loc[samples["orange_fold"] < 0, "label"]) == {"Contempt"}
    matched = samples.merge(baseline, on="name")
    assert (matched["label"] == matched["actual"]).all()
    samples.to_csv(EXERCISE_DIR / "splits.csv", index=False)
    print(len(samples), "images,", samples["subject"].nunique(), "subjects")
    print(pd.crosstab(samples["label"], samples["subject_fold"]))
    print("Contempt subjects:", samples.loc[samples["label"] == "Contempt", "subject"].nunique())
if __name__ == "__main__":
    main()
