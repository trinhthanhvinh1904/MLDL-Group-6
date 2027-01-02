from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from gender_cnn import GenderAnalyzer, GenderConfiguration
EXERCISE_DIR = Path(__file__).resolve().parent
FOLD_COUNT = 5
def assign_folds(splitter, samples, target):
    folds = pd.Series(0, index=samples.index)
    for number, (_, test_index) in enumerate(splitter.split(samples, samples[target], samples["subject"])):
        folds.iloc[test_index] = number
    return folds
def main():
    _, samples = GenderAnalyzer(GenderConfiguration(image_size=32)).load_samples()
    samples["subject_index"] = samples["subject"].rank(method="dense").astype(int) - 1
    samples["subject_fold"] = assign_folds(StratifiedGroupKFold(FOLD_COUNT, shuffle=True, random_state=42), samples, "label_index")
    samples["image_fold"] = assign_folds(StratifiedKFold(FOLD_COUNT, shuffle=True, random_state=42), samples, "label_index")
    assert samples.groupby("subject")["subject_fold"].nunique().max() == 1
    assert samples.groupby("subject")["label_index"].nunique().max() == 1
    samples.to_csv(EXERCISE_DIR / "gender_splits.csv", index=False)
    print(pd.crosstab(samples["subject_fold"], samples["label"]))
    print(samples.drop_duplicates("subject").pipe(lambda people: pd.crosstab(people["subject_fold"], people["label"])))
if __name__ == "__main__":
    main()
