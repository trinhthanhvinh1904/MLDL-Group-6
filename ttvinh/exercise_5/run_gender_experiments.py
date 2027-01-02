import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from gender_cnn import GenderAnalyzer, GenderConfiguration
from run_experiments import configure_gpu, describe, train_fold
EXERCISE_DIR = Path(__file__).resolve().parent
RESULT_DIR = EXERCISE_DIR / "results"
MODEL_PATH = EXERCISE_DIR / "gender_model.keras"
SELECTED = "efficientnet_hair_large"
FOLD_COUNT = 5
EFFICIENTNET = GenderConfiguration(architecture="efficientnet", learning_rate=1e-3, weight_power=1.0, square_crop=False)
SCRATCH = GenderConfiguration(architecture="small", filters=(32, 64, 128, 256, 512), image_size=96, epochs=120, learning_rate=3e-3, weight_power=1.0, square_crop=False)
HAIR = {"square_crop": True, "crop_margin": 1.6, "upward_shift": 0.2}
CONFIGURATIONS = {
    "efficientnet": EFFICIENTNET,
    "efficientnet_square": replace(EFFICIENTNET, square_crop=True),
    "efficientnet_hair": replace(EFFICIENTNET, **HAIR),
    "efficientnet_low_rate": replace(EFFICIENTNET, learning_rate=3e-4),
    "efficientnet_unweighted": replace(EFFICIENTNET, weight_power=0.0),
    "efficientnet_long": replace(EFFICIENTNET, epochs=40),
    "efficientnet_no_augmentation": replace(EFFICIENTNET, augmentation=False),
    "efficientnet_frozen": replace(EFFICIENTNET, fine_tuning=False),
    "efficientnet_hair_low_rate": replace(EFFICIENTNET, learning_rate=3e-4, **HAIR),
    "efficientnet_hair_unweighted": replace(EFFICIENTNET, weight_power=0.0, **HAIR),
    "efficientnet_hair_large": replace(EFFICIENTNET, image_size=224, **HAIR),
    "scratch": SCRATCH,
    "scratch_square": replace(SCRATCH, square_crop=True),
    "scratch_hair": replace(SCRATCH, **HAIR),
    "scratch_low_rate": replace(SCRATCH, learning_rate=1e-3),
    "scratch_hair_low_rate": replace(SCRATCH, learning_rate=1e-3, **HAIR),
    "scratch_four_blocks": replace(SCRATCH, filters=(32, 64, 128, 256)),
    "scratch_long": replace(SCRATCH, epochs=240),
    "efficientnet_hair_large_single": replace(EFFICIENTNET, image_size=224, epochs=115, **HAIR),
    "scratch_hair_single": replace(SCRATCH, epochs=690, **HAIR),
    "levi": replace(SCRATCH, architecture="levi", image_size=224, learning_rate=1e-3, dropout=0.0, **HAIR),
}
def load(configuration):
    images, _ = GenderAnalyzer(configuration).load_samples()
    return images, pd.read_csv(EXERCISE_DIR / "gender_splits.csv")
def report(pattern):
    parts = [np.load(path) for path in sorted(RESULT_DIR.glob(pattern))]
    print(f"{pattern}: {describe(np.concatenate([part['labels'] for part in parts]), np.concatenate([part['probabilities'] for part in parts]))}", flush=True)
def select(name, seed):
    prefix = f"selection_{name}" if seed == 1 else f"selection_{name}_seed{seed}"
    analyzer = GenderAnalyzer(CONFIGURATIONS[name])
    images, samples = load(CONFIGURATIONS[name])
    labels, folds = samples["label_index"].to_numpy(), samples["subject_fold"].to_numpy()
    for test_fold in range(FOLD_COUNT):
        validation_fold = (test_fold + 1) % FOLD_COUNT
        training = (folds != test_fold) & (folds != validation_fold)
        train_fold(RESULT_DIR / f"{prefix}_fold{test_fold}.npz", analyzer, images, labels, training, folds == validation_fold, seed, validation=True)
    report(f"{prefix}_fold?.npz")
def evaluate(name, protocol, seeds):
    images, samples = load(CONFIGURATIONS[name])
    labels = samples["subject_index" if protocol == "identity" else "label_index"].to_numpy()
    folds = samples["subject_fold" if protocol == "subject" else "image_fold"].to_numpy()
    analyzer = GenderAnalyzer(CONFIGURATIONS[name], labels.max() + 1)
    for seed in seeds:
        for fold in range(FOLD_COUNT):
            train_fold(RESULT_DIR / f"test_{protocol}_{name}_seed{seed}_fold{fold}.npz", analyzer, images, labels, folds != fold, folds == fold, seed)
            if name == SELECTED and protocol == "subject" and seed == 1 and fold == 0 and analyzer.model is not None:
                analyzer.model.save(MODEL_PATH)
        report(f"test_{protocol}_{name}_seed{seed}_fold?.npz")
def evaluate_single_image(name, task):
    images, samples = load(CONFIGURATIONS[name])
    labels = samples["subject_index" if task == "identity" else "label_index"].to_numpy()
    analyzer = GenderAnalyzer(CONFIGURATIONS[name], labels.max() + 1)
    for draw in range(FOLD_COUNT):
        training = np.zeros(len(samples), dtype=bool)
        training[samples.groupby("subject").sample(1, random_state=draw).index] = True
        train_fold(RESULT_DIR / f"test_single_{task}_{name}_seed1_fold{draw}.npz", analyzer, images, labels, training, ~training, 1)
    report(f"test_single_{task}_{name}_seed1_fold?.npz")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "evaluate"])
    parser.add_argument("--configurations", nargs="+", default=list(CONFIGURATIONS))
    parser.add_argument("--protocols", nargs="+", choices=["subject", "image", "identity", "single_gender", "single_identity"], default=["subject", "image"])
    parser.add_argument("--selection-seed", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    arguments = parser.parse_args()
    configure_gpu()
    RESULT_DIR.mkdir(exist_ok=True)
    for name in arguments.configurations:
        if arguments.stage == "select":
            select(name, arguments.selection_seed)
            continue
        for protocol in arguments.protocols:
            if protocol.startswith("single_"):
                evaluate_single_image(name, protocol.removeprefix("single_"))
                continue
            evaluate(name, protocol, arguments.seeds)
if __name__ == "__main__":
    main()
