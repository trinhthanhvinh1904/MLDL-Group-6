import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, f1_score
from expression_cnn import Configuration, ExpressionAnalyzer
EXERCISE_DIR = Path(__file__).resolve().parent
RESULT_DIR = EXERCISE_DIR / "results"
MODEL_PATH = EXERCISE_DIR / "expression_model.keras"
SELECTED = "efficientnet_selected_high_rate"
FOLD_COUNT = 5
SEEDS = (1, 2, 3)
SMALL = Configuration(architecture="small", image_size=96, epochs=60, learning_rate=1e-3)
SMALL_LONG = replace(SMALL, epochs=120)
FIVE_BLOCKS = replace(SMALL_LONG, filters=(32, 64, 128, 256, 512))
EFFICIENTNET = Configuration(architecture="efficientnet", learning_rate=3e-4)
CONFIGURATIONS = {
    "small": SMALL,
    "small_unweighted": replace(SMALL, weight_power=0.0),
    "lopes": replace(SMALL_LONG, architecture="lopes", image_size=32),
    "small_momentum": replace(SMALL, normalisation_momentum=0.9),
    "small_no_normalisation": replace(SMALL, batch_normalisation=False),
    "small_flatten": replace(SMALL, flatten=True),
    "small_three_blocks": replace(SMALL, filters=(32, 64, 128)),
    "small_long": SMALL_LONG,
    "small_longest": replace(SMALL, epochs=240),
    "small_long_no_normalisation": replace(SMALL_LONG, batch_normalisation=False),
    "small_long_flatten": replace(SMALL_LONG, flatten=True),
    "small_long_three_blocks": replace(SMALL_LONG, filters=(32, 64, 128)),
    "small_long_five_blocks": FIVE_BLOCKS,
    "small_five_blocks_longest": replace(FIVE_BLOCKS, epochs=240),
    "small_five_blocks_high_rate": replace(FIVE_BLOCKS, learning_rate=3e-3),
    "small_five_blocks_longest_high_rate": replace(FIVE_BLOCKS, epochs=240, learning_rate=3e-3),
    "small_five_blocks_box_crop_full_weights": replace(FIVE_BLOCKS, square_crop=False, weight_power=1.0),
    "small_long_single_convolution": replace(SMALL_LONG, convolutions_per_block=1),
    "small_long_kernel_5": replace(SMALL_LONG, kernel_size=5),
    "small_long_narrow": replace(SMALL_LONG, filters=(16, 32, 64, 128)),
    "small_long_wide": replace(SMALL_LONG, filters=(64, 128, 256, 512)),
    "small_long_low_rate": replace(SMALL_LONG, learning_rate=3e-4),
    "small_long_high_rate": replace(SMALL_LONG, learning_rate=3e-3),
    "convnext": Configuration(architecture="convnext"),
    "efficientnet_frozen": replace(EFFICIENTNET, fine_tuning=False, learning_rate=1e-3),
    "efficientnet": EFFICIENTNET,
    "efficientnet_unweighted": replace(EFFICIENTNET, weight_power=0.0),
    "efficientnet_full_weights": replace(EFFICIENTNET, weight_power=1.0),
    "efficientnet_no_augmentation": replace(EFFICIENTNET, augmentation=False),
    "efficientnet_box_crop": replace(EFFICIENTNET, square_crop=False),
    "efficientnet_box_crop_unweighted": replace(EFFICIENTNET, square_crop=False, weight_power=0.0),
    "efficientnet_box_crop_full_weights": replace(EFFICIENTNET, square_crop=False, weight_power=1.0),
    "efficientnet_selected_low_rate": replace(EFFICIENTNET, square_crop=False, weight_power=1.0, learning_rate=1e-4),
    "efficientnet_selected_high_rate": replace(EFFICIENTNET, square_crop=False, weight_power=1.0, learning_rate=1e-3),
    "efficientnet_selected_higher_rate": replace(EFFICIENTNET, square_crop=False, weight_power=1.0, learning_rate=2e-3),
}
SELECTED_CONFIGURATION = CONFIGURATIONS[SELECTED]
CONFIGURATIONS |= {
    "why_linear": replace(SMALL_LONG, activation="linear"),
    "why_tanh": replace(SMALL_LONG, activation="tanh"),
    "why_average_pooling": replace(SMALL_LONG, average_pooling=True),
    "why_no_dropout": replace(SMALL_LONG, dropout=0.0, spatial_dropout=0.0),
    "why_no_smoothing": replace(SMALL_LONG, label_smoothing=0.0),
    "why_no_augmentation": replace(SMALL_LONG, augmentation=False),
    "why_batch_16": replace(SMALL_LONG, batch_size=16),
    "why_batch_64": replace(SMALL_LONG, batch_size=64),
    "why_image_48": replace(SMALL_LONG, image_size=48),
    "why_image_160": replace(SMALL_LONG, image_size=160),
    "why_sgd_low_rate": replace(SMALL_LONG, optimizer="sgd", learning_rate=1e-2),
    "why_sgd_high_rate": replace(SMALL_LONG, optimizer="sgd", learning_rate=1e-1),
    "why_constant_rate": replace(SMALL_LONG, constant_rate=True),
    "why_dense": replace(SMALL_LONG, architecture="dense", filters=(128, 128)),
    "why_shuffled": replace(SMALL_LONG, shuffled_pixels=True),
    "why_no_normalisation_high_rate": replace(SMALL_LONG, batch_normalisation=False, learning_rate=3e-3),
    "why_efficientnet_random": replace(SELECTED_CONFIGURATION, pretrained=False, frozen_statistics=False, epochs=120),
    "why_efficientnet_statistics": replace(SELECTED_CONFIGURATION, frozen_statistics=False),
    "why_efficientnet_no_dropout": replace(SELECTED_CONFIGURATION, dropout=0.0),
    "why_efficientnet_no_smoothing": replace(SELECTED_CONFIGURATION, label_smoothing=0.0),
    "why_efficientnet_no_augmentation": replace(SELECTED_CONFIGURATION, augmentation=False),
    "why_efficientnet_oversampling": replace(SELECTED_CONFIGURATION, weight_power=0.0, oversampling=True),
}
class ProgressWriter(keras.callbacks.Callback):
    def __init__(self, output_path):
        super().__init__()
        self.name, self.progress_path = output_path.stem, output_path.parent / "progress.json"
    def write(self, epoch, scores):
        progress = {"name": self.name, "epoch": epoch, "epochs": self.params["epochs"], "seconds": time.time() - self.start, "time": time.time(), "scores": scores}
        self.progress_path.write_text(json.dumps(progress), encoding="utf-8")
    def on_train_begin(self, logs=None):
        self.start = time.time()
        self.write(0, {})
    def on_epoch_end(self, epoch, logs=None):
        self.write(epoch + 1, {key: float(value) for key, value in logs.items()})
def load(configuration):
    images, _ = ExpressionAnalyzer(configuration).load_samples()
    return images, pd.read_csv(EXERCISE_DIR / "splits.csv")
def describe(labels, probabilities):
    predicted = probabilities.argmax(axis=1)
    return f"accuracy {np.mean(predicted == labels):.3f}, balanced {balanced_accuracy_score(labels, predicted):.3f}, macro-F1 {f1_score(labels, predicted, average='macro'):.3f}"
def train_fold(output_path, analyzer, images, labels, training, tested, seed, validation=False):
    if output_path.exists():
        return
    start = time.perf_counter()
    validation_data = (images[tested], labels[tested]) if validation else None
    history = analyzer.fit(images[training], labels[training], seed, validation_data, [ProgressWriter(output_path)])
    probabilities = analyzer.predict_probabilities(images[tested])
    seconds = time.perf_counter() - start
    np.savez_compressed(output_path, index=np.flatnonzero(tested), probabilities=probabilities, labels=labels[tested], parameters=analyzer.model.count_params(), seconds=seconds, **history)
    print(f"  {output_path.stem}: {seconds:.0f} s", flush=True)
def report(pattern):
    parts = [np.load(path) for path in sorted(RESULT_DIR.glob(pattern))]
    labels = np.concatenate([part["labels"] for part in parts])
    print(f"{pattern}: {describe(labels, np.concatenate([part['probabilities'] for part in parts]))}", flush=True)
def select(names, seed):
    for name in names:
        prefix = f"selection_{name}" if seed == 1 else f"selection_{name}_seed{seed}"
        analyzer = ExpressionAnalyzer(CONFIGURATIONS[name])
        images, samples = load(CONFIGURATIONS[name])
        labels, folds = samples["label_index"].to_numpy(), samples["subject_fold"].to_numpy()
        for test_fold in range(FOLD_COUNT):
            validation_fold = (test_fold + 1) % FOLD_COUNT
            training = (folds != test_fold) & (folds != validation_fold)
            train_fold(RESULT_DIR / f"{prefix}_fold{test_fold}.npz", analyzer, images, labels, training, folds == validation_fold, seed, validation=True)
        report(f"{prefix}_fold?.npz")
def evaluate(name, protocol, seeds):
    images, samples = load(CONFIGURATIONS[name])
    labels = samples["label_index"].to_numpy()
    analyzer = ExpressionAnalyzer(CONFIGURATIONS[name])
    label_names = analyzer._g_emotion_labels
    folds = samples[f"{protocol}_fold"].to_numpy()
    if protocol == "orange":
        kept = folds >= 0
        label_names = [label for label in label_names if label != "Contempt"]
        images, folds = images[kept], folds[kept]
        labels = samples.loc[kept, "label"].map(label_names.index).to_numpy()
        analyzer = ExpressionAnalyzer(CONFIGURATIONS[name], class_count=len(label_names))
    for seed in seeds:
        for fold in np.unique(folds):
            output_path = RESULT_DIR / f"test_{protocol}_{name}_seed{seed}_fold{fold}.npz"
            train_fold(output_path, analyzer, images, labels, folds != fold, folds == fold, seed)
            if name == SELECTED and protocol == "subject" and seed == SEEDS[0] and fold == 0 and analyzer.model is not None:
                analyzer.model.save(MODEL_PATH)
        report(f"test_{protocol}_{name}_seed{seed}_fold?.npz")
def configure_gpu():
    if not tf.config.list_physical_devices("GPU"):
        raise SystemExit("No GPU is visible to TensorFlow")
    tf.config.experimental.set_memory_growth(tf.config.list_physical_devices("GPU")[0], True)
    keras.mixed_precision.set_global_policy("mixed_float16")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "evaluate"])
    parser.add_argument("--configurations", nargs="+", default=list(CONFIGURATIONS))
    parser.add_argument("--protocols", nargs="+", default=["subject", "image", "orange"])
    parser.add_argument("--selection-seed", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    arguments = parser.parse_args()
    configure_gpu()
    RESULT_DIR.mkdir(exist_ok=True)
    if arguments.stage == "select":
        select(arguments.configurations, arguments.selection_seed)
    else:
        for name in arguments.configurations:
            for protocol in arguments.protocols:
                evaluate(name, protocol, arguments.seeds)
if __name__ == "__main__":
    main()
