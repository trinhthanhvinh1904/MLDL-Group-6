# -*- coding: utf-8 -*-
"""
Exercise 5: CNN-based Gender Recognition on Cohn-Kanade
Uses subject-disjoint splits (zero person overlap between train, val, and test)
and compares against the trivial majority-class ('Always Female') baseline.
"""

import os
import re
import glob
import sys
import argparse
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.model_selection
import sklearn.metrics

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
import keras

from cnn_emotion import KerasFaceAnalyzerBase


class CustomGenderCNN(KerasFaceAnalyzerBase):
    """Subject-disjoint CNN gender classifier inheriting from KerasFaceAnalyzerBase."""

    _g_ck_gender_dict = {0: 'Male', 1: 'Female'}
    _g_ck_genders = {
        5: 1, 10: 1, 11: 1, 14: 1, 22: 1, 26: 1, 28: 1, 29: 1, 32: 1,
        34: 1, 35: 1, 37: 0, 42: 1, 44: 0, 45: 0, 46: 1, 50: 0, 51: 1,
        52: 1, 53: 0, 54: 0, 55: 1, 56: 0, 57: 1, 58: 0, 59: 1, 60: 1,
        61: 1, 62: 0, 63: 0, 64: 0, 65: 1, 66: 1, 67: 1, 68: 1, 69: 1,
        70: 1, 71: 1, 72: 1, 73: 0, 74: 1, 75: 0, 76: 1, 77: 1, 78: 1,
        79: 1, 80: 1, 81: 0, 82: 0, 83: 1, 84: 1, 85: 1, 86: 1, 87: 1,
        88: 0, 89: 0, 90: 1, 91: 1, 92: 0, 93: 0, 94: 1, 95: 1, 96: 0,
        97: 0, 98: 1, 99: 0, 100: 1, 101: 0, 102: 1, 103: 1, 104: 1, 105: 0,
        106: 1, 107: 0, 108: 1, 109: 1, 110: 1, 111: 1, 112: 1, 113: 0, 114: 1,
        115: 1, 116: 0, 117: 1, 118: 0, 119: 0, 120: 0, 121: 1, 122: 1, 124: 1,
        125: 1, 126: 0, 127: 1, 128: 1, 129: 1, 130: 1, 131: 0, 132: 0, 133: 1,
        134: 0, 135: 0, 136: 1, 137: 1, 138: 1, 139: 1, 147: 1, 148: 1, 149: 1,
        151: 1, 154: 1, 155: 1, 156: 1, 157: 1, 158: 1, 160: 0, 501: 1, 502: 1,
        503: 1, 504: 0, 505: 0, 506: 0, 895: 1, 999: 1,
    }
    _g_gender_labels = ['Male', 'Female']

    def __init__(self, img_size=64, seed=42):
        super().__init__()
        self._img_dim = (img_size, img_size)
        self._seed = seed
        self._X_train_fname = f'X_train_gender_{img_size}.npy'
        self._Y_train_fname = f'Y_train_gender_{img_size}.npy'
        self._G_train_fname = f'G_train_gender_{img_size}.npy'
        self._X_test_fname = f'X_test_gender_{img_size}.npy'
        self._Y_test_fname = f'Y_test_gender_{img_size}.npy'
        self._G_test_fname = f'G_test_gender_{img_size}.npy'

    def _load_ck_gender_data(self, input_dir):
        search_pattern = os.path.join(
            input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt'
        )
        files = sorted(glob.glob(search_pattern))
        assert len(files) > 0, 'No files found in input directory'

        pattern = re.compile(r'S(\d+)_(\d+)_(\d+)_landmarks.txt')
        imgs, labels, subjects = [], [], []

        for path in files:
            basename = os.path.basename(path)
            m = pattern.findall(basename)
            assert len(m) == 1
            subject_id = int(m[0][0])
            if subject_id not in self._g_ck_genders:
                continue

            img_path = path.replace('_landmarks.txt', '.png')
            img = cv2.imread(img_path, flags=cv2.IMREAD_GRAYSCALE).astype('float32') / 255.0
            with open(path, 'r') as f:
                landmarks = np.array([[float(v) for v in line.split()] for line in f])

            # Slightly wider crop (+10% margin) to capture forehead/hairline/jawline cues
            h, w = img.shape
            x_min, x_max = int(np.min(landmarks[:, 0])), int(np.max(landmarks[:, 0]))
            y_min, y_max = int(np.min(landmarks[:, 1])), int(np.max(landmarks[:, 1]))
            dx = int(0.10 * (x_max - x_min))
            dy = int(0.15 * (y_max - y_min))
            x1, x2 = max(0, x_min - dx), min(w, x_max + dx)
            y1, y2 = max(0, y_min - dy), min(h, y_max + int(0.05 * (y_max - y_min)))

            crop = cv2.resize(img[y1:y2, x1:x2], self._img_dim)
            # Per-image contrast normalization
            crop = (crop - crop.min()) / (crop.max() - crop.min() + 1e-8)
            imgs.append(crop.reshape(self._img_dim[0], self._img_dim[1], 1))
            labels.append(self._g_ck_genders[subject_id])
            subjects.append(subject_id)

        return np.asarray(imgs, dtype='float32'), np.asarray(labels, dtype='int32'), np.asarray(subjects, dtype='int32')

    def prepare_data(self, input_dir, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print('Loading Cohn-Kanade gender data...')
        X, y, subjects = self._load_ck_gender_data(input_dir)
        unique_subj = np.unique(subjects)
        n_female_subj = sum(self._g_ck_genders[s] == 1 for s in unique_subj)
        n_male_subj = len(unique_subj) - n_female_subj

        print(f'Found {len(X)} images across {len(unique_subj)} unique subjects '
              f'(Male: {n_male_subj} subj / {np.sum(y == 0)} imgs, '
              f'Female: {n_female_subj} subj / {np.sum(y == 1)} imgs)')

        # Subject-disjoint stratified split (~75% subjects train+val, ~25% subjects test)
        sgkf = sklearn.model_selection.StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=self._seed)
        train_idx, test_idx = next(sgkf.split(X, y, groups=subjects))

        X_train, y_train, g_train = X[train_idx], y[train_idx], subjects[train_idx]
        X_test, y_test, g_test = X[test_idx], y[test_idx], subjects[test_idx]

        assert set(g_train).isdisjoint(set(g_test)), 'Subject leakage detected!'
        print(f'Train+Val: {len(X_train)} imgs ({len(np.unique(g_train))} subjects) | '
              f'Test (UNSEEN subjects): {len(X_test)} imgs ({len(np.unique(g_test))} subjects)')

        Y_train = keras.utils.to_categorical(y_train, num_classes=2)
        Y_test = keras.utils.to_categorical(y_test, num_classes=2)

        for arr, fn in (
            (X_train, self._X_train_fname),
            (Y_train, self._Y_train_fname),
            (g_train, self._G_train_fname),
            (X_test, self._X_test_fname),
            (Y_test, self._Y_test_fname),
            (g_test, self._G_test_fname),
        ):
            np.save(os.path.join(output_dir, fn), arr)
        print('Saved subject-disjoint gender numpy arrays.')

    def _oversample_binary(self, X_tr, y_tr):
        rng = np.random.default_rng(self._seed)
        idx0 = np.where(y_tr == 0)[0]
        idx1 = np.where(y_tr == 1)[0]
        target = max(len(idx0), len(idx1))
        chosen0 = np.concatenate([idx0, rng.choice(idx0, size=target - len(idx0), replace=True)]) if len(idx0) < target else idx0
        chosen1 = np.concatenate([idx1, rng.choice(idx1, size=target - len(idx1), replace=True)]) if len(idx1) < target else idx1
        idx_all = np.concatenate([chosen0, chosen1])
        rng.shuffle(idx_all)
        return X_tr[idx_all], y_tr[idx_all]

    def _build_train_model(self):
        input_shape = (self._img_dim[0], self._img_dim[1], 1)
        inputs = keras.Input(shape=input_shape)

        # Online augmentation (stronger regularization helps generalize to UNSEEN people)
        x = keras.layers.RandomFlip('horizontal')(inputs)
        x = keras.layers.RandomRotation(0.04)(x)
        x = keras.layers.RandomTranslation(0.08, 0.08)(x)
        x = keras.layers.RandomZoom(0.10)(x)
        x = keras.layers.RandomContrast(0.20)(x)

        for filters, drop in ((32, 0.20), (64, 0.25), (128, 0.30)):
            x = keras.layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
            x = keras.layers.BatchNormalization(momentum=0.9)(x)
            x = keras.layers.Activation('relu')(x)
            x = keras.layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
            x = keras.layers.BatchNormalization(momentum=0.9)(x)
            x = keras.layers.Activation('relu')(x)
            x = keras.layers.MaxPooling2D(2)(x)
            x = keras.layers.Dropout(drop)(x)

        x = keras.layers.Conv2D(128, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.GlobalAveragePooling2D()(x)

        x = keras.layers.Dense(64, use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.Dropout(0.45)(x)
        outputs = keras.layers.Dense(2, activation='softmax')(x)

        return keras.Model(inputs=inputs, outputs=outputs, name='CustomGenderCNN')

    def _compile_train_model(self, model):
        model.compile(
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=2e-4),
            metrics=['accuracy'],
        )

    def train(self, output_dir, model_fname, epochs=45, batch_size=32):
        keras.utils.set_random_seed(self._seed)
        X_train_full, Y_train_full = self._load_training_data(output_dir)
        g_train_full = np.load(os.path.join(output_dir, self._G_train_fname))
        y_train_full = np.argmax(Y_train_full, axis=1)

        # Subject-disjoint train/val split as well!
        sgkf = sklearn.model_selection.StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=self._seed)
        tr_idx, val_idx = next(sgkf.split(X_train_full, y_train_full, groups=g_train_full))
        X_tr, y_tr, g_tr = X_train_full[tr_idx], y_train_full[tr_idx], g_train_full[tr_idx]
        X_val, y_val, g_val = X_train_full[val_idx], y_train_full[val_idx], g_train_full[val_idx]
        assert set(g_tr).isdisjoint(set(g_val)), 'Train/Val subject leakage!'

        X_tr_bal, y_tr_bal = self._oversample_binary(X_tr, y_tr)
        Y_tr_bal = keras.utils.to_categorical(y_tr_bal, num_classes=2)
        Y_val = keras.utils.to_categorical(y_val, num_classes=2)

        print(f'Train fold (balanced): {len(X_tr_bal)} imgs ({len(np.unique(g_tr))} subjects) | '
              f'Val fold (UNSEEN): {len(X_val)} imgs ({len(np.unique(g_val))} subjects)')

        model = self._build_train_model()
        self._compile_train_model(model)

        model_path = os.path.join(output_dir, model_fname)
        best_model_path = model_path + self._g_fname_ext_model_keras
        history_path = model_path + self._g_fname_ext_model_history

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=best_model_path,
                monitor='val_loss',
                mode='min',
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=12,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.CSVLogger(history_path, separator=',', append=False),
        ]

        model.fit(
            X_tr_bal,
            Y_tr_bal,
            batch_size=batch_size,
            epochs=epochs,
            shuffle=True,
            validation_data=(X_val, Y_val),
            callbacks=callbacks,
            verbose=1,
        )
        print(f'Best gender model saved to: {best_model_path}')

    def evaluate_and_save_plots(self, output_dir, model_fname, results_dir='results'):
        os.makedirs(results_dir, exist_ok=True)
        model_path = os.path.join(output_dir, model_fname)
        best_model_path = model_path + self._g_fname_ext_model_keras
        history_path = model_path + self._g_fname_ext_model_history

        # 1. Training curves
        history = pd.read_csv(history_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(history['epoch'], history['accuracy'], label='Train')
        axes[0].plot(history['epoch'], history['val_accuracy'], label='Validation (unseen subjects)')
        axes[0].set_title('Gender CNN Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(history['epoch'], history['loss'], label='Train')
        axes[1].plot(history['epoch'], history['val_loss'], label='Validation (unseen subjects)')
        axes[1].set_title('Gender CNN Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        curves_path = os.path.join(results_dir, f'{model_fname}_curves.png')
        plt.savefig(curves_path, dpi=150)
        plt.close(fig)

        # 2. Test evaluation (strictly unseen subjects)
        model = keras.models.load_model(best_model_path)
        X_test, Y_test = self._load_test_data(output_dir)
        g_test = np.load(os.path.join(output_dir, self._G_test_fname))
        y_true = np.argmax(Y_test, axis=1)
        y_prob = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)

        # Trivial baseline: always predict Female (class 1)
        y_trivial = np.ones_like(y_true)
        triv_acc = sklearn.metrics.accuracy_score(y_true, y_trivial)
        triv_bal = sklearn.metrics.balanced_accuracy_score(y_true, y_trivial)
        triv_f1 = sklearn.metrics.f1_score(y_true, y_trivial, average='macro')

        acc = sklearn.metrics.accuracy_score(y_true, y_pred)
        bal_acc = sklearn.metrics.balanced_accuracy_score(y_true, y_pred)
        macro_f1 = sklearn.metrics.f1_score(y_true, y_pred, average='macro')
        auc = sklearn.metrics.roc_auc_score(y_true, y_prob[:, 1])

        # Also check subject-level majority-vote accuracy
        subj_true, subj_pred = [], []
        for s in np.unique(g_test):
            mask = (g_test == s)
            subj_true.append(y_true[mask][0])
            subj_pred.append(int(np.mean(y_prob[mask, 1]) >= 0.5))
        subj_acc = sklearn.metrics.accuracy_score(subj_true, subj_pred)

        print('\n================ TEST SET RESULTS (UNSEEN SUBJECTS — GENDER) ================')
        print(f'Trivial "Always Female" Baseline : Acc = {100.0 * triv_acc:.2f}% | '
              f'Balanced Acc = {100.0 * triv_bal:.2f}% | Macro F1 = {triv_f1:.4f}')
        print(f'CustomGenderCNN (Per-Image)      : Acc = {100.0 * acc:.2f}% | '
              f'Balanced Acc = {100.0 * bal_acc:.2f}% | Macro F1 = {macro_f1:.4f} | ROC-AUC = {auc:.4f}')
        print(f'CustomGenderCNN (Per-Subject Avg): Acc = {100.0 * subj_acc:.2f}% ({len(subj_true)} unseen subjects)')
        print('-----------------------------------------------------------------------------')
        print(sklearn.metrics.classification_report(
            y_true, y_pred, target_names=self._g_gender_labels, digits=4, zero_division=0
        ))

        cm = sklearn.metrics.confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
        for ax, mat, title, is_norm in (
            (axes[0], cm, 'Gender Confusion Matrix (Counts)', False),
            (axes[1], cm_norm, 'Gender Confusion Matrix (Row-Normalized %)', True),
        ):
            im = ax.imshow(mat, interpolation='nearest', cmap=plt.cm.Blues)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ticks = [0, 1]
            ax.set_xticks(ticks)
            ax.set_xticklabels(self._g_gender_labels)
            ax.set_yticks(ticks)
            ax.set_yticklabels(self._g_gender_labels)
            thresh = mat.max() / 2.0
            for i in range(2):
                for j in range(2):
                    txt = f'{100.0 * mat[i, j]:.1f}%' if is_norm else f'{mat[i, j]}'
                    ax.text(
                        j, i, txt,
                        ha='center', va='center',
                        color='white' if mat[i, j] > thresh else 'black',
                        fontsize=12, fontweight='bold',
                    )
            ax.set_ylabel('True label')
            ax.set_xlabel('Predicted label')

        plt.tight_layout()
        cm_path = os.path.join(results_dir, f'{model_fname}_cm.png')
        plt.savefig(cm_path, dpi=150)
        plt.close(fig)
        print(f'Saved plots to: {curves_path} and {cm_path}')


def main(argv):
    parser = argparse.ArgumentParser(description='Exercise 5: Subject-disjoint CNN for Gender Recognition')
    parser.add_argument('input_dir', help='Path to cohn-kanade-organised directory')
    parser.add_argument('-O', '--output_dir', type=str, default='.', help='Output directory')
    parser.add_argument('-M', '--model_fname', type=str, default='gender_custom_cnn', help='Model base filename')
    parser.add_argument('-E', '--epochs', type=int, default=45, help='Max epochs (default: 45)')
    parser.add_argument('--skip-prepare', action='store_true', help='Skip data preparation')

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    analyzer = CustomGenderCNN(img_size=64, seed=42)
    if not args.skip_prepare:
        analyzer.prepare_data(input_dir, output_dir)
    analyzer.train(output_dir, args.model_fname, epochs=args.epochs)
    analyzer.evaluate_and_save_plots(output_dir, args.model_fname, results_dir=os.path.join(output_dir, 'results'))


if __name__ == '__main__':
    main(sys.argv)