# -*- coding: utf-8 -*-
"""
Exercise 4: Improved CNN for Facial Expression Recognition (Cohn-Kanade)
Inherits from KerasFaceAnalyzerBase in cnn_emotion.py.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.model_selection
import sklearn.metrics

# Enable oneDNN (AVX-512) for fast CPU training with batch_size=32
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
import keras

from cnn_emotion import KerasFaceAnalyzerBase


class CustomEmotionCNN(KerasFaceAnalyzerBase):
    """Compact VGG-style CNN with online augmentation and class-imbalance handling."""

    def __init__(self, img_size=64, seed=42):
        super().__init__()
        self._img_dim = (img_size, img_size)
        self._seed = seed
        self._X_train_fname = f'X_train_emo_{img_size}.npy'
        self._Y_train_fname = f'Y_train_emo_{img_size}.npy'
        self._X_test_fname = f'X_test_emo_{img_size}.npy'
        self._Y_test_fname = f'Y_test_emo_{img_size}.npy'

    def prepare_data(self, input_dir, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print('Loading Cohn-Kanade emotion data...')
        ck_data_df = pd.DataFrame.from_dict(self._load_ck_data(input_dir))
        print(f'Found {len(ck_data_df)} samples across {len(self._g_emotion_labels)} emotions:')
        counts = ck_data_df['emotion_label'].value_counts()
        for label in self._g_emotion_labels:
            c = counts.get(label, 0)
            print(f'  {label:10s}: {c:3d} ({100.0 * c / len(ck_data_df):5.2f}%)')

        # Per-image min-max normalization (illumination-robust, zero train/test leakage)
        X = np.asarray(ck_data_df['img'].values.tolist(), dtype='float32')
        X_min = X.min(axis=(1, 2, 3), keepdims=True)
        X_max = X.max(axis=(1, 2, 3), keepdims=True)
        X = (X - X_min) / (X_max - X_min + 1e-8)

        y = np.asarray(ck_data_df['emotion_index'].values.tolist(), dtype='int32')

        # Stratified 70/30 split so every rare emotion is fairly represented in test
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
            X, y, test_size=0.30, random_state=self._seed, stratify=y
        )
        print(f'Training+Val set: {len(X_train)} samples | Test set: {len(X_test)} samples')

        num_classes = len(self._g_emotion_labels)
        Y_train = keras.utils.to_categorical(y_train, num_classes=num_classes)
        Y_test = keras.utils.to_categorical(y_test, num_classes=num_classes)

        for arr, fn in (
            (X_train, self._X_train_fname),
            (Y_train, self._Y_train_fname),
            (X_test, self._X_test_fname),
            (Y_test, self._Y_test_fname),
        ):
            np.save(os.path.join(output_dir, fn), arr)
        print('Saved prepared numpy arrays.')

    def _oversample_train(self, X_tr, y_tr, target_minority=150):
        """Oversample minority classes on the training fold ONLY (no leakage into val/test)."""
        rng = np.random.default_rng(self._seed)
        classes = np.unique(y_tr)

        X_parts, y_parts = [], []
        for cls in classes:
            idx = np.where(y_tr == cls)[0]
            if len(idx) < target_minority:
                extra = rng.choice(idx, size=target_minority - len(idx), replace=True)
                chosen = np.concatenate([idx, extra])
            else:
                chosen = idx
            X_parts.append(X_tr[chosen])
            y_parts.append(y_tr[chosen])

        X_bal = np.concatenate(X_parts, axis=0)
        y_bal = np.concatenate(y_parts, axis=0)
        perm = rng.permutation(len(y_bal))
        return X_bal[perm], y_bal[perm]

    def _build_train_model(self):
        input_shape = (self._img_dim[0], self._img_dim[1], 1)
        num_classes = len(self._g_emotion_labels)

        inputs = keras.Input(shape=input_shape)

        # Online Keras 3 data augmentation (active ONLY during training)
        x = keras.layers.RandomFlip('horizontal')(inputs)
        x = keras.layers.RandomRotation(0.03)(x)
        x = keras.layers.RandomTranslation(0.06, 0.06)(x)
        x = keras.layers.RandomZoom(0.08)(x)
        x = keras.layers.RandomContrast(0.15)(x)

        # Block 1: 64 -> 32
        x = keras.layers.Conv2D(32, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.Conv2D(32, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.MaxPooling2D(2)(x)
        x = keras.layers.Dropout(0.15)(x)

        # Block 2: 32 -> 16
        x = keras.layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.MaxPooling2D(2)(x)
        x = keras.layers.Dropout(0.20)(x)

        # Block 3: 16 -> 8
        x = keras.layers.Conv2D(128, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.Conv2D(128, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.MaxPooling2D(2)(x)
        x = keras.layers.Dropout(0.25)(x)

        # Block 4 + Global Average Pooling
        x = keras.layers.Conv2D(128, 3, padding='same', use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.GlobalAveragePooling2D()(x)

        # Classification head
        x = keras.layers.Dense(128, use_bias=False)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.Activation('relu')(x)
        x = keras.layers.Dropout(0.40)(x)
        outputs = keras.layers.Dense(num_classes, activation='softmax')(x)

        return keras.Model(inputs=inputs, outputs=outputs, name='CustomEmotionCNN')

    def _compile_train_model(self, model):
        model.compile(
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
            metrics=['accuracy'],
        )

    def train(self, output_dir, model_fname, epochs=45, batch_size=32):
        keras.utils.set_random_seed(self._seed)
        X_train_full, Y_train_full = self._load_training_data(output_dir)
        y_train_full = np.argmax(Y_train_full, axis=1)

        # Stratified train/validation split (val keeps original real distribution)
        X_tr, X_val, y_tr, y_val = sklearn.model_selection.train_test_split(
            X_train_full, y_train_full, test_size=0.20, random_state=self._seed, stratify=y_train_full
        )

        # Balance training fold via oversampling (paired with online augmentation)
        X_tr_bal, y_tr_bal = self._oversample_train(X_tr, y_tr, target_minority=150)
        num_classes = len(self._g_emotion_labels)
        Y_tr_bal = keras.utils.to_categorical(y_tr_bal, num_classes=num_classes)
        Y_val = keras.utils.to_categorical(y_val, num_classes=num_classes)

        # Gentle residual class weight since Neutral (332) is still ~2x each minority (150)
        class_weight = {i: (1.0 if i == 0 else 1.4) for i in range(num_classes)}

        print(f'Train fold (balanced): {len(X_tr_bal)} samples | Val fold (original): {len(X_val)} samples')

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
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        print(f'Best model saved to: {best_model_path}')

    def evaluate_and_save_plots(self, output_dir, model_fname, results_dir='results'):
        os.makedirs(results_dir, exist_ok=True)
        model_path = os.path.join(output_dir, model_fname)
        best_model_path = model_path + self._g_fname_ext_model_keras
        history_path = model_path + self._g_fname_ext_model_history

        # 1. Training curves
        history = pd.read_csv(history_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(history['epoch'], history['accuracy'], label='Train')
        axes[0].plot(history['epoch'], history['val_accuracy'], label='Validation')
        axes[0].set_title('Emotion CNN Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(history['epoch'], history['loss'], label='Train')
        axes[1].plot(history['epoch'], history['val_loss'], label='Validation')
        axes[1].set_title('Emotion CNN Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        curves_path = os.path.join(results_dir, f'{model_fname}_curves.png')
        plt.savefig(curves_path, dpi=150)
        plt.close(fig)

        # 2. Test set evaluation
        model = keras.models.load_model(best_model_path)
        X_test, Y_test = self._load_test_data(output_dir)
        y_true = np.argmax(Y_test, axis=1)
        y_prob = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)

        acc = sklearn.metrics.accuracy_score(y_true, y_pred)
        bal_acc = sklearn.metrics.balanced_accuracy_score(y_true, y_pred)
        macro_f1 = sklearn.metrics.f1_score(y_true, y_pred, average='macro')
        weighted_f1 = sklearn.metrics.f1_score(y_true, y_pred, average='weighted')

        print('\n================ TEST SET RESULTS (EMOTION CNN) ================')
        print(f'Accuracy (CA)     : {100.0 * acc:.2f}%')
        print(f'Balanced Accuracy : {100.0 * bal_acc:.2f}%')
        print(f'Macro F1          : {macro_f1:.4f}')
        print(f'Weighted F1       : {weighted_f1:.4f}')
        print('----------------------------------------------------------------')
        print(sklearn.metrics.classification_report(
            y_true, y_pred, target_names=self._g_emotion_labels, digits=4, zero_division=0
        ))

        cm = sklearn.metrics.confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, mat, title, is_norm in (
            (axes[0], cm, 'Confusion Matrix (Counts)', False),
            (axes[1], cm_norm, 'Confusion Matrix (Row-Normalized %)', True),
        ):
            im = ax.imshow(mat, interpolation='nearest', cmap=plt.cm.Blues)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ticks = np.arange(len(self._g_emotion_labels))
            ax.set_xticks(ticks)
            ax.set_xticklabels(self._g_emotion_labels, rotation=45, ha='right')
            ax.set_yticks(ticks)
            ax.set_yticklabels(self._g_emotion_labels)
            thresh = mat.max() / 2.0
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    txt = f'{100.0 * mat[i, j]:.1f}%' if is_norm else f'{mat[i, j]}'
                    ax.text(
                        j, i, txt,
                        ha='center', va='center',
                        color='white' if mat[i, j] > thresh else 'black',
                        fontsize=9,
                    )
            ax.set_ylabel('True label')
            ax.set_xlabel('Predicted label')

        plt.tight_layout()
        cm_path = os.path.join(results_dir, f'{model_fname}_cm.png')
        plt.savefig(cm_path, dpi=150)
        plt.close(fig)
        print(f'Saved plots to: {curves_path} and {cm_path}')


def main(argv):
    parser = argparse.ArgumentParser(description='Exercise 4: Improved CNN for Facial Expression Recognition')
    parser.add_argument('input_dir', help='Path to cohn-kanade-organised directory')
    parser.add_argument('-O', '--output_dir', type=str, default='.', help='Output directory for numpy/model files')
    parser.add_argument('-M', '--model_fname', type=str, default='emotion_custom_cnn', help='Model base filename')
    parser.add_argument('-E', '--epochs', type=int, default=45, help='Max training epochs (default: 45)')
    parser.add_argument('--skip-prepare', action='store_true', help='Skip data preparation if .npy already exist')

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    analyzer = CustomEmotionCNN(img_size=64, seed=42)
    if not args.skip_prepare:
        analyzer.prepare_data(input_dir, output_dir)
    analyzer.train(output_dir, args.model_fname, epochs=args.epochs)
    analyzer.evaluate_and_save_plots(output_dir, args.model_fname, results_dir=os.path.join(output_dir, 'results'))


if __name__ == '__main__':
    main(sys.argv)