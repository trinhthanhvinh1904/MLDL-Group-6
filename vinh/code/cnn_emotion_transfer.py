# -*- coding: utf-8 -*-
"""
Exercise 4 (Part 2): Transfer Learning (MobileNetV2) for Facial Expression Recognition
Compares directly against AAM+SVM baseline and CustomEmotionCNN on the same 271 test split.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.model_selection
import sklearn.metrics

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
import keras

from cnn_emotion_vinh import CustomEmotionCNN


class MobileNetV2EmotionCNN(CustomEmotionCNN):
    """Two-stage Transfer Learning with ImageNet-pretrained MobileNetV2 (96x96 RGB)."""

    def __init__(self, img_size=96, seed=42):
        super().__init__(img_size=img_size, seed=seed)
        self._X_train_fname = f'X_train_emo_rgb_{img_size}.npy'
        self._Y_train_fname = f'Y_train_emo_rgb_{img_size}.npy'
        self._X_test_fname = f'X_test_emo_rgb_{img_size}.npy'
        self._Y_test_fname = f'Y_test_emo_rgb_{img_size}.npy'

    def prepare_data(self, input_dir, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print('Loading Cohn-Kanade emotion data (96x96 RGB for MobileNetV2)...')
        ck_data_df = pd.DataFrame.from_dict(self._load_ck_data(input_dir))
        print(f'Found {len(ck_data_df)} samples.')

        # Per-image min-max normalization -> [0, 1], then repeat grayscale to 3 RGB channels
        X = np.asarray(ck_data_df['img'].values.tolist(), dtype='float32')
        X_min = X.min(axis=(1, 2, 3), keepdims=True)
        X_max = X.max(axis=(1, 2, 3), keepdims=True)
        X = (X - X_min) / (X_max - X_min + 1e-8)
        X = np.repeat(X, 3, axis=-1)

        y = np.asarray(ck_data_df['emotion_index'].values.tolist(), dtype='int32')

        # Exact same stratified 70/30 split (seed=42) as CustomEmotionCNN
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
        print('Saved prepared RGB numpy arrays.')

    def _build_train_model(self):
        input_shape = (self._img_dim[0], self._img_dim[1], 3)
        num_classes = len(self._g_emotion_labels)

        inputs = keras.Input(shape=input_shape)

        # Online augmentation (active ONLY during training)
        x = keras.layers.RandomFlip('horizontal')(inputs)
        x = keras.layers.RandomRotation(0.03)(x)
        x = keras.layers.RandomTranslation(0.06, 0.06)(x)
        x = keras.layers.RandomZoom(0.08)(x)
        x = keras.layers.RandomContrast(0.15)(x)

        # MobileNetV2 expects inputs scaled to [-1, 1]
        x = keras.layers.Rescaling(scale=2.0, offset=-1.0)(x)

        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet',
        )
        base_model.trainable = False  # Stage 1: freeze backbone

        x = base_model(x)
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dropout(0.30)(x)
        x = keras.layers.Dense(128, activation='relu')(x)
        x = keras.layers.Dropout(0.30)(x)
        outputs = keras.layers.Dense(num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name='MobileNetV2EmotionCNN')
        self._base_model = base_model
        return model

    def train(self, output_dir, model_fname, stage1_epochs=10, stage2_epochs=25, batch_size=32):
        keras.utils.set_random_seed(self._seed)
        X_train_full, Y_train_full = self._load_training_data(output_dir)
        y_train_full = np.argmax(Y_train_full, axis=1)

        X_tr, X_val, y_tr, y_val = sklearn.model_selection.train_test_split(
            X_train_full, y_train_full, test_size=0.20, random_state=self._seed, stratify=y_train_full
        )

        X_tr_bal, y_tr_bal = self._oversample_train(X_tr, y_tr, target_minority=150)
        num_classes = len(self._g_emotion_labels)
        Y_tr_bal = keras.utils.to_categorical(y_tr_bal, num_classes=num_classes)
        Y_val = keras.utils.to_categorical(y_val, num_classes=num_classes)
        class_weight = {i: (1.0 if i == 0 else 1.4) for i in range(num_classes)}

        print(f'Train fold (balanced): {len(X_tr_bal)} samples | Val fold (original): {len(X_val)} samples')

        model = self._build_train_model()
        model_path = os.path.join(output_dir, model_fname)
        best_model_path = model_path + self._g_fname_ext_model_keras
        history_path = model_path + self._g_fname_ext_model_history

        # ---- Stage 1: Train classification head with frozen MobileNetV2 ----
        print(f'\n--- Stage 1: Feature extraction ({stage1_epochs} epochs, frozen backbone) ---')
        model.compile(
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
            metrics=['accuracy'],
        )
        h1 = model.fit(
            X_tr_bal,
            Y_tr_bal,
            batch_size=batch_size,
            epochs=stage1_epochs,
            shuffle=True,
            validation_data=(X_val, Y_val),
            class_weight=class_weight,
            callbacks=[
                keras.callbacks.ModelCheckpoint(
                    filepath=best_model_path,
                    monitor='val_loss',
                    mode='min',
                    save_best_only=True,
                    verbose=1,
                )
            ],
            verbose=1,
        )

        # ---- Stage 2: Fine-tune top 35 layers of MobileNetV2 (keep BN frozen) ----
        print(f'\n--- Stage 2: Fine-tuning top 35 layers (up to {stage2_epochs} epochs) ---')
        self._base_model.trainable = True
        for layer in self._base_model.layers[:-35]:
            layer.trainable = False
        for layer in self._base_model.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            optimizer=keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-4),
            metrics=['accuracy'],
        )
        h2 = model.fit(
            X_tr_bal,
            Y_tr_bal,
            batch_size=batch_size,
            epochs=stage1_epochs + stage2_epochs,
            initial_epoch=stage1_epochs,
            shuffle=True,
            validation_data=(X_val, Y_val),
            class_weight=class_weight,
            callbacks=[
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
                    patience=4,
                    min_lr=1e-6,
                    verbose=1,
                ),
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=9,
                    restore_best_weights=True,
                    verbose=1,
                ),
            ],
            verbose=1,
        )

        # Save combined Stage 1 + Stage 2 history
        n1 = len(h1.history['loss'])
        n2 = len(h2.history['loss'])
        hist_df = pd.DataFrame({
            'epoch': list(range(n1 + n2)),
            'accuracy': h1.history['accuracy'] + h2.history['accuracy'],
            'val_accuracy': h1.history['val_accuracy'] + h2.history['val_accuracy'],
            'loss': h1.history['loss'] + h2.history['loss'],
            'val_loss': h1.history['val_loss'] + h2.history['val_loss'],
        })
        hist_df.to_csv(history_path, index=False)
        self._stage1_epochs = n1
        print(f'Best MobileNetV2 model saved to: {best_model_path}')

    def evaluate_and_save_plots(self, output_dir, model_fname, results_dir='results'):
        super().evaluate_and_save_plots(output_dir, model_fname, results_dir=results_dir)


def main(argv):
    parser = argparse.ArgumentParser(description='Exercise 4: Transfer Learning (MobileNetV2) Emotion Classifier')
    parser.add_argument('input_dir', help='Path to cohn-kanade-organised directory')
    parser.add_argument('-O', '--output_dir', type=str, default='.', help='Output directory')
    parser.add_argument('-M', '--model_fname', type=str, default='emotion_mobilenetv2', help='Model base filename')
    parser.add_argument('--stage1-epochs', type=int, default=10, help='Stage 1 frozen epochs (default: 10)')
    parser.add_argument('--stage2-epochs', type=int, default=25, help='Stage 2 fine-tune epochs (default: 25)')
    parser.add_argument('--skip-prepare', action='store_true', help='Skip data preparation if RGB .npy exist')

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    analyzer = MobileNetV2EmotionCNN(img_size=96, seed=42)
    if not args.skip_prepare:
        analyzer.prepare_data(input_dir, output_dir)
    analyzer.train(
        output_dir,
        args.model_fname,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
    )
    analyzer.evaluate_and_save_plots(output_dir, args.model_fname, results_dir=os.path.join(output_dir, 'results'))


if __name__ == '__main__':
    main(sys.argv)