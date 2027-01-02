import re
import sys
from dataclasses import dataclass
from pathlib import Path
import cv2
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "cohn-kanade-organised"
sys.path.insert(0, str(PROJECT_DIR / "code"))
from cnn_emotion import KerasFaceAnalyzerBase
class ValidationScores(keras.callbacks.Callback):
    def __init__(self, analyzer, images, labels):
        super().__init__()
        self.analyzer, self.images, self.labels = analyzer, images, labels
    def on_epoch_end(self, epoch, logs=None):
        predicted = self.analyzer.predict_batches(self.images).argmax(axis=1)
        logs["val_accuracy"] = float(np.mean(predicted == self.labels))
        logs["val_balanced_accuracy"] = float(balanced_accuracy_score(self.labels, predicted))
@dataclass(frozen=True)
class Configuration:
    architecture: str = "efficientnet"
    fine_tuning: bool = True
    weight_power: float = 0.5
    augmentation: bool = True
    square_crop: bool = True
    image_size: int = 160
    epochs: int = 20
    learning_rate: float = 1e-4
    batch_size: int = 32
    dropout: float = 0.4
    label_smoothing: float = 0.1
    filters: tuple = (32, 64, 128, 256)
    convolutions_per_block: int = 2
    kernel_size: int = 3
    batch_normalisation: bool = True
    normalisation_momentum: float = 0.99
    flatten: bool = False
    activation: str = "relu"
    average_pooling: bool = False
    spatial_dropout: float = 0.1
    pretrained: bool = True
    frozen_statistics: bool = True
    oversampling: bool = False
    optimizer: str = "adamw"
    constant_rate: bool = False
    shuffled_pixels: bool = False
class ExpressionAnalyzer(KerasFaceAnalyzerBase):
    _g_ck_emotion_dict = {0: "Neutral", 1: "Anger", 2: "Contempt", 3: "Disgust", 4: "Fear", 5: "Happiness", 6: "Sadness", 7: "Surprise"}
    _g_emotion_labels = ["Neutral", "Anger", "Contempt", "Disgust", "Fear", "Happiness", "Sadness", "Surprise"]
    _g_emotion_map = {label: index for index, label in enumerate(_g_emotion_labels)}
    def __init__(self, configuration, class_count=None):
        super().__init__()
        self.configuration = configuration
        self.class_count = class_count or len(self._g_emotion_labels)
        self._img_dim = (configuration.image_size, configuration.image_size)
        self.model = None
        self.initial_optimizer_state = None
        self.steps_per_epoch = None
    def crop_face(self, image, landmarks):
        x_min, y_min = landmarks.min(axis=0)
        x_max, y_max = landmarks.max(axis=0)
        if not self.configuration.square_crop:
            return cv2.resize(image[int(y_min):int(y_max), int(x_min):int(x_max)], self._img_dim, interpolation=cv2.INTER_AREA)
        side = 1.15 * max(x_max - x_min, y_max - y_min)
        scale = self._img_dim[0] / side
        center_x, center_y = (x_min + x_max) / 2, (y_min + y_max) / 2
        transform = np.array([[scale, 0, self._img_dim[0] / 2 - scale * center_x], [0, scale, self._img_dim[1] / 2 - scale * center_y]])
        return cv2.warpAffine(image, transform, self._img_dim, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    def load_samples(self, input_dir=DATASET_DIR):
        images, rows = [], []
        for path in sorted(Path(input_dir).glob("S*_landmarks.txt")):
            image, landmarks, label_index, label = self._load_ck_sample(str(path))
            face = self.crop_face(image.astype("float32"), landmarks)
            low, high = np.percentile(face, [1, 99])
            images.append(np.clip((face - low) / max(high - low, 1e-6), 0, 1) * 255)
            rows.append({"name": path.name.replace("_landmarks.txt", ""), "subject": int(re.match(r"S(\d+)_", path.name).group(1)), "label": label, "label_index": label_index})
        return np.asarray(images, dtype="float32")[..., np.newaxis], pd.DataFrame(rows)
    def _build_augmentation(self):
        return keras.Sequential([
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(10 / 360, fill_mode="nearest"),
            keras.layers.RandomTranslation(0.06, 0.06, fill_mode="nearest"),
            keras.layers.RandomZoom(0.1, fill_mode="nearest"),
            keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
            keras.layers.RandomContrast(0.2, value_range=(0, 255)),
        ], name="augmentation")
    def _build_dense_network(self, features):
        features = keras.layers.Flatten()(keras.layers.Rescaling(1 / 127.5, offset=-1)(features))
        for units in self.configuration.filters:
            features = keras.layers.Dense(units, use_bias=False, kernel_initializer="he_normal")(features)
            features = keras.layers.BatchNormalization()(features)
            features = keras.layers.Activation(self.configuration.activation)(features)
        return features
    def _build_small_cnn(self, features):
        features = keras.layers.Rescaling(1 / 127.5, offset=-1)(features)
        if self.configuration.shuffled_pixels:
            order = np.random.default_rng(0).permutation(self._img_dim[0] * self._img_dim[1])
            features = keras.layers.Reshape((*self._img_dim, 1))(keras.ops.take(keras.layers.Flatten()(features), order, axis=1))
        for filters in self.configuration.filters:
            for _ in range(self.configuration.convolutions_per_block):
                features = keras.layers.Conv2D(filters, self.configuration.kernel_size, padding="same", use_bias=not self.configuration.batch_normalisation, kernel_initializer="he_normal")(features)
                if self.configuration.batch_normalisation:
                    features = keras.layers.BatchNormalization(momentum=self.configuration.normalisation_momentum)(features)
                features = keras.layers.Activation(self.configuration.activation)(features)
            features = (keras.layers.AveragePooling2D if self.configuration.average_pooling else keras.layers.MaxPooling2D)(2)(features)
            features = keras.layers.SpatialDropout2D(self.configuration.spatial_dropout)(features)
        return keras.layers.Flatten()(features) if self.configuration.flatten else keras.layers.GlobalAveragePooling2D()(features)
    def _build_lopes_cnn(self, features):
        features = keras.layers.Rescaling(1 / 127.5, offset=-1)(features)
        for filters, kernel_size in ((32, 5), (64, 7)):
            features = keras.layers.Conv2D(filters, kernel_size, activation="relu")(features)
            features = keras.layers.MaxPooling2D()(features)
        return keras.layers.Dense(256, activation="relu")(keras.layers.Flatten()(features))
    def _build_pretrained(self, features):
        constructors = {"efficientnet": keras.applications.EfficientNetV2B0, "convnext": keras.applications.ConvNeXtTiny}
        backbone = constructors[self.configuration.architecture](include_top=False, weights="imagenet" if self.configuration.pretrained else None, input_shape=(*self._img_dim, 3), pooling="avg")
        backbone.trainable = self.configuration.fine_tuning
        return backbone(keras.layers.Concatenate()([features] * 3), training=False if self.configuration.frozen_statistics else None)
    def _build_train_model(self):
        inputs = keras.Input(shape=(*self._img_dim, 1))
        builders = {"small": self._build_small_cnn, "lopes": self._build_lopes_cnn, "dense": self._build_dense_network}
        features = builders.get(self.configuration.architecture, self._build_pretrained)(inputs)
        features = keras.layers.Dropout(self.configuration.dropout)(features)
        outputs = keras.layers.Dense(self.class_count, activation="softmax", dtype="float32")(features)
        return keras.Model(inputs, outputs)
    def _compile_train_model(self, model, total_steps=1000):
        warmup_steps = max(total_steps // 10, 1)
        schedule = keras.optimizers.schedules.CosineDecay(self.configuration.learning_rate / 20, total_steps - warmup_steps, warmup_target=self.configuration.learning_rate, warmup_steps=warmup_steps)
        if self.configuration.constant_rate:
            schedule = self.configuration.learning_rate
        optimizer = keras.optimizers.SGD(schedule, momentum=0.9, nesterov=True, weight_decay=1e-4) if self.configuration.optimizer == "sgd" else keras.optimizers.AdamW(schedule, weight_decay=1e-4)
        model.compile(loss=keras.losses.CategoricalCrossentropy(label_smoothing=self.configuration.label_smoothing), optimizer=optimizer, metrics=["accuracy"], jit_compile=True)
    def compute_class_weights(self, labels):
        counts = np.bincount(labels, minlength=self.class_count)
        weights = (counts.sum() / (self.class_count * np.maximum(counts, 1))) ** self.configuration.weight_power
        weights *= counts.sum() / (weights * counts).sum()
        return {index: float(weight) for index, weight in enumerate(weights)}
    def oversample(self, images, labels, seed):
        generator = np.random.default_rng(seed)
        largest = np.bincount(labels).max()
        selected = np.concatenate([np.resize(generator.permutation(np.flatnonzero(labels == label)), largest) for label in np.unique(labels)])
        return images[selected], labels[selected]
    def build_dataset(self, images, labels, seed):
        if self.configuration.oversampling:
            images, labels = self.oversample(images, labels, seed)
        targets = keras.utils.to_categorical(labels, self.class_count).astype("float32")
        class_weights = self.compute_class_weights(labels)
        sample_weights = np.array([class_weights[label] for label in labels], dtype="float32")
        dataset = tf.data.Dataset.from_tensor_slices((images, targets, sample_weights))
        dataset = dataset.shuffle(len(images), seed=seed).repeat().batch(self.configuration.batch_size, drop_remainder=True)
        if self.configuration.augmentation:
            augmentation = self._build_augmentation()
            dataset = dataset.map(lambda batch, target, weight: (augmentation(batch, training=True), target, weight), num_parallel_calls=4)
        return dataset.prefetch(4)
    def prepare_model(self, image_count):
        fresh_model = self._build_train_model()
        if self.model is None:
            self.model = fresh_model
            self.steps_per_epoch = round(image_count / self.configuration.batch_size)
            self._compile_train_model(self.model, self.steps_per_epoch * self.configuration.epochs)
            self.model.optimizer.build(self.model.trainable_variables)
            self.initial_optimizer_state = [np.array(variable) for variable in self.model.optimizer.variables]
            return
        self.model.set_weights(fresh_model.get_weights())
        for variable, value in zip(self.model.optimizer.variables, self.initial_optimizer_state):
            variable.assign(value)
    def fit(self, images, labels, seed, validation_data=None, extra_callbacks=()):
        keras.utils.set_random_seed(seed)
        self.prepare_model(len(images))
        callbacks = [] if validation_data is None else [ValidationScores(self, *validation_data)]
        with tf.device("/CPU:0"):
            dataset = self.build_dataset(images, labels, seed)
        return self.model.fit(dataset, steps_per_epoch=self.steps_per_epoch, epochs=self.configuration.epochs, callbacks=[*callbacks, *extra_callbacks], verbose=0).history
    def predict_batches(self, images, batch_size=64):
        padding = -len(images) % batch_size
        padded = np.concatenate([images, np.zeros((padding, *images.shape[1:]), dtype=images.dtype)])
        return np.concatenate([np.asarray(self.model.predict_on_batch(padded[start:start + batch_size])) for start in range(0, len(padded), batch_size)])[:len(images)]
    def predict_probabilities(self, images):
        return (self.predict_batches(images) + self.predict_batches(images[:, :, ::-1])) / 2
