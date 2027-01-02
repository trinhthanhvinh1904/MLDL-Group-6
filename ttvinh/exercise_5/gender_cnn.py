import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
import cv2
import keras
import numpy as np
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "exercise_4"))
from expression_cnn import Configuration, ExpressionAnalyzer
GENDER_TABLE = runpy.run_path(str(Path(__file__).resolve().with_name("cohn_kanade_gender_update.py")))
@dataclass(frozen=True)
class GenderConfiguration(Configuration):
    crop_margin: float = 1.15
    upward_shift: float = 0.0
class GenderAnalyzer(ExpressionAnalyzer):
    _g_gender_labels = GENDER_TABLE["_g_gender_labels"]
    def __init__(self, configuration, class_count=None):
        super().__init__(configuration, class_count or len(self._g_gender_labels))
    def crop_face(self, image, landmarks):
        if not self.configuration.square_crop:
            return super().crop_face(image, landmarks)
        low, high = landmarks.min(axis=0), landmarks.max(axis=0)
        side = (high - low).max()
        center = (low + high) / 2 - [0, self.configuration.upward_shift * side]
        scale = self._img_dim[0] / (self.configuration.crop_margin * side)
        offset = np.array(self._img_dim) / 2 - scale * center
        transform = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
        return cv2.warpAffine(image, transform, self._img_dim, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    def _build_pretrained(self, features):
        return self._build_levi_cnn(features) if self.configuration.architecture == "levi" else super()._build_pretrained(features)
    def _build_levi_cnn(self, features):
        features = keras.layers.Rescaling(1 / 127.5, offset=-1)(features)
        for filters, kernel_size, strides in ((96, 7, 4), (256, 5, 1), (384, 3, 1)):
            features = keras.layers.Conv2D(filters, kernel_size, strides=strides, padding="same", use_bias=False, kernel_initializer="he_normal")(features)
            features = keras.layers.Activation("relu")(keras.layers.BatchNormalization()(features))
            features = keras.layers.MaxPooling2D(3, strides=2, padding="same")(features)
        features = keras.layers.Flatten()(features)
        for _ in range(2):
            features = keras.layers.Dropout(0.5)(keras.layers.Dense(512, activation="relu")(features))
        return features
    def load_samples(self, **options):
        images, samples = super().load_samples(**options)
        samples = samples.rename(columns={"label": "expression"}).drop(columns="label_index")
        samples["label_index"] = samples["subject"].map(GENDER_TABLE["_g_ck_genders"]).astype(int)
        samples["label"] = samples["label_index"].map(GENDER_TABLE["_g_ck_gender_dict"])
        return images, samples
