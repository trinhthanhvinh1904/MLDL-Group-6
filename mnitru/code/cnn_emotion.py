# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 16:59:16 2020

@author: pbourdon
"""

import os, glob, re, sys, argparse, itertools
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, sklearn.preprocessing, sklearn.model_selection, sklearn.metrics, sklearn.utils.class_weight
# TensorFlow 2.22 sur CPU : avec oneDNN, un pas à batch_size=1 prend ~5 s au lieu de ~40 ms.
# À définir avant le premier import de keras/tensorflow.
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
import keras

class KerasFaceAnalyzerBase():
    _g_ck_emotion_dict = {None:'???', 0:'Neutral', 1:'Anger', 2:'???', 3:'Disgust', 4:'Fear', 5:'Happiness', 6:'Sadness', 7:'Surprise'}
    _g_emotion_labels = ['Neutral','Anger','Disgust','Fear','Happiness','Sadness','Surprise']
    _g_emotion_map = {e:idx for idx, e in enumerate(_g_emotion_labels)}
    _g_fname_ext_model_weights = '.weights.h5'
    _g_fname_ext_model_history = '.history.csv'
    _g_fname_ext_model_per_epoch = '.epoch{epoch:02d}-loss{val_loss:.2f}.keras'
    _g_fname_ext_model = '.json'
    _g_fname_ext_model_keras = '.keras'    # format de sauvegarde Keras 3

    def __init__(self):
        self._img_dim = (64,64)
        self._data_generator_preproc = None
        self._X_train_fname = 'X_train.npy'
        self._Y_train_fname = 'Y_train.npy'
        self._X_test_fname = 'X_test.npy'
        self._Y_test_fname = 'Y_test.npy'

    @classmethod
    def _load_ck_sample(cls, path):
        basename = os.path.basename(path)
        r = re.compile(r'S(\d+)_(\d+)_(\d+)_landmarks.txt')
        res = r.findall(basename)
        assert len(res)==1, 'File does not match Cohn-Kanade pattern'
        subject_id, session_id, _ = res[0]
        subject_id = int(subject_id)
        session_id = int(session_id)
        name = basename.replace('_landmarks.txt', '')
    
        assert os.path.exists(path), 'Landmarks file {} does not exist'.format(path)
        img_path = path.replace('_landmarks.txt', '.png')
        assert os.path.exists(img_path), 'Image file {} does not exist'.format(img_path)
        img = cv2.imread(img_path, flags=cv2.IMREAD_GRAYSCALE).astype(float)/255.0

        emotion_path = path.replace('_landmarks.txt', '_emotion.txt')
        assert os.path.exists(emotion_path), 'Emotion label file {} does not exist'.format(emotion_path)
    
        with open(path, 'r') as f:
            landmarks = np.array([[float(x) for x in line.split()] for line in f])
        assert landmarks.shape[0]!=0, 'No landmark found in file {}'.format(path)
    
        with open(emotion_path, 'r') as f:
            emotion_label = cls._g_ck_emotion_dict.get(float(f.readline()))
            emotion_index = cls._g_emotion_map.get(emotion_label)
            
        return img, landmarks, emotion_index, emotion_label

    def _load_ck_data(self, input_dir):
        search_pattern = os.path.join(input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt')
        files = glob.glob(search_pattern)
        assert len(files)>0, 'No file found in input directory'
        # print('Found {} files'.format(len(files)))

        ck_data_dict = {'img':[], 'emotion_index':[], 'emotion_label':[]}
    
        n_landmarks = None
        for path in files:
            img, landmarks, emotion_index, emotion_label = self._load_ck_sample(path)
            if emotion_label not in self._g_emotion_labels: continue
            
            x_min, x_max = int(np.min(landmarks[:,0])), int(np.max(landmarks[:,0]))
            y_min, y_max = int(np.min(landmarks[:,1])), int(np.max(landmarks[:,1]))
            img_crop = img[y_min:y_max, x_min:x_max]
            img_crop = cv2.resize(img_crop, self._img_dim)

            if n_landmarks is None: n_landmarks = landmarks.shape[0]
            assert landmarks.shape[0]==n_landmarks, 'Mismatch in number of landmarks'

            if keras.backend.image_data_format() == 'channels_last':
                img_crop = img_crop.reshape(img_crop.shape[0], img_crop.shape[1], 1)    # tensorflow
            elif keras.backend.image_data_format() == 'channels_first':
                img_crop = img_crop.reshape(1, img_crop.shape[0], img_crop.shape[1])    # theano
            ck_data_dict['img'].append(img_crop)
            ck_data_dict['emotion_index'].append(emotion_index)
            ck_data_dict['emotion_label'].append(emotion_label)
            
        return ck_data_dict
    
    def prepare_data(self, input_dir, output_dir):
        print('Loading data...')
        ck_data_df = pd.DataFrame.from_dict(self._load_ck_data(input_dir))
        print('Found {} samples'.format(len(ck_data_df)))
        print(ck_data_df['emotion_label'].value_counts().apply(lambda x: '{:.2f}%'.format(x/len(ck_data_df)*100)))

        print('Normalizing...')
        # create min max normalized column
        X = np.asarray(ck_data_df['img'].values.tolist())
        X = X.reshape(len(X), -1)
        min_max_scaler = sklearn.preprocessing.MinMaxScaler()
        X_min_max = min_max_scaler.fit_transform(X)
        if keras.backend.image_data_format() == 'channels_last':
            ck_data_df['normalized_img'] = [arr.reshape(self._img_dim[0], self._img_dim[1], 1) for arr in X_min_max]    # tensorflow
        elif keras.backend.image_data_format() == 'channels_first':
            ck_data_df['normalized_img'] = [arr.reshape(1, self._img_dim[0], self._img_dim[1]) for arr in X_min_max]    # theano

        print('Splitting for cross-validation...')
        X = np.array(ck_data_df['normalized_img'].values.tolist())
        y = np.array(ck_data_df['emotion_index'].values.tolist())
        assert len(X)==len(y), 'Groundtruth error'
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=.3, random_state=42)
        print('Training Set: {} samples'.format(len(X_train)))
        print('Test Set: {} samples'.format(len(X_test)))

        print('Saving Keras-compliant data (one-hot encoded)...')
        Y_train = keras.utils.to_categorical(y_train, num_classes=len(self._g_emotion_labels))
        Y_test = keras.utils.to_categorical(y_test, num_classes=len(self._g_emotion_labels))
        print('X:', X_train.shape, X_test.shape)
        print('Y:', Y_train.shape, Y_test.shape)

        for arr, fn in ((X_train, self._X_train_fname), (Y_train, self._Y_train_fname), (X_test, self._X_test_fname), (Y_test, self._Y_test_fname)):
            path = os.path.join(output_dir, fn)
            print('{}'.format(path))
            np.save(path, arr)

    def _load_training_data(self, output_dir):
        print('Loading training data...')
        X_train = np.load(os.path.join(output_dir, self._X_train_fname))
        Y_train = np.load(os.path.join(output_dir, self._Y_train_fname))
        return X_train, Y_train

    def _load_test_data(self, output_dir):
        print('Loading test data...')
        X_test = np.load(os.path.join(output_dir, self._X_test_fname))
        Y_test = np.load(os.path.join(output_dir, self._Y_test_fname))
        return X_test, Y_test

    def _build_train_model(self):
        raise NotImplementedError('Keras model architecture needs to be implemented') 

    def _compile_train_model(self, model):
        raise NotImplementedError('Keras model compilation needs to be implemented') 
    
    def _build_data_generator(self, output_dir):
        X_train, Y_train = self._load_training_data(output_dir)

        print('Building image data generator...')
        # keras.backend.set_image_data_format('channels_last')
        # Keras 3 : ImageDataGenerator n'existe plus, l'augmentation se fait avec des couches
        # (les images sont déjà normalisées entre 0 et 1 : plus de rescale).
        data_generator = keras.Sequential([
            keras.layers.RandomRotation(10/360),        # rotation_range=10 (degrés)
            keras.layers.RandomTranslation(0.2, 0.2),   # height/width_shift_range=0.2
            keras.layers.RandomZoom(0.2),               # remplace shear_range=0.2
            keras.layers.RandomFlip('horizontal'),      # horizontal_flip=True
        ], name='data_augmentation')
        if self._data_generator_preproc is not None:
            data_generator.add(keras.layers.Lambda(self._data_generator_preproc))
        print(data_generator(X_train[:1].astype('float32'), training=True).shape)

        return data_generator

    def train(self, output_dir, model_fname, epochs=5):
        X_train, Y_train = self._load_training_data(output_dir)
        balance = [np.sum(Y_train[:,i])/Y_train.shape[0] for i in range(len(self._g_emotion_labels))]
        for e, b in zip(self._g_emotion_labels, balance):
            print('{}: {:.2f}%'.format(e, 100*b))

        data_generator = self._build_data_generator(output_dir)

        print('Building model...')
        model = self._build_train_model()
        self._compile_train_model(model)
        print(model.summary())

        print('Training...')
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path+self._g_fname_ext_model_history
        model_cb = keras.callbacks.ModelCheckpoint(filepath=model_path+self._g_fname_ext_model_per_epoch)
        history_cb = keras.callbacks.CSVLogger(history_path, separator=",", append=False)

        history = model.fit(X_train, Y_train, verbose=1, shuffle=True, epochs=epochs, validation_split=.2, callbacks=[model_cb, history_cb])

        print('Saving model...')
        with open(model_path+self._g_fname_ext_model, 'w') as json_file:
            json_file.write(model.to_json())
        model.save_weights(model_path+self._g_fname_ext_model_weights)
        model.save(model_path+self._g_fname_ext_model_keras)

    def _plot_confusion_matrix(self, cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
        plt.figure()
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title if not normalize else title+' (normalized)')
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)
    
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            value = cm[i, j] if not normalize else '{:.2f}%'.format(100*cm[i, j])
            plt.text(j, i, value, horizontalalignment='center', color='red' if cm[i, j] > thresh else 'black')
    
        plt.tight_layout()
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        
    def display_results(self, output_dir, model_fname):
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path+self._g_fname_ext_model_history

        print('Loading model...')
        # with open(model_path+self._g_fname_ext_model, 'r') as json_file:
        #     model = keras.models.model_from_json(json_file.read())
        # model.load_weights(model_path+self._g_fname_ext_model_weights)
        model = keras.models.load_model(model_path+self._g_fname_ext_model_keras)
        self._compile_train_model(model)

        print('Loading training history...')
        history = pd.read_csv(history_path, sep=',', engine='python')

        plt.figure()
        plt.plot(history['epoch'], history['accuracy'])
        plt.plot(history['epoch'], history['val_accuracy'])
        plt.title('model accuracy')
        plt.ylabel('accuracy')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.show()

        plt.figure()
        plt.plot(history['epoch'], history['loss'])
        plt.plot(history['epoch'], history['val_loss'])
        plt.title('model loss')
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.show()

        X_train, Y_train = self._load_training_data(output_dir)
        print('Evaluating model on train data...')
        score = model.evaluate(X_train, Y_train, verbose=0)
        print("%s: %.2f%%" % ('accuracy', score[1]*100))

    def test(self, output_dir, model_fname):
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path+self._g_fname_ext_model_history

        print('Loading model...')
        model = keras.models.load_model(model_path+self._g_fname_ext_model_keras)
        self._compile_train_model(model)

        X_test, Y_test = self._load_test_data(output_dir)
        print('Evaluating model on test data...')
        score = model.evaluate(X_test, Y_test, verbose=0)
        print("%s: %.2f%%" % ('accuracy', score[1]*100))

        print('Computing confusion matrix on test data...')
        Y_test_pred = model.predict(X_test)
        Y_test_pred = np.argmax(Y_test_pred, axis=1)
        Y_test = np.argmax(Y_test, axis=1)
        
        Y_test_pred = [self._g_emotion_labels[y] for y in Y_test_pred]
        Y_test = [self._g_emotion_labels[y] for y in Y_test]
        confusion_matrix = sklearn.metrics.confusion_matrix(Y_test, Y_test_pred, labels=self._g_emotion_labels)
        print('Confusion matrix:\n', confusion_matrix)
        # accuracy = sklearn.metrics.accuracy_score(Y_test, Y_test_pred)
        # print('Accuracy: {:.2f}%'.format(100*accuracy))
        self._plot_confusion_matrix(confusion_matrix, self._g_emotion_labels, normalize=False)
        self._plot_confusion_matrix(confusion_matrix, self._g_emotion_labels, normalize=True)

class MyKerasFaceAnalyzer(KerasFaceAnalyzerBase):
    def _build_train_model(self):
        if keras.backend.image_data_format() == 'channels_last':
            input_shape=(self._img_dim[0], self._img_dim[1], 1)
        elif keras.backend.image_data_format() == 'channels_first':
            input_shape=(1, self._img_dim[0], self._img_dim[1])
        
        model = keras.models.Sequential([keras.Input(shape=input_shape)])
        model.add(keras.layers.Flatten())   # fix: without it Dense outputs (64, 64, 7) instead of (7,)
        model.add(keras.layers.Dense(len(self._g_emotion_labels), activation='softmax'))

        return model

    def _compile_train_model(self, model):
        model.compile(loss='categorical_crossentropy', optimizer='adadelta', metrics=['accuracy'])


class _RandomVersionDataset(keras.utils.PyDataset):
    """Training batches where each face appears once per epoch, as a random one of its versions
    (clean or augmented), with its class weight as sample weight.

    With sampling_weight, an epoch is drawn at random with replacement instead, in proportion to these weights:
    same number of photos per epoch, but some photos are seen more often than others."""

    def __init__(self, versions, Y, sample_weight, batch_size, seed, sampling_weight=None, **kwargs):
        super().__init__(**kwargs)
        self._p = None if sampling_weight is None else sampling_weight / np.sum(sampling_weight)
        self._versions, self._Y, self._sw, self._batch_size = versions, Y, sample_weight.astype(np.float32), batch_size
        self._rng = np.random.default_rng(seed)
        self.epochs_seen = 0
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self._Y) / self._batch_size))

    def on_epoch_end(self):
        self.epochs_seen += 1
        n = len(self._Y)
        self._order = self._rng.permutation(n) if self._p is None else self._rng.choice(n, n, p=self._p)
        self._version = self._rng.integers(0, self._versions.shape[1], len(self._Y))

    def __getitem__(self, i):
        idx = self._order[i*self._batch_size:(i+1)*self._batch_size]
        return self._versions[idx, self._version[idx]], self._Y[idx], self._sw[idx]


class EmotionCNN(KerasFaceAnalyzerBase):
    """Exercise 4: CNN facial expression classifier.

    Each change answers a problem found when running the base class:

    - Face alignment with the eye landmarks (rotation + scale): eyes always land on the same pixels.
      Base: landmark bounding box stretched to 64x64, so head tilt and face proportions vary.
    - Per-image standardisation (lighting). Base: per-pixel min-max fitted on train + test together.
    - Split by subject (StratifiedGroupKFold): one person is never in both train and test.
      Base: random split, so the neutral and peak frames of one person land on both sides.
    - Validation set = held-out training subjects, used for early stopping and learning-rate decay.
    - Class weights against imbalance (Neutral is 66% of the samples), also applied to the validation
      loss so that early stopping watches the same objective as training.
    - Data augmentation that is actually applied (base builds it but model.fit never uses it), done
      at alignment time: random rotation / scale / shift of the eye-based transform, one warp from
      the full-resolution image, random mirror. Keras augmentation layers were tried first: chained,
      they resample the 64x64 image 3 times and blur it, so the net trains on blurred faces and is
      tested on sharp ones (train 51% vs 83% without them after 20 epochs).
    - Small VGG-style CNN (3 blocks of 2 conv + BatchNorm, dropout, global average pooling), Adam.
    """

    _eye_dist_ratio = 0.31   # inter-eye distance, as a fraction of the output width
    _eye_y_ratio = 0.29      # height of the eyes, as a fraction of the output height
    _augment_ranges = {'angle': 10.0,     # degrees, +/-
                       'scale': 0.08,     # relative, +/-
                       'shift': 0.05}     # fraction of the output size, +/- in x and y
    _n_augmented = 8                      # augmented versions per training face (plus the clean one)

    def __init__(self, img_size=64, seed=0, batch_size=32, learning_rate=1e-3):
        super().__init__()
        self._img_dim = (img_size, img_size)
        self._seed = seed
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._subjects_train_fname = 'subjects_train.npy'
        self._names_test_fname = 'names_test.npy'
        self._X_train_aug_fname = 'X_train_aug.npy'

    # ---------------------------------------------------------------- data
    def _align_face(self, img, landmarks, rng=None):
        """Similarity transform putting the eye centres at fixed positions, then crop to img_size.

        With rng, the transform is randomly perturbed (augmentation) and the face may be mirrored.
        """
        size = self._img_dim[0]
        big = 4 * size   # warp at 4x then downsample with INTER_AREA (no aliasing)
        left_eye = landmarks[36:42].mean(axis=0)    # eye on the left of the image
        right_eye = landmarks[42:48].mean(axis=0)
        dx, dy = right_eye - left_eye
        angle = np.degrees(np.arctan2(dy, dx))
        scale = self._eye_dist_ratio * big / np.hypot(dx, dy)
        shift = np.zeros(2)
        if rng is not None:
            r = self._augment_ranges
            angle += rng.uniform(-r['angle'], r['angle'])
            scale *= 1 + rng.uniform(-r['scale'], r['scale'])
            shift = rng.uniform(-r['shift'], r['shift'], 2) * big
        center = (left_eye + right_eye) / 2
        M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
        M[0, 2] += 0.5 * big - center[0] + shift[0]
        M[1, 2] += self._eye_y_ratio * big - center[1] + shift[1]
        face = cv2.warpAffine(img.astype(np.float32), M, (big, big), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        face = cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)
        if rng is not None and rng.random() < 0.5:
            face = face[:, ::-1]   # mirror: expressions are (nearly) symmetric
        return face

    def _sample_label(self, path, emotion_index, emotion_label):
        """Class index of one sample, or None to skip it (subclasses can predict something else)."""
        return emotion_index if emotion_label in self._g_emotion_labels else None

    def _load_dataset(self, input_dir):
        """Faces in file-name order: X (n, h, w, 1) aligned, X_aug (n, n_augmented, h, w, 1) augmented,
        labels y, subject groups and sample names."""
        assert keras.backend.image_data_format() == 'channels_last', 'channels_last expected (TensorFlow)'
        search_pattern = os.path.join(input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt')
        files = sorted(glob.glob(search_pattern))
        assert len(files) > 0, 'No file found in input directory'
        rng = np.random.default_rng(self._seed)
        X, X_aug, y, groups, names = [], [], [], [], []
        for path in files:
            img, landmarks, emotion_index, emotion_label = self._load_ck_sample(path)
            label = self._sample_label(path, emotion_index, emotion_label)
            if label is None:
                continue
            X.append(self._align_face(img, landmarks)[..., np.newaxis])
            X_aug.append([self._align_face(img, landmarks, rng)[..., np.newaxis] for _ in range(self._n_augmented)])
            y.append(label)
            name = os.path.basename(path).replace('_landmarks.txt', '')
            names.append(name)
            groups.append('Subject{:02d}'.format(int(name[1:4])))   # same group names as the AAM .tab file
        X_aug = np.array(X_aug)
        X_aug = self._standardize(X_aug.reshape((-1,) + X_aug.shape[2:])).reshape(X_aug.shape)
        return self._standardize(np.array(X)), X_aug, np.array(y), np.array(groups), np.array(names)

    @staticmethod
    def _standardize(X):
        """Per-image zero mean, unit variance: removes global lighting and contrast differences."""
        mean = X.mean(axis=(1, 2, 3), keepdims=True)
        std = X.std(axis=(1, 2, 3), keepdims=True)
        return ((X - mean) / (std + 1e-6)).astype(np.float32)

    def _subject_folds(self, y, groups, n_folds):
        """Stratified folds with no subject in two folds (same folds as tools/aam_svm_baseline.py)."""
        cv = sklearn.model_selection.StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=self._seed)
        y_names = np.array(self._g_emotion_labels)[y]   # stratify on names: same encoding as Orange (alphabetical)
        return list(cv.split(np.zeros(len(y)), y_names, groups))

    def _print_class_counts(self, y):
        counts = np.bincount(y, minlength=len(self._g_emotion_labels))
        print(', '.join('{} {}'.format(l, c) for l, c in zip(self._g_emotion_labels, counts)))

    def prepare_data(self, input_dir, output_dir, n_folds=4, test_fold=0):
        """Align faces, then hold out one subject-independent fold (1/n_folds of the data) as test set."""
        print('Loading and aligning faces...')
        X, X_aug, y, groups, names = self._load_dataset(input_dir)
        print('Found {} samples from {} subjects'.format(len(X), len(set(groups))))
        self._print_class_counts(y)
        train, test = self._subject_folds(y, groups, n_folds)[test_fold]
        assert not set(groups[train]) & set(groups[test]), 'Subject in both train and test'
        print('Training Set: {} samples, {} subjects'.format(len(train), len(set(groups[train]))))
        print('Test Set: {} samples, {} subjects'.format(len(test), len(set(groups[test]))))
        n_classes = len(self._g_emotion_labels)
        os.makedirs(output_dir, exist_ok=True)
        for arr, fn in ((X[train], self._X_train_fname),
                        (keras.utils.to_categorical(y[train], n_classes), self._Y_train_fname),
                        (X[test], self._X_test_fname),
                        (keras.utils.to_categorical(y[test], n_classes), self._Y_test_fname),
                        (groups[train], self._subjects_train_fname),
                        (names[test], self._names_test_fname),
                        (X_aug[train], self._X_train_aug_fname)):
            np.save(os.path.join(output_dir, fn), arr)
        self._save_examples(X[train][:16], y[train][:16], os.path.join(output_dir, 'aligned_faces.png'),
                            'Aligned, standardised network inputs ({}x{})'.format(*self._img_dim))
        self._save_examples(np.concatenate([X[train][:1], X_aug[train][0, :7], X[train][1:2], X_aug[train][1, :7]]),
                            np.repeat(y[train][:2], 8), os.path.join(output_dir, 'augmented_faces.png'),
                            'Augmentation: clean face then 7 random versions (rotation, scale, shift, mirror)')

    def _save_examples(self, X, y, path, title):
        fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
        for ax, img, label in zip(axes.flat, X, y):
            ax.imshow(img[..., 0], cmap='gray')
            ax.set_title(self._g_emotion_labels[label], fontsize=9)
            ax.axis('off')
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        plt.close(fig)

    # --------------------------------------------------------------- model
    def _build_train_model(self):
        L = keras.layers
        inputs = keras.Input(shape=(self._img_dim[0], self._img_dim[1], 1))
        x = inputs
        for filters in (32, 64, 128):
            for _ in range(2):
                x = L.Conv2D(filters, 3, padding='same', use_bias=False)(x)
                x = L.BatchNormalization(momentum=0.9)(x)   # default 0.99 lags with ~20 steps per epoch
                x = L.ReLU()(x)
            x = L.MaxPooling2D()(x)
            x = L.Dropout(0.25)(x)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(0.5)(x)
        outputs = L.Dense(len(self._g_emotion_labels), activation='softmax')(x)
        return keras.Model(inputs, outputs, name='emotion_cnn')

    def _compile_train_model(self, model):
        model.compile(loss='categorical_crossentropy', optimizer=keras.optimizers.Adam(self._learning_rate),
                      metrics=['accuracy'])

    def _class_weights(self, y):
        """Square root of the 'balanced' weights (n / (k * n_c)): full weights make one Fear face count
        24x a Neutral one and slow training down (40 epochs: val balanced accuracy 0.60 vs 0.73 with sqrt)."""
        classes = np.arange(len(self._g_emotion_labels))
        weights = np.sqrt(sklearn.utils.class_weight.compute_class_weight('balanced', classes=classes, y=y))
        weights /= np.mean(weights[y])   # average sample weight 1: same loss scale as unweighted
        print('class weights: ' + ', '.join('{} {:.2f}'.format(l, w) for l, w in zip(self._g_emotion_labels, weights)))
        return weights

    def _embed(self, X):
        """What _fit trains on: the images themselves here, frozen backbone features in EmotionResNet."""
        return X

    def _export_model(self, model):
        """Model from image to class probabilities, given the model returned by _fit."""
        return model

    def _class_entropy(self, X, X_aug, Y, groups, epochs):
        """None: every photo is seen once per epoch (see EntropySampling)."""
        return None

    def _fit(self, X, X_aug, Y, groups, epochs, history_path=None, verbose=2):
        class_entropy = self._class_entropy(X, X_aug, Y, groups, epochs)
        return self._train_network(X, X_aug, Y, groups, epochs, class_entropy, history_path, verbose)

    def _train_network(self, X, X_aug, Y, groups, epochs, class_entropy=None, history_path=None, verbose=0):
        """Train with a validation set made of held-out subjects; return the model of the best epoch."""
        keras.utils.set_random_seed(self._seed)
        y = np.argmax(Y, axis=1)
        train, val = self._subject_folds(y, groups, 6)[0]    # ~1/6 of the training subjects for validation
        weights = self._class_weights(y[train])
        model = self._build_train_model()
        self._compile_train_model(model)
        callbacks = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True),
                     keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-5)]
        if history_path is not None:
            callbacks.append(keras.callbacks.CSVLogger(history_path, separator=',', append=False))
        versions = np.concatenate([X[train][:, np.newaxis], X_aug[train]], axis=1)   # clean + augmented
        data = _RandomVersionDataset(versions, Y[train], weights[y[train]], self._batch_size, self._seed,
                                     sampling_weight=None if class_entropy is None else class_entropy[y[train]])
        model.fit(data, validation_data=(X[val], Y[val], weights[y[val]]), epochs=epochs,
                  callbacks=callbacks, verbose=verbose)
        return model

    def train(self, output_dir, model_fname, epochs=150):
        X_train, Y_train = self._load_training_data(output_dir)
        X_train_aug = np.load(os.path.join(output_dir, self._X_train_aug_fname))
        groups = np.load(os.path.join(output_dir, self._subjects_train_fname))
        self._print_class_counts(np.argmax(Y_train, axis=1))
        model_path = os.path.join(output_dir, model_fname)
        model = self._fit(self._embed(X_train), self._embed(X_train_aug), Y_train, groups, epochs,
                          history_path=model_path+self._g_fname_ext_model_history)
        model = self._export_model(model)
        model.summary()
        print('Saving model...')
        with open(model_path+self._g_fname_ext_model, 'w') as json_file:
            json_file.write(model.to_json())
        model.save_weights(model_path+self._g_fname_ext_model_weights)
        model.save(model_path+self._g_fname_ext_model_keras)

    # ---------------------------------------------------------- evaluation
    def _report(self, y_true, y_pred, title):
        labels = self._g_emotion_labels
        cm = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=range(len(labels)))
        lines = [title,
                 'accuracy = {:.3f}   balanced accuracy (mean recall per class) = {:.3f}'.format(
                     sklearn.metrics.accuracy_score(y_true, y_pred), sklearn.metrics.balanced_accuracy_score(y_true, y_pred)),
                 'confusion matrix (rows = actual, columns = predicted): ' + ', '.join(labels)]
        width = max(len(l) for l in labels)
        lines += ['  {:>{w}} '.format(l, w=width) + ' '.join('{:5d}'.format(v) for v in row) for l, row in zip(labels, cm)]
        lines.append(sklearn.metrics.classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels,
                                                           digits=3, zero_division=0))
        return '\n'.join(lines), cm

    def _save_report(self, text, cm, path_prefix, title):
        print(text)
        with open(path_prefix + '.report.txt', 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        self._plot_confusion_matrix(cm, self._g_emotion_labels, normalize=True, title=title)
        plt.savefig(path_prefix + '.confusion.png', dpi=110, bbox_inches='tight')

    def test(self, output_dir, model_fname):
        model_path = os.path.join(output_dir, model_fname)
        model = keras.models.load_model(model_path+self._g_fname_ext_model_keras)
        X_test, Y_test = self._load_test_data(output_dir)
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        text, cm = self._report(np.argmax(Y_test, axis=1), y_pred, 'Test set (subjects never seen in training): {} samples'.format(len(X_test)))
        self._save_report(text, cm, model_path + '.test', 'Test set')

    def cross_validate(self, input_dir, output_dir, model_fname, n_folds=5, epochs=150):
        """Subject-independent k-fold CV: every sample is predicted once by a model that never saw its subject."""
        X, X_aug, y, groups, names = self._load_dataset(input_dir)
        X, X_aug = self._embed(X), self._embed(X_aug)
        Y = keras.utils.to_categorical(y, len(self._g_emotion_labels))
        y_pred = np.full_like(y, -1)
        fold_of = np.full_like(y, -1)
        for k, (train, test) in enumerate(self._subject_folds(y, groups, n_folds)):
            print('=== fold {}/{}: {} train, {} test samples'.format(k+1, n_folds, len(train), len(test)))
            model = self._fit(X[train], X_aug[train], Y[train], groups[train], epochs,
                              history_path=os.path.join(output_dir, '{}.fold{}.history.csv'.format(model_fname, k+1)),
                              verbose=0)
            y_pred[test] = np.argmax(model.predict(X[test], verbose=0), axis=1)
            fold_of[test] = k
            print('    fold accuracy {:.3f}, balanced {:.3f}'.format(
                sklearn.metrics.accuracy_score(y[test], y_pred[test]),
                sklearn.metrics.balanced_accuracy_score(y[test], y_pred[test])))
        model_path = os.path.join(output_dir, model_fname)
        pd.DataFrame({'name': names, 'subject': groups, 'fold': fold_of,
                      'true': [self._g_emotion_labels[i] for i in y],
                      'pred': [self._g_emotion_labels[i] for i in y_pred]}).to_csv(model_path + '.cv_predictions.csv', index=False)
        text, cm = self._report(y, y_pred, 'Subject-independent {}-fold cross-validation: {} samples'.format(n_folds, len(y)))
        self._save_report(text, cm, model_path + '.cv', '{}-fold CV by subject'.format(n_folds))


class EmotionResNet(EmotionCNN):
    """Exercise 4, transfer learning: frozen ImageNet ResNet50V2 + small trained head.

    Data, folds, augmentation, class weights and reports are those of EmotionCNN. Differences:

    - Backbone = ResNet50V2 cut after stage conv4 (not the last layer: conv5 is specialised in ImageNet
      objects; inner validation balanced accuracy 0.58 with conv5, 0.73 with conv4, both averaged).
    - The 5x5 grid of conv4 is kept instead of global average pooling: faces are aligned, so 'where'
      (mouth, eyes, brows) matters (0.73 averaged -> 0.86 with the grid).
    - Head: standardisation, 1x1 convolution to 64 channels, dropout, softmax. About 77k trained weights.
    - The backbone never changes, so its features are computed once and only the head is trained on them.
    - No early stopping: number of epochs fixed by inner validation, so all training subjects are used.
    """

    _backbone_layer = 'conv4_block6_out'

    def __init__(self, img_size=160, seed=0, batch_size=64, learning_rate=1e-3, head_epochs=100):
        super().__init__(img_size=img_size, seed=seed, batch_size=batch_size, learning_rate=learning_rate)
        self._head_epochs = head_epochs
        self._backbone = None

    def _load_dataset(self, input_dir):
        X, X_aug, y, groups, names = super()._load_dataset(input_dir)
        return X, X_aug.astype(np.float16), y, groups, names    # half the memory and disk space

    def _get_backbone(self):
        """Standardised grey image -> conv4 feature grid (weights downloaded once to ~/.keras/models)."""
        if self._backbone is None:
            net = keras.applications.ResNet50V2(weights='imagenet', include_top=False, input_shape=self._img_dim + (3,))
            net = keras.Model(net.input, net.get_layer(self._backbone_layer).output, name='resnet50v2_conv4')
            net.trainable = False
            inputs = keras.Input(shape=self._img_dim + (1,))
            x = keras.ops.clip(0.5 * inputs, -1, 1)              # ResNet50V2 expects values in [-1, 1]...
            x = keras.layers.Concatenate()([x, x, x])            # ... and 3 channels
            self._backbone = keras.Model(inputs, net(x, training=False), name='backbone')
        return self._backbone

    def _embed(self, X):
        """Backbone features of images (n, h, w, 1) or of versions (n, v, h, w, 1)."""
        lead = X.shape[:-3]
        X = X.reshape((-1,) + X.shape[-3:])
        net = self._get_backbone()
        F = [np.asarray(net(X[i:i+64].astype(np.float32), training=False)).astype(np.float16) for i in range(0, len(X), 64)]
        F = np.concatenate(F)
        return F.reshape(lead + F.shape[1:])

    def _build_head(self, F):
        L, l2 = keras.layers, keras.regularizers.L2(1e-3)
        norm = L.Normalization(axis=(1, 2, 3))                   # statistics of the training faces only
        norm.adapt(F.astype(np.float32))
        inputs = keras.Input(shape=F.shape[1:])
        x = norm(inputs)
        x = L.Dropout(0.2)(x)
        x = L.Conv2D(64, 1, activation='relu', kernel_regularizer=l2)(x)
        x = L.Flatten()(x)
        x = L.Dropout(0.5)(x)
        outputs = L.Dense(len(self._g_emotion_labels), activation='softmax', kernel_regularizer=l2)(x)
        model = keras.Model(inputs, outputs, name='head')
        self._compile_train_model(model)
        return model

    def _train_network(self, F, F_aug, Y, groups, epochs):
        return self._train_head(F, F_aug, Y, epochs)     # no validation set: the subjects are not needed

    def _train_head(self, F, F_aug, Y, epochs, class_entropy=None, verbose=0, **kwargs):
        keras.utils.set_random_seed(self._seed)
        y = np.argmax(Y, axis=1)
        versions = np.concatenate([F[:, np.newaxis], F_aug], axis=1)
        data = _RandomVersionDataset(versions, Y, self._class_weights(y)[y], self._batch_size, self._seed,
                                     sampling_weight=None if class_entropy is None else class_entropy[y])
        model = self._build_head(F)
        model.fit(data, epochs=epochs, verbose=verbose, **kwargs)
        return model

    def _fit(self, F, F_aug, Y, groups, epochs, history_path=None, verbose=2):
        """Train the head on every training subject. With history_path, a first run that leaves 1/6 of the
        subjects out records the train / validation learning curves; it does not influence the final head."""
        epochs = min(epochs, self._head_epochs)
        class_entropy = self._class_entropy(F, F_aug, Y, groups, epochs)
        if history_path is not None:
            train, val = self._subject_folds(np.argmax(Y, axis=1), groups, 6)[0]
            self._train_head(F[train], F_aug[train], Y[train], epochs, class_entropy, verbose, validation_data=(F[val], Y[val]),
                             callbacks=[keras.callbacks.CSVLogger(history_path, separator=',', append=False)])
        return self._train_head(F, F_aug, Y, epochs, class_entropy, verbose)

    def _export_model(self, model):
        inputs = keras.Input(shape=self._img_dim + (1,))
        full = keras.Model(inputs, model(self._get_backbone()(inputs)), name='emotion_resnet')
        self._compile_train_model(full)
        return full


class EntropySampling():
    """Entropy-based sampling (put it before EmotionCNN or EmotionResNet in the bases): photos of the classes the
    network is unsure about are drawn more often, instead of every photo once per epoch. The class weights of
    the loss are kept.

    The entropy H(p) = -sum p log2(p) of a prediction is 0 when the network is certain. It is measured on
    subjects left out of the training part (4 inner folds): on photos already learnt it is close to 0 for
    every class. The test subjects are never used.
    """

    _entropy_floor = 0.1    # minimum, as a fraction of the highest class entropy: no class is forgotten

    def _class_entropy(self, X, X_aug, Y, groups, epochs):
        y = np.argmax(Y, axis=1)
        P = np.zeros(Y.shape)
        for train, val in self._subject_folds(y, groups, 4):
            P[val] = self._train_network(X[train], X_aug[train], Y[train], groups[train], epochs).predict(X[val], verbose=0)
        return self._entropy_per_class(P, y)

    def _entropy_per_class(self, P, y):
        entropy = -np.sum(P * np.log2(np.clip(P, 1e-12, 1)), axis=1)
        class_entropy = np.array([entropy[y == c].mean() for c in range(P.shape[1])])
        print('class entropy (bits): ' + ', '.join('{} {:.2f}'.format(l, h) for l, h in zip(self._g_emotion_labels, class_entropy)))
        return np.maximum(class_entropy, self._entropy_floor * class_entropy.max())


class EmotionCNNEntropy(EntropySampling, EmotionCNN):
    """EmotionCNN with entropy-based sampling.

    3 seeds, same 5 folds: balanced accuracy 85.9 -> 86.3, 95% CI of the difference [-1.7, +2.4], accuracy
    92.4 -> 91.6: no measurable gain, unlike EmotionResNetEntropy. Training takes 5 times longer.
    """


class EmotionResNetEntropy(EntropySampling, EmotionResNet):
    """EmotionResNet with entropy-based sampling.

    4 seeds, same 5 folds: Anger +4, Fear +2, Sadness +4 points of recall, Neutral -1; balanced accuracy
    88.6 -> 90.0, 95% CI of the difference [-0.1, +2.9]: a likely gain, not a proven one. Without the class
    weights, or with the entropy measured on training photos after every epoch, there is no gain.
    """


class GenderLabels():
    """Exercise 5: replaces the expression labels by the gender of the subject (put it before EmotionCNN or
    EmotionResNet in the bases). Faces, augmentation, networks, class weights and reports stay the same.

    Gender is a property of the person, not of the photo: splitting by subject matters even more than for
    expressions. With a random split the network can recognise the person and return his or her known gender.
    """

    _g_ck_gender_dict = {0:'Male', 1:'Female'}
    # subject number (SXXX in the file names) -> gender, given in the worksheet (cohn_kanade_gender_update.py)
    _g_ck_genders = {5:1, 10:1, 11:1, 14:1, 22:1, 26:1, 28:1, 29:1, 32:1, 34:1, 35:1, 37:0, 42:1, 44:0,
                     45:0, 46:1, 50:0, 51:1, 52:1, 53:0, 54:0, 55:1, 56:0, 57:1, 58:0, 59:1, 60:1, 61:1,
                     62:0, 63:0, 64:0, 65:1, 66:1, 67:1, 68:1, 69:1, 70:1, 71:1, 72:1, 73:0, 74:1, 75:0,
                     76:1, 77:1, 78:1, 79:1, 80:1, 81:0, 82:0, 83:1, 84:1, 85:1, 86:1, 87:1, 88:0, 89:0,
                     90:1, 91:1, 92:0, 93:0, 94:1, 95:1, 96:0, 97:0, 98:1, 99:0, 100:1, 101:0, 102:1, 103:1,
                     104:1, 105:0, 106:1, 107:0, 108:1, 109:1, 110:1, 111:1, 112:1, 113:0, 114:1, 115:1, 116:0, 117:1,
                     118:0, 119:0, 120:0, 121:1, 122:1, 124:1, 125:1, 126:0, 127:1, 128:1, 129:1, 130:1, 131:0, 132:0,
                     133:1, 134:0, 135:0, 136:1, 137:1, 138:1, 139:1, 147:1, 148:1, 149:1, 151:1, 154:1, 155:1, 156:1,
                     157:1, 158:1, 160:0, 501:1, 502:1, 503:1, 504:0, 505:0, 506:0, 895:1, 999:1}
    _g_gender_labels = ['Male','Female']
    _g_emotion_labels = _g_gender_labels    # class names used by the parent classes: 2 outputs instead of 7

    def _sample_label(self, path, emotion_index, emotion_label):
        return self._g_ck_genders[int(os.path.basename(path)[1:4])]    # every photo is usable, whatever its expression


class GenderCNN(GenderLabels, EmotionCNN):
    """Exercise 5: the CNN of exercise 4, trained from scratch on gender."""


class GenderResNet(GenderLabels, EmotionResNet):
    """Exercise 5: frozen ResNet50V2 of exercise 4 + a head trained on gender (same settings, not re-tuned)."""


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(description='CNN facial analysis')
    parser.add_argument('input_dir', help='input directory')
    parser.add_argument('-O', '--output_dir', type=str, default=None, help='output directory')
    parser.add_argument('-M', '--model_fname', type=str, default=None, help='model filename')
    parser.add_argument('-E', '--epochs', type=int, default=150, help='maximum number of epochs (default 150, early stopping)')
    parser.add_argument('-A', '--analyzer', default='EmotionResNetEntropy', choices=sorted(_g_analyzers),
                        help='classifier class (default EmotionResNetEntropy, the final version of exercise 4)')
    parser.add_argument('--cv', type=int, default=0, metavar='K',
                        help='run subject-independent K-fold cross-validation instead of one train/test split')

    if len(sys.argv)==1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir) if args.output_dir is not None else os.path.curdir
    model_fname = args.model_fname if args.model_fname is not None else 'cnn_face_emotion.model'
    epochs = args.epochs
    os.makedirs(output_dir, exist_ok=True)

    analyzer = _g_analyzers[args.analyzer]()   # fix: was KerasFaceAnalyzerBase(), whose model is not implemented

    if args.cv:
        analyzer.cross_validate(input_dir, output_dir, model_fname, n_folds=args.cv, epochs=epochs)
        return
    analyzer.prepare_data(input_dir, output_dir)
    analyzer.train(output_dir, model_fname, epochs=epochs)
    analyzer.display_results(output_dir, model_fname)
    analyzer.test(output_dir, model_fname)

_g_analyzers = {'MyKerasFaceAnalyzer': MyKerasFaceAnalyzer, 'EmotionCNN': EmotionCNN, 'EmotionResNet': EmotionResNet,
                'EmotionCNNEntropy': EmotionCNNEntropy, 'EmotionResNetEntropy': EmotionResNetEntropy,
                'GenderCNN': GenderCNN, 'GenderResNet': GenderResNet}

if __name__ == '__main__':
    main(sys.argv)



    
