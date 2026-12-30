"""Exercise 5 references for the gender CNN: "always Female" and AAM parameters + linear SVM.

Uses the .tab file of exercise 3 with the gender of each subject as label. Two evaluations of the same SVM:
split by subject (same 5 folds as cnn_emotion.py) and random split, to show how much a random split flatters
the result when photos of one person are on both sides. The PCA of the AAM was fitted on all photos.

    uv run python ../tools/aam_svm_gender.py cohn-kanade-organised-aam.tab [--out ../results/ex5]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tab_file')
    parser.add_argument('--out', default=os.path.join('..', 'results', 'ex5'))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from cnn_emotion import GenderLabels    # imported here: loads Keras

    data = pd.read_csv(args.tab_file, sep='\t')
    name, subject = data['mS#name'].values, data['D#subject'].values
    X = data[[c for c in data.columns if c[0] in 'st' and c[1:].isdigit()]].values
    y = np.array([GenderLabels._g_ck_gender_dict[GenderLabels._g_ck_genders[int(n[1:4])]] for n in name])
    order = np.argsort(name)    # file-name order, as cnn_emotion.py: the folds depend on it
    name, subject, X, y = name[order], subject[order], X[order], y[order]
    labels = GenderLabels._g_gender_labels

    lines = ['{} photos, {} subjects, {} AAM parameters; photos: '.format(len(y), len(set(subject)), X.shape[1])
             + ', '.join('{} {}'.format(l, (y == l).sum()) for l in labels)]
    always = np.full_like(y, 'Female')
    lines.append('always Female: accuracy {:.3f}, balanced accuracy {:.3f}'.format(
        accuracy_score(y, always), balanced_accuracy_score(y, always)))
    for split, cv in (('subject', StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)),
                      ('random', StratifiedKFold(n_splits=5, shuffle=True, random_state=0))):
        pred = np.empty_like(y)
        for train, test in cv.split(X, y, subject):
            pred[test] = make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, class_weight='balanced')).fit(
                X[train], y[train]).predict(X[test])
        lines.append('AAM + linear SVM, 5-fold, {} split: accuracy {:.3f}, balanced accuracy {:.3f}'.format(
            split, accuracy_score(y, pred), balanced_accuracy_score(y, pred)))
        lines.append('  confusion matrix (rows = actual, columns = predicted) {}: {}'.format(
            labels, confusion_matrix(y, pred, labels=labels).tolist()))
        pd.DataFrame({'name': name, 'subject': subject, 'true': y, 'pred': pred}).to_csv(
            os.path.join(args.out, 'aam_svm_gender.{}_5fold.csv'.format(split)), index=False)
    print('\n'.join(lines))
    with open(os.path.join(args.out, 'aam_svm_gender.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    sys.exit(main())
