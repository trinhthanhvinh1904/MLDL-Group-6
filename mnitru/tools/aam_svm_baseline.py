"""Exercise 3 baseline: AAM parameters + SVM, scored like the cohn-kanade-organised-aam-emotion.ows workflow.

Reproduces the workflow with Orange's scripting API, so the numbers can be checked without the GUI:
    File -> Select Rows (emotion is not '???') -> Select Columns (class: emotion) -> SVM -> Test & Score

Workflow settings (read from the .ows file): linear SVM, C=1, iteration limit 100, Orange's own
normalisation; Test & Score = stratified 2-fold cross-validation.

A second evaluation splits by subject (no person in both train and test folds): the photos of one
person share identity, lighting and camera, so a random split overestimates accuracy. This is the
fairer reference for the CNN of exercise 4.

    uv run python ../tools/aam_svm_baseline.py cohn-kanade-organised-aam.tab [--out ../results/ex3_baseline]
"""
import argparse
import os
import sys
import textwrap

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

import Orange  # noqa: E402
from Orange.classification import SVMLearner  # noqa: E402
from Orange.data import Domain, Table  # noqa: E402
from Orange.evaluation import CrossValidation  # noqa: E402

ORANGE_RANDOM_STATE = 42  # the seed Orange's Test & Score widget uses


def load_workflow_data(tab_file):
    """File -> Select Rows (emotion is not '???') -> Select Columns (class: emotion; name, subject as metas)."""
    table = Table.from_file(tab_file)
    domain = table.domain
    emotion = domain['emotion']
    keep = np.array([emotion.str_val(v) != '???' for v in table.get_column('emotion')])
    table = table[keep]
    features = [v for v in domain.variables + domain.metas if v.name[0] in 'st' and v.name[1:].isdigit()]
    metas = [domain['name'], domain['subject']]
    new_domain = Domain(features, class_vars=domain['emotion'], metas=metas)
    table = table.transform(new_domain)
    # purge_classes=True in Select Rows: drop the now-unused '???' value
    from Orange.preprocess.remove import Remove
    table = Remove(class_flags=Remove.RemoveUnusedValues)(table)
    return table


def plot_confusion(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(row_pct, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, '{}\n{:.0%}'.format(cm[i, j], row_pct[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if row_pct[i, j] > 0.5 else 'black')
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def report(name, y_true, y_pred, labels, out_prefix, lines):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    acc = np.trace(cm) / cm.sum()
    bal = balanced_accuracy_score(y_true, y_pred)
    lines.append('=' * 78)
    lines.append(name)
    lines.append('accuracy (CA) = {:.3f}   balanced accuracy (mean recall per class) = {:.3f}'.format(acc, bal))
    lines.append('confusion matrix (rows = actual, columns = predicted): ' + ', '.join(labels))
    width = max(len(l) for l in labels)
    for label, row in zip(labels, cm):
        lines.append('  {:>{w}} '.format(label, w=width) + ' '.join('{:5d}'.format(x) for x in row))
    lines.append(classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels, digits=3,
                                       zero_division=0))
    title = '\n'.join(textwrap.wrap(name, 60)) + '\nCA {:.1%}, balanced accuracy {:.1%}'.format(acc, bal)
    plot_confusion(cm, labels, title, out_prefix + '.png')
    return acc, bal


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tab_file', help='.tab file from aam_orange_data_builder.py')
    parser.add_argument('--out', default=os.path.join('..', 'results', 'ex3_baseline'),
                        help='output folder (default: ../results/ex3_baseline)')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = load_workflow_data(args.tab_file)
    labels = list(data.domain.class_var.values)
    y = data.Y.astype(int)
    # Subject names ('Subject05'...), not Orange's value indices: the fold assignment depends on the group
    # names, and these are the ones cnn_emotion.py uses, so both scripts get the same 5 folds.
    subject_var = data.domain['subject']
    subjects = np.array([subject_var.str_val(s) for s in data.get_column('subject')])
    lines = ['Orange {} - {} samples after removing "???", {} features, {} subjects'.format(
        Orange.version.version, len(data), len(data.domain.attributes), len(set(subjects)))]
    counts = np.bincount(y, minlength=len(labels))
    lines.append('class counts: ' + ', '.join('{} {}'.format(l, c) for l, c in zip(labels, counts)))
    majority = labels[int(np.argmax(counts))]
    lines.append('trivial baseline "always {}": accuracy {:.3f}, balanced accuracy {:.3f}'.format(
        majority, counts.max() / counts.sum(), 1 / len(labels)))

    # 1) Exactly the workflow: Orange SVM (linear, C=1, max 100 iterations), stratified 2-fold CV
    learner = SVMLearner(kernel='linear', C=1.0, max_iter=100)
    cv = CrossValidation(k=2, stratified=True, random_state=ORANGE_RANDOM_STATE)
    res = cv(data, [learner])
    report('Workflow settings: linear SVM C=1, max_iter=100, stratified 2-fold CV (random split)',
           res.actual.astype(int), res.predicted[0].astype(int), labels,
           os.path.join(args.out, 'confusion_workflow_2fold'), lines)

    # 2) and 3) Same classifier with 5 folds, random split vs split by subject (no person in both train and test)
    X = data.X
    splits = {
        'random': ('Same SVM, stratified 5-fold CV (random split)', 'confusion_random_5fold',
                   StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y)),
        'subject': ('Same SVM, subject-independent 5-fold CV (no subject in both train and test)',
                    'confusion_subject_5fold',
                    StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X, y, subjects)),
    }
    for title, filename, folds in splits.values():
        pred = np.empty_like(y)
        for train, test in folds:
            model = make_pipeline(StandardScaler(), SVC(kernel='linear', C=1.0, max_iter=100))
            model.fit(X[train], y[train])
            pred[test] = model.predict(X[test])
        report(title, y, pred, labels, os.path.join(args.out, filename), lines)
        names = [str(n) for n in data.get_column('name')]
        with open(os.path.join(args.out, filename.replace('confusion_', 'predictions_') + '.csv'), 'w') as f:
            f.write('name,subject,true,pred\n')
            for n, s, t, p in zip(names, subjects, y, pred):
                f.write('{},{},{},{}\n'.format(n, s, labels[t], labels[p]))

    text = '\n'.join(lines)
    with open(os.path.join(args.out, 'baseline_report.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(text)
    print('... results written to {}'.format(os.path.abspath(args.out)))


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore', category=FutureWarning)
    sys.exit(main())
