"""Compare subject-independent CV runs sample by sample (same samples, same folds).

    uv run python ../tools/compare_cv.py <run1.csv> <run2.csv> [...] --names "AAM + SVM,CNN,..." [--out figure.png]

A run trained with several seeds is given as seed0.csv+seed1.csv+...: its scores are the mean over the seeds.

Every CSV needs name, subject, true, pred columns. The script checks that all runs used the same
samples and the same 5 folds, prints per-class recall side by side, then a 95% confidence interval on
each difference: subjects (not photos) are resampled, because photos of one person are not independent.
"""
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

LABEL_SETS = [['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise'], ['Male', 'Female']]


def scores(cm):
    """accuracy, balanced accuracy, macro-F1 from confusion matrices (..., k, k), rows = actual."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    recall = tp / np.maximum(cm.sum(-1), 1)
    f1 = 2 * tp / np.maximum(cm.sum(-1) + cm.sum(-2), 1)
    return np.stack([tp.sum(-1) / cm.sum((-2, -1)), recall.mean(-1), f1.mean(-1)], -1), recall


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', nargs='+')
    parser.add_argument('--names', default='AAM + SVM,CNN', help='comma-separated run names')
    parser.add_argument('--out', default=None, help='bar chart output path')
    args = parser.parse_args()
    names = args.names.split(',')
    assert len(names) == len(args.csv) >= 2, 'one name per CSV file, at least two runs'
    runs = [[pd.read_csv(p).set_index('name') for p in paths.split('+')] for paths in args.csv]    # [run][seed]
    ref = runs[0][0]
    runs = [[r.loc[ref.index] for r in seeds] for seeds in runs]
    # Folds recomputed exactly as tools/aam_svm_baseline.py does (its CSV has no fold column)
    fold = np.empty(len(ref), dtype=int)
    for k, (_, test) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(
            np.zeros(len(ref)), np.unique(ref['true'], return_inverse=True)[1], ref['subject'])):
        fold[test] = k
    for n, r in ((n, r) for n, seeds in zip(names, runs) for r in seeds):
        assert len(r) == len(ref) and (r['true'] == ref['true']).all() and (r['subject'] == ref['subject']).all(), n
        assert 'fold' not in r or (r['fold'].values == fold).all(), '{}: different folds'.format(n)
    print('same samples, labels, subjects and folds: yes ({} photos, {} subjects)'.format(len(ref), ref['subject'].nunique()))
    if max(map(len, runs)) > 1:
        print('mean over the seeds: ' + ', '.join('{} {}'.format(n, len(seeds)) for n, seeds in zip(names, runs)))

    LABELS = next(ls for ls in LABEL_SETS if set(ref['true']) <= set(ls))
    # One confusion matrix per run, seed and subject: cms[run] = (seeds, subjects, k, k)
    k = len(LABELS)
    code = {l: i for i, l in enumerate(LABELS)}
    subj = np.unique(ref['subject'], return_inverse=True)[1]
    cms = [np.zeros((len(seeds), subj.max() + 1, k, k), dtype=int) for seeds in runs]
    for c, seeds in zip(cms, runs):
        for s, r in enumerate(seeds):
            np.add.at(c[s], (subj, r['true'].map(code).values, r['pred'].map(code).values), 1)
    total, recall = (np.stack(v) for v in zip(*((t.mean(0), r.mean(0)) for t, r in (scores(c.sum(1)) for c in cms))))

    print('{:18s}'.format('recall') + ''.join('{:>16s}'.format(n) for n in names) + '     n')
    for j, l in enumerate(LABELS):
        print('{:18s}'.format(l) + ''.join('{:16.1%}'.format(v) for v in recall[:, j]) + '{:6d}'.format((ref['true'] == l).sum()))
    metrics = ['accuracy', 'balanced accuracy', 'macro-F1']
    for m, metric in enumerate(metrics):
        print('{:18s}'.format(metric) + ''.join('{:16.1%}'.format(v) for v in total[:, m]))

    if max(map(len, runs)) == 1 and (ref.groupby('subject')['true'].nunique() == 1).all():    # label of the person (gender): one vote per person
        truth = ref.groupby('subject')['true'].first()
        print('per person, majority vote of the photos:')
        for n, (r,) in zip(names, runs):
            ok = (r['pred'] == r['true']).groupby(r['subject']).mean() > 0.5    # a tie counts as wrong
            print('  {}: {}/{} correct ({:.1%}); '.format(n, ok.sum(), len(ok), ok.mean())
                  + ', '.join('{} {}/{}'.format(l, ok[truth == l].sum(), (truth == l).sum()) for l in LABELS)
                  + '; wrong: ' + ', '.join(ok.index[~ok]))

    draws = np.random.default_rng(0).multinomial(subj.max() + 1, np.ones(subj.max() + 1) / (subj.max() + 1), size=5000)
    boot = np.stack([np.mean([scores(np.tensordot(draws, c, axes=(1, 0)))[0] for c in seeds], axis=0) for seeds in cms])
    print('\ndifference in points [95% CI, 5000 bootstrap draws of subjects]')
    for i in range(1, len(runs)):
        for j in range(i):
            d = 100 * (boot[i] - boot[j])
            lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
            print('{} - {}: '.format(names[i], names[j]) + ', '.join('{} {:+.1f} [{:+.1f}, {:+.1f}]'.format(
                metric, 100 * (total[i, m] - total[j, m]), lo[m], hi[m]) for m, metric in enumerate(metrics)))

    if args.out:
        fig, ax = plt.subplots(figsize=((9 if k > 2 else 7.5) * max(1, len(runs) / 2.8), 4))
        x, w = np.arange(k), 0.8 / len(runs)
        for i, n in enumerate(names):
            bars = ax.bar(x + (i - (len(runs) - 1) / 2) * w, recall[i], w * 0.95, label='{} (balanced {:.1%})'.format(n, total[i, 1]))
            ax.bar_label(bars, labels=['{:.0%}'.format(v) for v in recall[i]], fontsize=6.5, padding=1)
        ax.set_xticks(x, ['{}\n(n={})'.format(l, (ref['true'] == l).sum()) for l in LABELS], fontsize=8)
        ax.set_ylabel('recall')
        ax.set_ylim(0, 1.12)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=len(runs), fontsize=8, frameon=False)
        ax.set_title('Recall per class, subject-independent 5-fold CV (same folds)', fontsize=10)
        fig.tight_layout()
        fig.savefig(args.out, dpi=120)
        print('... figure saved:', args.out)


if __name__ == '__main__':
    sys.exit(main())
