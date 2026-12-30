# BC4.04b Machine Learning & Deep Learning project

Facial expression and gender recognition on the Cohn-Kanade dataset (USTH, Master ICT).

All scores below come from the same kind of evaluation: 5-fold cross-validation split by person, so nobody appears in both training and test. Balanced accuracy is the mean of the recalls of each class. It is the main metric because the classes are very uneven (593 of the 902 expression photos are Neutral).

## Exercises 3 and 4: facial expression (902 photos, 123 people, 7 classes)

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Always "Neutral" | 65.7% | 14.3% | |
| AAM + linear SVM (baseline) | 95.9% | 88.2% | 90.4% |
| CNN trained from scratch | 92.0% | 87.3% | 83.4% |
| ResNet50V2, frozen, new head | 95.2% | 89.4% | 89.1% |
| **ResNet50V2 + entropy sampling** | **96.3%** | **91.1%** | **91.3%** |

Each network row is one run. Averaged over 4 random seeds, balanced accuracy is 90.0% with entropy sampling and 88.6% without.

The gain over the baseline is +2.9 points of balanced accuracy, with a 95% confidence interval of [-1.5, +7.4]. The network competes with the baseline, but this dataset is too small to prove that it is better.

![Recall per expression](ex4_emotion/recall_comparison.png)

**Entropy sampling:** training photos are drawn more often from the classes where the network is least certain. That uncertainty is the mean entropy of its predictions on training people held out for this purpose. Three sampling variants were compared on these same folds, so the chosen one may look slightly better than it is.

## Exercise 5: gender (920 photos, 123 people)

| Model | Accuracy | Balanced accuracy | Recall Male | Recall Female |
|---|---|---|---|---|
| Always "Female" (baseline) | 67.3% | 50.0% | 0% | 100% |
| AAM + linear SVM | 84.9% | 81.2% | 70.4% | 91.9% |
| CNN trained from scratch | 86.6% | 87.3% | 89.4% | 85.3% |
| **ResNet50V2, frozen, new head** | **94.1%** | **93.9%** | **93.4%** | **94.5%** |

![Recall per gender](ex5_gender/recall_gender.png)

With a random split instead of a split by person, the AAM + SVM jumps from 84.9% to 97.8% accuracy, because it recognises people it has already seen.

## Contents

| Folder | What is in it |
|---|---|
| `ex3_baseline/` | AAM + SVM baseline: report, confusion matrices, predictions, AAM figures |
| `ex4_emotion/` | Model comparison, entropy experiments, then one folder per network |
| `ex5_gender/` | Model comparison, then one folder per model |
| `code/` | AAM scripts, `cnn_emotion.py` with all the networks, Orange workflow, Python environment |
| `tools/` | AAM + SVM scores, comparison of cross-validation runs, saving figures without opening windows |

In each network folder, `cv/` holds the 5-fold cross-validation and `test/` holds the final model, scored on people it never saw in training. The gender CNN only has `cv/`.

## Running the code

Put the dataset folder `cohn-kanade-organised/` next to `code/`, install [uv](https://docs.astral.sh/uv/), then work from the `code` folder. New results go to `results/`.

```
cd code
uv sync
```

AAM + SVM baseline:

```
uv run python aam_pca_train.py ../cohn-kanade-organised -O cohn-kanade-organised-aam.model
uv run python aam_orange_data_builder.py cohn-kanade-organised-aam.model cohn-kanade-organised-aam.tab
uv run python ../tools/aam_svm_baseline.py cohn-kanade-organised-aam.tab
uv run python ../tools/aam_svm_gender.py cohn-kanade-organised-aam.tab
```

Networks, first the cross-validation, then the final model:

```
uv run python cnn_emotion.py ../cohn-kanade-organised -A EmotionResNetEntropy --cv 5 -O ../results/emotion_cv -M emotion_resnet_entropy
uv run python cnn_emotion.py ../cohn-kanade-organised -A EmotionResNetEntropy -O ../results/emotion -M emotion_resnet_entropy
```

`-A` selects the network: `EmotionCNN`, `EmotionResNet`, `EmotionResNetEntropy`, `GenderCNN` or `GenderResNet`. The ResNet versions download the ImageNet weights of ResNet50V2 (95 MB) on the first run.

## Origin of the code

The AAM scripts, the Orange workflow and the base and sample classes of `cnn_emotion.py` are course material provided by the lecturer. The networks, the cross-validation and the scripts in `tools/` were added for this project.

## Not included

- The trained networks (`.keras`, about 35 MB each for the ResNet versions). The commands above train them again.
- The dataset, and every array, AAM model or figure that shows a participant's face or could rebuild it.
- The one-off scripts behind the 4-seed averages, the loss and sampling experiments and the identity recognition test. Their results are in the `.txt` files.
