# BC4.04b Machine Learning & Deep Learning project

Facial expression and gender recognition on the Cohn-Kanade dataset (USTH, Master ICT).

All scores below come from the same kind of evaluation: 5-fold cross-validation split by person, so nobody appears in both training and test. Balanced accuracy is the mean of the recalls of each class. It is the main metric because the classes are very uneven (593 of the 902 expression photos are Neutral).

## Exercises 3 and 4: facial expression (902 photos, 123 people, 7 classes)

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Always "Neutral" | 65.7% | 14.3% | |
| AAM + linear SVM (baseline) | 95.9% | 88.2% | 90.4% |
| CNN trained from scratch | 92.4% | 85.9% | 83.1% |
| CNN trained from scratch + entropy sampling | 91.6% | 86.3% | 82.7% |
| ResNet50V2, frozen, new head | 95.6% | 88.6% | 89.4% |
| **ResNet50V2, frozen, new head + entropy sampling** | 95.3% | **90.0%** | 89.1% |

There are two networks: a CNN built and trained from scratch, and a ResNet50V2 pre-trained on ImageNet with a new head. Both were tried with and without entropy sampling. Network scores are averages over several random seeds (3 for the CNN, 4 for the ResNet), because one run can differ from the next by a few points.

- **ResNet50V2 + entropy sampling against the baseline:** +1.8 points of balanced accuracy, 95% confidence interval [-2.6, +6.0]. It competes with the baseline, but this dataset is too small to prove that it is better.
- **CNN against the baseline:** lower accuracy, -3.5 points [-6.2, -1.0]. The gap in balanced accuracy, -2.3 points [-6.7, +2.3], is not conclusive.

![Recall per expression](ex4_emotion/recall_comparison.png)

**Entropy sampling:** training photos are drawn more often from the classes where the network is least certain. That uncertainty is the mean entropy of its predictions on training people held out for this purpose.

- ResNet50V2: +1.4 points of balanced accuracy [-0.1, +2.9], a likely gain. Three sampling variants were compared on these same folds, so the chosen one may look slightly better than it is.
- CNN: +0.4 points [-1.7, +2.4], no measurable gain, for a training that takes 5 times longer.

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
| `ex4_emotion/` | Model comparison, entropy experiments, predictions of every seed (`seeds/`), then one folder per network |
| `ex5_gender/` | Model comparison, then one folder per model |
| `code/` | AAM scripts, `cnn_emotion.py` with all the networks, Orange workflow, Python environment |
| `tools/` | AAM + SVM scores, comparison of cross-validation runs, saving figures without opening windows |

In each network folder, `cv/` holds one run of the 5-fold cross-validation, so its scores differ a little from the averages above. `test/` holds the final model, scored on people it never saw in training. The gender CNN and the emotion CNN with entropy sampling only have `cv/`.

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

`-A` selects the network: `EmotionCNN`, `EmotionCNNEntropy`, `EmotionResNet`, `EmotionResNetEntropy`, `GenderCNN` or `GenderResNet`. The ResNet versions download the ImageNet weights of ResNet50V2 (95 MB) on the first run.

Comparison of cross-validation runs, here the two networks with entropy sampling (`+` joins the seeds of one network):

```
uv run python ../tools/compare_cv.py ../ex4_emotion/seeds/emotion_cnn_entropy.seed0.csv+../ex4_emotion/seeds/emotion_cnn_entropy.seed1.csv+../ex4_emotion/seeds/emotion_cnn_entropy.seed2.csv ../ex4_emotion/resnet_entropy/cv/emotion_resnet_entropy.cv_predictions.csv --names "CNN,ResNet"
```

## Origin of the code

The AAM scripts, the Orange workflow and the base and sample classes of `cnn_emotion.py` are course material provided by the lecturer. The networks, the cross-validation and the scripts in `tools/` were added for this project.

## Not included

- The trained networks (`.keras`, about 35 MB each for the ResNet versions). The commands above train them again.
- The dataset, and every array, AAM model or figure that shows a participant's face or could rebuild it.
- The one-off scripts that trained the networks with several seeds, the loss and sampling experiments and the identity recognition test. Their results are in the `.txt` and `.csv` files.
