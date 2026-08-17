# Classification of 3D Shape Representations

These notebooks are from an introductory AI lecture in which I worked on the
classification of mechanical 3D shapes from the Engineering Shape Benchmark.
The project was split into several tasks; this repository contains my notebooks
for Task 1 and Task 3.

The project took place from April 2024 to August 2024.

The dataset used in the lecture contained 821 objects, 43 classes, and 82
precomputed shape features. For the experiments, the data was split into
training and test data with an 80:20 split that was balanced across the
classes.

## Notebooks

| Notebook | What I worked on |
| --- | --- |
| `Task01Classifier.ipynb` | Classification based on hand-crafted geometry features |
| `Task03Classifier.ipynb` | Classification based on autoencoder embeddings of projected STL models |

## Task 1

In Task 1, I treated the problem as a classical tabular classification task.
The input data consisted of geometry descriptors such as compactness, volume,
surface area, curvature, and hull-based features.

I compared several classifiers, including Decision Tree, Random Forest,
Gradient Boosted Classifier, and an MLP. I also looked at different feature
selection methods: Pearson correlation, ANOVA, Mutual Information, and Gini
importance.

The best approach in my experiments was Random Forest combined with
Gini-based feature selection. In the presentation results, this reached a test
accuracy of `0.79` after hyperparameter tuning and feature selection.

## Task 3

In Task 3, I moved away from the hand-crafted features and used learned
representations instead. The idea was to classify the objects based on the
latent space of an autoencoder.

For this, I normalized the STL meshes, projected each object from several view
directions, rasterized the projections into images, and passed these images
through a convolutional autoencoder. The resulting latent vectors were then used
as features for a Random Forest classifier.

I reused the stronger choices from Task 1: Random Forest as the classifier and
Gini importance for feature selection. The latent space had 500 features, from
which the most relevant features were selected. In the slide results, the best
Task 3 pipeline reached a test accuracy of `0.778`.

One important observation from this task was that better image reconstruction
did not automatically lead to better classification. Training the autoencoder
was also much more time-intensive than the classical feature-based approach.
Still, the latent-space approach showed that learned representations could be a
useful alternative to manually designed geometry descriptors.

## Required External Files

The notebooks expect the data and trained models in Google Drive:

- `Data_to_classif/holdout.csv`
- `Data_to_classif/engineering_shape_benchmark__purdue/`
- `Final_Models/task01_rf.sav`
- `Final_Models/task03_rf_v1.sav`
- `Final_Models/ae_v1`
- `Final_Models/gi_v1.csv`
