---
aliases:
- /tabular-foundation-models
draft: true
date: '2026-11-27'
title: "Understanding Tabular Foundation Models"
description: My notes for understanding tabular foundation models and comparing them hands-on against typical gradient boosting.
categories: [tabpfn, python, tabular data, foundation models, machine learning, xgboost]
image: images/tabpfn.png
---

In enterprise, research, health care, finance, etc., most machine learning happens on tabular data, i.e., tables with rows (samples) and columns (features).
For years, gradient-boosted decision trees like [XGBoost](https://xgboost.readthedocs.io/), [LightGBM](https://lightgbm.readthedocs.io/), and [CatBoost](https://catboost.ai/) have been the default choice for such data.
Deep learning has been very successful for text and images, but on tables it usually could not beat a well-tuned gradient boosting model.

Tabular foundation models (TFMs) like [TabPFN](https://github.com/PriorLabs/TabPFN) take a different approach.
Over the last months, I looked into TFMs in more detail and found them quite impressive.
In this blog post, I explain what TFMs are and how they differ from the usual data science workflow.
I then show how to use TabPFN in just a few lines of Python and compare it against gradient boosting on a simple example.

:::{.callout-note}
This is the first of two posts. In the second post (WIP), I look at how to benchmark tabular models systematically and how ensembling multiple TFMs can improve predictions further.
:::


# The Usual Workflow for Tabular Data

When working on a new prediction task with tabular data, the workflow typically looks like this:

1. Clean and preprocess the data, e.g., handle missing values and encode categorical features.
1. Engineer useful features.
1. Select a model, often a gradient boosting model.
1. Tune the model's hyperparameters with cross-validation.
1. Optionally, ensemble multiple tuned models.

For each new dataset, we repeat this process and train a new model from scratch.
This works well but takes time, compute, and experience.


# What Are Tabular Foundation Models?

TFMs are neural networks (transformers) that are pre-trained once across many datasets and then used for new datasets without any further training.

## How TabPFN Works

For TabPFN (version 3.5 at the time of writing), this works roughly as follows:

* **Pre-training on synthetic data:** TabPFN is trained on millions of artificially generated datasets. These datasets are sampled from a prior over possible data-generating processes, e.g., based on random causal graphs. Hence, the name prior-data fitted network (PFN). Notably, TabPFN does not see any real-world data during pre-training. Since large and diverse collections of real tabular datasets are hard to come by, TFMs are pre-trained on synthetic data, which can be generated in unlimited amounts.
* **In-context learning (ICL):** To make predictions, we pass the training data together with the test samples to the model in a single forward pass. The model then predicts the test samples based on the patterns in the training data. This is similar to how a large language model (LLM) answers based on examples given in the prompt.
* **No training or tuning:** Calling `fit()` on TabPFN does not train the model. It mainly stores the training data for later predictions. There is no gradient descent and no hyperparameter tuning on the dataset.

<!-- TODO: add images/nature-fig1.png (Fig. 1 from the Nature paper) and double-check that the paper is CC BY 4.0 -->

![Overview of TabPFN. Figure 1 from [Hollmann et al., Nature 2025](https://www.nature.com/articles/s41586-024-08328-6), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).](images/nature-fig1.png)

The figure from the TabPFN paper in Nature shows both steps.
During pre-training, TabPFN repeatedly gets a synthetic dataset, where the labels of some samples are hidden, and learns to predict these hidden labels from the remaining samples.
After pre-training, the model can be applied to a real-world dataset in the same way: The training samples with labels are the context and the test samples are the ones to predict.
Inside the model, each cell of the table gets its own representation.
The attention layers then alternate between attending across the features of a sample (row) and across the samples of a feature (column).
This way, the model can handle tables of different sizes and does not depend on the order of rows or columns.

## Benefits and Downsides

![The usual workflow for tabular data compared to a tabular foundation model.](images/workflow.svg)

So instead of training a new model for each dataset, we use the same pre-trained model for all datasets.
This has two main benefits:

1. **Speed on new datasets:** There is no feature engineering, no training, and no hyperparameter tuning. We get strong predictions on a new dataset within seconds or minutes, instead of hours of tuning.
1. **Accuracy:** TFMs often generalize better than gradient boosting, especially on small to medium-sized datasets. On the [TabArena leaderboard](https://tabarena.ai/), TFMs without any tuning are on par with or better than gradient boosting models tuned for hours.

The downsides are cost and scale.
Predictions are slower and need more memory than with gradient boosting since the model processes the entire training data for each prediction.
Ideally, TabPFN runs on a GPU.
There are also limits on how large the training data can be.
TabPFN-3.5 supports up to 1 million rows and 20,000 features, with up to 6,000 features recommended.
Row and feature limits trade off, so both maximums cannot necessarily be used at the same time.
For comparison, the TabPFN paper in Nature from early 2025 focused on datasets with up to 10,000 samples.

Note that the model weights of newer TabPFN versions (2.5 and later) are released under non-commercial licenses.
They can be used for research and evaluation but not in production.

## A Growing Family of TFMs

TabPFN is not the only TFM anymore.
Especially in recent months, several large companies released their own TFMs:

* [TabPFN](https://github.com/PriorLabs/TabPFN) by Prior Labs, which started the field and has been updated regularly since (v2, 2.5, 3, 3.5).
* [TabICL](https://github.com/soda-inria/tabicl) by Inria, which focuses on scaling to larger datasets more efficiently.
* [TabFM](https://huggingface.co/google/tabfm-1.0.0-pytorch) by Google Research, released in June 2026 and also integrated into BigQuery.
* [Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) by NVIDIA, released in September 2026 in three sizes and under a license allowing commercial use.

<!-- TODO: optionally add Mitra (Amazon), LimiX, TabDPT -->

Interestingly, all of them follow the same recipe as TabPFN: in-context learning with transformers pre-trained purely on synthetic data.
They mostly differ in architecture, how the synthetic data is generated, and how they scale to larger datasets.

## Limitations and Active Research

TFMs are still a young field.
Current limitations and areas of active research include:

* **Scale and speed:** Very large datasets with millions of rows still do not fit into the model's context. Also, predictions are expensive. One approach is to distill a TFM into a small neural network or tree ensemble for fast predictions in production.
* **Beyond IID data:** Most benchmarks assume independent and identically distributed (IID) samples with a random train/test split. Real-world data often has temporal shifts, groups, or other dependencies. I cover this in more detail in my next post.
* **Multiple tables and text:** In practice, data is often spread across multiple related tables or contains free text. Relational foundation models (e.g., KumoRFM) and text support in TabPFN-3.5 address this.
* **Licensing:** Several of the strongest TFMs come with non-commercial licenses, which limits their use in practice.


# Getting Started with TabPFN

TabPFN implements the familiar scikit-learn interface, so using it is straightforward. Note that the TabPFN model weights come with their own license, which is worth checking before using TabPFN commercially.

First, install it with (see [docs](https://docs.priorlabs.ai/quickstart)):

```bash
# install open-source version; runs locally
pip install tabpfn

# install latest, most powerfull version via client (needs an API key)
pip install --upgrade tabpfn-client
export TABPFN_TOKEN="<your-api-key>"
```

Then we can use it like any other scikit-learn classifier:

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from tabpfn import TabPFNClassifier

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = TabPFNClassifier()
# fit() is mainly kept for consistency with sklearn API. It does NOT train anything on this dataset
clf.fit(X_train, y_train)
# predict() or predict_proba() runs the actual in-context learning
proba = clf.predict_proba(X_test)[:, 1]

print("ROC AUC:", roc_auc_score(y_test, proba))
```

That's it! No preprocessing pipeline and no hyperparameter tuning.
`TabPFNRegressor` works the same way for regression tasks.


# Example: TabPFN vs. Gradient Boosting

To see how TabPFN compares to gradient boosting models in practice, I extended my [Kaggle notebook on airline passenger satisfaction](https://www.kaggle.com/code/stefanbschneider/airline-satisfaction-ml-cookbook).
The notebook previously compared XGBoost, LightGBM, and CatBoost. Now, it also includes TabPFN.

<!-- TODO: describe dataset (rows, features, target) and setup (subsample size, CV, metric, hardware) -->

<!-- TODO: results figure, e.g., ROC AUC vs. training set size per model, plus fit and predict time -->

<!-- TODO: results table -->

<!-- TODO: short discussion of results -->

Of course, this is just a single dataset.
The results depend on the dataset, the train/test split, how much effort went into tuning each model, and the metric we look at.
To compare different approaches properly, we need a systematic benchmark across many datasets.
This is the topic of my [next blog post](TODO).


# What's Next?

* [Next post: Benchmarking tabular models and ensembling TFMs](TODO)
* [TabPFN on GitHub](https://github.com/PriorLabs/TabPFN) and the [TabPFN docs](https://docs.priorlabs.ai/)
* [TabPFN paper in Nature](https://www.nature.com/articles/s41586-024-08328-6) by Hollmann et al.
* [TabArena leaderboard](https://tabarena.ai/) comparing tabular models across many datasets
