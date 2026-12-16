---
aliases:
- /tabular-foundation-models
draft: false
date: '2026-12-04'
title: "Understanding Tabular Foundation Models"
description: What tabular foundation models are, and how TabPFN beats XGBoost and CatBoost on an example dataset without any training.
categories: [tabpfn, python, tabular data, foundation models, machine learning, xgboost]
image: images/tabpfn-training.png
---

In enterprise, research, health care, finance, etc., most machine learning happens on tabular data, i.e., tables with rows (samples) and columns (features).
For years, gradient-boosted decision trees like [XGBoost](https://xgboost.readthedocs.io/), [LightGBM](https://lightgbm.readthedocs.io/), and [CatBoost](https://catboost.ai/) have been the default choice for such data.
Deep learning has been very successful for text and images, but on tables it usually could not beat a well-tuned gradient boosting model.

Tabular foundation models (TFMs) like [TabPFN](https://github.com/PriorLabs/TabPFN) take a different approach.
Over the last months, I looked into TFMs in more detail and found them quite impressive.
In this blog post, I explain what TFMs are and how they differ from the usual data science workflow.
I then show how to use TabPFN in just a few lines of Python and compare it against gradient boosting on a simple example.
In this example, TabPFN reaches on average about the same ROC AUC with 500 training samples that CatBoost only reaches with around 2,500.

:::{.callout-note}
This is the first of three posts. The [second post](../tabular-benchmarks/) looks at how to benchmark tabular models systematically. The [third post](../tfm-ensembles/) studies whether ensembling multiple TFMs can improve predictions further.
:::


# The Usual Workflow for Tabular Data

When working on a new prediction task with tabular data, the workflow typically involves selecting, training, tuning, and possibly ensembling a custom model per dataset:

1. Clean and preprocess the data, e.g., handle missing values and encode categorical features.
1. Engineer useful features.
1. Select a model, often a gradient boosting model.
1. Tune the model's hyperparameters with cross-validation.
1. Optionally, ensemble multiple tuned models.

For each new dataset, we repeat this process and train a new model from scratch.
This works well but takes time, compute, and experience.


# How Tabular Foundation Models Work

TFMs are neural networks (transformers) that are pre-trained once across many datasets and then used for new datasets without any further training.
So instead of training a new model for each dataset, we use the same pre-trained model for all datasets.

![The usual workflow for tabular data compared to a tabular foundation model.](images/workflow.svg)

Most TFMs share the following ideas:

* **Pre-training on synthetic data:** TFMs are pre-trained on millions of artificially generated datasets. These datasets are sampled from a prior over possible data-generating processes, e.g., based on random causal graphs. Hence, the name of TabPFN: prior-data fitted network (PFN). Since large and diverse collections of real tabular datasets are hard to come by, synthetic data is a practical alternative that can be generated in unlimited amounts. Notably, most TFMs do not see any real-world data during pre-training.
* **In-context learning (ICL):** To make predictions, we pass the training data together with the test samples to the model in a single forward pass. The model then predicts the test samples based on the patterns in the training data. This is similar to how a large language model (LLM) answers based on examples given in the prompt.
* **No training or tuning:** Calling `fit()` on a TFM does not train the model. It mainly stores the training data for later predictions. There is no gradient descent and no hyperparameter tuning on the dataset.

## Example: TabPFN (by Prior Labs)

Let's look at TabPFN (version 3.5 at the time of writing) as an example.
As far as I understand, most other TFMs work similarly.

![(a) TabPFN is pre-trained on synthetic datasets and then applied to unseen real-world datasets. Figure from the [TabPFN GitHub repository](https://github.com/PriorLabs/TabPFN) (Apache 2.0 license).](images/tabpfn-overview.svg)

During pre-training (left), TabPFN gets a synthetic dataset where the labels of the test samples are hidden.
It predicts these labels in a single forward pass based on the entire table and the loss compares its predictions with the true labels.
This is repeated across millions of synthetic datasets.
After pre-training (right), the model is applied to a real-world dataset in exactly the same way:
The training samples with their labels are the context and the test samples are the ones to predict.
Note that TabPFN predicts a full distribution rather than just a single value, which also gives us uncertainty estimates.

![(b) TabPFN-3.5 architecture. Figure from the [TabPFN GitHub repository](https://github.com/PriorLabs/TabPFN) (Apache 2.0 license).](images/tabpfn-architecture.svg)

Inside the model, the input table goes through three main steps:

1. **Distribution embedder:** Each column (feature) is embedded based on the distribution of its values. To keep this efficient, a small set of learned "inducing points" summarizes the training values of each column. Test values only read from these summaries and do not influence them.
1. **Row-wise attention:** All features within a row attend to each other. The result is one token per row (sample).
1. **Cross-row attention:** The training rows attend to each other and the test rows attend to the training rows. Test rows do not attend to each other, so the prediction for one test sample does not depend on the other test samples.

This way, the model can handle tables of different sizes, and its predictions do not depend on the order of the rows. To also become robust to the order of the columns and to preprocessing choices, TabPFN averages several forward passes with shuffled columns and different preprocessing (an internal ensemble).

## A Brief History of Tabular Foundation Models

TFMs evolved quickly over the last few years, from a promising proof of concept for tiny datasets to the state of the art on large benchmarks.
Here are the main milestones:

* **TabPFN v1 (2022/2023):** The original [TabPFN paper](https://arxiv.org/abs/2207.01848) (ICLR 2023) introduced the idea of pre-training a transformer on synthetic data for tabular in-context learning. It was limited to small classification tasks with up to 1,000 training samples, 100 purely numerical features without missing values, and 10 classes. Architecturally, each row (sample) was a single token and the model applied attention across rows.
* **TabPFN v2 (January 2025):** The [TabPFN paper in Nature](https://www.nature.com/articles/s41586-024-08328-6) switched to one representation per cell with two-way attention: Each cell attends to the other features in its row and then to the same feature across all rows. TabPFN v2 also added regression, categorical features, and missing values, and outperformed tuned gradient boosting on datasets with up to 10,000 samples.
* **TabICL and Mitra (2025):** Other groups started building their own TFMs. [TabICL](https://github.com/soda-inria/tabicl) by Inria found two-way attention over all cells too expensive for large datasets. Instead, it first compresses each row into a single token and then applies in-context learning across these row tokens. [Mitra](https://arxiv.org/abs/2510.21204) by Amazon kept the two-way attention of TabPFN v2 but focused on the synthetic data, pre-training on a carefully selected mixture of different priors.
* **TabPFN-2.5 (November 2025):** Scaled TabPFN to datasets with up to 50,000 rows and 2,000 features.
* **TabPFN-3 (May 2026):** Adopted a multi-stage architecture that compresses rows before in-context learning, similar to TabICL. Together with other inference optimizations, this made it up to 20x faster than TabPFN-2.5 and scaled it to datasets with up to 1 million rows. TabPFN-3.5 followed in September 2026 with better performance on non-IID data and native support for text and date features.
* **Big tech enters (2026):** Google released [TabFM](https://huggingface.co/google/tabfm-1.0.0-pytorch) in June 2026, a hybrid design combining ideas from TabPFN and TabICL, which is integrated into BigQuery. NVIDIA followed with [Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) in September 2026, released in three sizes under a license allowing commercial use.
* **TabPFN-4 (December 2026):** Scales TabPFN by another factor of 10 to datasets with up to 10 million rows. According to [Prior Labs](https://priorlabs.ai/blog-posts/tabpfn-4), it is at or near the top of TabArena and clearly ahead on benchmarks with large datasets. So far, it is only available via API, and no technical or architecture details have been published yet.

Interestingly, all of these models follow the same basic recipe: in-context learning with transformers pre-trained on synthetic data.
The main architectural trend went from one token per row (TabPFN v1), to one representation per cell (TabPFN v2), to compressing each row before attending across rows (TabICL, TabPFN-3).
The latter is much cheaper and is what made it possible to scale TFMs to much larger datasets.
Today, the models mostly differ in the details of the architecture, how the synthetic data is generated, how far they scale, and their licenses.


# Benefits, Limitations, and Active Research

## Benefits

Compared to the usual workflow, TFMs have two main benefits:

1. **Speed on new datasets:** There is no training, no hyperparameter tuning, and little or no feature engineering. We get strong predictions on a new dataset within seconds or minutes, instead of hours of tuning.
1. **Accuracy:** TFMs often generalize better than gradient boosting, especially on small to medium-sized datasets. On the [TabArena leaderboard](https://tabarena.ai/), TFMs without any tuning are on par with or better than gradient boosting models tuned for hours.

## Limitations and Active Research

TFMs are still a young field with some limitations, most of which are areas of active research:

* **Compute cost:** Predictions are slower and need more memory than with gradient boosting since the model processes the entire training data for each prediction. Ideally, TFMs run on a GPU. One approach to speed up predictions in production is to distill a TFM into a small neural network or tree ensemble.
* **Dataset size:** There are limits on how large the training data can be. TabPFN-3.5 supports up to 1 million rows and 20,000 features, with up to 6,000 features recommended. Row and feature limits trade off, so both maximums cannot necessarily be used at the same time. Still, this is a big step up from the TabPFN paper in Nature from early 2025, which focused on datasets with up to 10,000 samples, and the recently released TabPFN-4 scales to 10 million rows.
* **Non-IID data:** Most benchmarks assume independent and identically distributed (IID) samples with a random train/test split. Real-world data often has temporal shifts, groups, or other non-IID dependencies. I cover this in more detail in my [next post](../tabular-benchmarks/).
* **Multiple tables and text:** In practice, data is often spread across multiple related tables or contains free text. Relational foundation models (e.g., KumoRFM) and the text support in TabPFN-3.5 address this.
* **Licensing:** Several of the strongest TFMs come with non-commercial licenses. For example, the model weights of TabPFN 2.5 and later can be used for research and evaluation but not in production. Others, like Kumo Tabular, allow commercial use.


# Getting Started with TabPFN

TabPFN implements the familiar scikit-learn interface, so using it is straightforward. Note that the TabPFN model weights come with their own license, which is worth checking before using TabPFN commercially.

First, install it with (see [docs](https://docs.priorlabs.ai/quickstart)):

```bash
# install open-source version; runs locally
pip install tabpfn

# install latest, most powerful version via client (needs an API key)
pip install --upgrade tabpfn-client
export TABPFN_TOKEN="<your-api-key>"
```

Then we can use it like any other scikit-learn classifier:

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
# to run open-source TabPFN locally 
from tabpfn import TabPFNClassifier
# to run latest TabPFN via the API client
# from tabpfn_client import TabPFNClassifier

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

I created this [Kaggle notebook](https://www.kaggle.com/code/stefanbschneider/airline-satisfaction-tabpfn-vs-gradient-boosting) to compare TabPFN against typical gradient boosting methods (XGBoost, CatBoost, LightGBM) in terms of data handling and results.
I also included a random forest as a simple baseline.

## Setup

The notebook uses the airline passenger satisfaction data from the [Kaggle Playground Series](https://www.kaggle.com/competitions/playground-series-s6e10).
The goal is to predict whether a passenger is satisfied (binary classification) based on 21 features about the passenger and the flight, e.g., age, travel class, flight distance, delays, and ratings of different services like wifi or seat comfort.
Four features are categorical and one has a few missing values.

To keep the runtime short, I used a random subset of 10,000 rows out of the 700,000 rows in the original training data.
All models use their default hyperparameters without any tuning and are evaluated with the same 5-fold cross-validation (CV).
I measure prediction quality with ROC AUC (area under the receiver operating characteristic curve) as well as the time for fitting and predicting.
Everything ran on Kaggle with a T4 GPU, using the open-source TabPFN-3.5 model locally.

In terms of data handling, the random forest needs the most work: Missing values need to be imputed and categorical features one-hot encoded.
The gradient boosting models handle both out of the box, but need to be told which features are categorical.
TabPFN works directly on the raw data.

## Results

![Prediction quality and time per model. Mean and standard deviation over the 5 CV folds.](images/results.png)

| Model | ROC AUC | Fit time (s) | Predict time (s) |
|---|---|---|---|
| TabPFN | 0.958 ± 0.005 | 0.70 | 6.92 |
| CatBoost | 0.955 ± 0.004 | 7.11 | 0.007 |
| LightGBM | 0.954 ± 0.004 | 0.15 | 0.013 |
| RandomForest | 0.952 ± 0.007 | 0.51 | 0.057 |
| XGBoost | 0.949 ± 0.004 | 0.19 | 0.012 |

All models reach quite similar prediction quality.
TabPFN has the highest ROC AUC, followed by CatBoost.
The differences are small and within the standard deviation across folds.
This standard deviation mostly reflects that some folds are easier than others for all models, though.
Comparing the models fold by fold, TabPFN was better than all other models in each of the five folds.
The margin is small: on average 0.003 over CatBoost (0.001 to 0.004 across folds) and 0.009 over XGBoost (0.007 to 0.010).

The timings show the trade-off of TFMs nicely:
Fitting TabPFN is fast because `fit()` only stores and preprocesses the data.
The actual work happens in `predict()`, where TabPFN processes the training data together with the test samples.
Predicting 2,000 test samples took around 7 seconds, which is several hundred to a thousand times slower than for the gradient boosting models.
CatBoost takes the longest to fit, mainly because it trains 1,000 trees by default, compared to 100 trees for XGBoost and LightGBM.

## How Much Training Data Is Needed?

To see how the models compare with less data, I repeated the comparison with increasing numbers of training samples, from 100 up to 8,000 (80% of the 10,000 rows in each CV fold).

![ROC AUC vs. number of training samples. Mean and standard error over the 5 CV folds.](images/learning-curve.png)

Here, TabPFN stands out more clearly.
It has the highest ROC AUC for all training set sizes, and the gap is largest for small to medium datasets.
With just 500 training samples, TabPFN reaches an average ROC AUC of 0.95.
CatBoost needs around 2,500 samples to get there and LightGBM around 5,000. XGBoost stays just below 0.95 even with 8,000 samples.
With more training data, the other models catch up and the gap becomes smaller.

To check whether TabPFN's advantage holds for larger data, I also ran the notebook with 125,000 rows ([notebook version](https://www.kaggle.com/code/stefanbschneider/airline-satisfaction-tabpfn-vs-gradient-boosting?scriptVersionId=379991588)).
With 100,000 training samples per fold, TabPFN still had the highest ROC AUC in all five folds (0.959 vs. 0.956 for CatBoost and LightGBM).
However, predicting the 25,000 test samples per fold took around 9 minutes on the T4 GPU, compared to less than a second for the gradient boosting models.

Of course, this is just a single dataset.
The results depend on the dataset, the train/test split, how much effort went into tuning each model, and the metric we look at.
To compare different approaches properly, we need a systematic benchmark across many datasets.
This is the topic of my [next blog post](../tabular-benchmarks/).


# When to Use a TFM?

As a rough rule of thumb:

* **Try a TFM first** if you need good predictions quickly, without spending time on tuning, especially when the training data is small to medium-sized.
* **Stick with gradient boosting** if you need very fast or cheap predictions in production, have no GPU, or cannot use the TFM's license.

Note that this is changing fast.
Until recently, TFMs were mainly suitable for small datasets with IID samples.
Newer versions like TabPFN-3.5 and TabPFN-4 target large and non-IID datasets as well, although independent benchmarks still show gradient boosting and tuned deep learning models ahead on many such datasets (see my [next post](../tabular-benchmarks/)).
Still, it is worth trying TFMs even on datasets where they would have been out of reach a year ago.


# What's Next?

* [Next post: Benchmarking tabular models](../tabular-benchmarks/)
* [Third post: Ensembling tabular foundation models](../tfm-ensembles/)
* [TabPFN on GitHub](https://github.com/PriorLabs/TabPFN) and the [TabPFN docs](https://docs.priorlabs.ai/)
* [TabPFN paper in Nature](https://www.nature.com/articles/s41586-024-08328-6) by Hollmann et al.
* [TabArena leaderboard](https://tabarena.ai/) comparing tabular models across many datasets
