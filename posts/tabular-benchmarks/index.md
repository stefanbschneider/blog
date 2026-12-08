---
aliases:
- /tabular-benchmarks
draft: false
date: '2026-12-05'
title: "Benchmarking Tabular Models: Why One-Off Comparisons Mislead"
description: Why comparing tabular models on a few datasets is easy to get wrong, how the TabArena and BeyondArena benchmarks do it properly, and how to benchmark your own model with them.
categories: [tabular data, foundation models, benchmarking, tabarena, machine learning]
image: images/protocol.png
---

In my [previous post](../tabular-foundation-models/), I explained what tabular foundation models (TFMs) are and compared TabPFN against gradient boosting on a single dataset.
One dataset is just an anecdote, though.
In this post, I look at why such comparisons are easy to get wrong and how the TabArena and BeyondArena benchmarks compare tabular models systematically.
I also show how to read their leaderboard and how to benchmark your own model with them in a few lines of Python.

:::{.callout-note}
This is the second of three posts. The [first post](../tabular-foundation-models/) introduces TFMs. The [third post](../tfm-ensembles/) uses BeyondArena to study whether ensembling multiple TFMs helps.
:::


# Why One-Off Comparisons Mislead

Blog posts, papers, and Kaggle notebooks (including [mine](../tabular-foundation-models/)) often compare a few models on one or a few datasets.
Such comparisons are easy to get wrong:

* **Unequal tuning budgets:** A new model with carefully chosen settings is compared against baselines with default hyperparameters. Gradient boosting with defaults is much weaker than gradient boosting tuned for a few hours.
* **Dataset selection:** With a handful of datasets, it is easy to (unintentionally) pick the ones where the favorite model shines. Many popular benchmark datasets are also tiny, duplicated, or have problems like leaky features.
* **Data leakage:** Tuning hyperparameters or selecting models on the test set leads to overly optimistic results. So does preprocessing that uses statistics of the test data.
* **Too few splits:** A single train/test split is noisy. Differences of a few tenths of a percent can easily flip with another random seed.
* **Non-IID data:** Most comparisons use a random split, which assumes independent and identically distributed (IID) samples. In practice, we often predict the future from the past or new customers from known ones. A random split then overestimates how well a model works in production.

To compare models properly, we need many carefully selected datasets, a fixed protocol for tuning and evaluation that applies to all models, and repeated splits.
That is what TabArena and BeyondArena provide.


# TabArena: A Living Benchmark for Tabular Data

[TabArena](https://tabarena.ai/) ([paper](https://arxiv.org/abs/2506.16791), NeurIPS 2025 Datasets and Benchmarks Track) is a benchmark for tabular machine learning.
It is "living": the [leaderboard](https://tabarena.ai/) is updated as new models come out, and anyone can submit a model with the [open-source code](https://github.com/autogluon/tabarena).

![TabArena evaluates every model with the same protocol on many datasets and splits and ranks them on a leaderboard.](images/protocol.svg)

Its design addresses the pitfalls above:

* **Curated datasets:** 51 datasets that were manually selected from a much larger pool of candidates, removing tiny, duplicated, or problematic datasets.
* **Repeated splits:** Each dataset is evaluated on 9 to 30 train/test splits, so results are not driven by a single lucky split.
* **Same protocol for all models:** Each model is evaluated with its default hyperparameters, after hyperparameter tuning, and after tuning plus ensembling its tuned configurations. Tuning and model selection only use validation data from cross-validation on the training data. The test data is only used for the final score.
* **Leaderboard:** Models are ranked with an Elo score computed from pairwise comparisons across all datasets, similar to the LLM leaderboards on [LMArena](https://lmarena.ai/). It also reports other metrics like the improvability and the training and prediction time (more on these below).

Another nice property: TabArena stores the validation and test predictions of all models and configurations.
This makes it possible to simulate new combinations of models (e.g., ensembles) afterwards, without training anything.
I use this in my [next post](../tfm-ensembles/).

The main findings of TabArena are, roughly:

* Tuning and ensembling matter a lot, and the ranking of models changes with them. Deep learning models that are tuned and ensembled can match or beat gradient boosting.
* TFMs are very strong on the small and medium-sized datasets they support, even without any tuning.
* An ensemble across different types of models is better than any single model.


# BeyondArena: Benchmarking Beyond IID Data

TabArena, like most benchmarks, only contains IID datasets with random splits.
[BeyondArena](https://arxiv.org/abs/2606.30410) builds on the same code and goes "beyond IID":

* **142 datasets** ([on Hugging Face](https://huggingface.co/datasets/TabArena/BeyondArena)) from tiny to 1 million rows and from few to thousands of features.
* **Three types of splits:** IID (random), temporal (train on the past, predict the future), and grouped (all samples of a group, e.g., a patient or a store, are either in the training or in the test data).
* **Validation that matches the split:** For temporal and grouped tasks, the validation data used for tuning and ensembling is split the same way as the test data. Otherwise, models would be tuned for an easier problem than the one they are evaluated on.

The main finding of the BeyondArena paper: TFMs excel on tiny to medium-sized IID data, while traditional tree-based and deep learning models still dominate on non-IID, large, and high-dimensional datasets.
Since then, many new TFMs were added to the [leaderboard](https://tabarena.ai/), including TabPFN-3.5, NVIDIA's Kumo Tabular, Google's TabFM, and Seldon.
At the time of writing (December 2026), the BeyondArena leaderboard lists 36 entries: 32 models, 23 of them TFMs, and 4 systems. Systems are complete pipelines that do their own tuning and ensembling, such as the TabPFN-4-Plus API.


# How to Read the Leaderboard

The [leaderboard](https://tabarena.ai/) has a lot of numbers. These are the ones I find most useful:

* **Elo:** The main ranking. Each pair of models is compared on each dataset, and the Elo score summarizes all these "matches" like in chess. A reference model is fixed at 1000 (on TabArena, a random forest with default hyperparameters). A 100-point gap means the stronger model wins about 64% of the comparisons. The leaderboard also shows a confidence interval. Overlapping intervals are a warning sign, but they do not prove that two models are equally good: Both are evaluated on the same datasets, so a paired comparison per dataset can still find a clear difference.
* **Improvability:** How much lower the error would be on a dataset by switching to the best model there, averaged over datasets. It is easier to interpret than Elo: For a model with an improvability of 8%, the best model on each dataset has, on average, an 8% lower error.
* **Default, tuned, and tuned + ensembled:** Most models appear several times. Comparing these rows shows how much a model depends on tuning. TFMs usually only have a default entry since they are not tuned.
* **Train and predict time:** Strong models are often slow. For production use, the prediction time can matter as much as the accuracy.
* **Subsets:** BeyondArena can be filtered by dataset size (tiny to large) and split type (IID, temporal, grouped). Since the ranking changes a lot between subsets, it is worth looking at the subset closest to your own data rather than only at the overall ranking.

A note of caution: The overall ranking is an average over many different datasets.
For your specific dataset, the best model can be a different one.
The leaderboard tells you which models to try first, not which one will win.


# Benchmarking Your Own Model

TabArena is not only a leaderboard but also a Python package.
It runs models with exactly the same protocol as the leaderboard and compares them against the stored results of all other models.
So you only need to run your own model, not all the baselines.

After installing TabArena (see the [installation guide](https://github.com/autogluon/tabarena#installation)), this runs a linear model on two TabArena datasets and compares it against the leaderboard:

```python
from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.contexts import TabArenaContext

# 1. Choose the models: here "Linear" with its default config only (0 tuning configs)
experiments = TabArenaV0pt1ExperimentBundle(models=[("Linear", 0)]).build_experiments()

# 2. Run them with TabArena's protocol on the first split of two datasets
context = TabArenaContext()
context.build_and_run_jobs(
    experiments,
    expname="experiments/my_run",
    subset="lite",
    build_kwargs={"dataset_names": ["blood-transfusion-service-center", "anneal"]},
    new_result_prefix="[New] ",
)

# 3. Compare against the stored results of all other models
leaderboard = context.compare(output_dir="eval/my_run")
print(leaderboard[["method", "elo", "improvability"]].head(20))
```

This takes a few minutes on a laptop.
The leaderboard then contains a row `[New] LR (default)` next to all existing models.
To benchmark your own model, you wrap it in TabArena's model interface (based on AutoGluon) and pass it instead of `"Linear"`.
The [quickstart example](https://github.com/autogluon/tabarena/blob/main/examples/benchmarking/run_quickstart_tabarena_model.py) shows this for a custom random forest, including a search space for tuning.
`BeyondArenaContext` and `BeyondArenaExperimentBundle` work the same way for BeyondArena.

Of course, two datasets and one split are again just an anecdote.
For a meaningful result, run all datasets and splits. This takes much more compute, especially with tuning.


# Conclusion

One-off comparisons of tabular models are easy to get wrong: unequal tuning, a few hand-picked datasets, leakage, a single split, or IID splits for non-IID data.
TabArena and BeyondArena avoid these pitfalls with curated datasets, repeated splits, and the same protocol for every model.
Their leaderboard is a good starting point to choose which models to try, especially when filtered to the subset closest to your data.

In my [next post](../tfm-ensembles/), I use the predictions stored by BeyondArena to study whether ensembling multiple TFMs improves on the best single one.


# What's Next?

* [Next post: Ensembling tabular foundation models](../tfm-ensembles/)
* [Previous post: Understanding tabular foundation models](../tabular-foundation-models/)
* [TabArena leaderboard](https://tabarena.ai/) and [code](https://github.com/autogluon/tabarena)
* [TabArena paper](https://arxiv.org/abs/2506.16791) by Erickson et al.
* [BeyondArena paper: "Beyond IID: How General Are Tabular Foundation Models, Really?"](https://arxiv.org/abs/2606.30410)
