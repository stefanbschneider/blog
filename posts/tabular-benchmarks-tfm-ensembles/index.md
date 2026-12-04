---
aliases:
- /tabular-benchmarks-tfm-ensembles
draft: true
date: '2026-12-04'
title: "Benchmarking Tabular Models and Ensembling Tabular Foundation Models"
description: Why one-off comparisons of tabular models mislead, what TabArena and BeyondArena measure, and my results on ensembling multiple tabular foundation models.
categories: [tabular data, foundation models, benchmarking, ensembling, tabarena, machine learning]
image: images/equal_budget_summary.png
---

In my [previous post](../tabular-foundation-models/), I explained what tabular foundation models (TFMs) are and compared TabPFN against gradient boosting on a single dataset.
One dataset is just an anecdote, though.
In this post, I look at how to compare tabular models systematically with the TabArena and BeyondArena benchmarks.
I then use the data from BeyondArena to answer a question I was curious about: Does it help to ensemble multiple different TFMs?

:::{.callout-tip}
## Key result
On the BeyondArena benchmark, combining different TFMs with weights fitted on validation data reduces the error of the best single TFM by about 2% on average.
At equal compute, adding a second strong TFM to TabPFN-3.5 helps much more than doubling TabPFN-3.5's own internal ensemble (about 4% vs. 0.4% lower error on small datasets).
The gains are modest, vary across datasets, and depend on the second model being strong.
All code and results are in my [beyondarena-ensemble repository](https://github.com/stefanbschneider/beyondarena-ensemble).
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

Its design addresses the pitfalls above:

* **Curated datasets:** 51 datasets that were manually selected from a much larger pool of candidates, removing tiny, duplicated, or problematic datasets.
* **Repeated splits:** Each dataset is evaluated on 9 to 30 train/test splits, so results are not driven by a single lucky split.
* **Same protocol for all models:** Each model is evaluated with its default hyperparameters, after hyperparameter tuning, and after tuning plus ensembling its tuned configurations. Tuning and model selection only use validation data from cross-validation on the training data. The test data is only used for the final score.
* **Leaderboard:** Models are ranked with an Elo score computed from pairwise comparisons across all datasets, similar to the LLM leaderboards on [LMArena](https://lmarena.ai/). It also reports other metrics like the improvability (how much worse a model is than the best one on each dataset) and the training and prediction time.

Another nice property: TabArena stores the validation and test predictions of all models and configurations.
This makes it possible to simulate new combinations of models (e.g., ensembles) afterwards, without training anything.
I use this in my experiments below.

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
At the time of writing, the BeyondArena roster contains 26 models, 18 of which are TFMs.


# My Experiments: Ensembling Tabular Foundation Models

Ensembling is one of the most reliable tricks for tabular data:
Averaging the predictions of multiple models usually beats each individual model.
TFMs already use this internally.
For example, TabPFN-3.5 runs 8 forward passes with different feature orders and preprocessing and averages them.

This raised the following questions for me:

1. Does an ensemble across different TFMs improve on the best single TFM, even though each TFM already ensembles internally?
1. Does it matter whether the combined TFMs come from the same "family" (e.g., TabPFN-3 and TabPFN-3.5) or from different ones (e.g., TabPFN-3.5 and Kumo Tabular)?
1. With a fixed compute budget, is it better to use more internal ensemble members of one TFM or to add a second TFM?

## Setup

Most of my experiments did not train or predict anything.
Instead, I reused the validation and test predictions that BeyondArena stores for all its models (71 GB in total).
I streamed them and kept only the parts I needed (4.4 GB), which made all experiments run on a 4-core machine without a GPU in under an hour.

* **Ensembling method:** I used greedy ensemble selection ([Caruana et al., 2004](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)), which TabArena also uses. It repeatedly adds the model that most improves the ensemble's validation score and thereby learns a weight per model. Weights are fitted on validation predictions only.
* **Tasks:** BeyondArena's default protocol `core2k` with 2,000 splits across 142 datasets. For the comparisons between TFMs, I used the 120 datasets (up to 100k training rows) where all 18 TFMs have predictions.
* **Statistics:** I first average the errors over the splits of a dataset, so each dataset counts once. I report the mean relative error reduction across datasets with a 95% bootstrap interval, the share of datasets that improved, and paired Wilcoxon tests (Holm-adjusted for multiple comparisons).

For the third question, the stored predictions are not enough since they only contain TabPFN's output after its internal averaging.
Here, I called the [TabPFN API](https://docs.priorlabs.ai/) with different numbers of internal ensemble members on the 84 BeyondArena datasets with at most 10k training rows (split 0).
This took 420 API calls.

The [repository's README](https://github.com/stefanbschneider/beyondarena-ensemble#readme) follows the same structure as this section, with the full tables, additional checks, and the commands to reproduce everything.

## Result 1: Ensembling across TFMs helps, with fitted weights

![Left: Error reduction of ensembles across TFMs over the best single TFM (selected per task on validation). Right: Ensembles within a TFM family vs. ensembles of the same number of TFMs from different families.](images/tfm_pools.png)

* Greedy ensemble selection over all 18 TFMs reduces the error of the best single TFM by **2.0% on average** (95% interval: 0.7% to 4.0%) and improves 73% of datasets.
* Using only one TFM per family (10 models) works just as well (1.9%).
* A simple average of all 18 TFMs with equal weights is **5.2% worse** than the best single TFM. The TFMs differ too much in quality, so the weights matter.

Details: [Step 2 in the repository](https://github.com/stefanbschneider/beyondarena-ensemble#step-2-across-tfms-or-within-one).

## Result 2: The family matters less than the strength

Combining TFMs from different families helps slightly more than combining TFMs from the same family (right side of the figure above).
However, the difference is small and only significant for one family (Kumo), and just barely.

When looking at all 153 pairs of TFMs, what really decides whether a pair helps is how strong the added model is.
Once I account for that, I could not detect any effect of the family.
All TFMs seem to make quite similar errors, presumably because they are all trained on similar synthetic data.

## Result 3: A second TFM beats more members of the same TFM

![Equal-budget comparison on the 84 small BeyondArena datasets. Each bar compares averaging TabPFN-3.5 (8 members) with another TFM against TabPFN-3.5 with 16 members. The grey bar shows the gain of going from 8 to 16 members.](images/equal_budget.png)

* TabPFN-3.5's internal ensemble is already saturated: going from 8 to 16 members lowers the error by only **0.4%** on average.
* Averaging 8 TabPFN-3.5 members with **Kumo Tabular, LimiX-2, Seldon, or TabFM** instead lowers the error by **4.0% to 4.5%** compared to 16 TabPFN-3.5 members.
* Kumo Tabular and Seldon also predict faster than 8 TabPFN-3.5 members, so the pair is not even more expensive.
* Weak partners (TabSwift, TabDPT) make the average **worse** than TabPFN-3.5 alone.

Details: [Step 3 in the repository](https://github.com/stefanbschneider/beyondarena-ensemble#step-3-more-members-of-one-tfm-or-a-second-tfm-at-equal-compute).

## Bonus: A BeyondArena Ensemble

TabArena has a "TabArena ensemble" across all its models that beats every single model.
BeyondArena does not have one yet, so I built one as well.

![Ensembles across BeyondArena models compared to the best single model per task subset (Elo, higher is better).](images/ensemble_by_subset.png)

* Ensembling all 26 models only slightly beats the best single model (Kumo Tabular) on `core2k` (Elo 1433 vs. 1415), and the difference is not significant per dataset.
* The reason: Some models (gradient-boosted trees, RealMLP, TabM) stop training early based on their validation data, which makes their validation scores too optimistic. Greedy ensemble selection trusts these scores and gives these models too much weight. The TabArena paper observed the same effect.
* Ensembling only the 18 TFMs reaches the highest overall Elo of 1484. Excluding the five early-stopping models reaches 1477.
* No ensemble wins everywhere: On large, temporal, and grouped tasks, the ensemble of all models is best by a wide margin. On tiny, small, and IID tasks, the TFM-only ensemble is best.

Details, including the full leaderboard and the ensemble weights: [Step 4 in the repository](https://github.com/stefanbschneider/beyondarena-ensemble#step-4-a-cross-model-beyondarena-ensemble).

## Limitations

These results come with some caveats:

* **Modest and variable gains:** The average gains are a few percent of error and vary a lot between datasets. In result 3, the median gain for the best partners is only 0.5% to 1%, so the mean is partly driven by datasets with large improvements.
* **Small datasets only for result 3:** The equal-budget comparison only covers TabPFN-3.5 on 84 small datasets, split 0, without text columns. These are exactly the datasets where TFMs are strongest. Other TFMs' internal ensembles may saturate later.
* **Selection on test results:** I compared several ensembles and partners on the test results. The best ones look somewhat better than they would on fresh data.
* **Compute:** An ensemble of several TFMs needs to run all of them at prediction time. In practice, this is a trade-off against latency and cost.
* **Simulation:** Except for the TabPFN API calls, everything is simulated from stored predictions. Some of these stored predictions do not exactly reproduce the hosted scores (details in the repository).


# Conclusion

Systematic benchmarks like TabArena and BeyondArena are essential to tell which tabular models are really better, since one-off comparisons are easily misleading.
Using the predictions stored by BeyondArena, I found that ensembling different TFMs with fitted weights gives a modest but consistent improvement over the best single TFM.
Spending extra compute on a second strong TFM pays off much more than adding more internal ensemble members to one TFM.
Whether the TFMs come from the same family matters much less than how strong they are.

All code, results, and further details are in my [beyondarena-ensemble repository](https://github.com/stefanbschneider/beyondarena-ensemble).


# What's Next?

* [Previous post: Understanding tabular foundation models](../tabular-foundation-models/)
* [My beyondarena-ensemble repository](https://github.com/stefanbschneider/beyondarena-ensemble) with code, results, and details
* [TabArena leaderboard](https://tabarena.ai/) and [code](https://github.com/autogluon/tabarena)
* [TabArena paper](https://arxiv.org/abs/2506.16791) by Erickson et al.
* [BeyondArena paper: "Beyond IID: How General Are Tabular Foundation Models, Really?"](https://arxiv.org/abs/2606.30410)
