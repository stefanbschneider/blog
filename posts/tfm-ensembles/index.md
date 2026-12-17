---
aliases:
- /tfm-ensembles
draft: false
date: '2026-12-06'
title: "Ensembling Tabular Foundation Models"
description: Does it help to ensemble multiple tabular foundation models? My results on the BeyondArena benchmark, comparing ensembling within vs. across model families.
categories: [tabular data, foundation models, ensembling, tabpfn, tabarena, machine learning]
image: images/equal_budget_summary.png
---

Tabular foundation models (TFMs) like TabPFN already average several predictions internally.
In this post, I study whether it pays off to ensemble several *different* TFMs on top of that.
To answer this, I use the [BeyondArena](../tabular-benchmarks/#beyondarena-benchmarking-beyond-iid-data) benchmark, which stores the predictions of all its models on 142 datasets with IID, temporal, and grouped splits.
My experiments use the 26 models, 18 of them TFMs, that were on the leaderboard in mid-November 2026.

:::{.callout-note}
This is the third of three posts. The [first post](../tabular-foundation-models/) introduces TFMs and the [second post](../tabular-benchmarks/) explains how TabArena and BeyondArena benchmark tabular models.
:::

:::{.callout-tip}
## Key result
On the BeyondArena benchmark, combining different TFMs with weights fitted on validation data reduces the error of the best single TFM by about 2% on average.
At equal or lower compute, adding a second strong TFM to TabPFN-3.5 helps much more than doubling TabPFN-3.5's own internal ensemble (about 4% vs. 0.4% lower error on average on small datasets; median: 0.5% to 1% vs. 0.2%).
The gains are modest, vary across datasets, and depend on the second model being strong.
All code and results are in my [tfm-ensemble repository](https://github.com/stefanbschneider/tfm-ensemble).
:::


# Why Ensemble TFMs?

Ensembling is one of the most reliable tricks for tabular data:
Averaging the predictions of multiple models usually beats each individual model.
TFMs already use this internally.
For example, TabPFN-3.5 runs 8 forward passes with different feature orders and preprocessing and averages them.

This raised the following questions for me:

1. Does an ensemble across different TFMs improve on the best single TFM, even though each TFM already ensembles internally?
1. Does it matter whether the combined TFMs come from the same "family" (e.g., TabPFN-3 and TabPFN-3.5) or from different ones (e.g., TabPFN-3.5 and Kumo Tabular)?
1. With a fixed compute budget, is it better to use more internal ensemble members of one TFM or to add a second TFM?


# Setup

Most of my experiments did not train or predict anything.
Instead, I reused the validation and test predictions that BeyondArena stores for all its models (71 GB in total).
I streamed them and kept only the parts I needed (4.4 GB), which made all experiments run on a 4-core machine without a GPU in under an hour.

* **Ensembling method:** I used greedy ensemble selection ([Caruana et al., 2004](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf)), which TabArena also uses. It repeatedly adds the model that most improves the ensemble's validation score and thereby learns a weight per model. Weights are fitted on validation predictions only.
* **Tasks:** BeyondArena's default protocol `core2k` with 2,000 splits across 142 datasets. For the comparisons between TFMs, I used the 120 datasets (up to 100k training rows) where all 18 TFMs have predictions.
* **Statistics:** I first average the errors over the splits of a dataset, so each dataset counts once. I report the mean relative error reduction across datasets with a 95% bootstrap interval, the share of datasets that improved, and paired Wilcoxon tests (Holm-adjusted for multiple comparisons).

For the third question, the stored predictions are not enough since they only contain TabPFN's output after its internal averaging.
Here, I called the [TabPFN API](https://docs.priorlabs.ai/) (420 times) with different numbers of internal ensemble members on the 84 BeyondArena datasets with at most 10k training rows (split 0).

The [repository's README](https://github.com/stefanbschneider/tfm-ensemble#readme) follows the same structure as this section, with the full tables, additional checks, and the commands to reproduce everything.


# Results

## Result 1: Ensembling across TFMs helps, with fitted weights

![Left: Error reduction of ensembles across TFMs over the best single TFM (selected per task on validation). Right: Ensembles within a TFM family vs. ensembles of the same number of TFMs from different families.](images/tfm_pools.png)

* Greedy ensemble selection over all 18 TFMs reduces the error of the best single TFM by **2.0% on average** (95% interval: 0.7% to 4.0%) and improves 73% of datasets.
* Using only one TFM per family (10 models) works just as well (1.9%).
* A simple average of all 18 TFMs with equal weights is **5.2% worse** than the best single TFM. The TFMs differ too much in quality, so the weights matter.

Details: [Step 2 in the repository](https://github.com/stefanbschneider/tfm-ensemble#step-2-across-tfms-or-within-one).

## Result 2: The family matters less than the strength

Combining TFMs from different families helps slightly more than combining TFMs from the same family (right side of the figure above).
However, the difference is small and only significant for one family (Kumo), and just barely.

When looking at all 153 pairs of TFMs, what really decides whether a pair helps is how strong the added model is.
Once I account for that, I could not detect any effect of the family.
All TFMs make quite similar errors (their residuals correlate at about 0.95, only slightly more within a family), presumably because they are all trained on similar synthetic data.

## Result 3: A second TFM beats more members of the same TFM

![Comparison on the 84 small BeyondArena datasets. Each bar compares averaging TabPFN-3.5 (8 members) with another TFM against TabPFN-3.5 with 16 members. The grey bar shows the gain of going from 8 to 16 members.](images/equal_budget.png)

* TabPFN-3.5's internal ensemble is already saturated: going from 8 to 16 members lowers the error by only **0.4%** on average (95% interval: 0.0% to 0.9%).
* Averaging 8 TabPFN-3.5 members with **Kumo Tabular, LimiX-2, Seldon, or TabFM** instead lowers the error by **4.0% to 4.5%** on average compared to 16 TabPFN-3.5 members (95% interval for Kumo Tabular: 2.0% to 7.7%, similar for the others; median: 0.5% to 1%).
* Kumo Tabular and Seldon predict faster than 8 TabPFN-3.5 members, so these pairs cost no more than 16 TabPFN-3.5 members. LimiX-2 and TabFM are 9 to 17 times slower, so they only win at a much higher compute budget.
* Weak partners (TabSwift, TabDPT) make the average **worse** than TabPFN-3.5 alone.

Details: [Step 3 in the repository](https://github.com/stefanbschneider/tfm-ensemble#step-3-more-members-of-one-tfm-or-a-second-tfm-at-equal-compute).


# Bonus: A BeyondArena Ensemble

TabArena has a "TabArena ensemble" across all its models that beats every single model.
BeyondArena does not have one yet, so I built one as well.

![Ensembles across BeyondArena models compared to the best single model per task subset (Elo, higher is better).](images/ensemble_by_subset.png)

* Ensembling all 26 models only slightly beats the best single model (Kumo Tabular) on `core2k` (Elo 1433 vs. 1415), and the difference is not significant per dataset.
* A likely reason: Some models (gradient-boosted trees, RealMLP, TabM) stop training early based on their validation data, which makes their validation scores too optimistic. Greedy ensemble selection trusts these scores and gives these models too much weight. The TabArena paper observed the same effect.
* Ensembling only the 18 TFMs reaches the highest overall Elo of 1484 and, unlike the ensemble of all models, reduces the error of Kumo Tabular significantly (by 2.6% on average). Excluding the five early-stopping models reaches 1477.
* No ensemble wins everywhere: On large, temporal, and grouped tasks, the ensemble of all models is clearly best. On small and IID tasks, the TFM-only ensemble is best; on tiny tasks, it only ties the best single model.

Details, including the full leaderboard and the ensemble weights: [Step 4 in the repository](https://github.com/stefanbschneider/tfm-ensemble#step-4-a-cross-model-beyondarena-ensemble).


# Limitations

These results come with some caveats:

* **Modest and variable gains:** The average gains are a few percent of error and vary a lot between datasets. In result 3, the median gain for the best partners is only 0.5% to 1%, so the mean is partly driven by datasets with large improvements.
* **Small datasets only for result 3:** The equal-budget comparison only covers TabPFN-3.5 on 84 small datasets, split 0, without text columns. These are exactly the datasets where TFMs are strongest. Other TFMs' internal ensembles may saturate later.
* **Selection on test results:** I compared several ensembles and partners on the test results. The best ones look somewhat better than they would on fresh data.
* **Compute:** An ensemble of several TFMs needs to run all of them at prediction time. In practice, this is a trade-off against latency and cost.
* **Snapshot of the leaderboard:** The leaderboard has grown since my experiments, to 32 models (23 of them TFMs) and 4 systems, e.g., LightPFN-2, FirePFN, Causilo-1.5, and TabPFN-4. These newer models are not part of my experiments, so the best single model and the best partners may be different today.
* **Simulation:** Except for the TabPFN API calls, everything is simulated from stored predictions. Some of these stored predictions do not exactly reproduce the hosted scores (details in the repository).


# Conclusion

Using the predictions stored by BeyondArena, I found that ensembling different TFMs with fitted weights gives a modest but statistically significant improvement over the best single TFM on average.
Spending extra compute on a second strong TFM pays off much more than adding more internal ensemble members to one TFM.
Whether the TFMs come from the same family matters much less than how strong they are.

All code, results, and further details are in my [tfm-ensemble repository](https://github.com/stefanbschneider/tfm-ensemble).


# What's Next?

* [First post: Understanding tabular foundation models](../tabular-foundation-models/)
* [Second post: Benchmarking tabular models](../tabular-benchmarks/)
* [My tfm-ensemble repository](https://github.com/stefanbschneider/tfm-ensemble) with code, results, and details
* [TabArena leaderboard](https://tabarena.ai/) and [code](https://github.com/autogluon/tabarena)
* [TabArena paper](https://arxiv.org/abs/2506.16791) by Erickson et al.
* [BeyondArena paper: "Beyond IID: How General Are Tabular Foundation Models, Really?"](https://arxiv.org/abs/2606.30410)
