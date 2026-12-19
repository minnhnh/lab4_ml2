# Random Forest and Decision Tree Comparison

**Random Forest and comparison section: Nguyễn Hoàng Anh (2410064)**

## Materials and Methods

### Data and shared protocol

On Spambase [1], a classifier has to separate spam from ordinary mail using 57 numeric features. Of the 4,601 emails, 3,680 went into training and 921 into testing. Dry Bean [2] has 16 measurements per grain and seven varieties. Its split gave 10,888 training rows and 2,723 test rows.

The Decision Tree (DT) and Random Forest (RF) used the same input columns and saved row assignments. Identical feature vectors stayed together both in the train/test split and in each of the five folds within training. An earlier [Gini baseline](https://github.com/minnhnh/lab4_ml2/commit/50abdd9) had already been evaluated on this test set. The final selection code ranks candidates using training folds alone. The test scores below therefore describe a reused split.

### Random Forest construction and model selection

Each forest contains 100 decision trees trained on separate bootstrap samples [3]. At each split, the tree considers a random subset of features. For the final comparison both forests used entropy, a minimum of two samples to split a node and no depth limit. Spambase used seven candidate features out of 57 and a minimum leaf size of one. Dry Bean used eight out of 16 and at least five samples per leaf.

A first experiment varied the tree count from 1 to 100 at eight settings. With the count fixed at 100, a second experiment compared Gini and entropy across feature counts. Using all features provided a control. Only settings that sampled a subset could enter the final search over depth and leaf size. Among candidates within one standard error of the best mean validation accuracy, the one with the fewest mean leaves per tree was selected.

The standard scikit-learn forest prediction averages class probabilities [4]. The lab asks for direct voting [5], so each tree contributed one class label. The most frequent label won. Ties went to the first tied class in the fixed class order. Four Dry Bean test rows needed this rule. No Spambase test row did.

### Metrics and timing

Accuracy and error rate divide the counts of correct and incorrect predictions by the test size. Macro F1 gives each class equal weight. In the comparison table, validation scores are arithmetic means across the five folds for both models. Depth and leaf counts refer to trees fitted on the full training partition.

After one warm-up per model, six timed rounds alternated the order of DT and RF on the same machine. RF prediction includes all 100 tree predictions and the vote count. Loading files, checking predictions and scoring were outside the timer. Table 2 reports medians from Python 3.13.7 with NumPy 2.5.5, pandas 3.1.2 and scikit-learn 1.10.0. The separate tree-count experiment reports mean validation prediction time across folds.

## Results

### Training-only selection and bootstrap audit

Each of the 100 trees per dataset drew with replacement from the training partition. That gave 3,680 draws per Spambase tree and 10,888 per Dry Bean tree. On average, a sample included 63.18% and 63.23% of the distinct training row IDs, respectively. The remaining rows were out of bag for that tree. Checking all 200 samples against the saved test IDs found no overlap.

For the tree-count sweep with Gini and `max_features="sqrt"`, Spambase cross-validation accuracy increased from 87.50% with one tree to 94.38% with 50 trees, then was 94.21% at 100 trees. For Dry Bean, it increased from 88.33% with one tree to 92.16% with 50 trees and 92.20% with 100 trees. Thus, adding trees improved performance substantially over a single randomized tree, while the gain from 50 to 100 trees was small in this sweep.

On Spambase, entropy with five candidate features gave the highest mean validation accuracy at 94.65%. Using seven features gave 94.59% and reduced the mean number of leaves from 258.16 to 224.22 in the validation folds. Both settings met the one-standard-error threshold, so the smaller trees were retained.

For Dry Bean, increasing the minimum leaf size from one to five with eight candidate features reduced the mean training-validation gap from 7.72 to 4.40 percentage points. Mean validation accuracy rose slightly from 92.28% to 92.39%. The corresponding mean leaf count fell from 400.84 to 228.50.

### Held-out classification performance

Table 1 compares the pruned DT and the selected RF on the same test rows.

| Dataset | Model | Correct / test | Errors | Accuracy | Error rate | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spambase | DT | 840 / 921 | 81 | 91.21% | 8.79% | 0.9061 |
| Spambase | RF | 879 / 921 | 42 | **95.44%** | **4.56%** | **0.9520** |
| Dry Bean | DT | 2,491 / 2,723 | 232 | 91.48% | 8.52% | 0.9279 |
| Dry Bean | RF | 2,520 / 2,723 | 203 | **92.54%** | **7.46%** | **0.9389** |

*Table 1. Classification results on the shared test sets.*

Matching predictions by dataset and row ID explains the changes in Table 1. On Spambase, RF corrected 47 DT errors and introduced eight new ones. Both models got 832 emails right and 34 wrong. The net reduction of 39 errors raised accuracy by 4.23 percentage points.

On Dry Bean, both classifiers identified 2,444 grains correctly and misclassified 156. RF corrected 76 errors but missed 47 grains that DT classified correctly. The resulting gain of 1.07 percentage points comes from 29 fewer errors across 2,723 grains, calculated before rounding the two accuracy values.

Figure 1 separates the two types of mail errors. DT incorrectly flagged 22 ordinary emails as spam and missed 59 spam emails. RF made 15 false alarms and missed 27. On Dry Bean, both models labelled 65 SIRA grains as DERMASON. Only 53 of those grains were the same. In the other direction, the number of DERMASON grains labelled SIRA fell from 44 to 37.

### Generalization, complexity, and votes

RF reached 99.95% training accuracy on Spambase and 96.91% on Dry Bean. Subtracting test accuracy gives gaps of 4.51 and 4.37 percentage points. The pruned trees had smaller gaps of 3.52 and 0.88 points. Higher test accuracy alone would give a misleading impression of the effect on overfitting here.

On the full Spambase training set the pruned tree had depth 13 and 49 leaves. Across the 100 RF trees, depth averaged 29.90 and the number of leaves averaged 271.54. For Dry Bean, the single tree had depth 10 and 40 leaves, compared with RF means of 16.89 and 280.10. Median RF depths were 29.5 and 16.5, the reference points used to select the example trees below.

The vote margin is the difference between the largest and second-largest vote counts. Figure 3 includes a separate bar for unanimous votes. For Spambase the median margin was 94 for correct predictions and 36 for errors. For Dry Bean the medians were 100 and 41.

For email `row_id=14`, the pruned tree predicted ordinary mail. The forest correctly identified spam by 92 votes to eight. For grain `row_id=158`, DT predicted DERMASON. RF gave 61 votes to the true variety SEKER, 38 to DERMASON and one to SIRA. Tree 3 in each forest was close to the median depth and voted for the winning class in these examples.

**Figure 1.** The [Spambase](../outputs/figures/rf_spambase_confusion.png) and [Dry Bean](../outputs/figures/rf_dry_bean_confusion.png) confusion matrices give counts and percentages within each actual class.

**Figure 2.** The [eight leading RF features](../outputs/figures/rf_importance.png) are ranked by mean decrease in impurity. The first feature changed from `char_freq_$` in DT to `char_freq_!` in RF for Spambase and from `ShapeFactor1` to `MajorAxisLength` for Dry Bean. Impurity-based rankings can favor features with many distinct values [4].

![Vote margins on both test sets](../outputs/figures/rf_voting_margin.png)

*Figure 3. Vote margins as percentages within correct and incorrect predictions. Each color sums to 100% per dataset.*

The [Spambase tree](../outputs/figures/rf_spambase_representative_tree.png) and [Dry Bean tree](../outputs/figures/rf_dry_bean_representative_tree.png) show only the first three levels below the root. The path table records every decision through the leaf.

### Computational cost

Table 2 separates fitting time from the time needed to predict the complete test set.

| Dataset | Model | Fit (ms) | Test prediction + voting (ms) | RF / DT fit ratio | RF / DT prediction ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Spambase | DT | 50.59 | 1.69 | - | - |
| Spambase | RF | 642.41 | 51.90 | 12.70× | 30.66× |
| Dry Bean | DT | 241.49 | 1.52 | - | - |
| Dry Bean | RF | 9,771.28 | 147.12 | 40.46× | 96.76× |

*Table 2. Median elapsed time over six paired rounds after warm-up. Ratios compare RF with DT on the same dataset.*

Both the fit and the vote count add to the cost of using the forest. The prediction times in Table 2 cover 921 emails or 2,723 grains, so the most useful comparison is between the two classifiers within each dataset.

## Discussion

For Spambase, 32 of the 39 fewer errors came from detecting spam that the single tree tended to miss. False alarms also fell by seven. This matters for a mail filter since a reduction in missed spam could otherwise come at the cost of more ordinary mail being blocked.

Dry Bean was different. The two directions of confusion between SIRA and DERMASON accounted for 102 of the 203 RF errors in Figure 1. Three SIRA grains received all 100 votes for DERMASON. On Spambase, two spam emails received 100 votes for ordinary mail. These five cases help explain why the agreement in Figure 3 cannot be read as a calibrated probability.

The feature rankings in Figure 2 summarize many splits. For an individual prediction, following one path in the pruned DT is easier than reconstructing 100 paths. The paired examples show how to inspect the forest vote while retaining that distinction.

## Conclusion

The largest gain was on Spambase, with 42 errors instead of 81. On Dry Bean, RF reduced errors from 232 to 203, although the number of SIRA grains misclassified as DERMASON stayed at 65. Both forests improved test accuracy and Macro F1 on this split. The pruned trees remained faster and easier to trace, with smaller gaps between training and test accuracy.

## Reproducibility files

With the shared split, training folds and DT outputs in place, run these commands from the project root using seed 42 as defined in `src/config.py`. Bootstrap analysis checks the saved selection against the CV results before fitting.

```bash
python -m src.rf_experiments
python -m src.rf_bootstrap
python -m src.rf_final
python -m src.rf_analysis
python -m src.rf_timing
python -m src.model_comparison
```

- Final RF settings and scores: [rf_selected.csv](../outputs/tables/rf_selected.csv), [rf_metrics.csv](../outputs/tables/rf_metrics.csv)
- CV studies: [tree count](../outputs/tables/rf_n_estimators.csv), [feature/criterion](../outputs/tables/rf_features.csv), [regularization](../outputs/tables/rf_tuning.csv)
- Bootstrap and tree statistics: [bootstrap summary](../outputs/tables/rf_bootstrap_summary.csv), [tree statistics](../outputs/tables/rf_tree_statistics.csv)
- Paired comparison and timing: [metric deltas](../outputs/tables/dt_rf_metric_deltas.csv), [paired errors](../outputs/tables/model_error_comparison.csv), [six timing runs](../outputs/tables/model_timing_repeats.csv), [timing medians](../outputs/tables/model_timing_summary.csv)
- Error explanation: [test votes and margins](../outputs/tables/rf_test_votes.csv), [representative cases](../outputs/tables/rf_representative_cases.csv), [full paths](../outputs/tables/rf_representative_paths.csv)

## References

[1] M. Hopkins, E. Reeber, G. Forman, and J. Suermondt, “Spambase,” UCI Machine Learning Repository, 1999. [https://doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X).

[2] UCI Machine Learning Repository, “Dry Bean,” dataset 602, 2020. [https://doi.org/10.24432/C50S4B](https://doi.org/10.24432/C50S4B).

[3] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).

[4] Scikit-learn developers, “Ensembles: Random Forests,” scikit-learn 1.10.0 documentation. [https://scikit-learn.org/stable/modules/ensemble.html#forest](https://scikit-learn.org/stable/modules/ensemble.html#forest).

[5] “Classification II,” Machine Learning and Data Mining II, [original lab assignment](../docs/TD-Classification-II.pdf).
