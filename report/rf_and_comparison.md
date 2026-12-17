# Random Forest and Decision Tree Comparison

**Random Forest and comparison section: Nguyễn Hoàng Anh (2410064)**

## Materials and Methods

### Data and shared protocol

The experiments use the UCI Spambase dataset (4,601 emails, 57 numeric features, and two classes) and Dry Bean dataset (13,611 grains, 16 numeric features, and seven classes) [1, 2]. Both classifiers use the same feature columns, preprocessing, and saved train/test assignments. Spambase has 3,680 training and 921 test rows; Dry Bean has 10,888 training and 2,723 test rows. Identical feature vectors are kept on one side of each split to prevent duplicate observations crossing between training and test. The source CSVs are checked against their pinned SHA-256 hashes before loading.

The shared training partitions are evaluated using five grouped folds. All model and hyperparameter decisions are made from those training folds; the test partition is reserved for the final evaluation. The selected DT settings are the pruned configurations in `outputs/tables/dt_selected.csv`.

### Random Forest construction and model selection

A Random Forest (RF) combines decision trees trained with independent randomization and aggregates their class predictions by voting [3]. Each final forest contains 100 trees. Each tree draws a bootstrap sample with replacement, with the number of draws equal to the size of the training partition. At each node, the tree considers a randomly selected feature subset. The main configurations use the Entropy split criterion, `min_samples_split=2`, and unlimited depth. Spambase uses `max_features="sqrt"` (7 of 57 features); Dry Bean uses 8 of 16 features and `min_samples_leaf=5`. Bootstrap sampling and a fixed seed of 42 are used for reproducibility. No final forest uses all available features at every split.

The sensitivity study first compared eight tree counts (1, 5, 10, 20, 30, 50, 75, and 100) and alternative split criteria and feature counts using the same five folds. A narrower regularization sweep then compared depth limits and minimum leaf sizes for the strongest feature settings. The final configuration is selected with the one-standard-error rule: configurations within one standard error of the best mean fold accuracy are eligible, and the eligible configuration with the fewest mean leaves per tree is preferred. This procedure selects the simpler of near-equivalent candidates without using test results.

Every tree casts one vote. The class with the most votes is the RF prediction. A vote tie is resolved by the first class in the model's fixed `classes_` order, without consulting the true label. The implementation records the vote count for each class, the top-two vote margin, and any ties. On the final test set, there were no Spambase vote ties and four Dry Bean ties.

### Metrics and timing

Accuracy is the proportion of correctly classified rows; error rate is the proportion classified incorrectly. Precision, recall, and F1 are also calculated for each class, followed by their unweighted class means (Macro Precision, Macro Recall, and Macro F1). The train/test gap is training accuracy minus test accuracy, in percentage points.

Fit and prediction were measured separately. Prediction time for RF includes predictions from all 100 trees and direct vote aggregation. Timing uses the same local runtime, machine, train/test rows, and selected configurations for both models. One warm-up pass was excluded; six measured runs alternated which model ran first. The reported time is the median. CSV loading and metric calculation are excluded. The available runtime was Python 3.14.10, NumPy 2.5.5, pandas 2.3.3, and scikit-learn 1.10.0; the project README specifies Python 3.13.7. Therefore, the measured times describe this workspace environment and may differ in the group's submission environment.

## Results

### Training-only selection and bootstrap audit

With 100 bootstrap draws per tree, the mean unique-row share was 63.18% for Spambase and 63.23% for Dry Bean, close to the expected 63.2%. The remaining sampled-out training rows form the out-of-bag set for each tree. The audit checked all 100 trees and found no test rows in any bootstrap sample.

For the tree-count sweep with Gini and `max_features="sqrt"`, Spambase cross-validation accuracy increased from 87.50% with one tree to 94.38% with 50 trees, then was 94.21% at 100 trees. For Dry Bean, it increased from 88.33% with one tree to 92.16% with 50 trees and 92.20% with 100 trees. Thus, adding trees improved performance substantially over a single randomized tree, while the gain from 50 to 100 trees was small in this sweep.

In the feature and criterion sweep, Entropy with `max_features="log2"` gave 94.65% mean CV accuracy on Spambase, while Entropy with `sqrt` gave 94.59%. These results were within the one-standard-error range. The final Spambase configuration uses `sqrt` and unlimited depth, with a mean CV accuracy of 94.59% and fewer mean leaves than the eligible `log2` configuration. For Dry Bean, Entropy with all 16 features was evaluated as a control, but excluded from final selection because it does not randomize over a subset. Entropy with eight features reached 92.28% mean CV accuracy. The selected eight-feature forest uses unlimited depth and five rows per leaf; its CV accuracy was 92.39%, and its mean leaves per tree (228.5) were substantially below the eligible one-row-per-leaf alternative (400.8).

### Held-out classification performance

**Table 1. Test performance of the selected DT and RF models.**

| Dataset | Model | Correct / test | Errors | Accuracy | Error rate | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spambase | DT | 840 / 921 | 81 | 91.21% | 8.79% | 0.9061 |
| Spambase | RF | 879 / 921 | 42 | **95.44%** | **4.56%** | **0.9520** |
| Dry Bean | DT | 2,491 / 2,723 | 232 | 91.48% | 8.52% | 0.9279 |
| Dry Bean | RF | 2,520 / 2,723 | 203 | **92.55%** | **7.45%** | **0.9389** |

On Spambase, RF improved accuracy by 4.23 percentage points and reduced errors by 39 (48.15% relative to DT). On Dry Bean, it improved accuracy by 1.07 points and reduced errors by 29 (12.50%). Both improvements are supported by the held-out results, with a larger gain on Spambase.

The paired predictions show where these changes occurred. On Spambase, both models were correct on 832 rows and wrong on 34; RF corrected 47 DT errors and introduced 8 new errors. On Dry Bean, both were correct on 2,444 rows and wrong on 156; RF corrected 76 DT errors and introduced 47 new errors. The four paired groups sum to all test rows for each dataset.

For Spambase, where class 0 is non-spam and class 1 is spam, RF made 15 false-positive predictions and missed 27 spam emails. DT made 22 false positives and missed 59 spam emails. For Dry Bean, the most frequent remaining confusion was SIRA predicted as DERMASON: 65 rows for both models. DERMASON predicted as SIRA decreased from 44 under DT to 37 under RF. RF improved these totals but did not remove the confusion between the two varieties.

### Generalization, complexity, and votes

RF had higher training accuracy than DT on both datasets, and a larger train/test gap on both. For Spambase, the gap was 4.51 percentage points for RF and 3.52 for DT. For Dry Bean, it was 4.37 for RF and 0.88 for DT. This indicates stronger fitting of the training data by the selected forests; nevertheless, RF retained higher test accuracy in both comparisons. The result does not support claiming that RF reduced overfitting in these experiments.

The selected DTs have depths 13 and 10, with 49 and 40 leaves, respectively. The RF tree depth medians are 29.5 for Spambase and 16.5 for Dry Bean; median leaf counts are 270.5 and 279. A single RF tree is therefore much larger than the pruned DT, and the full forest contains 100 such trees. DT can be explained by following one path from root to leaf. RF's per-row prediction depends on the vote across the forest, so a representative tree illustrates one vote only and does not explain the ensemble by itself.

Correct predictions tended to have wider vote margins than errors. On Spambase, the median difference between the leading and runner-up vote counts was 94 among correct predictions and 36 among incorrect predictions. For Dry Bean, the corresponding medians were 100 and 41. These margins describe agreement among trees; they are not calibrated probabilities.

For an example, Spambase `row_id=14` is spam. DT predicted class 0, while RF predicted class 1 with 92 votes to 8. The representative RF tree (tree 3, selected near the forest median depth) also voted for class 1. For Dry Bean `row_id=158`, the true class is SEKER. DT predicted DERMASON, while RF predicted SEKER with 61 votes to 38 for DERMASON and one for SIRA. The representative RF tree 3 voted SEKER. The path tables record the complete DT and representative-tree paths for these rows.

**Figure 1.** RF confusion matrices show counts and row-normalized percentages: [Spambase](../outputs/figures/rf_spambase_confusion.png), [Dry Bean](../outputs/figures/rf_dry_bean_confusion.png). **Figure 2.** [Mean decrease in impurity for the eight highest-ranked RF features](../outputs/figures/rf_importance.png). On Spambase, `char_freq_!` ranks first in RF while `char_freq_$` ranks first in DT. On Dry Bean, `MajorAxisLength` ranks first in RF; `ShapeFactor1` ranks first in DT. Impurity-based importance is calculated from training splits and can favor features with many distinct values; it is a predictive split summary, not evidence of a causal relationship [4]. **Figure 3.** [Top-two RF vote margins for correct and incorrect test predictions](../outputs/figures/rf_voting_margin.png). The representative trees are displayed only through depth 3: [Spambase](../outputs/figures/rf_spambase_representative_tree.png), [Dry Bean](../outputs/figures/rf_dry_bean_representative_tree.png).

### Computational cost

**Table 2. Median sequential runtime after one warm-up and six alternating runs.**

| Dataset | Model | Fit (ms) | Test prediction + voting (ms) | RF / DT fit ratio | RF / DT prediction ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Spambase | DT | 63.56 | 2.07 | — | — |
| Spambase | RF | 829.27 | 52.91 | 13.05× | 25.51× |
| Dry Bean | DT | 306.65 | 2.05 | — | — |
| Dry Bean | RF | 9,942.56 | 145.31 | 32.42× | 70.89× |

In this runtime, the selected RF configurations required more time for both fitting and prediction than DT. RF's higher test accuracy therefore came with increased computation and model size. These timings are hardware- and environment-specific; the six-run medians make the within-environment comparison less sensitive to a single noisy run.

## Discussion

RF improved test accuracy and Macro F1 on both datasets. The improvement was substantial on Spambase and modest on Dry Bean. Paired row-level results show that the aggregate gain is not uniform: RF both repairs DT errors and introduces new ones. On Dry Bean, the SIRA/DERMASON overlap remains the main error source, while on Spambase RF reduced both types of class confusion.

Bootstrap sampling and random feature subsets make the trees differ, and majority voting combines their predictions [3]. The grouped five-fold results support the selected configurations, while the held-out results confirm that the selected RFs outperform the pruned DTs on the reported test metrics. However, the RF train/test gaps are larger, especially on Dry Bean. In this experiment the forests fit the training data more closely, even though their test scores are better. The test results alone do not establish that the same advantage will hold on a different split or source population.

The feature ranking and vote examples provide useful summaries, but RF is harder to interpret per sample than one pruned DT. The importance values are impurity-based, and one representative tree accounts for only one of 100 votes. Directly inspecting the per-class vote counts and margins gives a more faithful description of an RF prediction.

The runtime comparison favors DT when computation and compact explanations matter. RF may be preferred when the held-out accuracy gain justifies the additional fit time, prediction time, and complexity. The choice depends on the dataset and the cost assigned to these trade-offs; the results do not make either model best on every criterion.

## Conclusion

Using the shared train/test partitions, 100-tree RF improved test accuracy over the pruned DT on Spambase (95.44% versus 91.21%) and Dry Bean (92.55% versus 91.48%). It reduced test errors by 39 emails and 29 grains, respectively. The selected forests also had larger train/test gaps, more complex tree structures, and substantially longer median fit and prediction times. RF provided better test classification in this experiment, while DT remained smaller, faster, and easier to trace for an individual prediction.

## Reproducibility files

Run `python -m src.rf_bootstrap`, `python -m src.rf_experiments`, `python -m src.rf_final`, `python -m src.rf_analysis`, `python -m src.rf_timing`, and `python -m src.model_comparison` from the repository root. The experiment and analysis outputs are saved under `outputs/tables/` and `outputs/figures/`.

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

[5] “Classification II: Labwork requirements,” Machine Learning and Data Mining II, course assignment, [local specification](../docs/LABWORK_REQUIREMENTS.md).
