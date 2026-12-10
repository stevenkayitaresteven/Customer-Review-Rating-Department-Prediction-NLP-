# Evaluation report

Trained on **6400** reviews (synthetic data, seed 42). Evaluation sets:

* `test`: held-out split of the same (synthetic) distribution, 1600 reviews.
* `gold_dev`: hand-written, hand-labelled reviews whose wording is not in the training templates. It was used for error analysis while developing the rules and lexicon, so its scores are optimistic.
* `gold_holdout`: a second hand-written set that was written after development and never used for tuning: **the most honest estimate of real-world performance**.

## Headline metrics

| set | n | rating acc | rating ±1 acc | rating MAE | rating QWK | feedback macro-F1 | dept micro-F1 | primary dept acc | issue micro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| test | 1600 | 0.846 | 0.989 | 0.168 | 0.952 | 0.988 | 0.997 | 0.858 | 0.972 |
| gold_dev | 64 | 0.625 | 0.984 | 0.391 | 0.902 | 0.922 | 0.918 | 0.891 | 0.955 |
| gold_holdout | 50 | 0.560 | 0.960 | 0.520 | 0.803 | 0.875 | 0.832 | 0.780 | 0.642 |

## Text vs. stars: why read the review?

A star rating is one number per review. Mapping stars to feedback type (1-2 = negative, 3 = mixed, 4-5 = positive) is what a star-only system can do; reading the text separates genuinely mixed reviews (a 4-star review with a delivery complaint, a 2-star review that praises the product).

| set | method | feedback macro-F1 |
|---|---|---|
| test | stars -> feedback type | 0.744 |
| test | text model | 0.988 |
| gold_dev | stars -> feedback type | 0.758 |
| gold_dev | text model | 0.922 |
| gold_holdout | stars -> feedback type | 0.854 |
| gold_holdout | text model | 0.875 |

Star/text discrepancy flag (fires when |stars given − text-derived rating| ≥ 2). The synthetic data contains deliberate mismatches (a customer clicking 5 stars on a complaint); the hand-written sets have few or none, so any flag there is a false alarm.

| set | true mismatches | flagged | precision | recall |
|---|---|---|---|---|
| test | 153 | 164 | 0.902 | 0.967 |
| gold_dev | 3 | 4 | 0.750 | 1.000 |
| gold_holdout | 0 | 2 | 0.000 | 0.000 |

## Feedback type: consistency rules

The classifier's label is post-processed with two logical constraints: a review that raises an issue is not purely *positive*, and a *negative* review that clearly praises an untroubled department is *mixed*.

| dataset | method | accuracy | macro_f1 |
|---|---|---|---|
| test | classifier only | 0.993 | 0.993 |
| test | classifier + consistency rules | 0.988 | 0.988 |
| gold_dev | classifier only | 0.891 | 0.878 |
| gold_dev | classifier + consistency rules | 0.922 | 0.922 |
| gold_holdout | classifier only | 0.920 | 0.910 |
| gold_holdout | classifier + consistency rules | 0.900 | 0.875 |

## Issue extraction: rules vs. model vs. hybrid

| dataset | method | micro_precision | micro_recall | micro_f1 | macro_f1 |
|---|---|---|---|---|---|
| test | rules | 0.952 | 0.698 | 0.805 | 0.798 |
| gold_dev | rules | 1.000 | 0.909 | 0.952 | 0.944 |
| gold_holdout | rules | 0.857 | 0.273 | 0.414 | 0.319 |
| test | model | 1.000 | 0.970 | 0.985 | 0.983 |
| gold_dev | model | 0.882 | 0.455 | 0.600 | 0.564 |
| gold_holdout | model | 0.719 | 0.523 | 0.605 | 0.607 |
| test | hybrid | 0.965 | 0.979 | 0.972 | 0.971 |
| gold_dev | hybrid | 0.941 | 0.970 | 0.955 | 0.951 |
| gold_holdout | hybrid | 0.703 | 0.591 | 0.642 | 0.652 |

## Department detection

| dataset | method | micro_precision | micro_recall | micro_f1 | macro_f1 | subset_accuracy |
|---|---|---|---|---|---|---|
| test | keyword lexicon | 0.949 | 0.765 | 0.847 | 0.865 | 0.525 |
| test | classifier | 0.996 | 0.996 | 0.996 | 0.996 | 0.983 |
| test | classifier + aspects | 0.996 | 0.998 | 0.997 | 0.997 | 0.986 |
| gold_dev | keyword lexicon | 0.862 | 0.750 | 0.802 | 0.813 | 0.531 |
| gold_dev | classifier | 0.896 | 0.950 | 0.922 | 0.915 | 0.766 |
| gold_dev | classifier + aspects | 0.888 | 0.950 | 0.918 | 0.912 | 0.766 |
| gold_holdout | keyword lexicon | 0.812 | 0.765 | 0.788 | 0.810 | 0.500 |
| gold_holdout | classifier | 0.762 | 0.897 | 0.824 | 0.836 | 0.600 |
| gold_holdout | classifier + aspects | 0.765 | 0.912 | 0.832 | 0.841 | 0.620 |

## Ablation: features and classifiers (rating & feedback type)

| configuration | test rating acc | test rating MAE | test rating QWK | gold_dev rating acc | gold_dev rating MAE | gold_dev rating QWK | gold_holdout rating acc | gold_holdout rating MAE | gold_holdout rating QWK | test feedback macro-F1 | gold_dev feedback macro-F1 | gold_holdout feedback macro-F1 | train+predict seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sentiment lexicon features + LogReg | 0.636 | 0.454 | 0.843 | 0.625 | 0.391 | 0.893 | 0.700 | 0.380 | 0.860 | 0.909 | 0.891 | 0.886 | 0.630 |
| Word TF-IDF + Complement NB | 0.789 | 0.249 | 0.926 | 0.469 | 0.828 | 0.656 | 0.380 | 1.080 | 0.394 | 0.896 | 0.765 | 0.610 | 0.094 |
| Word TF-IDF + LogReg | 0.836 | 0.175 | 0.953 | 0.484 | 0.688 | 0.731 | 0.500 | 0.700 | 0.648 | 0.996 | 0.824 | 0.761 | 4.537 |
| Word+Char TF-IDF + LogReg | 0.836 | 0.172 | 0.955 | 0.547 | 0.609 | 0.757 | 0.500 | 0.700 | 0.646 | 0.998 | 0.822 | 0.783 | 6.736 |
| Word+Char TF-IDF + Sentiment + LinearSVC | 0.851 | 0.160 | 0.957 | 0.562 | 0.484 | 0.868 | 0.480 | 0.620 | 0.748 | 0.998 | 0.878 | 0.826 | 5.248 |
| Word+Char TF-IDF + Sentiment + LogReg (final) | 0.844 | 0.168 | 0.954 | 0.594 | 0.438 | 0.884 | 0.540 | 0.580 | 0.765 | 0.992 | 0.878 | 0.886 | 24.855 |

## Per-class detail (test)

**Feedback type**

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| positive | 1.000 | 0.976 | 0.988 | 589 |
| negative | 0.987 | 0.998 | 0.992 | 453 |
| mixed | 0.975 | 0.991 | 0.983 | 558 |

**Departments** (classes with support > 0)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Product | 0.994 | 0.998 | 0.996 | 890 |
| Delivery | 0.987 | 1.000 | 0.994 | 688 |
| Customer Service | 1.000 | 0.998 | 0.999 | 584 |
| Billing & Payments | 1.000 | 0.995 | 0.997 | 367 |
| Returns & Refunds | 1.000 | 0.995 | 0.997 | 388 |
| Website & App | 1.000 | 0.998 | 0.999 | 422 |

**Issues** (classes with support > 0)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| poor_quality | 0.935 | 0.966 | 0.950 | 119 |
| defective_product | 1.000 | 0.962 | 0.980 | 130 |
| not_as_described | 1.000 | 1.000 | 1.000 | 130 |
| late_delivery | 1.000 | 0.986 | 0.993 | 72 |
| damaged_package | 0.828 | 0.986 | 0.900 | 73 |
| lost_package | 0.895 | 0.977 | 0.934 | 87 |
| wrong_item | 1.000 | 1.000 | 1.000 | 77 |
| slow_response | 1.000 | 0.989 | 0.995 | 95 |
| rude_staff | 1.000 | 1.000 | 1.000 | 89 |
| unresolved_issue | 1.000 | 1.000 | 1.000 | 81 |
| overcharged | 1.000 | 0.970 | 0.985 | 66 |
| hidden_fees | 1.000 | 1.000 | 1.000 | 50 |
| payment_failure | 1.000 | 1.000 | 1.000 | 63 |
| refund_delay | 1.000 | 0.875 | 0.933 | 56 |
| difficult_return | 0.792 | 0.966 | 0.870 | 59 |
| refund_denied | 0.921 | 0.983 | 0.951 | 59 |
| app_crash | 1.000 | 1.000 | 1.000 | 62 |
| checkout_problem | 1.000 | 0.975 | 0.987 | 79 |
| login_problem | 1.000 | 0.941 | 0.970 | 68 |

## Per-class detail (gold_dev)

**Feedback type**

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| positive | 1.000 | 0.929 | 0.963 | 14 |
| negative | 1.000 | 0.882 | 0.938 | 34 |
| mixed | 0.762 | 1.000 | 0.865 | 16 |

**Departments** (classes with support > 0)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Product | 0.833 | 0.926 | 0.877 | 27 |
| Delivery | 1.000 | 1.000 | 1.000 | 24 |
| Customer Service | 0.889 | 0.941 | 0.914 | 17 |
| Billing & Payments | 0.900 | 0.818 | 0.857 | 11 |
| Returns & Refunds | 0.917 | 1.000 | 0.957 | 11 |
| Website & App | 0.769 | 1.000 | 0.870 | 10 |

**Issues** (classes with support > 0)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| poor_quality | 1.000 | 1.000 | 1.000 | 4 |
| defective_product | 1.000 | 1.000 | 1.000 | 6 |
| not_as_described | 1.000 | 0.667 | 0.800 | 3 |
| late_delivery | 1.000 | 0.833 | 0.909 | 6 |
| damaged_package | 1.000 | 1.000 | 1.000 | 5 |
| lost_package | 1.000 | 1.000 | 1.000 | 2 |
| wrong_item | 1.000 | 1.000 | 1.000 | 5 |
| slow_response | 0.889 | 1.000 | 0.941 | 8 |
| rude_staff | 1.000 | 1.000 | 1.000 | 2 |
| unresolved_issue | 1.000 | 1.000 | 1.000 | 3 |
| overcharged | 1.000 | 1.000 | 1.000 | 4 |
| hidden_fees | 1.000 | 1.000 | 1.000 | 1 |
| payment_failure | 0.500 | 1.000 | 0.667 | 1 |
| refund_delay | 1.000 | 1.000 | 1.000 | 4 |
| difficult_return | 1.000 | 1.000 | 1.000 | 2 |
| refund_denied | 1.000 | 1.000 | 1.000 | 2 |
| app_crash | 1.000 | 1.000 | 1.000 | 2 |
| checkout_problem | 0.600 | 1.000 | 0.750 | 3 |
| login_problem | 1.000 | 1.000 | 1.000 | 3 |

## Per-class detail (gold_holdout)

**Feedback type**

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| positive | 1.000 | 0.846 | 0.917 | 13 |
| negative | 0.931 | 0.931 | 0.931 | 29 |
| mixed | 0.700 | 0.875 | 0.778 | 8 |

**Departments** (classes with support > 0)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Product | 0.810 | 1.000 | 0.895 | 17 |
| Delivery | 0.640 | 0.941 | 0.762 | 17 |
| Customer Service | 0.800 | 0.800 | 0.800 | 10 |
| Billing & Payments | 0.778 | 0.875 | 0.824 | 8 |
| Returns & Refunds | 1.000 | 0.857 | 0.923 | 7 |
| Website & App | 0.800 | 0.889 | 0.842 | 9 |

**Issues** (classes with support > 0)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| poor_quality | 0.667 | 0.400 | 0.500 | 5 |
| defective_product | 0.500 | 0.333 | 0.400 | 3 |
| not_as_described | 0.667 | 1.000 | 0.800 | 2 |
| late_delivery | 0.800 | 1.000 | 0.889 | 4 |
| damaged_package | 1.000 | 0.667 | 0.800 | 3 |
| lost_package | 0.000 | 0.000 | 0.000 | 1 |
| wrong_item | 0.333 | 0.333 | 0.333 | 3 |
| slow_response | 1.000 | 0.667 | 0.800 | 3 |
| rude_staff | 1.000 | 1.000 | 1.000 | 1 |
| unresolved_issue | 0.500 | 0.250 | 0.333 | 4 |
| overcharged | 0.500 | 0.333 | 0.400 | 3 |
| hidden_fees | 1.000 | 1.000 | 1.000 | 1 |
| payment_failure | 0.500 | 1.000 | 0.667 | 1 |
| refund_delay | 0.000 | 0.000 | 0.000 | 1 |
| difficult_return | 1.000 | 1.000 | 1.000 | 1 |
| refund_denied | 1.000 | 0.500 | 0.667 | 2 |
| app_crash | 1.000 | 0.667 | 0.800 | 3 |
| checkout_problem | 1.000 | 1.000 | 1.000 | 2 |
| login_problem | 1.000 | 1.000 | 1.000 | 1 |

Figures (confusion matrices, per-class F1) are in [`figures/`](figures/).
