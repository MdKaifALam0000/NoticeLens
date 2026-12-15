# NoticeLens Evaluation Summary

- **Selected Classifier (validation macro F1):** Linear SVM
- **Dataset Splits:** Train=420, Validation=90, Test=90

## Classification Comparison (Held-Out Test Set)

| Algorithm | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7889 | 0.8214 | 0.7889 | 0.7771 |
| Logistic Regression | 0.8556 | 0.8784 | 0.8556 | 0.8512 |
| Linear SVM | 0.8333 | 0.9167 | 0.8333 | 0.8297 |

## Information Extraction Comparison (64 Benchmark Notices)

| Approach | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Keyword-based baseline | 0.4187 | 0.4271 | 0.4229 |
| Proposed hybrid approach | 0.9293 | 0.9246 | 0.9270 |
