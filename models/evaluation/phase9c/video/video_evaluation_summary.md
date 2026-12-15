# Video Model Final Test Evaluation Summary

- **Architecture:** EfficientNet-B0 (Frozen) + 2-Layer GRU (256) + Linear(256, 3) Head
- **Checkpoint:** `best_video_temporal.pth` (SHA-256: `335287bdcd368ee81661bd6446b191a0b4c01d8ee3f3dd0d73823a651717aee6`)
- **Test Samples:** 300 (100 Real, 100 AI-generated, 100 Manipulated)
- **Accuracy:** 0.9200 (95% CI: [0.8867, 0.9467])
- **Balanced Accuracy:** 0.9200
- **Macro F1-Score:** 0.9194 (95% CI: [0.8867, 0.9450])
- **Macro Precision:** 0.9194
- **Macro Recall:** 0.9200
- **Weighted F1-Score:** 0.9194
- **Matthews Correlation Coefficient (MCC):** 0.8803
- **Macro ROC-AUC (OvR):** 0.9818
- **Macro PR-AUC (OvR):** 0.9700

## Confusion Matrix (Raw Counts)
```
                  Predicted Real   Predicted AI-gen   Predicted Manipulated   Total
Actual Real             87               8                  5                       100
Actual AI-gen           9                90                 1                       100
Actual Manipulated      0                1                  99                      100
```

## Top Misclassification Pairs
- **AI-generated -> Real:** 9 errors (3.00% of total test set)
- **Real -> AI-generated:** 8 errors (2.67% of total test set)
- **Real -> Manipulated:** 5 errors (1.67% of total test set)
- **AI-generated -> Manipulated:** 1 errors (0.33% of total test set)
- **Manipulated -> AI-generated:** 1 errors (0.33% of total test set)
