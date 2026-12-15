# Image Model Final Test Evaluation Summary

- **Architecture:** Vision Transformer ViT-B/16 (Frozen) + Linear(768, 3) Head
- **Checkpoint:** `best_image_head.pth` (SHA-256: `75d3bfa99fdc2c1ebbae7290fe6e6800a9e50aab12e1f4462509049a7d6b1a57`)
- **Test Samples:** 450 (150 Real, 150 AI-generated, 150 Manipulated)
- **Accuracy:** 0.6133 (95% CI: [0.5689, 0.6578])
- **Balanced Accuracy:** 0.6133
- **Macro F1-Score:** 0.6142 (95% CI: [0.5698, 0.6591])
- **Macro Precision:** 0.6160
- **Macro Recall:** 0.6133
- **Weighted F1-Score:** 0.6142
- **Matthews Correlation Coefficient (MCC):** 0.4203
- **Macro ROC-AUC (OvR):** 0.8016
- **Macro PR-AUC (OvR):** 0.6833

## Confusion Matrix (Raw Counts)
```
                  Predicted Real   Predicted AI-gen   Predicted Manipulated   Total
Actual Real             85               21                 44                      150
Actual AI-gen           17               103                30                      150
Actual Manipulated      41               21                 88                      150
```

## Top Misclassification Pairs
- **Real -> Manipulated:** 44 errors (9.78% of total test set)
- **Manipulated -> Real:** 41 errors (9.11% of total test set)
- **AI-generated -> Manipulated:** 30 errors (6.67% of total test set)
- **Real -> AI-generated:** 21 errors (4.67% of total test set)
- **Manipulated -> AI-generated:** 21 errors (4.67% of total test set)
- **AI-generated -> Real:** 17 errors (3.78% of total test set)
