import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# ------------------------------------------------------------
# USE YOUR EXISTING ARRAYS
# ------------------------------------------------------------
# Just pass in your y_test and y_pred from the OLS script
# Example: after training/testing OLS, you already have them
# y_test = ...
# y_pred = ...

def find_best_threshold(y_true, y_pred, thresholds=np.arange(0.0, 0.3, 0.01)):
    results = []
    for th in thresholds:
        y_true_class = (y_true >= th).astype(int)
        y_pred_class = (y_pred >= th).astype(int)

        precision = precision_score(y_true_class, y_pred_class, zero_division=0)
        recall = recall_score(y_true_class, y_pred_class, zero_division=0)
        f1 = f1_score(y_true_class, y_pred_class, zero_division=0)

        results.append((th, precision, recall, f1))

    # Convert results
    th_vals = [r[0] for r in results]
    f1_vals = [r[3] for r in results]

    # Pick best threshold
    best_idx = np.argmax(f1_vals)
    best_threshold = th_vals[best_idx]

    # Plot
    plt.plot(th_vals, f1_vals, marker='o', label="F1-score")
    plt.axvline(best_threshold, color='red', linestyle='--',
                label=f"Best threshold = {best_threshold:.2f}")
    plt.xlabel("Threshold (°C)")
    plt.ylabel("F1-score")
    plt.title("Threshold Sensitivity Analysis")
    plt.legend()
    plt.show()

    return best_threshold

# ------------------------------------------------------------
# RUN ON YOUR DATA
# ------------------------------------------------------------
best_th = find_best_threshold(y_test, y_pred)
print("Best Threshold for confusion matrix:", best_th)

# ------------------------------------------------------------
# PRINT CONFUSION MATRIX
# ------------------------------------------------------------
y_true_class = (y_test >= best_th).astype(int)
y_pred_class = (y_pred >= best_th).astype(int)

cm = confusion_matrix(y_true_class, y_pred_class)
print("\nConfusion Matrix at best threshold:\n", cm)
