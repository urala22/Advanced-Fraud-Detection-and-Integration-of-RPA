from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, confusion_matrix, classification_report
import csv

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_metrics_json(metrics: dict, out_dir: str, round_num: int | None = None):
    ensure_dir(out_dir)
    suffix = f"_round_{round_num}" if round_num is not None else ''
    with open(f"{out_dir}/metrics{suffix}.json", 'w') as f:
        json.dump(metrics, f, indent=2)

def save_predictions_csv(y_true, y_prob, y_pred, out_dir: str, round_num: int | None = None):
    ensure_dir(out_dir)
    suffix = f"_round_{round_num}" if round_num is not None else ''
    df = pd.DataFrame({'y_true': y_true, 'y_prob': y_prob, 'y_pred': y_pred})
    df.to_csv(f"{out_dir}/predictions{suffix}.csv", index=False)

def plot_and_save_roc(y_true, y_prob, out_dir: str, round_num: int | None = None):
    ensure_dir(out_dir)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC AUC = {auc:.4f}')
    plt.plot([0,1],[0,1], linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    suffix = f"_round_{round_num}" if round_num is not None else ''
    plt.savefig(f"{out_dir}/roc{suffix}.png", bbox_inches='tight')
    plt.close()

def plot_and_save_pr(y_true, y_prob, out_dir: str, round_num: int | None = None):
    ensure_dir(out_dir)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision, label=f'AP = {ap:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='lower left')
    suffix = f"_round_{round_num}" if round_num is not None else ''
    plt.savefig(f"{out_dir}/pr{suffix}.png", bbox_inches='tight')
    plt.close()

def plot_and_save_cm(y_true, y_pred, out_dir: str, round_num: int | None = None):
    ensure_dir(out_dir)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion Matrix')
    plt.colorbar()
    import numpy as np
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Non-Fraud','Fraud'])
    plt.yticks(tick_marks, ['Non-Fraud','Fraud'])
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), horizontalalignment='center', color='white' if cm[i, j] > thresh else 'black')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    suffix = f"_round_{round_num}" if round_num is not None else ''
    plt.savefig(f"{out_dir}/cm{suffix}.png", bbox_inches='tight')
    plt.close()

def f1_optimal_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * (precision*recall) / (precision + recall + 1e-12)
    idx = f1[:-1].argmax()
    return float(thresholds[idx])

def evaluate_and_persist(y_true, y_prob, threshold: float, out_dir: str, round_num: int | None = None):
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        'threshold': threshold,
        'roc_auc': float(roc_auc_score(y_true, y_prob)),
        'average_precision': float(average_precision_score(y_true, y_prob)),
        'report': classification_report(y_true, y_pred, output_dict=True)
    }

    save_metrics_json(metrics, out_dir, round_num)
    save_predictions_csv(y_true, y_prob, y_pred, out_dir, round_num)
    plot_and_save_roc(y_true, y_prob, out_dir, round_num)
    plot_and_save_pr(y_true, y_prob, out_dir, round_num)
    plot_and_save_cm(y_true, y_pred, out_dir, round_num)

    return metrics

def append_metrics_history(metrics: dict, out_dir: str, round_num: int | None = None):
    ensure_dir(out_dir)
    path = Path(out_dir) / 'metrics_history.csv'
    report = metrics.get('report', {})
    macro_f1 = report.get('macro avg', {}).get('f1-score', None)
    weighted_f1 = report.get('weighted avg', {}).get('f1-score', None)
    fraud_rec = report.get('1', {}).get('recall', None)
    fraud_prec = report.get('1', {}).get('precision', None)

    row = {
        'round': round_num,
        'threshold': metrics.get('threshold'),
        'roc_auc': metrics.get('roc_auc'),
        'average_precision': metrics.get('average_precision'),
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'fraud_precision': fraud_prec,
        'fraud_recall': fraud_rec,
    }

    write_header = not path.exists()
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)
