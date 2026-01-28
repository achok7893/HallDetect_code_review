# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)
from scipy.stats import spearmanr

def beta_str(beta):
    return str(int(beta)) if float(beta).is_integer() else f"{beta:.1f}"

def compute_binary_classification_metrics(
    scores, labels, betas=[0.5, 1, 2], threshold_for_given=0.5
):
    labels = np.array(labels)
    scores = np.array(scores)

    n = len(labels)
    prevalence = labels.mean()

    # ROC and PR AUC
    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)

    # Spearman correlation
    spearman_corr, spearman_p = spearmanr(scores, labels)

    # Precision-Recall curve for max F-beta thresholds
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(labels, scores)

    # Compute max F-beta metrics & thresholds for all betas
    metrics_at_max_fbeta = {}
    for beta in betas:
        f_scores = (1 + beta ** 2) * (precision_curve * recall_curve) / (
            (beta ** 2) * precision_curve + recall_curve + 1e-15
        )
        idx = np.argmax(f_scores)
        max_fbeta = f_scores[idx]
        max_prec = precision_curve[idx]
        max_rec = recall_curve[idx]
        max_threshold = pr_thresholds[idx] if idx < len(pr_thresholds) else 1.0

        metrics_at_max_fbeta[beta] = {
            "fbeta": max_fbeta,
            "precision": max_prec,
            "recall": max_rec,
            "threshold": max_threshold,
        }

    # Compute metrics at the given threshold
    pred_at_given = (scores >= threshold_for_given).astype(int)
    metrics_at_given_thresh = {}
    for beta in betas:
        prec = precision_score(labels, pred_at_given, zero_division=0)
        rec = recall_score(labels, pred_at_given, zero_division=0)
        fbeta = fbeta_score(labels, pred_at_given, beta=beta, zero_division=0)
        metrics_at_given_thresh[beta] = {
            "fbeta": fbeta,
            "precision": prec,
            "recall": rec,
        }

    # Dummy classifiers:
    dummy_preds_prev = np.random.binomial(1, prevalence, size=n)
    dummy_preds_allpos = np.ones(n, dtype=int)
    dummy_preds_5050 = np.random.binomial(1, 0.5, size=n)

    dummy_metrics = {}
    for beta in betas:
        # Prevalence dummy
        prec_prev = precision_score(labels, dummy_preds_prev, zero_division=0)
        rec_prev = recall_score(labels, dummy_preds_prev, zero_division=0)
        fbeta_prev = fbeta_score(labels, dummy_preds_prev, beta=beta, zero_division=0)
        # All positive dummy
        prec_allpos = precision_score(labels, dummy_preds_allpos, zero_division=0)
        rec_allpos = recall_score(labels, dummy_preds_allpos, zero_division=0)
        fbeta_allpos = fbeta_score(labels, dummy_preds_allpos, beta=beta, zero_division=0)
        # 50/50 random dummy
        prec_5050 = precision_score(labels, dummy_preds_5050, zero_division=0)
        rec_5050 = recall_score(labels, dummy_preds_5050, zero_division=0)
        fbeta_5050 = fbeta_score(labels, dummy_preds_5050, beta=beta, zero_division=0)

        dummy_metrics[beta] = {
            "prev": {"fbeta": fbeta_prev, "precision": prec_prev, "recall": rec_prev},
            "allpos": {"fbeta": fbeta_allpos, "precision": prec_allpos, "recall": rec_allpos},
            "rand50": {"fbeta": fbeta_5050, "precision": prec_5050, "recall": rec_5050},
        }

    # Build the rows dict (keys = metric names)
    rows = {}

    for beta in betas:
        b_str = beta_str(beta)
        rows[f"F{b_str}"] = [
            metrics_at_max_fbeta[beta]["fbeta"],               # Actual at max FBeta threshold
            metrics_at_given_thresh[beta]["fbeta"],            # Actual at given threshold
            dummy_metrics[beta]["prev"]["fbeta"],              # Dummy Prevalence
            dummy_metrics[beta]["allpos"]["fbeta"],            # Dummy Always Positive
            dummy_metrics[beta]["rand50"]["fbeta"],            # Dummy 50% Random
        ]
        rows[f"Precision at F{b_str}"] = [
            metrics_at_max_fbeta[beta]["precision"],
            metrics_at_given_thresh[beta]["precision"],
            dummy_metrics[beta]["prev"]["precision"],
            dummy_metrics[beta]["allpos"]["precision"],
            dummy_metrics[beta]["rand50"]["precision"],
        ]
        rows[f"Recall at F{b_str}"] = [
            metrics_at_max_fbeta[beta]["recall"],
            metrics_at_given_thresh[beta]["recall"],
            dummy_metrics[beta]["prev"]["recall"],
            dummy_metrics[beta]["allpos"]["recall"],
            dummy_metrics[beta]["rand50"]["recall"],
        ]

    # Other metrics
    other_metrics = {
        "ROC AUC": roc_auc,
        "PR AUC": pr_auc,
        "Spearman Correlation": spearman_corr,
        "Spearman p-value": spearman_p,
    }

    # Thresholds for max F-beta
    for beta in betas:
        other_metrics[f"Threshold (max F{beta_str(beta)})"] = metrics_at_max_fbeta[beta]["threshold"]

    # Add other metrics to rows
    for metric_name, val in other_metrics.items():
        rows[metric_name] = [val] + [np.nan] * 4

    # Create dataframe
    df = pd.DataFrame(
        rows,
        index=[
            "Actual at max FBeta",
            "Actual at given threshold",
            "Dummy Prevalence",
            "Dummy Always Positive",
            "Dummy 50% Random",
        ],
    )

    return df
