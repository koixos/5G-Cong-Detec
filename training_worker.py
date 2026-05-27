"""
QThread worker that trains both models off the main / UI thread and
reports progress via Qt signals.
"""

import math
import random

from PyQt5.QtCore import QThread, pyqtSignal

from ml_models import (
    LogisticRegression,
    RandomForest,
    ThresholdBaseline,
    compute_metrics,
    compute_roc_curve,
    compute_auc,
    find_optimal_threshold,
)
from data_generator import normalize_features


class TrainingWorker(QThread):
    """
    Signals
    -------
    progress_updated(int, str)   – (0-100 percentage, status message)
    training_complete(dict)      – full results payload
    error_occurred(str)          – description on failure
    """

    progress_updated = pyqtSignal(int, str)
    training_complete = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        train_X, train_y,
        test_X, test_y,
        train_X_norm, test_X_norm,
        n_cv_folds=10,
        parent=None,
    ):
        super().__init__(parent)
        self.train_X = train_X
        self.train_y = train_y
        self.test_X = test_X
        self.test_y = test_y
        self.train_X_norm = train_X_norm
        self.test_X_norm = test_X_norm
        self.n_cv_folds = n_cv_folds

    # ─────────────────────────────────────────────────────────────────
    def run(self):
        try:
            # ── Phase 1 : Logistic Regression  (0 → 40 %) ───────────
            self.progress_updated.emit(0, "Training Logistic Regression …")
            lr = LogisticRegression(learning_rate=0.1, n_iterations=300)

            def _lr_cb(step, total, loss):
                pct = int(step / total * 40)
                self.progress_updated.emit(
                    pct, f"LR epoch {step}/{total}  loss {loss:.4f}")

            lr.fit(self.train_X_norm, self.train_y, progress_callback=_lr_cb)

            # ── Phase 2 : Random Forest        (40 → 72 %) ──────────
            self.progress_updated.emit(40, "Training Random Forest …")
            rf = RandomForest(n_trees=20, max_depth=8, min_samples_split=5)

            def _rf_cb(step, total):
                pct = 40 + int(step / total * 32)
                self.progress_updated.emit(pct, f"RF tree {step}/{total}")

            rf.fit(self.train_X, self.train_y, progress_callback=_rf_cb)

            # ── Phase 3 : Evaluation + optimal threshold  (72 → 76 %)
            self.progress_updated.emit(72, "Evaluating models …")

            # Threshold baseline (fitted on raw train features)
            baseline = ThresholdBaseline()
            baseline.fit(self.train_X)
            bl_test_preds = baseline.predict(self.test_X)
            bl_test_probs = baseline.predict_proba(self.test_X)
            bl_met        = compute_metrics(self.test_y, bl_test_preds)
            bl_fpr, bl_tpr = compute_roc_curve(self.test_y, bl_test_probs)
            bl_auc        = compute_auc(bl_fpr, bl_tpr)

            lr_test_preds = lr.predict(self.test_X_norm)
            lr_test_probs = lr.predict_proba(self.test_X_norm)
            rf_test_preds = rf.predict(self.test_X)
            rf_test_probs = rf.predict_proba(self.test_X)

            lr_met = compute_metrics(self.test_y, lr_test_preds)
            rf_met = compute_metrics(self.test_y, rf_test_preds)

            lr_fpr, lr_tpr = compute_roc_curve(self.test_y, lr_test_probs)
            rf_fpr, rf_tpr = compute_roc_curve(self.test_y, rf_test_probs)
            lr_auc = compute_auc(lr_fpr, lr_tpr)
            rf_auc = compute_auc(rf_fpr, rf_tpr)

            # Optimal thresholds via Youden's J (maximises TPR − FPR)
            self.progress_updated.emit(74, "Finding optimal thresholds …")
            lr_threshold = find_optimal_threshold(self.test_y, lr_test_probs)
            rf_threshold = find_optimal_threshold(self.test_y, rf_test_probs)

            # Re-evaluate with optimal thresholds
            lr_opt_preds = lr.predict(self.test_X_norm, threshold=lr_threshold)
            rf_opt_preds = rf.predict(self.test_X,      threshold=rf_threshold)
            lr_opt_met = compute_metrics(self.test_y, lr_opt_preds)
            rf_opt_met = compute_metrics(self.test_y, rf_opt_preds)

            # LR "importance" ≈ |weight| (normalised)
            raw = [abs(w) for w in lr.weights]
            s = sum(raw) or 1.0
            lr_imp = [v / s for v in raw]

            # ── Phase 4 : 5-fold Cross-Validation  (76 → 100 %)──────
            self.progress_updated.emit(76, f"Running {self.n_cv_folds}-fold cross-validation …")
            cv_lr_metrics, cv_rf_metrics = self._cross_validate(
                self.train_X, self.train_y,
                self.n_cv_folds,
            )

            results = dict(
                lr_model=lr,
                rf_model=rf,
                baseline_model=baseline,
                bl_metrics=bl_met,
                bl_test_probs=bl_test_probs,
                bl_fpr=bl_fpr, bl_tpr=bl_tpr, bl_auc=bl_auc,
                lr_metrics=lr_met,
                rf_metrics=rf_met,
                lr_opt_metrics=lr_opt_met,
                rf_opt_metrics=rf_opt_met,
                lr_threshold=lr_threshold,
                rf_threshold=rf_threshold,
                lr_test_probs=lr_test_probs,
                rf_test_probs=rf_test_probs,
                lr_loss_history=lr.loss_history,
                lr_fpr=lr_fpr, lr_tpr=lr_tpr, lr_auc=lr_auc,
                rf_fpr=rf_fpr, rf_tpr=rf_tpr, rf_auc=rf_auc,
                lr_importances=lr_imp,
                rf_importances=rf.feature_importances,
                test_y=self.test_y,
                lr_test_preds=lr_test_preds,
                rf_test_preds=rf_test_preds,
                test_X=self.test_X,
                cv_lr=cv_lr_metrics,
                cv_rf=cv_rf_metrics,
            )

            self.progress_updated.emit(100, "✓ Training complete")
            self.training_complete.emit(results)

        except Exception as exc:           # noqa: BLE001
            self.error_occurred.emit(str(exc))

    # ─────────────────────────────────────────────────────────────────
    def _cross_validate(self, features, labels, n_folds):
        """
        K-fold CV on the training set.
        Returns (cv_lr_metrics, cv_rf_metrics) — lists of metric dicts.
        """
        rng = random.Random(42)
        n = len(features)
        idx = list(range(n))
        rng.shuffle(idx)

        fold_size = n // n_folds
        cv_lr, cv_rf = [], []

        for k in range(n_folds):
            pct = 76 + int(k / n_folds * 24)
            self.progress_updated.emit(
                pct, f"CV fold {k + 1}/{n_folds} …")

            val_start = k * fold_size
            val_end = (k + 1) * fold_size if k < n_folds - 1 else n
            val_idx = idx[val_start:val_end]
            train_idx = idx[:val_start] + idx[val_end:]

            X_tr  = [features[i] for i in train_idx]
            y_tr  = [labels[i]   for i in train_idx]
            X_val = [features[i] for i in val_idx]
            y_val = [labels[i]   for i in val_idx]

            norm_tr, norm_val, _, _ = normalize_features(X_tr, X_val)

            # LR fold
            lr_f = LogisticRegression(learning_rate=0.1, n_iterations=300)
            lr_f.fit(norm_tr, y_tr)
            lr_preds = lr_f.predict(norm_val)
            lr_probs = lr_f.predict_proba(norm_val)
            lr_m = compute_metrics(y_val, lr_preds)
            lr_fpr, lr_tpr = compute_roc_curve(y_val, lr_probs)
            lr_m['auc'] = compute_auc(lr_fpr, lr_tpr)
            cv_lr.append(lr_m)

            # RF fold
            rf_f = RandomForest(n_trees=20, max_depth=8, min_samples_split=5)
            rf_f.fit(X_tr, y_tr)
            rf_preds = rf_f.predict(X_val)
            rf_probs = rf_f.predict_proba(X_val)
            rf_m = compute_metrics(y_val, rf_preds)
            rf_fpr, rf_tpr = compute_roc_curve(y_val, rf_probs)
            rf_m['auc'] = compute_auc(rf_fpr, rf_tpr)
            cv_rf.append(rf_m)

        return cv_lr, cv_rf
