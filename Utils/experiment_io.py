"""Revision-run output plumbing.

Writes everything the revision protocol needs so that no experiment has to be
re-trained in order to add an analysis later:

    config.json          运行配置快照
    split_manifest.json  数据划分清单（含每折的图审计信息）
    metrics.json         每折指标 + 跨折汇总 + OOF 指标
    runtime.json         参数量 / 显存 / 耗时 / 吞吐
    training_curve.csv   每折每 epoch 的 loss 与指标
    oof_predictions.csv  五折验证集拼接而成的 OOF 逐样本预测
    test_predictions.csv 留出测试集的逐样本预测
"""
import json
import os
import platform
import subprocess
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

OOF_COLUMNS = ['fold', 'row_in_fold', 'drug1', 'drug2', 'cell_line', 'label', 'synergy_score',
               'fusion_prob', 'bio_prob', 'graph_prob', 'regression_pred',
               'bio_entropy', 'graph_entropy', 'bio_weight', 'graph_weight', 'gate_mean']

CURVE_COLUMNS = ['fold', 'epoch', 'train_loss', 'train_ACC', 'train_AUC', 'val_ACC', 'val_AUC', 'lr', 'epoch_seconds']


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def _dump(path: str, payload):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)


def entropy_from_prob(prob: np.ndarray) -> np.ndarray:
    """Binary entropy of p(positive), matching the formulation used for gating."""
    p = np.clip(prob.astype(np.float64), 1e-9, 1.0)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def git_revision(repo_dir: str) -> Dict[str, str]:
    info = {}
    for key, cmd in (('commit', ['git', 'rev-parse', 'HEAD']),
                     ('dirty', ['git', 'status', '--porcelain'])):
        try:
            out = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, timeout=10)
            info[key] = out.stdout.strip() or ('clean' if key == 'dirty' else 'unknown')
        except Exception as exc:
            info[key] = f'unavailable ({exc})'
    return info


class RunRecorder(object):
    def __init__(self, run_dir: str, run_name: str, config: Dict):
        self.run_dir = run_dir
        self.run_name = run_name
        os.makedirs(run_dir, exist_ok=True)
        self.config = dict(config)
        self.config['run_name'] = run_name
        self.split_manifest: Dict = {}
        self.fold_records: Dict[int, pd.DataFrame] = {}
        self.test_records: Dict[int, pd.DataFrame] = {}
        self.curves: List[Dict] = []
        self.fold_metrics: List[Dict] = []
        self.fold_runtime: List[Dict] = []
        self._write_config()

    def _write_config(self):
        payload = dict(self.config)
        payload['hardware'] = {
            'hostname': platform.node(),
            'gpu': self.config.get('gpu_name', 'unknown'),
            'gpu_total_memory_gb': self.config.get('gpu_total_memory_gb'),
            'python': platform.python_version(),
            'platform': platform.platform(),
        }
        payload['code'] = git_revision(self.config.get('repo_dir', '.'))
        _dump(os.path.join(self.run_dir, 'config.json'), payload)

    def set_split_manifest(self, manifest: Dict):
        self.split_manifest = manifest
        _dump(os.path.join(self.run_dir, 'split_manifest.json'), manifest)

    def add_curve_rows(self, rows: List[Dict]):
        self.curves.extend(rows)

    def add_fold(self, fold: int, val_records: Optional[pd.DataFrame], test_records: Optional[pd.DataFrame],
                 metrics: Dict, runtime: Dict):
        if val_records is not None:
            self.fold_records[fold] = val_records
        if test_records is not None:
            self.test_records[fold] = test_records
        self.fold_metrics.append(dict(metrics, fold=fold))
        self.fold_runtime.append(dict(runtime, fold=fold))

    def finalize(self) -> Dict:
        oof = pd.concat(self.fold_records.values(), ignore_index=True) if self.fold_records else pd.DataFrame(columns=OOF_COLUMNS)
        if len(oof):
            oof = oof.sort_values(['fold', 'row_in_fold']).reset_index(drop=True)
            oof.to_csv(os.path.join(self.run_dir, 'oof_predictions.csv'), index=False)
        test = pd.concat(self.test_records.values(), ignore_index=True) if self.test_records else pd.DataFrame(columns=OOF_COLUMNS)
        if len(test):
            test.to_csv(os.path.join(self.run_dir, 'test_predictions.csv'), index=False)
        if self.curves:
            pd.DataFrame(self.curves, columns=CURVE_COLUMNS).to_csv(os.path.join(self.run_dir, 'training_curve.csv'), index=False)

        summary = {
            'run_name': self.run_name,
            'dataset': self.config.get('dataset'),
            'cv_mode': self.config.get('cv_mode'),
            'variant': self.config.get('variant'),
            'split_seed': self.config.get('split_seed'),
            'train_seed': self.config.get('train_seed'),
            'folds': self.fold_metrics,
            'per_fold_mean': _mean_over_folds(self.fold_metrics),
            'per_fold_std': _std_over_folds(self.fold_metrics),
            'oof': _oof_metrics(oof),
            'test_set': _oof_metrics(test),
            'oof_n_samples': int(len(oof)),
            'test_n_samples': int(len(test)),
        }
        _dump(os.path.join(self.run_dir, 'metrics.json'), summary)

        runtime = {
            'run_name': self.run_name,
            'protocol': {
                'checkpoint_selection_metric': self.config.get('checkpoint_selection_metric', 'val_auc'),
                'early_stopping_metric': self.config.get('early_stopping_metric', 'val_auc'),
                'early_stopping_patience': self.config.get('early_stop_patience', 40),
                'max_epochs': self.config.get('max_epochs', self.config.get('epochs')),
                'scheduler': self.config.get('scheduler', 'OneCycleLR'),
                'primary_classification_metric': self.config.get('primary_classification_metric', 'AUC'),
            },
            'folds': self.fold_runtime,
            'per_epoch_seconds_mean': _mean_field(self.fold_runtime, 'epoch_seconds_mean'),
            'total_seconds': float(sum(f.get('fold_seconds', 0.0) for f in self.fold_runtime)),
        }
        _dump(os.path.join(self.run_dir, 'runtime.json'), runtime)
        return summary


def _mean_field(rows: List[Dict], key: str) -> Optional[float]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


METRIC_KEYS = ['ACC', 'BACC', 'Prec', 'Rec', 'F1', 'AUC', 'MCC', 'kappa', 'ap']


def _mean_over_folds(fold_metrics: List[Dict]) -> Dict[str, float]:
    out = {}
    for key in METRIC_KEYS + ['RMSE', 'MAE', 'PCC', 'SCC', 'CI']:
        vals = [f[key] for f in fold_metrics if key in f and f[key] is not None]
        if vals:
            out[key] = float(np.mean(vals))
    return out


def _std_over_folds(fold_metrics: List[Dict]) -> Dict[str, float]:
    out = {}
    for key in METRIC_KEYS + ['RMSE', 'MAE', 'PCC', 'SCC', 'CI']:
        vals = [f[key] for f in fold_metrics if key in f and f[key] is not None]
        if vals:
            out[key] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def _oof_metrics(records: pd.DataFrame) -> Dict[str, float]:
    """Metrics over the concatenated out-of-fold predictions."""
    if records is None or not len(records):
        return {}
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                                 cohen_kappa_score, f1_score, matthews_corrcoef, precision_score,
                                 recall_score, roc_auc_score)
    y = records['label'].to_numpy()
    p = records['fusion_prob'].to_numpy()
    yhat = (p > 0.5).astype(int)
    out = {
        'n': int(len(y)),
        'n_positive': int(y.sum()),
        'positive_ratio': float(y.mean()),
        'ACC': float(accuracy_score(y, yhat)),
        'BACC': float(balanced_accuracy_score(y, yhat)),
        'Prec': float(precision_score(y, yhat, zero_division=0)),
        'Rec': float(recall_score(y, yhat, zero_division=0)),
        'F1': float(f1_score(y, yhat, zero_division=0)),
        'MCC': float(matthews_corrcoef(y, yhat)),
        'kappa': float(cohen_kappa_score(y, yhat)),
    }
    if len(np.unique(y)) > 1:
        out['AUC'] = float(roc_auc_score(y, p))
        out['ap'] = float(average_precision_score(y, p))
    for branch in ('bio', 'graph'):
        col = f'{branch}_prob'
        if col in records and records[col].notna().all() and len(np.unique(y)) > 1:
            out[f'AUC_{branch}'] = float(roc_auc_score(y, records[col].to_numpy()))
    if 'regression_pred' in records and records['regression_pred'].notna().all():
        from scipy.stats import pearsonr, spearmanr
        sp = records['regression_pred'].to_numpy()
        st = records['synergy_score'].to_numpy()
        mask = ~np.isnan(st)
        if mask.sum() > 2:
            (pcc, _) = pearsonr(sp[mask], st[mask])
            (scc, _) = spearmanr(sp[mask], st[mask])
            out['PCC'] = float(pcc)
            out['SCC'] = float(scc)
            out['MAE'] = float(np.mean(np.abs(sp[mask] - st[mask])))
            out['RMSE'] = float(np.sqrt(np.mean((sp[mask] - st[mask]) ** 2)))
    return out
