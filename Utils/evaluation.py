from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, cohen_kappa_score, matthews_corrcoef, average_precision_score, roc_auc_score

def metrics_graph(trues, y_pred, preds):
    ACC = accuracy_score(trues, y_pred)
    BACC = balanced_accuracy_score(trues, y_pred)
    roc_auc = roc_auc_score(trues, preds)
    F1 = f1_score(trues, y_pred, average='binary')
    Prec = precision_score(trues, y_pred, average='binary')
    Rec = recall_score(trues, y_pred, average='binary')
    kappa = cohen_kappa_score(trues, y_pred)
    mcc = matthews_corrcoef(trues, y_pred)
    ap = average_precision_score(trues, preds)
    return (ACC, BACC, Prec, Rec, F1, roc_auc, mcc, kappa, ap)