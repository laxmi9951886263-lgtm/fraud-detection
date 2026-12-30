# 1. Explore the data
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay)

df = pd.read_csv('transactions.csv')
print(df.head())
print(df.describe())
print('Missing values:\n', df.isnull().sum())
print('Duplicate rows:', df.duplicated().sum())
print(df['Is_Fraud'].value_counts())

df['Is_Fraud'].value_counts().plot(kind='bar', title='Genuine (0) vs Fraud (1)')
plt.show()

for col in ['Transaction_Amount', 'Transaction_Frequency', 'Account_Age']:
    df.boxplot(column=col, by='Is_Fraud')
    plt.show()

print(df.groupby('Is_Fraud').mean())

# 2. Anomaly detection (labels are not used for training)
X = df.drop(columns='Is_Fraud').copy()
X['Transaction_Amount'] = np.log1p(X['Transaction_Amount'])
X = StandardScaler().fit_transform(X)
y = df['Is_Fraud']

models = {
    'Isolation Forest': IsolationForest(n_estimators=200, contamination=0.05, random_state=42),
    'Local Outlier Factor': LocalOutlierFactor(n_neighbors=35, contamination=0.05),
    'One-Class SVM': OneClassSVM(nu=0.05)
}

pred, score = {}, {}
for name, model in models.items():
    out = model.fit_predict(X)              # -1 means anomaly
    pred[name] = (out == -1).astype(int)
    if name == 'Local Outlier Factor':
        score[name] = -model.negative_outlier_factor_
    else:
        score[name] = -model.decision_function(X)

# 3 and 4. Compare with actual labels and evaluate
rows = {}
for name in models:
    p = pred[name]
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    rows[name] = {'Precision': precision_score(y, p),
                  'Recall': recall_score(y, p),
                  'F1': f1_score(y, p),
                  'ROC_AUC': roc_auc_score(y, score[name]),
                  'PR_AUC': average_precision_score(y, score[name]),
                  'Caught': tp, 'Missed': fn, 'False_Alarms': fp}
    ConfusionMatrixDisplay.from_predictions(y, p)
    plt.title(name)
    plt.show()

results = pd.DataFrame(rows).T
print(results.round(3).to_string())

results[['Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC']].plot(kind='bar', figsize=(10, 5), rot=0)
plt.ylim(0, 1)
plt.title('Model comparison')
plt.show()

print('Best model by F1:', results['F1'].idxmax())

# 5. Limitations and improvements
print("""
Limitations:
- The data is synthetic.
- Some frauds are missed and some genuine transactions are flagged.
- The 5% anomaly rate is assumed and matches this data.
- The models are not tested on new, unseen data.
- Only four features are used.

Improvements:
- Use real data with more features (time, location, device).
- Test on later, unseen transactions.
- Tune the threshold based on the cost of errors.
- Try supervised models when enough labels are available.
""")