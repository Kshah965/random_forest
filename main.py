import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from RandomForest import RandomForest

ntree_values = [1, 5, 10, 20, 30, 40, 50]
depths_to_try = [1, 3, 5, 7, 10, None]
def load_wdbc(path):
    df = pd.read_csv(path)
    y = df['label']
    X = df.drop(columns=['label'])
    X.columns = [str(i) for i in range(X.shape[1])]
    return X, y

def load_loan(path):
    df = pd.read_csv(path)
    df = df.dropna()
    y = df['label']
    X = df.drop(columns=['label'])
    X.columns = [str(i) for i in range(X.shape[1])]
    return X, y

def load_titanic(path):
    df = pd.read_csv(path)
    df = df.dropna()
    y = df['label']
    X = df.drop(columns=['label'])
    X.columns = [str(i) for i in range(X.shape[1])]
    return X, y

def load_raisin(path):
    df = pd.read_csv(path)
    y = df['label']
    X = df.drop(columns=['label'])
    X.columns = [str(i) for i in range(X.shape[1])]
    return X, y


def find_best_depth(X, y, depths, ntree=20, folds=5, runs=3):
    #looks for best depths by running the model w ntree=20 3 tumesand sued the best accuracy
    print("finfing depth")
    best_depth = None
    best_acc = -1
    for depth in depths:
        accs = []
        for _ in range(runs):
            rf = RandomForest(ntree=ntree, folds=folds, max_depth=depth)
            acc, _, _, _ = rf.train(X, y)
            accs.append(acc)
        mean_acc = np.mean(accs)
        print(f"depth={depth}, acc={mean_acc:.4f}")
        if mean_acc > best_acc:
            best_acc = mean_acc
            best_depth = depth
    print(f"Best depth: {best_depth} with accuracy: {best_acc:.4f}")
    return best_depth

def run_experiment(X, y, ntree_values, max_depth, folds=5, runs=5):
    results = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    for ntree in ntree_values:
        accs, precs, recs, f1s = [], [], [], []
        for _ in range(runs):
            rf = RandomForest(ntree=ntree, folds=folds, max_depth=max_depth)
            acc, prec, rec, f1 = rf.train(X, y)
            accs.append(acc)
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
        results['accuracy'].append(np.mean(accs))
        results['precision'].append(np.mean(precs))
        results['recall'].append(np.mean(recs))
        results['f1'].append(np.mean(f1s))
        print(f"  ntree={ntree} | acc={results['accuracy'][-1]:.4f} | prec={results['precision'][-1]:.4f} | rec={results['recall'][-1]:.4f} | f1={results['f1'][-1]:.4f}")
    return results

def plot_results(ntree_values, results, dataset_name):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f'Random Forest Metrics - {dataset_name}')
    metrics = [('accuracy', 'Accuracy'), ('precision', 'Precision'),
               ('recall', 'Recall'), ('f1', 'F1 Score')]
    for ax, (key, title) in zip(axes.flatten(), metrics):
        ax.plot(ntree_values, results[key], marker='o')
        ax.set_title(title)
        ax.set_xlabel('Number of Trees (ntree)')
        ax.set_ylabel(title)
    plt.tight_layout()
    plt.savefig(f'{dataset_name}_metrics.png')
    plt.show()



# WDBC
print("\nWDBC Dataset")
X_wdbc, y_wdbc = load_wdbc('wdbc.csv')
best_depth_wdbc = find_best_depth(X_wdbc, y_wdbc, depths_to_try)
print(f"\nRunning depth={best_depth_wdbc}")
results_wdbc = run_experiment(X_wdbc, y_wdbc, ntree_values, best_depth_wdbc)
plot_results(ntree_values, results_wdbc, 'WDBC')

# Loan
print("\nLoan Dataset")
X_loan, y_loan = load_loan('loan.csv')
best_depth_loan = find_best_depth(X_loan, y_loan, depths_to_try)
print(f"\nRunning depth={best_depth_loan}")
results_loan = run_experiment(X_loan, y_loan, ntree_values, best_depth_loan)
plot_results(ntree_values, results_loan, 'Loan')

# Raisin
print("\nRaisin Dataset ")
X_raisin, y_raisin = load_raisin('raisin.csv')
best_depth_raisin = find_best_depth(X_raisin, y_raisin, depths_to_try)
print(f"\nRunning with depth={best_depth_raisin}")
results_raisin = run_experiment(X_raisin, y_raisin, ntree_values, best_depth_raisin)
plot_results(ntree_values, results_raisin, 'Raisin')

#titanic
print("\nTitanic Dataset")
X_titanic, y_titanic = load_titanic('titanic.csv')
best_depth_titanic = find_best_depth(X_titanic, y_titanic, depths_to_try)
print(f"\nRunning with depth={best_depth_titanic}")
results_titanic = run_experiment(X_titanic, y_titanic, ntree_values, best_depth_titanic)
plot_results(ntree_values, results_titanic, 'Titanic')