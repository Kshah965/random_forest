from collections import Counter
import desicionTree as dt
import numpy as np
import pandas as pd



class RandomForest:
    def __init__(self, ntree, folds, gini=False, heuristic=False, max_depth=None):
        self.ntree = ntree
        self.folds = folds  
        self.gini = gini
        self.heuristic = heuristic
        self.trees = []
        self.max_depth = max_depth
          

   
    def bootstrap(self, X: pd.DataFrame, y: pd.DataFrame):
        index = np.random.choice(len(X), len(y), replace=True)
        boots_X = X.iloc[index]
        boots_y = y.iloc[index]
        return boots_X, boots_y
    

    def stratified_kFolds(self, y:pd.DataFrame):
        y = np.array(y)
        uniquelabels = np.unique(y)
        IndexMap = {}
        for label in uniquelabels:
            indices = np.where(y == label)[0]
            np.random.shuffle(indices)
            IndexMap[label] = indices
        folds = []
        for _ in range(self.folds):
            folds.append([])
        for label, indices in IndexMap.items():         
            chunks = np.array_split(indices, self.folds)
            for i in range(self.folds):
                folds[i].extend(chunks[i])
        return folds


    def train(self, X, y):
        folds = self.stratified_kFolds(y)
        accuracies, precisions, recalls, f1_scores = [], [], [], []
        for current_fold in range(self.folds):
            self.trees = [] 
            test_indices = folds[current_fold]
            train_indices = []
            for i in range(self.folds):
                if i != current_fold:
                    train_indices.extend(folds[i])
            X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
            X_test, y_test = X.iloc[test_indices], y.iloc[test_indices] 
            for _ in range(self.ntree):
                X_boot, y_boot = self.bootstrap(X_train, y_train)
                m = int(np.sqrt(X.shape[1]))
                tree = dt.DecisionTree(gini=self.gini, heuristic=self.heuristic, m=m, max_depth=self.max_depth) 
                tree.train(X_boot, y_boot)
                self.trees.append(tree)
            predictions = []
            for i in range(len(X_test)):
                pred = self.predict(X_test.iloc[i])
                predictions.append(pred)  
            precision, recall, f1_score, accuracy = self.evaluate_metrics(y_test, predictions)
            accuracies.append(accuracy)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1_score)
        return np.mean(accuracies), np.mean(precisions), np.mean(recalls), np.mean(f1_scores)


    def predict(self, X: pd.Series):
        predictions = []
        for tree in self.trees:
            predictions.append(tree.predict(tree.root, X))
        majority_vote = Counter(predictions)
        return majority_vote.most_common(1)[0][0]


    def evaluate_metrics(self, y_actual, y_predict):
        y_actual = np.array(y_actual)
        y_predict = np.array(y_predict)
        unique_labels = np.unique(y_actual) #just incase i have more than 2 classes
        accuracy = np.mean(y_actual == y_predict)
        precisions, recalls, f1_scores = [], [], []
        for label in unique_labels:
            TP = np.sum((y_actual == label) & (y_predict == label))
            FP = np.sum((y_actual != label) & (y_predict == label))
            FN = np.sum((y_actual == label) & (y_predict != label))
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        return np.mean(precisions), np.mean(recalls), np.mean(f1_scores), accuracy

