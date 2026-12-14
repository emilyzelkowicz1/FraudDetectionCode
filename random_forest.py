import os
import warnings
warnings.simplefilter("ignore")
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, recall_score, PrecisionRecallDisplay, RocCurveDisplay, ConfusionMatrixDisplay)
 
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
 
from src.data import load_splits
from src.evaluate import evaluate

from sklearn.preprocessing import StandardScaler

SEED = 42 #fixed seed
 
#load the training validation and testing data
X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
 
#create a folder to store the results
os.makedirs("results", exist_ok=True)

#SMOTE finds neighbours by distance so the features need to be on the same scale first
#money columns are very skewed so take ln(1 + x) to shrink the big values
money = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
X_train[money] = np.log1p(X_train[money])
X_val[money] = np.log1p(X_val[money])
X_test[money] = np.log1p(X_test[money])

#scale all features to mean 0 and std 1 and fit the scaler on the training data only
scaler = StandardScaler()
scaler.fit(X_train)
X_train = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns, index=X_train.index)
X_val = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns, index=X_val.index)
X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
 
#create three different training datasets and only apply resampling to the training data 5% fraud
#oversampling using SMOTE
#uses ML to create synthetic fraud transactions to create balance
target_fraud_share = 0.05 
sampling_ratio = target_fraud_share / (1 - target_fraud_share) 
X_over, y_over = SMOTE(random_state=SEED, sampling_strategy=sampling_ratio).fit_resample(X_train, y_train)

#undersampling using random undersampling
#keeps all fraud transactions and randomly remove legitimate transactions untill the fraud share is 5%
X_under, y_under = RandomUnderSampler(random_state=SEED, sampling_strategy=sampling_ratio).fit_resample(X_train, y_train)

datasets = {"S1 Original": (X_train, y_train), "S2 SMOTE": (X_over, y_over), "S3 Undersample": (X_under, y_under)}
 
#max_depth values to test for the random forest model from limited to unlimited depth
max_depths = [10, 20, None]
      
#thresholds to test (all: 0.01, 0.02, etc to 0.99)   
thresholds = np.arange(0.01, 1.00, 0.01)    
 
results = []     

#ROC and precision-recall plot creation
roc_fig, roc_ax = plt.subplots()
pr_fig, pr_ax = plt.subplots()
 
#train random forest model using each dataset
for dataset_name, (X, y) in datasets.items():
    print(dataset_name, "- training rows:", len(y), "- frauds:", y.sum())
 
    best_score = -1   

    #test diff max_depth values
    for depth in max_depths:
 
        #initialize random forest classifier
        rfModel = RandomForestClassifier(n_estimators=100, max_depth=depth, n_jobs=-1, random_state=SEED)
 
        #train model
        rfModel.fit(X, y)

        #calculate probability of fraud for validation data
        y_val_prob = rfModel.predict_proba(X_val)[:, 1]
 
        #calc validation score
        score = average_precision_score(y_val, y_val_prob)
 
        print("max_depth =", depth, "val PR-AUC =", round(score, 4))
 
        #save model with the highest validation score
        if score > best_score:
            best_score = score
            best_model = rfModel
 
    #get validation probabilities from the best model
    y_val_prob = best_model.predict_proba(X_val)[:, 1]
 
    #calc recall on validation data for each threshold
    recall_scores = np.array([recall_score(y_val, y_val_prob >= t, zero_division=0) for t in thresholds])
 
    #choose the highest threshold that still achieves maximum recall 
    best_threshold = thresholds[recall_scores == recall_scores.max()][-1] #last threshold with max recall
 
    print("Best threshold =", round(best_threshold, 2))
 
    #get predicted probabilities for the testing data
    y_test_prob = best_model.predict_proba(X_test)[:, 1]
 
    #evaluate model using the default and best thresholds
    for threshold in [0.5, best_threshold]:
 
        model_results = evaluate(y_test, y_test_prob, threshold)
 
        model_results["model"] = "Random Forest"
        model_results["scenario"] = dataset_name
        model_results["max_depth"] = best_model.max_depth
 
        results.append(model_results)
 
        #make predictions using current threshold
        y_pred = y_test_prob >= threshold
 
        #create and save the confusion matrix
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, values_format=",")
 
        plt.title(f"Random Forest - {dataset_name} - threshold {threshold:.2f}")
 
        plt.savefig(f"results/rf_cm_{dataset_name.split()[0]}_{threshold:.2f}.png")
 
        plt.close()
 
    #add the model to the ROC plot
    RocCurveDisplay.from_predictions(y_test, y_test_prob, name=dataset_name, ax=roc_ax)
 
    #add the model to the precision-recall plot
    PrecisionRecallDisplay.from_predictions(y_test, y_test_prob, name=dataset_name, ax=pr_ax)
 
#save plots
roc_fig.savefig("results/rf_roc.png")
pr_fig.savefig("results/rf_pr.png")
 
#create dataframe containing the results
results_table = pd.DataFrame(results)
 
#save results to CSV
results_table.to_csv("results/random_forest_results.csv", index=False)
 
#display eval results
print(results_table[["scenario", "threshold", "TP", "FP", "recall", "precision", "f1", "pr_auc"]].round(4))