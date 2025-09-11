# 라이브러리 및 데이터 불러오기

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터를 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.

''' 코드 작성 바랍니다 '''

X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target  

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

####### A 작업자 작업 수행 #######

print("*"*20,"[DT Modeling]","*"*20)

#### 하이퍼 파라미터 세팅
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2,3,4,5],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

dt = DecisionTreeClassifier(random_state=42)
grid = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=1
)
grid.fit(X_train, y_train)
print("[DT] Best Params:", grid.best_params_)
print("[DT] Best CV Accuracy:", grid.best_score_)
best_dt = grid.best_estimator_


importances_DT = best_dt.feature_importances_
feature_names = np.array(X_train.columns)
    
plt.figure(figsize=(20, 8))
plt.bar(range(len(importances_DT)), importances_DT)
plt.xticks(range(len(importances_DT)), feature_names, rotation=45)
plt.ylabel("Importance")
plt.title("Feature Importances (DT)")
plt.show()


####### B 작업자 작업 수행 #######

print("*"*20,"[XGB Modeling]","*"*20)

num_classes = np.unique(y_train).size
xgb = XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    tree_method="hist",
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,         
    verbosity=0
)

param_grid = {
    "max_depth": [3, 5, 7, 9, 15],
    "learning_rate": [0.1, 0.01, 0.001],
    "n_estimators": [50, 100, 200, 300],
}


grid = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=1,
    verbose=0,
    refit=True
)

grid.fit(X_train, y_train)

print("[XGB] Best Params:", grid.best_params_)
print("[XGB] Best CV Accuracy:", grid.best_score_)

best_xgb = grid.best_estimator_


importances_XGB = best_xgb.feature_importances_
feature_names = np.array(X_train.columns)

plt.figure(figsize=(20, 8))
plt.bar(range(len(importances_XGB)), importances_XGB)
plt.xticks(range(len(importances_XGB)), feature_names, rotation=45)
plt.ylabel("Importance")
plt.title("Feature Importances (XGB)")
plt.show()
