import xgboost as xgb
import shap
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 加载加州房价数据集
california = fetch_california_housing()
X, y = california.data, california.target
feature_names = california.feature_names

# 分割数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 使用XGBoost训练模型
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

params = {
    'objective': 'reg:squarederror',  # 回归任务
    'max_depth': 4,
    'learning_rate': 0.1,
    'n_estimators': 100
}
model = xgb.train(params, dtrain, num_boost_round=100)

# 创建Explainer对象并计算SHAP值
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# 绘制全局特征重要性图
shap.summary_plot(shap_values, X_test, feature_names=feature_names)

# 绘制某个样本的局部解释图
shap.initjs()
shap.force_plot(explainer.expected_value, shap_values[0].values, X_test[0], feature_names=feature_names)


# 由于SHAP返回的是Explanation对象，取出SHAP值来绘制依赖图
shap.dependence_plot('MedInc', shap_values.values, X_test, feature_names=feature_names)