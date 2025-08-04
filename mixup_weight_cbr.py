import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
import shap
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import mahalanobis
from sklearn.metrics.pairwise import cosine_similarity
warnings.filterwarnings("ignore", category=ConvergenceWarning)
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV
import optuna
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from hillclimbers import climb_hill, partial
import seaborn as sns
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
def evaluate_predictions(y_test, predicted_labels):
    """
    评估预测结果的性能指标，包括 MSE、MAE、R²、MMRE、MdMRE、Pred(0.25)
    
    参数:
    - y_test: 测试集的真实标签
    - predicted_labels: 测试集的预测标签
    
    返回:
    - 一个字典，包含所有的性能指标
    """
    # 计算均方误差 (MSE)
    mse = mean_squared_error(y_test, predicted_labels)

    # 计算平均绝对误差 (MAE)
    mae = mean_absolute_error(y_test, predicted_labels)

    # 计算 R² 决定系数
    r2 = r2_score(y_test, predicted_labels)

    # 计算 MRE（相对误差）
    mre = np.abs((y_test - predicted_labels) / (y_test + 1e-10))

    # 计算 MMRE（平均相对误差）
    mmre = np.mean(mre)

    # 计算 MdMRE（中位数相对误差）
    mdmre = np.median(mre)

    # 计算 Pred(0.25)（相对误差小于 25% 的比例）
    pred_025 = np.mean(mre <= 0.25)

    
    print(f"均方误差 (MSE): {mse}")
    print(f"平均绝对误差 (MAE): {mae}")
    print(f"R² 决定系数: {r2}")
    print(f"MMRE (Mean Magnitude of Relative Error): {mmre}")
    print(f"MdMRE (Median Magnitude of Relative Error): {mdmre}")
    print(f"Pred(0.25): {pred_025}")

    # 返回一个包含所有性能指标的字典
    # results = {
    #     'MSE': mse,
    #     'MAE': mae,
    #     'R²': r2,
    #     'MMRE': mmre,
    #     'MdMRE': mdmre,
    #     'Pred(0.25)': pred_025
    # }
    results = [mse,mae,r2,mmre,mdmre,pred_025]
    return results

# 文件路径
file_paths = {
    "cocomo81": "./data/cocomo81.csv",
    "data_china": "./data/Data_china.csv",
    "data_de": "./data/data_De.csv",
    "finnish": "./data/finnish.csv",
    "kemerer": "./data/kemerer.csv",
    "maxwell": "./data/maxwell.csv",
    "miyazayi": "./data/Miyazayi.csv",
    "nasa93": "./data/nasa93.csv",
    "tele": "./data/tele.csv",
    'ISBSG-EN(MIS_ERT)':"./data/ISBSG/Enhancement/ISBSG-EN(MIS_ERT).csv",
    'ISBSG-NE(MIS_ERT)':"./data/ISBSG/Newdevelopment/ISBSG-NE(MIS_ERT).csv",
}

# 提取所有数据集名称到一个列表中
dataset_names = list(file_paths.keys())
# 存储每个数据集的特征工程处理后的结果

processed_datasets = {}
variance_threshold_value = 0.001
output_directory = './processed_data'  # 你可以指定保存文件的路径

# 如果输出目录不存在，则创建
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# 对每个数据集进行特征工程处理
for dataset_name, file_path in file_paths.items():
    try:
        # 读取数据集
        data = pd.read_csv(file_path, encoding='UTF-8')

        # 处理 ID 列或无关列（如果有）
        if 'ID' in data.columns:
            data = data.drop(columns=['ID'])

        # 分离特征和目标变量，假设最后一列是目标变量
        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

        # 编码非数值型特征
        for col in X.select_dtypes(include=['object']).columns:
            X[col] = X[col].astype(str)
            X = pd.get_dummies(X, columns=[col], drop_first=True)

        # 标准化特征
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        # 使用方差选择器剔除方差较小的特征
        selector = VarianceThreshold(threshold=variance_threshold_value)
        X_reduced = selector.fit_transform(X_scaled)

        # 获取保留的特征列名
        selected_columns = X.columns[selector.get_support()].str.strip()

        # 将缩放后的数据转换为 DataFrame
        X_reduced_df = pd.DataFrame(X_reduced, columns=selected_columns)

        # 存储处理后的特征 (X) 和目标变量 (y)
        processed_datasets[dataset_name] = {
            'X': X_reduced_df,
            'y': y.reset_index(drop=True)  # 重置索引，确保 y 的索引与 X 对齐
        }
        # 处理完成后的结果保存在 processed_datasets 字典中
        # 每个数据集以 'X' 和 'y' 的形式存储在字典中 
        # 处理完成后，processed_datasets 中存储的每个数据集都可以通过 processed_datasets[dataset_name]['X'] 和 processed_datasets[dataset_name]['y'] 来分别访问特征和目标变量。
        # 将处理后的数据集保存为CSV文件
        output_file_path = os.path.join(output_directory, f"{dataset_name}_processed.csv")

        # 合并特征和目标变量，保存为一个完整的数据集
        processed_data = pd.concat([X_reduced_df, y.reset_index(drop=True)], axis=1)

        # 输出到CSV文件
        processed_data.to_csv(output_file_path, index=False)
        print(f"Processed dataset saved to {output_file_path}")

    except Exception as e:
        print(f"Error processing {dataset_name}: {str(e)}")
def mixup_data(x, y, alpha, beta, n):
    batch_size = x.shape[0]
    mixed_x_list = []
    mixed_y_list = []
    if n == 0:
        mixed_x = x
        mixed_y = y
    else:
        for _ in range(n):
            lam = np.random.beta(alpha, beta, size=batch_size)
            index = np.random.permutation(batch_size)

            mixed_x = lam.reshape(batch_size, 1) * x + (1 - lam.reshape(batch_size, 1)) * np.array(x)[index]
            mixed_y = lam * y + (1 - lam) * np.array(y)[index]

            mixed_x_list.append(mixed_x)
            mixed_y_list.append(mixed_y)

        mixed_x = np.concatenate(mixed_x_list, axis=0)
        mixed_y = np.concatenate(mixed_y_list, axis=0)

    return mixed_x, mixed_y


name = dataset_names[1]
n_mixup = 1
seed = 23
print(name)
if name == 'data_china':
    X = processed_datasets[name]['X'].drop(columns='N_effort')
else:
    X = processed_datasets[name]['X']
y = processed_datasets[name]['y']

# feature_names = X.columns
X.columns = X.columns.str.replace('[^A-Za-z0-9_]+', '', regex=True)
# Ensure unique column names
def make_unique(feature_names):
    seen = {}
    for col in feature_names:
        if col in seen:
            seen[col] += 1
            new_col = f"{col}_{seen[col]}"
        else:
            seen[col] = 0
            new_col = col
        yield new_col

X.columns = list(make_unique(X.columns))
feature_names = X.columns
# 标准化X与y
X_mean = X.mean()
X_std =  X.std()
y_mean = y.mean()
y_std = y.std()

X = (X - X_mean) / X_std
y = (y - y_mean) / y_std

# 划分训练测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
if name == 'data_china':
    X_train = pd.DataFrame(X_train, columns=feature_names)
    X_test = pd.DataFrame(X_test, columns=feature_names)
    y_train = pd.Series(y_train)
    y_test = pd.Series(y_test)
else:
    mixed_x, mixed_y = mixup_data(X_train, np.array(y_train), alpha=1, beta=1, n=n_mixup)
    X_train = pd.DataFrame(mixed_x, columns=feature_names)
    X_test = pd.DataFrame(X_test, columns=feature_names)
    y_train = pd.Series(mixed_y)
    y_test = pd.Series(y_test)


# 假设 X_train 和 y_train 是您的训练数据和标签
def calculate_feature_importance(models, X_train, y_train):
    feature_importances = {}

    # LightGBM
    lgb_model = models['LightGBM']
    lgb_model.fit(X_train, y_train)
    explainer1 = shap.Explainer(lgb_model, X_train)
    # 使用 SHAP 计算特征贡献
    shap_values = explainer1.shap_values(X_train, check_additivity=False)
    shap_values_array = np.array(shap_values)
    feature_importance = np.abs(shap_values_array).mean(axis=0)
    normalized_weights = feature_importance / feature_importance.sum()
    feature_importances['LightGBM'] = normalized_weights / np.sum(normalized_weights)
    
    # XGBoost
    xgb_model = models['XGBoost']
    xgb_model.fit(X_train, y_train)
    explainer2 = shap.Explainer(xgb_model, X_train)
    # 使用 SHAP 计算特征贡献
    shap_values = explainer2.shap_values(X_train, check_additivity=False)
    shap_values_array = np.array(shap_values)
    feature_importance = np.abs(shap_values_array).mean(axis=0)
    normalized_weights = feature_importance / feature_importance.sum()
    feature_importances['XGBoost'] = normalized_weights / np.sum(normalized_weights)

    # Random Forest
    rf_model = models['RF']
    rf_model.fit(X_train, y_train)
    explainer3 = shap.Explainer(rf_model, X_train)
    # 使用 SHAP 计算特征贡献
    shap_values = explainer3.shap_values(X_train, check_additivity=False)
    shap_values_array = np.array(shap_values)
    feature_importance = np.abs(shap_values_array).mean(axis=0)
    normalized_weights = feature_importance / feature_importance.sum()
    feature_importances['RF'] = normalized_weights / np.sum(normalized_weights)

    # Gradient Boosting
    gb_model = models['GBR']
    gb_model.fit(X_train, y_train)
    explainer5 = shap.Explainer(gb_model, X_train)
    shap_values = explainer5.shap_values(X_train, check_additivity=False)
    shap_values_array = np.array(shap_values)
    feature_importance = np.abs(shap_values_array).mean(axis=0)
    normalized_weights = feature_importance / feature_importance.sum()
    feature_importances['GBR'] = normalized_weights / np.sum(normalized_weights)


    # Linear Regression (using permutation importance)
    # 创建并训练线性回归模型
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    # 使用 SHAP 计算特征贡献
    explainer = shap.LinearExplainer(lr_model, X_train)
    shap_values = explainer.shap_values(X_train)
    shap_values_array = np.array(shap_values)
    feature_importance = np.abs(shap_values_array).mean(axis=0)
    normalized_weights = feature_importance / feature_importance.sum()
    feature_importances['LR'] = normalized_weights / np.sum(normalized_weights)
    
    # SVR (using permutation importance)
    svr_model = models['SVR']
    svr_model.fit(X_train, y_train)
    explainer7 = shap.Explainer(svr_model, X_train)
    # 使用 SHAP 计算特征贡献
    shap_values = explainer7.shap_values(X_train)
    shap_values_array = np.array(shap_values)
    feature_importance = np.abs(shap_values_array).mean(axis=0)
    normalized_weights = feature_importance / feature_importance.sum()
    feature_importances['SVR'] = normalized_weights / np.sum(normalized_weights)

    return feature_importances

# 初始化模型
models = {
    'LightGBM': lgb.LGBMRegressor(verbosity=-1),
    'XGBoost': xgb.XGBRegressor(),
    'RF': RandomForestRegressor(),
    'GBR': GradientBoostingRegressor(),
    'LR': LinearRegression(),
    'SVR': SVR(kernel='linear')
}

# 计算所有模型的特征重要性
feature_importances = calculate_feature_importance(models, X_train, y_train)

# 输出特征重要性
for model_name, importance in feature_importances.items():
    print(f"{model_name} Feature Importances:")
    print(pd.Series(importance, index=X_train.columns), "\n")


def plot_feature_importances(feature_importances, feature_names):
    # 将特征重要性转换为 DataFrame
    df_importances = pd.DataFrame(feature_importances, index=feature_names).T
    plt.rcParams['font.size'] = 15
    # 绘制特征重要性的热图
    plt.figure(figsize=(18, 6))
    sns.heatmap(df_importances, annot=False, cmap='RdYlGn', cbar_kws={'label': 'Normalized Importance'})
    # plt.title('Feature Importances Across Different Models')
    # plt.xlabel('Features')
    # plt.ylabel('Models')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
# 获取特征名称
feature_names = X_train.columns

# 调用绘图函数
plot_feature_importances(feature_importances, feature_names)
plt.savefig('weight_feature.pdf', format='pdf', bbox_inches='tight')

weight = feature_importances['LightGBM']

# 对特征进行加权
X_train_weighted = X_train * weight
X_test_weighted = X_test * weight

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
weight_distances, weight_indices = knn_model.kneighbors(X_test_weighted)

weight_similar_case_sets = []

for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # print(f"Test case {i+1}:")
    weight_similar_cases = X_train.iloc[index]
    weight_similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    weight_similar_cases_df = weight_similar_cases.copy()
    weight_similar_cases_df['Target'] = weight_similar_targets.values

    # 输出相似案例集合
    weight_similar_case_sets.append(weight_similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train_weighted.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = lgb.LGBMRegressor(n_estimators=50, random_state=42, verbosity=-1)
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test_weighted.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_weighted_lightgbm = pd.Series(predictions, index=X_test_weighted.index)

# 评价结果
print("LightGBM加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_weighted_lightgbm.values)

# 不加权的结果

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test)

similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    similar_case_sets.append(similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = lgb.LGBMRegressor(n_estimators=50, random_state=42, verbosity=-1)
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_lgb = pd.Series(predictions, index=X_test.index)

# 评价结果

print("\n LightGBM不加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_lgb.values)

weight = feature_importances['XGBoost']

# 对特征进行加权
X_train_weighted = X_train * weight
X_test_weighted = X_test * weight

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
weight_distances, weight_indices = knn_model.kneighbors(X_test_weighted)

weight_similar_case_sets = []

for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # print(f"Test case {i+1}:")
    weight_similar_cases = X_train.iloc[index]
    weight_similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    weight_similar_cases_df = weight_similar_cases.copy()
    weight_similar_cases_df['Target'] = weight_similar_targets.values

    # 输出相似案例集合
    weight_similar_case_sets.append(weight_similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train_weighted.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = xgb.XGBRegressor(random_state=42)
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test_weighted.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_weighted_xgb = pd.Series(predictions, index=X_test_weighted.index)

# 评价结果
print("XGBoost加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_weighted_xgb.values)

# 不加权的结果

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test)

similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    similar_case_sets.append(similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = xgb.XGBRegressor(n_estimators=50, random_state=42)
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_xgb = pd.Series(predictions, index=X_test.index)

# 评价结果

print("\n XGBoost不加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_xgb.values)

weight = feature_importances['RF']

# 对特征进行加权
X_train_weighted = X_train * weight
X_test_weighted = X_test * weight

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
weight_distances, weight_indices = knn_model.kneighbors(X_test_weighted)

weight_similar_case_sets = []

for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    weight_similar_cases = X_train.iloc[index]
    weight_similar_targets = y_train.iloc[index]

    weight_similar_cases_df = weight_similar_cases.copy()
    weight_similar_cases_df['Target'] = weight_similar_targets.values

    weight_similar_case_sets.append(weight_similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    similar_cases_X = X_train_weighted.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = RandomForestRegressor()
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test_weighted.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_weighted_rf = pd.Series(predictions, index=X_test_weighted.index)

# 评价结果
print("RF加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_weighted_rf.values)

# 不加权的结果

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test)

similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    similar_case_sets.append(similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = RandomForestRegressor()
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_rf = pd.Series(predictions, index=X_test.index)

# 评价结果

print("\n RF不加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_rf.values)

weight = feature_importances['GBR']

# 对特征进行加权
X_train_weighted = X_train * weight
X_test_weighted = X_test * weight

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
weight_distances, weight_indices = knn_model.kneighbors(X_test_weighted)

weight_similar_case_sets = []

for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # print(f"Test case {i+1}:")
    weight_similar_cases = X_train.iloc[index]
    weight_similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    weight_similar_cases_df = weight_similar_cases.copy()
    weight_similar_cases_df['Target'] = weight_similar_targets.values

    # 输出相似案例集合
    weight_similar_case_sets.append(weight_similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train_weighted.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = GradientBoostingRegressor()
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test_weighted.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_weighted_gbr = pd.Series(predictions, index=X_test_weighted.index)

# 评价结果
print("GBR加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_weighted_gbr.values)

# 不加权的结果

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test)

similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    similar_case_sets.append(similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = GradientBoostingRegressor()
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_gbr = pd.Series(predictions, index=X_test.index)

# 评价结果

print("\n GBR不加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_gbr.values)

weight = feature_importances['LR']

# 对特征进行加权
X_train_weighted = X_train * weight
X_test_weighted = X_test * weight

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
weight_distances, weight_indices = knn_model.kneighbors(X_test_weighted)

weight_similar_case_sets = []

for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # print(f"Test case {i+1}:")
    weight_similar_cases = X_train.iloc[index]
    weight_similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    weight_similar_cases_df = weight_similar_cases.copy()
    weight_similar_cases_df['Target'] = weight_similar_targets.values

    # 输出相似案例集合
    weight_similar_case_sets.append(weight_similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train_weighted.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = LinearRegression()
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test_weighted.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_weighted_lr = pd.Series(predictions, index=X_test_weighted.index)

# 评价结果
print("LR加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_weighted_lr.values)

# 不加权的结果

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test)

similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    similar_case_sets.append(similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 Gradient Boosting 回归模型
    model_similar = LinearRegression()
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_lr = pd.Series(predictions, index=X_test.index)

# 评价结果

print("\n LR不加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_lr.values)

weight = feature_importances['SVR']

# 对特征进行加权
X_train_weighted = X_train * weight
X_test_weighted = X_test * weight

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
weight_distances, weight_indices = knn_model.kneighbors(X_test_weighted)

weight_similar_case_sets = []

for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # print(f"Test case {i+1}:")
    weight_similar_cases = X_train.iloc[index]
    weight_similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    weight_similar_cases_df = weight_similar_cases.copy()
    weight_similar_cases_df['Target'] = weight_similar_targets.values

    # 输出相似案例集合
    weight_similar_case_sets.append(weight_similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(weight_distances, weight_indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train_weighted.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 svr 回归模型
    model_similar = SVR(kernel='rbf')
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test_weighted.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_weighted_svr = pd.Series(predictions, index=X_test_weighted.index)

# 评价结果
print("SVR加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_weighted_svr.values)

# 不加权的结果

# 基于kNN的案例检索
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean') 

# 特征加权检索得到的相似案例信息
knn_model.fit(X_train, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test)

similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    similar_case_sets.append(similar_cases_df)

# 基于相似案例与目标案例之间的距离进行预测
predictions = []
for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 svr 回归模型
    model_similar = SVR(kernel='rbf')
    model_similar.fit(similar_cases_X, similar_cases_y)

    # 使用训练好的模型对目标测试案例进行预测
    prediction = model_similar.predict(X_test.iloc[[i]])[0]
    predictions.append(prediction)

# 将所有预测结果存储为 Pandas Series
predicted_labels_svr = pd.Series(predictions, index=X_test.index)

# 评价结果

print("\n SVR不加权后的结果: \n")
results_shap_gbr = evaluate_predictions(y_test.values, predicted_labels_svr.values)


# 计算绝对误差
errors = {
    'LightGBM': np.abs(predicted_labels_weighted_lightgbm - y_test),
    'XGBoost': np.abs(predicted_labels_weighted_xgb - y_test),
    'Random Forest': np.abs(predicted_labels_weighted_rf - y_test),
    'Gradient Boosting': np.abs(predicted_labels_weighted_gbr - y_test),
    'Linear Regression': np.abs(predicted_labels_weighted_lr - y_test),
    'SVR': np.abs(predicted_labels_weighted_svr - y_test)
}

# 设置图形风格
sns.set(style="whitegrid")

# 绘制箱线图
plt.figure(figsize=(12, 6))
sns.boxplot(data=errors_df, palette="pastel")
plt.title('Comparison of Prediction Errors', fontsize=16)
plt.ylabel('Absolute Error', fontsize=12)
plt.ylim(0, 0.25)  # 设置Y轴范围
plt.xticks(rotation=45, fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)

# 添加背景色和边框
plt.gca().set_facecolor('whitesmoke')
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

# 显示图像
plt.tight_layout()
plt.show()
