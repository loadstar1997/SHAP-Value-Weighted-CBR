import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.ensemble import RandomForestRegressor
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

# 计算核矩阵
def compute_kernel(X, kernel='rbf', gamma=1.0):
    if kernel == 'rbf':
        return rbf_kernel(X, gamma=gamma)
    else:
        raise NotImplementedError(f"Kernel {kernel} is not implemented")

# 计算中心化的核矩阵
def center_kernel(K):
    N = K.shape[0]
    H = np.eye(N) - np.ones((N, N)) / N
    return H @ K @ H

# 计算HSIC值
def compute_hsic(X, y, gamma=1.0):
    K_X = center_kernel(compute_kernel(X, gamma=gamma))
    K_y = center_kernel(compute_kernel(y[:, np.newaxis], gamma=gamma))
    return np.trace(K_X @ K_y)

# HSIC-Lasso特征选择
def hsic_lasso(X, y, gamma=1.0, alpha=0.1):
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 计算每个特征的HSIC值
    hsic_values = np.array([compute_hsic(X_scaled[:, i:i+1], y, gamma=gamma) for i in range(X_scaled.shape[1])])
    
    # 构建Lasso模型
    lasso = Lasso(alpha=alpha)
    
    # 将HSIC值作为目标权重，使用Lasso进行特征选择
    lasso.fit(X_scaled * hsic_values, y)
    
    # 返回选中的特征（权重不为0的特征）
    selected_features = np.where(lasso.coef_ != 0)[0]
    
    return selected_features, lasso.coef_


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
    "tele": "./data/tele.csv"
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

name = dataset_names[0]
print('name')
X = processed_datasets[name]['X']
y = processed_datasets[name]['y']


# 设置 Lasso 与 HSIC-Lasso 模型的正则化强度参数 alpha
alpha_value = 100

# 初始化并训练 Lasso 模型
lasso = Lasso(alpha=alpha_value)
lasso.fit(X, y)

# 输出 Lasso 回归系数（即特征的权重）
# print("Lasso coefficients (Feature weights):")
# for i, coef in enumerate(lasso.coef_):
#     print(f"Feature {i}: {coef}")

# 查看被选择的特征 (系数不为0的特征)
lasso_selected_features = np.where(lasso.coef_ != 0)[0]
lasso_coef = lasso.coef_
print(f"Lasso Selected features: {lasso_selected_features}")


# 进行HSIC-Lasso特征选择
hsic_lasso_selected_features, hsic_lasso_coef = hsic_lasso(np.array(X), np.array(y), gamma=2 ** -3, alpha=alpha_value)

print(f"HSIC-Lasso coefficients: {hsic_lasso_coef}")
print(f"HSIC-Lasso Selected features: {hsic_lasso_selected_features}")

# 获取 Lasso 和 HSIC-Lasso 选择的特征集合
lasso_selected_features_set = set(lasso_selected_features)
hsic_selected_features_set = set(hsic_lasso_selected_features)

# 取交集：两个模型都选择的特征
intersection_features = lasso_selected_features_set.intersection(hsic_selected_features_set)

print(f"交集特征索引：{sorted(intersection_features)}")
print(f"交集特征名称：{X.columns[list(intersection_features)]}")

# 取并集：Lasso 或 HSIC-Lasso 中至少一个模型选择的特征
union_features = lasso_selected_features_set.union(hsic_selected_features_set)

print(f"并集特征索引：{sorted(union_features)}")
print(f"并集特征名称：{X.columns[list(union_features)]}")


intersection_features = sorted(list(intersection_features))
union_features = sorted(list(union_features))

# 对原始矩阵 X 进行特征选择
X_selected_intersection = X.iloc[:, intersection_features]  
X_selected_union = X.iloc[:, union_features]

# 确定参与建模的特征子集名称
feature_names = X_selected_union.columns


X_selected_intersection = np.array(X_selected_intersection) 
X_selected_union = np.array(X_selected_union)

# 选择输入和输出
X = np.array(X_selected_union)
y = np.array(y)  # 同样地，确保 y 是 NumPy 数组

##################################################################################




# 将 X 转换为 DataFrame 格式以便处理特征名称
X = pd.DataFrame(X, columns=feature_names)

# 训练 XGBoost 模型
dtrain = xgb.DMatrix(X, label=y)

params = {
    'objective': 'reg:squarederror',  # 回归任务
    'max_depth': 10,
    'learning_rate': 0.1
}
model = xgb.train(params, dtrain, num_boost_round=200)

# 创建 SHAP Explainer 对象并计算 SHAP 值
explainer = shap.Explainer(model, X)
shap_values = explainer(X)

# 提取 SHAP 值以用于 summary_plot
shap_values_array = shap_values.values  # 或者直接传递 shap_values

# 使用 summary_plot 绘制全局特征重要性图
# shap.summary_plot(shap_values_array, X)
# # 绘制某个样本的局部解释图
# shap.initjs()
# shap.force_plot(explainer.expected_value, shap_values[0].values, X_test[0], feature_names=feature_names)

# 获取特征列表并找到 'N_effort' 的索引
feature_names = list(X.columns.str.strip())
n_effort_index = feature_names.index('N_effort')

# 删除 'N_effort' 相关的特征数据
# 删除 X 中对应的列
X_updated = X.drop(columns=['N_effort'])

# 删除 shap_values 中对应的特征维度
shap_values_array = shap_values.values
shap_values_updated = np.delete(shap_values_array, n_effort_index, axis=1)

# 同步更新 feature_names，删除 'N_effort'
feature_names_updated = [name for i, name in enumerate(feature_names) if i != n_effort_index]

# 绘制 summary_plot 并获取当前的 Figure 和 Axes
fig, ax = plt.subplots()  # 创建一个空白的 figure 和轴对象
shap.summary_plot(shap_values_updated, X_updated, feature_names=feature_names_updated, show=False)  # show=False 防止自动显示图表

# 通过设置 ax 来调整 X 轴范围
ax = plt.gca()  # 获取当前的轴对象
ax.set_xlim(-500, 500)  # 设置 X 轴范围


# 绘制 AFP 的依赖图
fig2, ax2 = plt.subplots()  # 创建新的 figure 和轴对象用于依赖图

# 设置依赖图的 X 轴范围
ax2.set_xlim(0, 0.1)
ax2.set_ylim(-600, 200)

shap.dependence_plot('AFP', shap_values_updated, X_updated, feature_names=feature_names_updated, ax=ax2)

# 显示依赖图
plt.show()


# 标准化 y 变量
scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()  # 将 y 进行标准化

# 划分训练测试集
X_train, X_test, y_train, y_test = train_test_split(X_updated, y_scaled, test_size=0.2, random_state=2)

# 确保 X_train, X_test, y_train, y_test 都是 Pandas 格式
X_train = pd.DataFrame(X_train, columns=X_updated.columns)
X_test = pd.DataFrame(X_test, columns=X_updated.columns)
y_train = pd.Series(y_train)
y_test = pd.Series(y_test)


# 训练 XGBoost 模型来得到 SHAP 值
dtrain = xgb.DMatrix(X_train, label=y_train)
params = {
    'objective': 'reg:squarederror',  # 回归任务
    'max_depth': 10,
    'learning_rate': 0.1
}
model = xgb.train(params, dtrain, num_boost_round=100)

# 创建 SHAP Explainer 对象并计算 SHAP 值
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_train)

# 计算每个特征的平均 SHAP 值作为特征权重
shap_values_array = shap_values.values
feature_importance = np.abs(shap_values_array).mean(axis=0)

# 将权重标准化到 [0, 1] 范围
normalized_weights = feature_importance / feature_importance.sum()

# 对特征进行加权
X_train_weighted = X_train * normalized_weights
X_test_weighted = X_test * normalized_weights

# 创建 KNeighborsRegressor 模型
knn_model = KNeighborsRegressor(n_neighbors=9, metric='euclidean')

# 训练模型
knn_model.fit(X_train_weighted, y_train)

# 对测试集进行相似案例检索
distances, indices = knn_model.kneighbors(X_test_weighted)

# 输出相似案例集合
similar_case_sets = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    print(f"Test case {i+1}:")
    similar_cases = X_train.iloc[index]
    similar_targets = y_train.iloc[index]

    # 创建一个 DataFrame 来展示相似案例及其标签
    similar_cases_df = similar_cases.copy()
    similar_cases_df['Target'] = similar_targets.values

    # 输出相似案例集合
    print(similar_cases_df)
    similar_case_sets.append(similar_cases_df)

    print(f"Distances: {distance}\n")


# 基于相似案例与目标案例之间的距离进行预测
predictions = []

for i, (distance, index) in enumerate(zip(distances, indices)):
    # 获取相似案例的特征和标签
    similar_cases_X = X_train.iloc[index]
    similar_cases_y = y_train.iloc[index]

    # 使用相似案例训练 XGBoost 模型
    dtrain_similar = xgb.DMatrix(similar_cases_X, label=similar_cases_y)
    model_similar = xgb.train(params, dtrain_similar, num_boost_round=50)  # 使用较小的轮数以避免过拟合

    # 使用训练好的模型对目标测试案例进行预测
    dtest = xgb.DMatrix(X_test.iloc[[i]])  # 需要预测的目标测试案例
    prediction = model_similar.predict(dtest)[0]
    predictions.append(prediction)

    # 输出预测值
    print(f"Test case {i+1}: Predicted value: {prediction}\n")

# 将所有预测结果存储为 Pandas Series
predicted_labels = pd.Series(predictions, index=X_test.index)

# 打印所有测试样本的预测值
print("Predictions for all test cases:")
print(predicted_labels)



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

    # 打印所有的结果
    print(f"真实的测试集标签：{y_test}")
    print(f"预测的测试集标签：{predicted_labels}")
    
    print(f"均方误差 (MSE): {mse}")
    print(f"平均绝对误差 (MAE): {mae}")
    print(f"R² 决定系数: {r2}")
    print(f"MMRE (Mean Magnitude of Relative Error): {mmre}")
    print(f"MdMRE (Median Magnitude of Relative Error): {mdmre}")
    print(f"Pred(0.25): {pred_025}")

    # 返回一个包含所有性能指标的字典
    results = {
        'MSE': mse,
        'MAE': mae,
        'R²': r2,
        'MMRE': mmre,
        'MdMRE': mdmre,
        'Pred(0.25)': pred_025
    }
    
    return results



evaluate_predictions(y_test.values, predicted_labels.values)




































'''
# 灰色关联度计算函数
def grey_relational_coefficient(x, y, min_diff=1e-5, rho=0.5):
    diff = np.abs(x - y)
    min_diff_val = np.min(diff)
    max_diff_val = np.max(diff)
    rel_coeff = (min_diff_val + rho * max_diff_val) / (diff + rho * max_diff_val + min_diff)
    return np.mean(rel_coeff, axis=1)

# 主函数：结合多个相似性度量
def predict_with_multiple_similarities(X_train, y_train, X_test, similarity_metrics_weights, n_similar=5, rho=0.5, sigma=1.0):
    """
    X_train: 训练集特征
    y_train: 训练集标签
    X_test: 测试集特征
    similarity_metrics_weights: 相似性度量与权重的字典，例如 {"euclidean": 0.4, "cosine": 0.6}
    n_similar: 最相似的样本数
    rho: 灰色关联度的分辨系数
    sigma: 高斯距离的参数
    """
    
    predicted_labels = []  # 用于存储预测的标签
    
    # 计算训练集协方差矩阵及其逆 (仅在马哈拉诺比斯距离下使用)
    if "mahalanobis" in similarity_metrics_weights:
        cov_matrix = np.cov(X_train, rowvar=False)
        cov_inv = np.linalg.pinv(cov_matrix)

    for i, test_sample in enumerate(X_test):
        test_sample = np.array(test_sample).reshape(1, -1)  # 将测试样本 reshape 成 (1, -1)
        
        combined_distances = np.zeros(X_train.shape[0])  # 用于存储组合后的距离
        
        # 遍历每个相似性度量及其权重，分别计算距离/相似度并加权求和
        for metric, weight in similarity_metrics_weights.items():
            if metric == "euclidean":
                distances = pairwise_distances(X_train, test_sample, metric='euclidean').flatten()
            elif metric == "manhattan":
                distances = pairwise_distances(X_train, test_sample, metric='manhattan').flatten()
            elif metric == "mahalanobis":
                distances = np.array([mahalanobis(test_sample.flatten(), train_sample, cov_inv) for train_sample in X_train])
            elif metric == "grey_relation":
                distances = 1 - grey_relational_coefficient(X_train, test_sample, rho=rho)
            elif metric == "cosine":
                cos_similarities = cosine_similarity(test_sample, X_train).flatten()
                distances = 1 - cos_similarities
            elif metric == "gaussian":
                distances = pairwise_distances(X_train, test_sample, metric='euclidean').flatten()
                distances = np.exp(-(distances ** 2) / (2 * sigma ** 2))
            else:
                raise ValueError(f"Unknown similarity metric: {metric}")
            
            # 根据该度量的权重对距离进行加权，并累加到 combined_distances
            combined_distances += weight * distances
        
        # 获取距离最近的 n_similar 个训练样本的索引
        similar_indices = np.argsort(combined_distances)[:n_similar]
        
        # 根据索引从训练集中取出相似的样本及其标签
        similar_labels = y_train[similar_indices]
        similar_combined_distances = combined_distances[similar_indices]
        
        # 计算权重 (反距离加权)
        weights = 1 / (similar_combined_distances + 1e-5)
        weights = weights / np.sum(weights)  # 归一化权重
        
        # 基于相似性进行加权平均标签 (适用于回归问题)
        weighted_label = np.sum(similar_labels * weights) / np.sum(weights)
        
        # 将加权结果作为当前测试样本的预测标签
        predicted_labels.append(weighted_label)
        
        # 输出当前测试样本的信息
        print(f"测试样本 {i+1}:")
        print(f"最相似的 {n_similar} 个训练样本索引：{similar_indices}")
        print(f"相应的组合距离：{similar_combined_distances}")
        print(f"相应的权重：{weights}")
        print(f"预测的标签：{weighted_label}")
        print("-" * 30)
    
    return np.array(predicted_labels)

# 评价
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
    mre = np.abs((y_test - predicted_labels) / (y_test + 1e-5))

    # 计算 MMRE（平均相对误差）
    mmre = np.mean(mre)

    # 计算 MdMRE（中位数相对误差）
    mdmre = np.median(mre)

    # 计算 Pred(0.25)（相对误差小于 25% 的比例）
    pred_025 = np.mean(mre <= 0.25)

    # 打印所有的结果
    print(f"真实的测试集标签：{y_test}")
    print(f"预测的测试集标签：{predicted_labels}")
    
    print(f"均方误差 (MSE): {mse}")
    print(f"平均绝对误差 (MAE): {mae}")
    print(f"R² 决定系数: {r2}")
    print(f"MMRE (Mean Magnitude of Relative Error): {mmre}")
    print(f"MdMRE (Median Magnitude of Relative Error): {mdmre}")
    print(f"Pred(0.25): {pred_025}")

    # 返回一个包含所有性能指标的字典
    results = {
        'MSE': mse,
        'MAE': mae,
        'R²': r2,
        'MMRE': mmre,
        'MdMRE': mdmre,
        'Pred(0.25)': pred_025
    }
    
    return results

##################################################################################

X_train, X_test, y_train, y_test = train_test_split(X_selected_intersection, y, test_size=0.2, random_state=12)

# 定义多种相似性度量及其权重
similarity_metrics_weights = {
    "euclidean": 0.4,
    "cosine": 0.4,
    "grey_relation": 0.2
}

n_similar = 7

# 进行预测，使用多个相似性度量的组合
predicted_labels_intersection = predict_with_multiple_similarities(X_train, y_train, X_test, similarity_metrics_weights, n_similar=n_similar)

result_intersection = evaluate_predictions(y_test, predicted_labels_intersection)

##################################################################################

X_train, X_test, y_train, y_test = train_test_split(X_selected_union, y, test_size=0.2, random_state=12)


# 进行预测，使用多个相似性度量的组合

predicted_labels_union = predict_with_multiple_similarities(X_train, y_train, X_test, similarity_metrics_weights, n_similar=n_similar)

result_union = evaluate_predictions(y_test, predicted_labels_union)

result_mean = evaluate_predictions(y_test, (predicted_labels_intersection+predicted_labels_union)/2)
'''
