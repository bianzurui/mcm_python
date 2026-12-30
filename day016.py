
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    learning_curve
)
import numpy as np

# 1. 创建模拟数据
rng = np.random.default_rng(42)

X = rng.normal(0, 1, (300, 4))

score = (
    1.5 * X[:, 0]
    - 1.2 * X[:, 1]
    + 1.8 * X[:, 2]
)

y = (score > 0).astype(int)

# 2. 划分训练集和测试集
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 1. 设置参数搜索范围
param_grid = {
    "max_depth": [2, 3, 4, 5],
    "min_samples_split": [2, 5, 10]
}

# 2. 创建网格搜索
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

# 3. 执行搜索
grid.fit(X_train, y_train)

# 4. 查看最优结果
print("最佳参数：", grid.best_params_)
print("交叉验证准确率：", grid.best_score_)

# 5. 使用独立测试集评价
best_model = grid.best_estimator_
test_pred = best_model.predict(X_test)

from sklearn.metrics import accuracy_score

print("测试集准确率：",
      accuracy_score(y_test, test_pred))

# 6. 绘制学习曲线所需的数据
sizes, train_scores, valid_scores = learning_curve(
    best_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy",
    train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0]
)

print("训练样本数量：", sizes)
print("平均训练成绩：", train_scores.mean(axis=1))
print("平均验证成绩：", valid_scores.mean(axis=1))
