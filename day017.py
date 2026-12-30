
# Day17：支持向量机（SVM）实战

# 1. 导入需要的工具
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# 2. 创建模拟数据
rng = np.random.default_rng(42)

X = rng.normal(0, 1, (300, 4))

score = (
    1.5 * X[:, 0]
    - 1.2 * X[:, 1]
    + 1.8 * X[:, 2]
)

y = (score > 0).astype(int)


# 3. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. 创建三个 SVM 模型
models = {
    "SVM Linear": make_pipeline(
        StandardScaler(),
        SVC(kernel="linear", C=1)
    ),

    "SVM RBF": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1, gamma="scale")
    ),

    "SVM Poly": make_pipeline(
        StandardScaler(),
        SVC(kernel="poly", C=1, degree=3)
    )
}


# 5. 创建五折交叉验证
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 6. 比较三个模型
results = {}

print("========== SVM交叉验证结果 ==========")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    results[name] = scores.mean()

    print("\n模型：", name)
    print("每次准确率：", np.round(scores, 3))
    print("平均准确率：", round(scores.mean(), 3))
    print("标准差：", round(scores.std(), 3))


# 7. 找出交叉验证平均准确率最高的模型
best_name = max(results, key=results.get)
best_model = models[best_name]

print("\n========== 最佳模型 ==========")
print("最佳模型：", best_name)
print("交叉验证准确率：", round(results[best_name], 3))


# 8. 在训练集上训练最佳模型
best_model.fit(X_train, y_train)


# 9. 使用独立测试集进行预测
test_pred = best_model.predict(X_test)

test_acc = accuracy_score(y_test, test_pred)

print("\n========== 独立测试集结果 ==========")
print("测试集准确率：", round(test_acc, 3))
