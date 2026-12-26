# 1. 导入工具
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# 2. 生成模拟数据
rng = np.random.default_rng(42)

X = rng.normal(0, 1, (200, 3))

# 3. 生成分类标签
score = (
    1.5 * X[:, 0]
    - 1.2 * X[:, 1]
    + 1.8 * X[:, 2]
)

y = (score > 0).astype(int)

# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. 创建逻辑回归模型
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

# 6. 训练模型
model.fit(X_train, y_train)

# 7. 预测分类结果
pred = model.predict(X_test)

# 8. 预测爆满的概率
prob = model.predict_proba(X_test)[:, 1]

# 9. 计算准确率
acc = accuracy_score(y_test, pred)

print("准确率：", acc)

# 10. 输出混淆矩阵
print("混淆矩阵：")
print(confusion_matrix(y_test, pred))

# 11. 查看前5条预测概率
print("前5条爆满概率：")
print(np.round(prob[:5], 3))