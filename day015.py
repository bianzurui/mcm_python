
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 1. 生成模拟数据
rng = np.random.default_rng(42)

X = rng.normal(0, 1, (300, 4))

score = (
    1.5 * X[:, 0]
    - 1.2 * X[:, 1]
    + 1.8 * X[:, 2]
)

y = (score > 0).astype(int)

# 2. 划分数据
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. 创建两个模型
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42
    )
}

# 4. 训练并比较
for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    print(name)
    print("Accuracy:", round(acc, 3))
    print("F1:", round(f1, 3))

    print("特征重要性：")
    print(np.round(model.feature_importances_, 3))
