
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error

# 1. 生成模拟数据
rng = np.random.default_rng(42)

X = rng.normal(0, 1, (200, 6))

y = (
    100
    + 30 * X[:, 0]
    - 20 * X[:, 1]
    + 10 * X[:, 2]
    + rng.normal(0, 10, 200)
)

# 2. 划分数据
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 创建三个模型
models = {
    "Linear": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),
    "Ridge": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),
    "Lasso": make_pipeline(
        StandardScaler(),
        Lasso(alpha=1.0)
    )
}

# 4. 训练并比较模型
for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)

    print(name, "MAE:", round(mae, 2))