# 1. 导入工具
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

# 2. 创建模拟数据
rng = np.random.default_rng(42)

t = np.linspace(5, 35, 60)
X = t.reshape(-1, 1)

y = 120 + 12*t - 0.25*t**2
y = y + rng.normal(0, 12, 60)

# 3. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 4. 进一步划分验证集
X_sub, X_val, y_sub, y_val = train_test_split(
    X_train, y_train,
    test_size=0.25,
    random_state=42
)

# 5. 初始化最小误差
best_mae = float("inf")

# 6. 自动比较1～5次模型
for degree in range(1, 6):

    model = make_pipeline(
        PolynomialFeatures(
            degree=degree,
            include_bias=False
        ),
        LinearRegression()
    )

    model.fit(X_sub, y_sub)

    pred = model.predict(X_val)

    mae = mean_absolute_error(y_val, pred)

    print(degree, "次模型验证MAE：", mae)

    # 保存目前最好的模型
    if mae < best_mae:
        best_mae = mae
        best_degree = degree
        best_model = model

# 7. 输出最佳次数
print("最佳次数：", best_degree)
print("最佳验证MAE：", best_mae)

# 8. 重新训练最佳模型
best_model.fit(X_train, y_train)

# 9. 最终测试
final_pred = best_model.predict(X_test)

final_mae = mean_absolute_error(
    y_test, final_pred
)

print("最终测试MAE：", final_mae)

# 10. 预测25℃时的游客人数
new_pred = best_model.predict([[25]])

print("25℃预测游客人数：", new_pred)