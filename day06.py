import pandas as pd

# 1. 创建原始数据
df = pd.DataFrame({
    "Date": [
        "2026-11-01", "2026-11-02",
        "2026-11-03", "2026-11-04",
        "2026-11-05", "2026-11-06",
        "2026-11-07", "2026-11-08",
        "2026-11-09", "2026-11-10"
    ],

    "Temperature": [20, 22, 25, 21, 18,
                    19, 26, 28, 23, 24],

    "Rain": [0, 5, 0, 2, 0,
             3, 0, 0, 4, 1],

    "Visitor": [200, 350, 400, 280, 190,
                220, 450, 480, 300, 330]
})

# 2. 转换日期类型
df["Date"] = pd.to_datetime(df["Date"])

# 3. 查看原始数据
print(df)
# 4. 创建是否下雨的特征
df["RainFlag"] = (df["Rain"] > 0).astype(int)
# 5. 创建温度等级
df["TemperatureLevel"] = pd.cut(
    df["Temperature"],
    bins=[-float("inf"), 20, 23, float("inf")],
    labels=["低温", "中温", "高温"]
)
# 6. 创建交互特征
df["WeatherInteraction"] = (
    df["Temperature"] * df["Rain"]
)
# 7. 提取月份
df["Month"] = df["Date"].dt.month

# 8. 提取星期几
df["DayOfWeek"] = df["Date"].dt.dayofweek

# 9. 创建是否周末的特征
df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)
# 10. 查看特征工程后的完整数据
print("特征工程后的数据：")
print(df)
# 11. 选择模型输入特征
X = df[
    [
        "Temperature",
        "Rain",
        "RainFlag",
        "WeatherInteraction",
        "DayOfWeek",
        "IsWeekend"
    ]
]

# 12. 选择预测目标
y = df["Visitor"]

# 13. 查看数据
print("X的数据：")
print(X)

print("y的数据：")
print(y)
from sklearn.model_selection import train_test_split

# 14. 划分训练集和测试集
# 按时间顺序划分数据集
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]
# 15. 查看数据规模
print("训练集大小：", X_train.shape)
print("测试集大小：", X_test.shape)
from sklearn.preprocessing import StandardScaler

# 16. 创建标准化工具
scaler = StandardScaler()

# 17. 标准化训练集
X_train_scaled = scaler.fit_transform(X_train)

# 18. 标准化测试集
X_test_scaled = scaler.transform(X_test)

# 19. 查看结果
print("训练集标准化结果：")
print(X_train_scaled)

print("测试集标准化结果：")
print(X_test_scaled)