
import pandas as pd
import matplotlib.pyplot as plt

# 1. 创建数据
df = pd.DataFrame({
    "Date": [
        "2026-11-01", "2026-11-02",
        "2026-11-03", "2026-11-04",
        "2026-11-05", "2026-11-06",
        "2026-11-07", "2026-11-08",
        "2026-11-09", "2026-11-10"
    ],
    "Temperature": [20, 22, 25, 21, 18, 19, 26, 28, 23, 24],
    "Rain": [0, 5, 0, 2, 0, 3, 0, 0, 4, 1],
    "Visitor": [200, 350, 400, 280, 190, 220, 450, 480, 300, 330]
})

# 2. 日期处理
df["Date"] = pd.to_datetime(df["Date"])
df["DayOfWeek"] = df["Date"].dt.dayofweek

# 3. 创建周末特征
df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

df["DayType"] = df["IsWeekend"].map({
    0: "工作日",
    1: "周末"
})

# 4. 创建降雨特征
df["RainFlag"] = (
    df["Rain"] > 0
).astype(int)

# 5. 创建温度等级
df["TemperatureLevel"] = pd.cut(
    df["Temperature"],
    bins=[float("-inf"), 20, 23, float("inf")],
    labels=["低温", "中温", "高温"]
)

print("===== 完整特征数据 =====")
print(df)

# 6. 降雨与日期类型分组
rain_result = df.groupby(
    ["DayType", "RainFlag"]
)["Visitor"].agg([
    "count", "mean", "median", "std"
]).reset_index()

print("\n===== 降雨分组统计 =====")
print(rain_result.round(2))

# 7. 温度与日期类型分组
temp_result = df.groupby(
    ["DayType", "TemperatureLevel"],
    observed=True
)["Visitor"].agg([
    "count", "mean", "median", "std"
]).reset_index()

print("\n===== 温度分组统计 =====")
print(temp_result.round(2))

# 8. 设置中文字体
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

# 9. 创建降雨分组标签
rain_result["Group"] = (
    rain_result["DayType"]
    + "-"
    + rain_result["RainFlag"].map({
        0: "无雨",
        1: "有雨"
    })
)

# 10. 绘制降雨分组图
plt.figure(figsize=(8, 4))
plt.bar(rain_result["Group"], rain_result["mean"])
plt.title("Rain and DayType vs Visitor")
plt.xlabel("Group")
plt.ylabel("Average Visitor")
plt.tight_layout()
plt.show()

# 11. 创建温度分组标签
temp_result["Group"] = (
    temp_result["DayType"]
    + "-"
    + temp_result["TemperatureLevel"].astype(str)
)

# 12. 绘制温度分组图
plt.figure(figsize=(8, 4))
plt.bar(temp_result["Group"], temp_result["mean"])
plt.title("Temperature and DayType vs Visitor")
plt.xlabel("Group")
plt.ylabel("Average Visitor")
plt.tight_layout()
plt.show()
