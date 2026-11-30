import pandas as pd

# 1. 创建第一部分天气数据
weather1 = {
    "Date": ["2026-11-01", "2026-11-02", "2026-11-03"],
    "Temperature": [20, 22, 25],
    "Rain": [0, 5, 0]
}
# 2. 创建第二部分天气数据
weather2 = {
    "Date": ["2026-11-04", "2026-11-05"],
    "Temperature": [21, 18],
    "Rain": [2, 0]
}
# 3. 转换为DataFrame
df1 = pd.DataFrame(weather1)
df2 = pd.DataFrame(weather2)
# 4. 查看数据
print(df1)
print(df2)
# 5. 拼接两份天气数据
weather_df = pd.concat(
    [df1, df2],
    ignore_index=True
)
# 6. 查看拼接结果
print("完整天气数据：")
print(weather_df)
# 7. 创建游客数据
visitor_data = {
    "Date": [
        "2026-11-01",
        "2026-11-02",
        "2026-11-03",
        "2026-11-04",
        "2026-11-05"
    ],
    "Visitor": [200, 350, 400, 280, 190]
}
# 8. 转换为DataFrame
visitor_df = pd.DataFrame(visitor_data)
# 9. 查看游客数据
print("游客数据：")
print(visitor_df)
# 10. 根据日期合并
final_df = pd.merge(
    weather_df,
    visitor_df,
    on="Date",
    how="inner"
)
# 11. 查看最终数据
print("最终完整数据：")
print(final_df)
# 12. 检查数据规模
print("数据规模：")
print(final_df.shape)
# 13. 检查每列缺失值
print("缺失值数量：")
print(final_df.isnull().sum())
# 14. 检查重复行
print("重复数据数量：")
print(final_df.duplicated().sum())
# 15. 转换日期类型
final_df["Date"] = pd.to_datetime(final_df["Date"])
# 16. 查看最终数据类型
print("最终数据类型：")
print(final_df.dtypes)