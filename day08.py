import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 创建模拟数据
df = pd.DataFrame({
    "Temperature_C": [16, 18, 20, 22, 24, 26,
                      28, 30, 19, 23, 27, 31],

    "FeelsLike": [16.5, 18.4, 20.7, 22.5, 24.6, 26.9,
                  28.5, 30.8, 19.6, 23.3, 27.5, 31.2],

    "Rain": [0, 1, 0, 2, 0, 1, 3, 0, 2, 1, 0, 2],

    "Weekend": [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],

    "Holiday": [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],

    "Visitor": [220, 230, 330, 255, 380, 420,
                350, 430, 270, 390, 500, 390],

    "DayType": ["工作日", "工作日", "周末", "工作日",
                "周末", "工作日", "周末", "工作日",
                "周末", "工作日", "周末", "工作日"]
})

print("数据预览：")
print(df.head())

# 2. 计算协方差
cov_result = df["Temperature_C"].cov(
    df["Visitor"]
)

# 3. 计算 Pearson 相关系数
pearson_result = df["Temperature_C"].corr(
    df["Visitor"],
    method="pearson"
)

# 4. 计算 Spearman 秩相关系数
spearman_result = df["Temperature_C"].corr(
    df["Visitor"],
    method="spearman"
)

# 5. 输出结果
print("\n协方差：", cov_result)
print("Pearson：", pearson_result)
print("Spearman：", spearman_result)

# 6. 选择数值型变量
numeric_df = df.select_dtypes(
    include="number"
)

# 7. 计算 Pearson 相关矩阵
corr_matrix = numeric_df.corr(
    method="pearson"
)

# 8. 输出相关矩阵
print("\n相关矩阵：")
print(corr_matrix.round(3))

# 9. 设置中文字体
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False

# 10. 创建画布
plt.figure(figsize=(9, 7))

# 11. 绘制热力图
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".3f",
    vmin=-1,
    vmax=1
)

# 12. 设置标题
plt.title("游客数据相关矩阵热力图")

# 13. 显示图像
plt.tight_layout()
plt.show()

# 14. 选择解释变量，不包含 Visitor
X = numeric_df[
    ["Temperature_C", "FeelsLike",
     "Rain", "Weekend", "Holiday"]
]

# 15. 计算解释变量之间的相关矩阵
predictor_corr = X.corr(
    method="pearson"
)

# 16. 自动检查高度相关的变量
for i in range(len(predictor_corr.columns)):
    for j in range(i + 1, len(predictor_corr.columns)):

        r = predictor_corr.iloc[i, j]

        if abs(r) > 0.8:
            print(
                "需要关注：",
                predictor_corr.columns[i],
                "与",
                predictor_corr.columns[j],
                "相关系数：",
                round(r, 3)
            )
