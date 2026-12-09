import numpy as np
import pandas as pd
from scipy import stats

# 1. 单样本检验数据
visitor = np.array([
    320, 310, 350, 290, 330,
    340, 305, 315, 360, 325
])

# 2. 独立样本检验数据
weekend = np.array([
    200, 450, 480
])

weekday = np.array([
    350, 400, 280, 190,
    220, 300, 330
])

# 3. 配对样本检验数据
model_A = np.array([
    12, 15, 10, 18,
    14, 16, 11, 20
])

model_B = np.array([
    10, 13, 9, 14,
    12, 13, 10, 15
])

# 4. 相关性分析数据
temperature = np.array([
    16, 18, 20, 22, 24,
    26, 28, 30, 32, 25
])

visitor_corr = np.array([
    150, 180, 220, 260, 300,
    350, 400, 450, 500, 320
])

# 1. 单样本 t 检验

result1 = stats.ttest_1samp(
    visitor,
    popmean=300
)

print("单样本 t 检验")
print("t统计量：", result1.statistic)
print("p-value：", result1.pvalue)

# 2. Welch 独立样本 t 检验

result2 = stats.ttest_ind(
    weekend,
    weekday,
    equal_var=False,
    alternative="two-sided"
)

print("\n独立样本 t 检验")
print("t统计量：", result2.statistic)
print("p-value：", result2.pvalue)
print("自由度：", result2.df)

# 3. 配对样本 t 检验

difference = model_A - model_B

print("平均误差改善：", np.mean(difference))

result3 = stats.ttest_rel(
    model_A,
    model_B,
    alternative="two-sided"
)

print("\n配对样本 t 检验")
print("t统计量：", result3.statistic)
print("p-value：", result3.pvalue)
print("自由度：", result3.df)

# 4. Pearson 相关性显著性检验

result4 = stats.pearsonr(
    temperature,
    visitor_corr
)

print("\nPearson 相关性检验")
print("Pearson系数：", result4.statistic)
print("p-value：", result4.pvalue)

# 5. Spearman 相关性显著性检验

result5 = stats.spearmanr(
    temperature,
    visitor_corr
)

print("\nSpearman 相关性检验")
print("Spearman系数：", result5.statistic)
print("p-value：", result5.pvalue)