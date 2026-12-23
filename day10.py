import numpy as np
from scipy import stats

# 1. 准备两个模型的误差数据
model_A = np.array([12, 15, 10, 18, 14, 16, 11, 20])
model_B = np.array([10, 13, 9, 14, 12, 13, 10, 15])

# 2. 计算每一天的误差差值
difference = model_A - model_B

# 3. 计算样本数量和平均差值
n = len(difference)
mean_diff = np.mean(difference)

# 4. 计算差值的标准差
sd_diff = np.std(difference, ddof=1)

# 5. 计算标准误
se = sd_diff / np.sqrt(n)

# 6. 配对t检验
result = stats.ttest_rel(model_A, model_B)

# 7. 计算t临界值
t_critical = stats.t.ppf(0.975, df=n-1)

# 8. 计算95%置信区间
margin = t_critical * se

lower = mean_diff - margin
upper = mean_diff + margin

# 9. 计算配对效应量
effect_size = mean_diff / sd_diff

# 10. 输出结果
print("平均误差差值：", mean_diff)
print("标准误：", se)

print("t统计量：", result.statistic)
print("p-value：", result.pvalue)

print("95%置信区间：", lower, upper)

print("配对效应量：", effect_size)