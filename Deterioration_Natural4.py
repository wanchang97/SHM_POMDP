import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma
import os

# --- 全局绘图配置（增强可见性） ---
plt.rcParams.update({
    'font.size': 16,
    'font.family': 'serif',
    "text.usetex": True,      # 启用 LaTeX 渲染以匹配您的文档
    "text.latex.preamble": r"\usepackage{mathptmx}"
})

# 1. 路径与基础设置
script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
folder_path = os.path.join(script_dir, 'figures', 'Deterioration_Natural')
os.makedirs(folder_path, exist_ok=True)

np.random.seed(42)
T, dt = 50, 0.001
time = np.arange(0, T + dt, dt)
n_steps, n_sims = len(time), 5
E0 = 200  # 初始杨氏模量 (GPa)

# 2. 物理参数校准 (基于 Table 3)
# Gradual (Gamma): 50年约 10% 劣化
target_mu_g, cv_g = 20, 0.2
beta_g = target_mu_g / ((cv_g * target_mu_g)**2)
alpha_g = (target_mu_g * beta_g) / T

# Sudden (CPP): 基于 lambda=0.04, 均值 5 GPa 的跳跃
lam, mu_j, cv_j = 0.04, 5, 0.25
beta_j = mu_j * (cv_j**2)
alpha_j = mu_j / beta_j

# 3. 执行绘图
fig, axes = plt.subplots(1, 3, figsize=(20, 7))

for i in range(n_sims):
    # 计算渐进劣化 (Gamma)
    inc_g = np.random.gamma(alpha_g * dt, beta_g, size=n_steps - 1)
    D_grad = np.concatenate(([0], np.cumsum(inc_g)))
    
    # 计算突发劣化 (CPP)
    num_jumps = np.random.poisson(lam * T)
    jump_times = np.sort(np.random.uniform(0, T, num_jumps))
    jump_sizes = np.random.gamma(alpha_j, beta_j, num_jumps)
    D_sudden = np.zeros_like(time)
    for tj, sj in zip(jump_times, jump_sizes):
        D_sudden[time >= tj] += sj

    # 总模量
    E_t = E0 - D_grad - D_sudden

    # 绘图
    axes[0].plot(time, D_grad, alpha=0.8, label=f'R{i+1}')
    axes[1].step(time, D_sudden, where='post', alpha=0.8)
    axes[2].plot(time, E_t, alpha=0.8)

# 4. 关键：解决显示不全的格式调整
axes[0].set_title(r"\textbf{Gradual Deterioration}", pad=15)
axes[0].set_ylabel(r"Deterioration (GPa)", labelpad=10)

axes[1].set_title(r"\textbf{Sudden Deterioration}", pad=15)
axes[1].set_ylabel(r"Deterioration (GPa)", labelpad=10)

axes[2].set_title(r"\textbf{Total Young's Modulus} $E(t)$", pad=15)
axes[2].set_ylabel(r"Stiffness (GPa)", labelpad=10)

for ax in axes:
    ax.set_xlabel("Time (years)")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_xlim(0, T)

# --- 布局优化核心步骤 ---
plt.tight_layout(rect=[0.05, 0.03, 1, 0.95]) # 留出左侧和底部空间
# 或者使用 subplots_adjust 强制留白
# fig.subplots_adjust(left=0.1, bottom=0.15, wspace=0.3)

save_path = os.path.join(folder_path, 'NaturalDeterioration_Fixed.png')
plt.savefig(save_path, bbox_inches='tight', dpi=300) # bbox_inches='tight' 自动包含溢出部分
plt.show()

print(f"图像已保存至: {save_path}")