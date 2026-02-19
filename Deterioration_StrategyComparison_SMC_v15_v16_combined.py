import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D # <--- Added for custom legend

# --- 1. CONFIGURATION (全局配置) ---
np.random.seed(42)

# 时间设置
T = 50
dt_physics = 0.01   # 物理模拟的高分辨率（为了自然的锯齿感）
dt_decision = 1.0   # 决策时间步长（每年一次）
n_physics_steps = int(T / dt_physics) + 1
physics_time = np.linspace(0, T, n_physics_steps)

# 成本定义
C_insp = 100
C_repair = 4000
C_fail = 40000 
C_rebuild = 20000

# 结构参数
E0 = 200.0
E_fail = 140.0
E_critical = 160.0 
C_beam = 0.3 

# --- PHYSICS PARAMETERS (物理劣化参数 - 激进设定以展示失效) ---
# 渐进劣化: 目标50年下降约70GPa (激进)
target_mu_g = 70.0
cv_g = 0.2
var_g = (target_mu_g * cv_g)**2
theta_g = var_g / target_mu_g       # Scale
k_g_total = target_mu_g / theta_g   # Shape (Total)
alpha_g_rate = k_g_total / T        # Shape per year

# 突发冲击: Compound Poisson Process
lambda_shock = 0.04
mu_j = 5.0
cv_j = 0.25
var_j = (mu_j * cv_j)**2
theta_j = var_j / mu_j
k_j = mu_j / theta_j

# 观测噪声
sigma_passive = 0.0005 
sigma_active  = 0.00005 
N_particles = 1000

# --- 2. PHYSICS ENGINE (物理引擎) ---

def generate_natural_deterioration(dt_step, n_steps):
    """生成精细的自然劣化曲线（渐进 + 突发）"""
    # 渐进劣化
    shape_step = alpha_g_rate * dt_step
    if shape_step > 0:
        gradual_inc = np.random.gamma(shape_step, theta_g, size=n_steps-1)
    else:
        gradual_inc = np.zeros(n_steps-1)
    gradual_curve = np.concatenate(([0], np.cumsum(gradual_inc)))
    
    # 突发劣化
    prob_shock = 1 - np.exp(-lambda_shock * dt_step)
    is_shock = np.random.rand(n_steps-1) < prob_shock
    sudden_inc = np.zeros(n_steps-1)
    n_shocks = np.sum(is_shock)
    if n_shocks > 0:
        sudden_inc[is_shock] = np.random.gamma(k_j, theta_j, size=n_shocks)
    sudden_curve = np.concatenate(([0], np.cumsum(sudden_inc)))
    
    return gradual_curve, sudden_curve

# --- 3. PARTICLE FILTER (粒子滤波) ---

def init_particles(n):
    # 初始信念：新桥梁，带有制造公差 N(E0, 2.0)
    return np.random.normal(E0, 2.0, n), np.ones(n)/n

def predict_particles(particles, dt_step):
    # 粒子前向演化
    shape_p = alpha_g_rate * dt_step
    grad_p = np.random.gamma(shape_p, theta_g, size=len(particles))
    
    prob_s = 1 - np.exp(-lambda_shock * dt_step)
    is_s = np.random.rand(len(particles)) < prob_s
    sud_p = is_s * np.random.gamma(k_j, theta_j, size=len(particles))
    
    return np.maximum(particles - grad_p - sud_p, 0.1)

def update_particles(particles, weights, z_obs, sigma):
    z_pred = C_beam / particles
    lik = np.exp(-0.5 * ((z_obs - z_pred)/sigma)**2)
    w_new = weights * lik + 1e-300
    w_new /= np.sum(w_new)
    
    # 重采样
    if 1.0/np.sum(w_new**2) < len(particles)/2:
        idx = np.random.choice(np.arange(len(particles)), size=len(particles), p=w_new)
        particles = particles[idx]
        w_new = np.ones(len(particles))/len(particles)
        
    return particles, w_new

# --- 4. STRATEGY SIMULATION (核心逻辑) ---

def run_simulation(strategy_type, params, natural_D_curves, return_history=True):
    gradual_curve, sudden_curve = natural_D_curves
    base_deterioration = gradual_curve + sudden_curve
    
    # Offset 用于追踪维修带来的状态提升
    # E(t) = E0 - Natural(t) + Offset(t)
    current_repair_offset = 0 
    
    # 日志
    log_time = []
    log_belief_mean = []
    log_belief_ci_low = []
    log_belief_ci_high = []
    log_actions = [] 
    total_cost = 0
    
    # 初始化粒子
    particles, weights = init_particles(N_particles)
    
    # 决策循环 (按年)
    decision_steps = np.arange(0, T + dt_decision, dt_decision)
    
    for i, t_now in enumerate(decision_steps):
        # --- A. 确定真实的物理状态 ---
        phy_idx = int(t_now / dt_physics)
        if phy_idx >= len(base_deterioration): phy_idx = len(base_deterioration) - 1
        
        # 真实刚度 = 初始 - 自然劣化 + 维修补偿
        E_true = E0 - base_deterioration[phy_idx] + current_repair_offset
        E_true = max(E_true, 0.1) 
        
        # --- B. 粒子预测 (Prediction) ---
        if i > 0:
            particles = predict_particles(particles, dt_decision)
            
        # --- C. 被动监测 (Passive Monitoring) ---
        z_pass = (C_beam / E_true) + np.random.normal(0, sigma_passive)
        particles, weights = update_particles(particles, weights, z_pass, sigma_passive)
        
        # 计算信念指标
        b_mean = np.average(particles, weights=weights)
        b_std = np.sqrt(np.average((particles - b_mean)**2, weights=weights))
        # 风险概率: P(E < E_critical)
        risk_prob = np.sum(weights[particles < E_critical])
        
        # --- D. 决策逻辑 (Decision Logic) ---
        action = "Nothing"
        
        # 1. Reactive: 什么都不做，直到失效
        if strategy_type == "Reactive":
            pass 
            
        # 2. Preventive: 定期维修
        elif strategy_type == "Preventive":
            interval = params.get('interval', 15)
            # 使用容差处理浮点数取模问题
            if t_now > 0 and abs(t_now % interval) < 1e-5:
                action = "Repair"
                
        # 3. Heuristic (Mean): 基于均值阈值检查
        elif strategy_type == "Heuristic_Mean":
            thresh_mean = params.get('thresh_mean', 175.0)
            if t_now > 0:
                # 如果均值低 或 不确定性过大(std>5)，则检查
                if b_mean < thresh_mean or b_std > 5.0:
                    action = "Inspect"
                    
        # 4. Heuristic (ProbOfFailure): 基于风险的策略
        elif strategy_type == "Heuristic_ProbOfFailure":
            # w = [Interval, P_th_Inspect, P_th_Repair]
            w = params.get('w', [100, 0.005, 0.02]) 
            dt_I, p_th_I, p_th_R = w
            
            if t_now > 0:
                # 时钟触发 (Interval)
                if abs(t_now % dt_I) < 1e-5:
                    action = "Inspect"
                # 风险触发 (Risk > Threshold)
                elif risk_prob > p_th_I:
                    action = "Inspect"
                    
        # --- E. 执行检查 (Execute Inspect) ---
        if action == "Inspect":
            total_cost += C_insp
            # 获取高精度数据
            z_act = (C_beam / E_true) + np.random.normal(0, sigma_active)
            particles, weights = update_particles(particles, weights, z_act, sigma_active)
            
            # 重新评估信念
            b_mean = np.average(particles, weights=weights)
            risk_prob = np.sum(weights[particles < E_critical])
            
            # 检查后的决策 (Post-Inspection Logic)
            if strategy_type == "Heuristic_Mean":
                # 如果确认不安全 -> 维修
                if b_mean < E_critical:
                    action = "Repair"
                    
            elif strategy_type == "Heuristic_ProbOfFailure":
                # 如果确认风险仍高 -> 维修
                p_th_R = params['w'][2]
                if risk_prob > p_th_R:
                    action = "Repair"

        # --- F. 执行维修/失效 (Execute Repair/Collapse) ---
        step_cost = 0
        
        # 检查是否发生物理失效
        if E_true < E_fail:
            action = "Collapse"
            step_cost += C_fail + C_rebuild
            
            # 重置物理状态 & 信念
            current_repair_offset = base_deterioration[phy_idx] 
            E_true = E0
            particles, weights = init_particles(N_particles)
            
        # 执行维修
        elif action == "Repair":
            step_cost += C_repair
            
            # 重置物理状态
            current_repair_offset = base_deterioration[phy_idx]
            E_true = E0
            # 重置信念 (The Fix: Clean Slate)
            particles, weights = init_particles(N_particles)
            
        total_cost += step_cost
        
        # --- G. 记录 ---
        if return_history:
            log_time.append(t_now)
            # 记录信念统计
            b_mean = np.average(particles, weights=weights)
            b_std = np.sqrt(np.average((particles - b_mean)**2, weights=weights))
            log_belief_mean.append(b_mean)
            log_belief_ci_low.append(b_mean - 1.96*b_std)
            log_belief_ci_high.append(b_mean + 1.96*b_std)
            if action != "Nothing":
                log_actions.append((t_now, action))

    if not return_history:
        return {'cost': total_cost}

    # --- H. 重建精细历史 (用于绘图) ---
    # 根据维修动作，在精细时间轴上重建 E(t)
    fine_E = []
    offset_map = np.zeros_like(base_deterioration)
    repair_times = [a[0] for a in log_actions if a[1] in ["Repair", "Collapse"]]
    
    for rt in repair_times:
        idx = int(rt / dt_physics)
        if idx < len(offset_map):
            curr_offset = base_deterioration[idx]
            offset_map[idx:] = curr_offset 
            
    fine_E_curve = E0 - base_deterioration + offset_map
    
    return {
        'fine_time': physics_time,
        'fine_E': fine_E_curve,
        'belief_t': log_time,
        'belief_mean': log_belief_mean,
        'belief_low': log_belief_ci_low,
        'belief_high': log_belief_ci_high,
        'actions': log_actions,
        'cost': total_cost
    }

# --- 5. EXECUTE & PLOT (执行与绘图) ---

if __name__ == "__main__":
    # 1. 生成共享的“自然”劣化曲线
    gradual, sudden = generate_natural_deterioration(dt_physics, n_physics_steps)

    # 2. 定义策略配置
    strategies_cfg = {
        "Reactive": {},
        "Preventive": {'interval': 15},
        "Heuristic_Mean": {'thresh_mean': 175.0},
        # Antonios: 永不定期检查(100), 风险>0.5%检查, 风险>2%维修
        "Heuristic_ProbOfFailure": {'w': [100, 0.005, 0.02]} 
    }

    results = {}
    for name, cfg in strategies_cfg.items():
        results[name] = run_simulation(name, cfg, (gradual, sudden))

    # 3. 绘图 (单次轨迹)
    fig, axes = plt.subplots(4, 1, figsize=(10, 16), sharex=True, sharey=True)
    cols = ['#d62728', '#ff7f0e', '#1f77b4', '#2ca02c'] # 红, 橙, 蓝, 绿

    for i, (name, res) in enumerate(results.items()):
        ax = axes[i]
        color = cols[i]
        
        # 真实刚度
        ax.plot(res['fine_time'], res['fine_E'], color='black', lw=1.5, label='True Stiffness')
        
        # 信念
        if "Heuristic" in name:
            ax.plot(res['belief_t'], res['belief_mean'], color=color, ls='--', label='Belief Mean')
            ax.fill_between(res['belief_t'], res['belief_low'], res['belief_high'], color=color, alpha=0.2, label='95% CI')
        
        # 动作标记
        for t, act in res['actions']:
            if act == "Inspect":
                y_val = res['fine_E'][int(t/dt_physics)]
                ax.scatter(t, y_val, marker='o', facecolors='white', edgecolors='blue', s=60, zorder=5, label='Inspection')
            elif act == "Repair":
                ax.axvline(x=t, color='green', ls='-', lw=3, alpha=0.5, label='Repair')
            elif act == "Collapse":
                ax.axvline(x=t, color='red', ls='-', lw=3, alpha=0.5, label='Collapse')
                
        # 设置
        ax.set_ylim(130, 210)
        ax.axhline(E_critical, color='gray', ls=':', label='Safety Limit (160)')
        ax.axhline(E_fail, color='black', ls='-', lw=1, label='Failure Limit (140)')
        ax.set_ylabel("Stiffness (GPa)")
        
        title_str = f"{name} | Total Cost: ${res['cost']:,.0f}"
        if name == "Preventive": title_str += " (Repair every 15y)"
        ax.set_title(title_str, fontweight='bold', color=color, loc='left')
        ax.grid(True, alpha=0.3)
        
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='lower left', ncol=5, fontsize=8)

    axes[-1].set_xlabel("Time (Years)")
    plt.tight_layout()
    plt.savefig('Strategy_Comparison_v15_v16.png', dpi=300)
    plt.show()

    # 4. Monte Carlo 总成本对比
    N_MC = 100
    mc_results = {k: [] for k in strategies_cfg.keys()}

    print(f"Running Monte Carlo simulation ({N_MC} runs)...")
    for i in range(N_MC):
        if i % 10 == 0:
            print(f"Processing Run {i}/{N_MC}...")
        gradual, sudden = generate_natural_deterioration(dt_physics, n_physics_steps)
        
        for name, cfg in strategies_cfg.items():
            cost = run_simulation(name, cfg, (gradual, sudden), return_history=False)['cost']
            mc_results[name].append(cost)

    # --- 绘图: 带自定义图例的箱线图 ---
    plt.figure(figsize=(10, 6))
    labels = list(mc_results.keys())
    data = [mc_results[k] for k in labels]

    # 计算均值并打印
    means = [np.mean(d) for d in data]
    print("Mean costs:", dict(zip(labels,means)))

    # 绘制箱线图
    plt.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showmeans=True,
        # 定义均值点样式 (白钻)
        meanprops={"marker":"D", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":8},
        # 定义中位数线样式 (红线)
        medianprops=dict(color='red', linewidth=2),
        # 定义箱体样式 (浅蓝)
        boxprops=dict(facecolor='lightblue', color='blue'),
        # 定义异常值样式 (空心圆)
        flierprops=dict(marker='o', markerfacecolor='none', markeredgecolor='black', markersize=6)
    )

    plt.ylabel("Total Lifetime Cost ($)")
    plt.title(f"Monte Carlo Cost Comparison ({N_MC} Runs)")
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    # --- 创建自定义图例 ---
    legend_elements = [
        Line2D([0], [0], color='red', lw=2, label='Median (Typical Cost)'),
        Line2D([0], [0], marker='D', color='w', label='Mean (Risk-Neutral)',
               markerfacecolor='white', markeredgecolor='black', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='Outliers (Rare Events)',
               markerfacecolor='none', markeredgecolor='black', markersize=6),
        Line2D([0], [0], color='lightblue', lw=4, label='Interquartile Range (IQR)')
    ]
    
    plt.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig('Monte_Carlo_Cost_Comparison_v15_v16_Legend.png', dpi=300)
    plt.show()
    print("Plot generated successfully.")