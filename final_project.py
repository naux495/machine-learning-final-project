import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. 真實化模擬：連續軌跡數據生成
# ==========================================

def generate_continuous_realistic_eeg(duration=60.0, fs=250):
    """
    生成連續的神經訊號，模擬手部速度與腦波振幅的關係。
    
    模擬條件擴充：
    1. 連續性 (Continuous): 目標是連續變化的速度，而非離散標籤。
    2. 比例性 (Proportional): 腦波抑制程度與速度成正比。
    3. 非平穩性 (Non-stationary): 加入乘性雜訊模擬神經浮動。
    """
    n_samples = int(duration * fs)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    
    # --- A. 生成平滑的目標軌跡 (Target Velocity) ---
    # 使用多個正弦波疊加，模擬自然且隨意的手部速度變化
    # 頻率較低，模擬手臂移動的物理慣性
    velocity = (
        0.6 * np.sin(2 * np.pi * 0.2 * t) +       # 主要動作
        0.3 * np.sin(2 * np.pi * 0.5 * t + 1.0) + # 細微調整
        0.1 * np.sin(2 * np.pi * 0.05 * t)        # 緩慢趨勢
    )
    # 正規化到 -1 ~ 1 之間 (負值代表左移，正值代表右移)
    velocity = velocity / np.max(np.abs(velocity))
    
    # --- B. 模擬腦波 ERD 機制 (C3/C4) ---
    # 生理機制: 
    # 右手動 (Velocity > 0) -> 左腦 (C3) 抑制
    # 左手動 (Velocity < 0) -> 右腦 (C4) 抑制
    # 關鍵擴充: 速度越快 (絕對值越大) -> 抑制越強 (比例性)
    
    freq_mu = 10.0     # Mu 波頻率
    noise_level = 0.4  # 加性雜訊強度 (Addictive Noise)
    base_amp = 1.0     # 靜止時的基礎振幅
    
    # 初始化振幅包絡線 (Envelope)
    amp_c3 = base_amp * np.ones_like(velocity)
    amp_c4 = base_amp * np.ones_like(velocity)
    
    # 根據速度調整振幅 (Proportional ERD)
    # 係數 0.7 代表最大速度時，振幅會下降約 70%
    
    # 當右手動 (v > 0)
    mask_right = velocity > 0
    amp_c3[mask_right] = base_amp - (velocity[mask_right] * 0.7)
    
    # 當左手動 (v < 0)
    mask_left = velocity < 0
    amp_c4[mask_left] = base_amp - (np.abs(velocity[mask_left]) * 0.7)
    
    # --- C. 生成實際 EEG 訊號 (載波 + 雜訊) ---
    
    # [真實化擴充] 加入乘性雜訊 (Multiplicative Noise / Jitter)
    # 模擬神經放電的不穩定性，即使意圖相同，振幅也會有微小抖動
    jitter_c3 = np.random.normal(1, 0.15, n_samples)
    jitter_c4 = np.random.normal(1, 0.15, n_samples)
    
    # 訊號合成公式: (振幅包絡 * 抖動) * 載波 + 背景雜訊
    raw_c3 = (amp_c3 * jitter_c3) * np.sin(2 * np.pi * freq_mu * t) + np.random.normal(0, noise_level, n_samples)
    raw_c4 = (amp_c4 * jitter_c4) * np.sin(2 * np.pi * freq_mu * t) + np.random.normal(0, noise_level, n_samples)
    
    # 堆疊成 (Samples, 2 Channels)
    X = np.stack([raw_c3, raw_c4], axis=1)
    
    return X, velocity, t

# 生成 60秒 的連續數據
X_raw, y_velocity, t_raw = generate_continuous_realistic_eeg(duration=60.0)
print(f"Data Generated. Shape: {X_raw.shape}")

# ==========================================
# 2. 特徵提取 (Feature Extraction)
# ==========================================

def sliding_window_power(signal, fs, window_sec=0.5, step_sec=0.1):
    """
    滑動視窗特徵提取：模擬即時系統的處理方式
    """
    window_samples = int(window_sec * fs)
    step_samples = int(step_sec * fs)
    
    n_steps = (len(signal) - window_samples) // step_samples
    
    features = []
    targets = [] 
    time_points = []
    
    # 1. 帶通濾波 (8-13Hz) - 提取 Mu 波
    nyquist = 0.5 * fs
    b, a = butter(4, [8/nyquist, 13/nyquist], btype='band')
    sig_filt = filtfilt(b, a, signal)
    
    for i in range(n_steps):
        start = i * step_samples
        end = start + window_samples
        
        # 提取視窗數據
        segment = sig_filt[start:end]
        
        # 2. 計算能量特徵 (Log-Power)
        # Log 轉換能讓特徵分佈更接近常態，適合線性模型
        power = np.sum(segment**2)
        log_power = np.log(power + 1e-6) 
        
        features.append(log_power)
        
        # 取視窗中心的 "真實速度" 作為訓練目標
        mid_point = (start + end) // 2
        targets.append(y_velocity[mid_point])
        time_points.append(t_raw[mid_point])
        
    return np.array(features), np.array(targets), np.array(time_points)

# 分別提取 C3 和 C4 的特徵
print("Extracting features...")
feat_c3, targets, t_feat = sliding_window_power(X_raw[:, 0], 250)
feat_c4, _, _ = sliding_window_power(X_raw[:, 1], 250)

# 合併特徵矩陣 (Samples, 2 Features) -> [C3_Power, C4_Power]
X_features = np.stack([feat_c3, feat_c4], axis=1)

# ==========================================
# 3. 模型訓練：脊迴歸 (Ridge Regression)
# ==========================================

# 分割數據: 前 80% 時間訓練，後 20% 時間測試 (模擬 Time-series split)
split_idx = int(len(X_features) * 0.8)

X_train, y_train = X_features[:split_idx], targets[:split_idx]
X_test, y_test = X_features[split_idx:], targets[split_idx:]
t_test = t_feat[split_idx:]

# 使用 Ridge Regression
# alpha=10.0 是正規化強度，數值越大越能抵抗雜訊過擬合
regressor = Ridge(alpha=10.0)
regressor.fit(X_train, y_train)

# 進行預測
y_pred = regressor.predict(X_test)

# ==========================================
# 4. 結果評估與視覺化
# ==========================================

# 計算評估指標
r2 = r2_score(y_test, y_pred)
corr_coef = np.corrcoef(y_test, y_pred)[0, 1]

print("-" * 40)
print("Continuous Trajectory Decoding Results:")
print(f"Correlation (r): {corr_coef:.3f}")
print(f"R-squared Score: {r2:.3f}")
print("-" * 40)

# 繪圖
plt.figure(figsize=(14, 6))

# 畫出真實軌跡 vs 預測軌跡
plt.plot(t_test, y_test, label='True Velocity (Hand Movement)', color='black', linewidth=2, alpha=0.7)
plt.plot(t_test, y_pred, label='AI Decoded Velocity', color='#d62728', linestyle='--', linewidth=2)

plt.title(f"Continuous Neural Decoding Result\nCorrelation r = {corr_coef:.2f}", fontsize=16)
plt.xlabel("Time (seconds)", fontsize=12)
plt.ylabel("Hand Velocity\n(-1: Left Fast ... 0: Stop ... +1: Right Fast)", fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# 標註區域解釋
plt.axhline(0, color='gray', linestyle=':', linewidth=1)
plt.text(t_test[0], 0.8, "Right Hand Moving", fontsize=10, color='blue', alpha=0.5)
plt.text(t_test[0], -0.8, "Left Hand Moving", fontsize=10, color='blue', alpha=0.5)

plt.tight_layout()
plt.show()