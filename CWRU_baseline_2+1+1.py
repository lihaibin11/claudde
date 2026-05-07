import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split, WeightedRandomSampler
import scipy.io as sio
from scipy.fftpack import fft
from scipy.signal import hilbert
import matplotlib
import os
os.environ["TORCH_HOME"] = "D:/11类比学习/results_20260415_101104"
os.environ["HUGGINGFACE_HUB_CACHE"] = "D:/11类比学习/results_20260415_101104"
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


# ==================== 1. 全局配置类 ====================
class Config:
    SEED = 42
    CUDA_VISIBLE_DEVICES = "0"
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    DATASET_CHOICE = 'CWRU'
    DATA_ROOT = r"D:\西储大学+渥太华\西储大学轴承数据\48k Drive End Bearing Fault Data仅驱动端"
    SIGNAL_LEN = 1024
    STRIDE = 512
    MAX_SAMPLES_PER_CLASS = 2000
    TRAIN_VAL_SPLIT = 0.8

    INCREMENTAL_SCENARIO = "2+1+1"
    INITIAL_CLASSES = ['normal', 'inner']
    INCREMENTAL_ROUNDS = [['outer'], ['ball']]

    FEAT_DIM = 128
    PROJ_DIM = 64
    TEMPERATURE = 0.07
    NUM_SCALES = 3
    REDUCTION = 8

    INITIAL_EPOCHS = 30
    INCREMENTAL_EPOCHS = 40
    INITIAL_BATCH_SIZE = 32
    INCREMENTAL_BATCH_SIZE = 16
    INITIAL_LR = 5e-5
    INCREMENTAL_LR_MAPPING = 2e-5
    INCREMENTAL_LR_REASONING = 5e-5
    INCREMENTAL_LR_ATTENTION = 1e-5
    WEIGHT_DECAY = 1e-5
    LAMBDA_EWC = 1000
    FREEZE_RATIO = 0.3

    W_CLS = 1.0
    W_CONTRAST = 0.6
    W_CENTER = 0.6#0.3
    W_EWC = 0.8
    W_PROTO = 1.0
    W_MARGIN = 3.0#1.5

    TSNE_PERPLEXITY = 180
    TSNE_ITER = 8000
    SAVE_DIR = "./results_" + os.environ.get('USER', 'user')

    NORMAL_OUTER_MARGIN_THRESHOLD = -0.2#0.15
    MANDATORY_NEG_RATIO = 0.9#0.6


# ==================== 2. 工具函数（优先级2） ====================
def set_global_seed(seed=Config.SEED):
    """设置全局随机种子，增强鲁棒性"""
    seed = int(seed)  # 强制类型转换，避免非整数种子
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    print(f"全局随机种子已设置为: {seed}")


# ==================== 3. 可视化模块（优先级3） ====================
def plot_confusion_matrix(y_true, y_pred, class_names, title='Confusion Matrix', save_path=None, normalize=False):
    """绘制混淆矩阵，增加空值/异常防护"""
    # 空值检查
    if len(y_true) == 0 or len(y_pred) == 0:
        print("警告：y_true或y_pred为空，无法绘制混淆矩阵")
        return
    # 确保类别数匹配
    max_cls = max(len(np.unique(y_true)), len(np.unique(y_pred)))
    if len(class_names) < max_cls:
        print(f"警告：类别名称数量({len(class_names)})少于实际类别数({max_cls})，自动补充")
        class_names = class_names + [f"cls_{i}" for i in range(len(class_names), max_cls)]

    cm = confusion_matrix(y_true, y_pred, normalize='true' if normalize else None)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names[:len(cm)])
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap='Blues', values_format='.2f' if normalize else 'd')
    plt.title(title, fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    if save_path:
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存至: {save_path}")
    plt.close()


def visualize_tsne(features, labels, class_names, title='t-SNE Visualization', save_path=None):
    """t-SNE可视化，优化内存和鲁棒性"""
    # 核心防护：空值/维度检查
    if len(features) == 0 or len(labels) == 0:
        print("警告：特征或标签为空，无法绘制t-SNE")
        return
    if features.ndim != 2:
        print(f"警告：特征维度错误({features.ndim})，需为2维数组")
        return

    # 特征归一化（保留原有逻辑，增加数值稳定性）
    features = features.astype(np.float32)  # 降低内存占用
    for cls in np.unique(labels):
        idx = labels == cls
        norm = np.linalg.norm(features[idx], axis=1, keepdims=True) + 1e-8
        features[idx] = features[idx] / norm
    global_norm = np.linalg.norm(features, axis=1, keepdims=True) + 1e-8
    features = features / global_norm

    # PCA降维（优化内存，仅当特征维度>50时执行）
    n_samples = len(features)
    pca_n_components = min(50, n_samples - 1)  # 避免PCA样本数不足报错
    if features.shape[1] > pca_n_components and pca_n_components > 0:
        pca = PCA(n_components=pca_n_components, random_state=Config.SEED, whiten=True)
        features = pca.fit_transform(features)

    # TSNE参数优化（核心防护，避免perplexity超出样本数）
    perplexity = min(40, n_samples // 20)
    perplexity = max(5, perplexity)  # 下限改为5，适配小样本
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=Config.SEED,
        n_iter=15000,
        n_iter_without_progress=3000,
        init='pca',
        learning_rate=200,
        early_exaggeration=80,
        metric='cosine',
        angle=0.2,
        verbose=0  # 关闭冗余输出
    )
    features_2d = tsne.fit_transform(features)

    # 绘图逻辑（优化颜色/标记循环，避免索引越界）
    plt.figure(figsize=(12, 10))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', '*']
    unique_labels = np.unique(labels)
    # 确保类别名称与标签匹配
    if len(class_names) < len(unique_labels):
        class_names = class_names + [f"cls_{i}" for i in range(len(class_names), len(unique_labels))]

    for i, cls_idx in enumerate(unique_labels):
        cls_name = class_names[i] if i < len(class_names) else f"cls_{cls_idx}"
        idx = labels == cls_idx
        if np.sum(idx) > 0:
            plt.scatter(
                features_2d[idx, 0], features_2d[idx, 1],
                label=cls_name, alpha=0.85, s=35,
                color=colors[i % len(colors)],
                marker=markers[i % len(markers)],
                edgecolors='black', linewidth=0.8
            )
    plt.legend(fontsize=14, loc='best')
    plt.title(title, fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=14)
    plt.ylabel('t-SNE Dimension 2', fontsize=14)
    plt.grid(alpha=0.15, linestyle='--')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE图像已保存至: {save_path}")
    plt.close()


# ==================== 4. 数据加载模块（优先级4） ====================
def extract_causal_specific_factors(signal, fs=48000):
    """提取故障因果特征，增加输入防护"""
    # 输入检查：确保信号为一维数组
    signal = signal.flatten() if signal.ndim > 1 else signal
    if len(signal) == 0:
        return np.zeros(7, dtype=np.float32)

    # 时域特征
    amp_mean = np.mean(np.abs(signal))
    amp_std = np.std(signal)
    amp_rms = np.sqrt(np.mean(signal ** 2))

    # 频域特征（增加空值防护）
    fft_vals = fft(signal)
    freq = np.fft.fftfreq(len(signal), 1 / fs)
    pos_idx = freq >= 0
    fft_amp = np.abs(fft_vals[pos_idx]) if len(fft_vals) > 0 else np.array([])
    dominant_freq = freq[pos_idx][np.argmax(fft_amp)] if len(fft_amp) > 0 else 0.0
    freq_energy = np.sum(fft_amp ** 2) if len(fft_amp) > 0 else 0.0

    # 相位特征
    analytic = hilbert(signal)
    phase = np.angle(analytic)
    phase_mean = np.mean(phase)
    phase_std = np.std(phase)

    return np.array([amp_mean, amp_std, amp_rms, dominant_freq, freq_energy, phase_mean, phase_std], dtype=np.float32)


def load_mat(file_path):
    """加载.mat文件，兼容v7.3和普通格式，增强报错处理"""
    if not os.path.exists(file_path):
        print(f"警告：文件不存在 {file_path}")
        return None
    try:
        return sio.loadmat(file_path)
    except Exception as e1:
        try:
            import h5py
            with h5py.File(file_path, 'r') as f:
                mat_data = {}
                # 优化h5py键值读取逻辑，避免转置错误
                for k, v in f.items():
                    if isinstance(v, h5py.Dataset):
                        arr = np.array(v)
                        # 仅当数组为2维且列数>1时转置（适配CWRU数据格式）
                        mat_data[k] = arr.T if (arr.ndim == 2 and arr.shape[1] > 1) else arr
                return mat_data
        except Exception as e2:
            print(f"加载文件失败 {file_path} | 普通格式错误: {e1} | h5py错误: {e2}")
            return None


def load_data_cwru(data_root, class_names, signal_len=Config.SIGNAL_LEN, stride=Config.STRIDE,
                   max_samples_per_class=Config.MAX_SAMPLES_PER_CLASS):
    """加载CWRU轴承数据，优化路径和样本数控制"""
    if not os.path.isdir(data_root):
        print(f"警告：数据根目录不存在 {data_root}")
        return np.empty((0, 1, signal_len)), np.empty((0, 7)), np.empty(0, dtype=np.int64)

    pattern = {'normal': r'N', 'inner': r'IR', 'outer': r'OR', 'ball': r'B'}
    class_data = {name: {'signals': [], 'feats': [], 'labels': []} for name in class_names}

    # 遍历文件（按后缀过滤，避免非.mat文件）
    mat_files = [f for f in os.listdir(data_root) if f.lower().endswith('.mat')]
    for file in mat_files:
        file_path = os.path.join(data_root, file)
        # 匹配目标类别
        matched_cls = None
        for cls_name in class_names:
            if re.search(pattern[cls_name], file, re.IGNORECASE):
                matched_cls = cls_name
                break
        if not matched_cls:
            continue

        # 检查当前类别样本数是否已达上限
        if len(class_data[matched_cls]['signals']) >= max_samples_per_class:
            continue

        # 加载mat文件
        mat = load_mat(file_path)
        if mat is None:
            continue

        # 提取DE_time信号（核心逻辑优化）
        signal = None
        for k in mat.keys():
            if 'DE_time' in k and isinstance(mat[k], np.ndarray):
                signal = mat[k].flatten()
                break
        # 备用逻辑：提取第一列信号
        if signal is None:
            for k in mat.keys():
                arr = mat[k]
                if isinstance(arr, np.ndarray) and arr.ndim >= 1:
                    signal = arr.flatten() if arr.ndim == 1 else arr[:, 0].flatten()
                    break
        if signal is None or len(signal) < signal_len:
            print(f"警告：文件{file}信号长度不足 {len(signal) if signal is not None else 0}")
            continue

        # 滑动窗口截取信号
        for start in range(0, len(signal) - signal_len + 1, stride):
            if len(class_data[matched_cls]['signals']) >= max_samples_per_class:
                break
            seg = signal[start:start + signal_len]
            class_data[matched_cls]['signals'].append(seg.reshape(1, -1))
            class_data[matched_cls]['feats'].append(extract_causal_specific_factors(seg, fs=48000))
            class_data[matched_cls]['labels'].append(class_names.index(matched_cls))

    # 合并数据
    signals, feats, labels = [], [], []
    for name in class_names:
        cls_signals = class_data[name]['signals']
        cls_feats = class_data[name]['feats']
        cls_labels = class_data[name]['labels']
        signals += cls_signals
        feats += cls_feats
        labels += cls_labels
        print(f"[数据加载] 类别 {name}: 加载样本数 {len(cls_signals)}")

    # 转换为数组（空值防护）
    signals_arr = np.array(signals, dtype=np.float32) if signals else np.empty((0, 1, signal_len), dtype=np.float32)
    feats_arr = np.array(feats, dtype=np.float32) if feats else np.empty((0, 7), dtype=np.float32)
    labels_arr = np.array(labels, dtype=np.int64) if labels else np.empty(0, dtype=np.int64)

    # 特征归一化（空值防护）
    if len(feats_arr) > 0:
        feats_arr = (feats_arr - feats_arr.mean(axis=0)) / (feats_arr.std(axis=0) + 1e-8)

    return signals_arr, feats_arr, labels_arr


def create_balanced_sampler(labels):
    """创建加权采样器，增强空值防护"""
    if len(labels) == 0:
        print("警告：标签为空，无法创建采样器")
        return None
    # 处理单类别情况
    if len(np.unique(labels)) == 1:
        return WeightedRandomSampler(np.ones(len(labels)), len(labels), replacement=True)

    class_counts = np.bincount(labels)
    class_weights = 1.0 / (class_counts + 1e-8)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def build_balanced_replay_loader(replay_buffer, batch_size=Config.INCREMENTAL_BATCH_SIZE):
    """构建重放缓冲区的均衡加载器"""
    if len(replay_buffer.get("label", [])) == 0:
        print("警告：重放缓冲区为空")
        return None
    # 转换为tensor（确保数据类型正确）
    signal_tensor = torch.tensor(replay_buffer["signal"], dtype=torch.float32) if isinstance(replay_buffer["signal"],
                                                                                             np.ndarray) else \
    replay_buffer["signal"]
    multi_tensor = torch.tensor(replay_buffer["multi"], dtype=torch.float32) if isinstance(replay_buffer["multi"],
                                                                                           np.ndarray) else \
    replay_buffer["multi"]
    label_tensor = torch.tensor(replay_buffer["label"], dtype=torch.int64) if isinstance(replay_buffer["label"],
                                                                                         np.ndarray) else replay_buffer[
        "label"]

    labels = label_tensor.numpy()
    sampler = create_balanced_sampler(labels)
    dataset = TensorDataset(signal_tensor, multi_tensor, label_tensor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=False,
        drop_last=False  # 避免小批次丢失
    )


def get_class_counts(loader):
    """统计加载器中各类别的样本数，增强空值防护"""
    if loader is None:
        return np.array([])
    all_labels = []
    for batch in loader:
        if len(batch) >= 3 and batch[2] is not None:
            # 处理tensor和numpy数组两种情况
            labels = batch[2].numpy() if isinstance(batch[2], torch.Tensor) else batch[2]
            all_labels.append(labels)
    if len(all_labels) == 0:
        return np.array([])
    all_labels = np.concatenate(all_labels)
    max_cls = int(all_labels.max()) + 1 if len(all_labels) > 0 else 0
    counts = np.bincount(all_labels, minlength=max_cls)
    return counts

# ==================== 5. 故障因果图模块 ====================
class FaultMultiDimGraph:
    def __init__(self):
        self.node_attrs = {
            'normal': {'physics': {'amp_rms': 0.1, 'dominant_freq': 0, 'phase_std': 0.05}, 'status': '无故障',
                       'stage': '健康'},
            'inner': {'physics': {'amp_rms': 0.8, 'dominant_freq': 1770, 'phase_std': 0.8}, 'status': '内圈损伤',
                      'stage': '早期故障'},
            'outer': {'physics': {'amp_rms': 0.9, 'dominant_freq': 1360, 'phase_std': 0.9}, 'status': '外圈损伤',
                      'stage': '中期故障'},
            'ball': {'physics': {'amp_rms': 0.7, 'dominant_freq': 1080, 'phase_std': 0.7}, 'status': '滚动体损伤',
                     'stage': '中期故障'}
        }
        self.edges = [
            ('inner', 'ball', '因果'),
            ('outer', 'ball', '因果'),
            ('normal', 'inner', '类属'),
            ('normal', 'ball', '类属'),
            ('inner', 'outer', '互斥')
        ]
        self.mandatory_negative_pairs = [('normal', 'outer'), ('normal', 'inner'), ('normal', 'ball')]

    def get_positive_pairs(self, class_names):
        name2idx = {name: i for i, name in enumerate(class_names)}
        pos_pairs = []
        for u, v, rel in self.edges:
            if rel not in ['因果', '类属']:
                continue
            if u in name2idx and v in name2idx:
                pos_pairs.append((name2idx[u], name2idx[v]))
                pos_pairs.append((name2idx[v], name2idx[u]))
        return np.array(pos_pairs) if pos_pairs else np.empty((0, 2), dtype=np.int64)

    def get_negative_pairs(self, class_names, num_pairs):
        if len(class_names) < 2:
            return np.empty((0, 2), dtype=np.int64)
        name2idx = {name: i for i, name in enumerate(class_names)}
        all_idx = list(name2idx.values())
        pos_set = set((u, v) for u, v, _ in self.edges if u in name2idx and v in name2idx)
        pos_set.update((v, u) for u, v, _ in self.edges if u in name2idx and v in name2idx)
        neg_pairs = []

        mandatory_num = int(num_pairs * Config.MANDATORY_NEG_RATIO)
        for u_name, v_name in self.mandatory_negative_pairs:
            if u_name in name2idx and v_name in name2idx:
                u_idx = name2idx[u_name]
                v_idx = name2idx[v_name]
                for _ in range(mandatory_num // len(self.mandatory_negative_pairs)):
                    neg_pairs.append((u_idx, v_idx))
                    neg_pairs.append((v_idx, u_idx))

        max_attempts = num_pairs * 100
        attempts = 0
        while len(neg_pairs) < num_pairs and attempts < max_attempts:
            attempts += 1
            u = np.random.choice(all_idx)
            v = np.random.choice(all_idx)
            if u == v:
                continue
            if (u, v) not in pos_set and (u, v) not in neg_pairs and (v, u) not in neg_pairs:
                neg_pairs.append((u, v))
        if len(neg_pairs) < num_pairs:
            neg_pairs = (neg_pairs * (num_pairs // len(neg_pairs) + 1))[:num_pairs]
        return np.array(neg_pairs) if neg_pairs else np.empty((0, 2), dtype=np.int64)


# ==================== 6. 模型组件模块（核心修复：频域掩码长度） ====================
class BearingFaultAttention(nn.Module):
    def __init__(self, in_channels, signal_len=Config.SIGNAL_LEN // 8, fs=48000, num_scales=Config.NUM_SCALES,
                 reduction=Config.REDUCTION):
        super().__init__()
        self.num_scales = num_scales
        self.in_channels = in_channels
        self.signal_len = signal_len
        self.fs = fs
        self.scale_convs = nn.ModuleList([
            nn.Conv1d(in_channels, in_channels, kernel_size=2 * i + 1, padding=i, groups=in_channels)
            for i in range(1, num_scales + 1)
        ])
        self.scale_fusion = nn.Conv1d(in_channels * num_scales, in_channels, 1)
        self.time_att = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, in_channels // reduction, 1),
            nn.ReLU(),
            nn.Conv1d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        self.freq_att = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, in_channels // reduction, 1),
            nn.ReLU(),
            nn.Conv1d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )

        # ========== 【核心修复1：修正频域掩码长度，匹配rfft输出维度】 ==========
        fft_len = signal_len // 2 + 1  # rfft输出长度 = 信号长度//2 +1
        self.register_buffer('fault_freq_mask', torch.ones(fft_len))

        # 计算下采样后的频率轴（3次stride=2卷积，采样率变为48000/8=6000Hz）
        downsampled_fs = fs / (2 ** 3)
        freq_bins = np.fft.rfftfreq(signal_len, 1 / downsampled_fs)

        # 安全循环：只遍历到fft_len-1
        for i, f in enumerate(freq_bins):
            if i >= fft_len:
                break
            if 1000 < f < 1900:
                self.fault_freq_mask[i] = 2.5
            elif f < 50:
                self.fault_freq_mask[i] = 1.5
            else:
                self.fault_freq_mask[i] = 0.5

        self.gate = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels),
            nn.LayerNorm(in_channels),
            nn.Sigmoid()
        )
        self.register_buffer('old_channel_mask', torch.ones(in_channels))

    def set_old_channel_mask(self, mask):
        self.old_channel_mask = mask.to(self.old_channel_mask.device)

    def forward(self, x, is_incremental=False):
        B, C, L = x.shape
        scale_feats = [conv(x) for conv in self.scale_convs]
        x_multi = torch.cat(scale_feats, dim=1)
        x_multi = self.scale_fusion(x_multi)
        time_weight = self.time_att(x_multi)
        x_time = x_multi * time_weight

        x_fft = torch.fft.rfft(x_multi, dim=-1)
        # 安全切片：只取掩码长度的部分
        x_fft = x_fft * self.fault_freq_mask[:x_fft.shape[-1]]
        x_fft_amp = torch.abs(x_fft)
        freq_weight = self.freq_att(x_fft_amp)
        x_freq = x_multi * freq_weight

        time_flat = x_time.mean(dim=-1)
        freq_flat = x_freq.mean(dim=-1)
        gate_weight = self.gate(torch.cat([time_flat, freq_flat], dim=1))
        x_fused = x_multi * gate_weight.unsqueeze(-1)

        if is_incremental:
            x_fused = x_fused * self.old_channel_mask.unsqueeze(0).unsqueeze(-1) + \
                      x_multi * (1 - self.old_channel_mask.unsqueeze(0).unsqueeze(-1))
        return x_fused


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, class_counts=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if class_counts is not None and len(class_counts) > 0:
            total = sum(class_counts)
            self.alpha = torch.tensor([total / c for c in class_counts], dtype=torch.float32)
            self.alpha = self.alpha / self.alpha.sum() * len(class_counts)
        else:
            self.alpha = None

    def forward(self, input, target):
        if self.alpha is not None:
            alpha = self.alpha.to(input.device)
        else:
            alpha = torch.ones(input.shape[1], device=input.device)
        ce_loss = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        at = alpha[target]
        focal_loss = at * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CausalFeatureExtractor(nn.Module):
    def __init__(self, signal_len=Config.SIGNAL_LEN, feat_dim=Config.FEAT_DIM):
        super().__init__()
        self.signal_len = signal_len
        self.feat_dim = feat_dim
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, 2, 2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, 2, 1), nn.BatchNorm1d(128), nn.ReLU()
        )
        self.attention = BearingFaultAttention(in_channels=128, signal_len=signal_len // 8)
        self.fc_signal = nn.Linear(128 * (signal_len // 8), feat_dim // 2)
        self.fc_multi = nn.Linear(7, feat_dim // 2)
        self.decouple = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.LayerNorm(feat_dim))
        self.is_incremental = False

    def set_incremental_mode(self, mode=True, old_channel_mask=None):
        self.is_incremental = mode
        if old_channel_mask is not None:
            self.attention.set_old_channel_mask(old_channel_mask)

    def forward(self, x_signal, x_multi):
        x_conv = self.conv(x_signal)
        x_att = self.attention(x_conv, is_incremental=self.is_incremental)
        x_conv_flat = x_conv.view(x_signal.size(0), -1)
        x_att_flat = x_att.view(x_signal.size(0), -1)
        x_signal_fused = 0.6 * x_att_flat + 0.4 * x_conv_flat
        x = torch.cat([F.relu(self.fc_signal(x_signal_fused)), F.relu(self.fc_multi(x_multi))], dim=1)
        return self.decouple(x)


class AnalogyMappingLayer(nn.Module):
    def __init__(self, feat_dim=Config.FEAT_DIM, proj_dim=Config.PROJ_DIM, num_classes=0, temp=Config.TEMPERATURE):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim))
        self.temp = temp
        self.prototypes = nn.Parameter(
            torch.randn(num_classes, proj_dim) if num_classes > 0 else torch.empty(0, proj_dim))
        self.register_buffer('centers', torch.zeros(num_classes, proj_dim))
        self.register_buffer('counts', torch.zeros(num_classes))

    def update_center(self, feats, labels):
        with torch.no_grad():
            labels = torch.clamp(labels, 0, self.centers.shape[0] - 1)
            for cls in torch.unique(labels):
                cls = cls.item()
                mask = labels == cls
                if mask.sum() > 0 and cls < self.centers.shape[0]:
                    self.centers[cls] = (self.centers[cls] * self.counts[cls] + feats[mask].mean(dim=0)) / (
                            self.counts[cls] + mask.sum())
                    self.counts[cls] += mask.sum()

    def contrastive_loss(self, query_feat, pos_feats, neg_feats):
        if len(query_feat) == 0 or len(pos_feats) == 0 or len(neg_feats) == 0:
            return torch.tensor(0.0, device=query_feat.device)
        query = F.normalize(query_feat, dim=1)
        pos = F.normalize(pos_feats, dim=1)
        neg = F.normalize(neg_feats, dim=1)
        pos_sim = torch.matmul(query, pos.t()) / self.temp
        neg_sim = torch.matmul(query, neg.t()) / self.temp
        pos_exp = torch.exp(pos_sim)
        neg_exp = torch.sum(torch.exp(neg_sim), dim=1, keepdim=True)
        loss = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8))
        return loss.mean()

    def center_consistency_loss(self, feats, labels):
        if len(feats) == 0 or len(labels) == 0:
            return torch.tensor(0.0, device=feats.device)
        labels = torch.clamp(labels, 0, self.centers.shape[0] - 1)
        feats_norm = F.normalize(feats, dim=1)
        with torch.no_grad():
            centers_norm = F.normalize(self.centers[labels], dim=1)
        loss = 1 - (feats_norm * centers_norm).sum(dim=1).mean()
        return loss

    def prototype_regularization(self, old_classes_num):
        if old_classes_num >= self.prototypes.shape[0] or old_classes_num == 0:
            return 0.0
        old_protos = F.normalize(self.prototypes[:old_classes_num], dim=1)
        new_protos = F.normalize(self.prototypes[old_classes_num:], dim=1)
        if len(old_protos) == 0 or len(new_protos) == 0:
            return 0.0
        dist = torch.cdist(old_protos, new_protos, p=2)
        loss = torch.clamp(0.6 - dist.min(), min=0).mean()
        return loss * 0.1

    def normal_outer_margin_loss(self):
        if self.prototypes.shape[0] < 3:
            return torch.tensor(0.0, device=self.prototypes.device)
        normal_proto = F.normalize(self.prototypes[0:1], dim=1)
        outer_proto = F.normalize(self.prototypes[2:3], dim=1)
        cos_sim = torch.matmul(normal_proto, outer_proto.t()).mean()
        loss = torch.clamp(cos_sim - Config.NORMAL_OUTER_MARGIN_THRESHOLD, min=0.0) * 10.0
        return loss

    def forward(self, causal_feat, labels=None, pos_pairs=None, neg_pairs=None, update_center=False):
        proj_feat = self.proj(causal_feat)
        if update_center and labels is not None and len(labels) > 0:
            self.update_center(proj_feat, labels)
        if self.prototypes.shape[0] == 0:
            logits = torch.zeros(proj_feat.shape[0], 0, device=proj_feat.device)
        else:
            proto_norm = F.normalize(self.prototypes, dim=1)
            proj_norm = F.normalize(proj_feat, dim=1)
            logits = torch.matmul(proj_norm, proto_norm.t()) / self.temp

        contrast_loss = torch.tensor(0.0, device=proj_feat.device)
        if labels is not None and len(labels) > 0 and pos_pairs is not None and neg_pairs is not None:
            batch_unique_cls = torch.unique(labels)
            cls_feat_dict = {cls.item(): [] for cls in batch_unique_cls}
            for feat, lbl in zip(proj_feat, labels):
                cls_feat_dict[lbl.item()].append(feat)
            q_feat, p_feat, n_feat = [], [], []
            for (u, v) in pos_pairs:
                if u in cls_feat_dict and v in cls_feat_dict and len(cls_feat_dict[u]) > 0 and len(
                        cls_feat_dict[v]) > 0:
                    q_feat.append(torch.stack(cls_feat_dict[u]).mean(dim=0))
                    p_feat.append(torch.stack(cls_feat_dict[v]).mean(dim=0))
            for (u, v) in neg_pairs[:len(q_feat) * 2]:
                if u in cls_feat_dict and v in cls_feat_dict and len(cls_feat_dict[v]) > 0:
                    n_feat.append(torch.stack(cls_feat_dict[v]).mean(dim=0))
            min_len = min(len(q_feat), len(p_feat), len(n_feat))
            if min_len > 0:
                contrast_loss = self.contrastive_loss(
                    torch.stack(q_feat[:min_len]),
                    torch.stack(p_feat[:min_len]),
                    torch.stack(n_feat[:min_len])
                )

        center_loss = torch.tensor(0.0, device=proj_feat.device)
        if labels is not None and len(labels) > 0 and self.counts.sum() > 0:
            center_loss = self.center_consistency_loss(proj_feat, labels)

        margin_loss = self.normal_outer_margin_loss()
        return logits, proj_feat, contrast_loss, center_loss, margin_loss

    def expand_prototypes(self, new_classes, device):
        if new_classes <= 0:
            return
        old_protos_data = self.prototypes.data.clone() if self.prototypes.shape[0] > 0 else torch.empty(0, self.proj[
            -1].out_features, device=device)
        new_protos = torch.randn(new_classes, old_protos_data.shape[1] if old_protos_data.shape[1] > 0 else 64,
                                 device=device)
        if old_protos_data.shape[0] > 0:
            old_norm = F.normalize(old_protos_data, dim=1)
            for i in range(new_classes):
                for _ in range(100):
                    new_proto = torch.randn(old_protos_data.shape[1], device=device)
                    new_norm = F.normalize(new_proto.unsqueeze(0), dim=1)
                    dist = 1 - torch.matmul(new_norm, old_norm.t()).max()
                    if dist > 0.6:
                        new_protos[i] = new_proto
                        break
        self.prototypes = nn.Parameter(torch.cat([old_protos_data, new_protos], dim=0))
        new_centers = torch.zeros(new_classes, self.prototypes.size(1), device=device)
        self.centers = torch.cat([self.centers, new_centers], dim=0) if self.centers.shape[0] > 0 else new_centers
        new_counts = torch.zeros(new_classes, device=device)
        self.counts = torch.cat([self.counts, new_counts], dim=0) if self.counts.shape[0] > 0 else new_counts


class AnalogyReasoningModel(nn.Module):
    def __init__(self, signal_len=Config.SIGNAL_LEN, feat_dim=Config.FEAT_DIM, proj_dim=Config.PROJ_DIM, num_classes=0):
        super().__init__()
        self._proj_dim = proj_dim
        self._num_classes = num_classes
        self.input_layer = CausalFeatureExtractor(signal_len, feat_dim)
        self.mapping_layer = AnalogyMappingLayer(feat_dim, proj_dim, num_classes)
        if num_classes > 0:
            self.reasoning_layer = nn.Sequential(
                nn.Linear(proj_dim + num_classes, num_classes),
                nn.LayerNorm(num_classes),
                nn.Softmax(dim=1)
            )
        else:
            self.reasoning_layer = nn.Identity()

    def set_incremental_mode(self, mode=True, old_channel_mask=None):
        self.input_layer.set_incremental_mode(mode, old_channel_mask)

    def forward(self, x_signal, x_multi, labels=None, pos_pairs=None, neg_pairs=None, update_center=False):
        causal_feat = self.input_layer(x_signal, x_multi)
        logits, proj_feat, contrast_loss, center_loss, margin_loss = self.mapping_layer(
            causal_feat, labels, pos_pairs, neg_pairs, update_center
        )
        if self._num_classes > 0 and logits.shape[1] == self._num_classes:
            fusion_feat = torch.cat([proj_feat, logits], dim=1)
            self._last_classification_feature = fusion_feat.detach()
            pred = self.reasoning_layer(fusion_feat)
        else:
            pred = torch.softmax(logits, dim=1) if logits.shape[1] > 0 else logits
            self._last_classification_feature = proj_feat.detach()
        return pred, logits, contrast_loss, center_loss, margin_loss, causal_feat, proj_feat

    def safe_incremental_update(self, new_num_classes, device):
        old_num = self._num_classes
        if new_num_classes <= old_num:
            return
        self.mapping_layer.expand_prototypes(new_num_classes - old_num, device)
        new_in_dim = self._proj_dim + new_num_classes
        new_reasoning = nn.Sequential(
            nn.Linear(new_in_dim, new_num_classes),
            nn.LayerNorm(new_num_classes),
            nn.Softmax(dim=1)
        ).to(device)
        if old_num > 0 and hasattr(self.reasoning_layer, '__iter__'):
            old_weight = self.reasoning_layer[0].weight.data.clone()
            old_bias = self.reasoning_layer[0].bias.data.clone()
            nn.init.xavier_uniform_(new_reasoning[0].weight)
            nn.init.zeros_(new_reasoning[0].bias)
            weight_rows = min(old_num, new_num_classes)
            weight_cols = min(self._proj_dim + old_num, new_in_dim)
            if weight_rows > 0 and weight_cols > 0:
                new_reasoning[0].weight.data[:weight_rows, :weight_cols] = old_weight[:weight_rows, :weight_cols]
            if weight_rows > 0:
                new_reasoning[0].bias.data[:weight_rows] = old_bias[:weight_rows]
        self.reasoning_layer = new_reasoning
        self._num_classes = new_num_classes

    def freeze_input_layer(self, freeze_ratio=Config.FREEZE_RATIO):
        conv_layers = list(self.input_layer.conv.children())
        freeze_num = int(len(conv_layers) * freeze_ratio)
        for i, layer in enumerate(conv_layers):
            if i < freeze_num:
                for param in layer.parameters():
                    param.requires_grad = False
            else:
                for param in layer.parameters():
                    param.requires_grad = True
        for param in self.input_layer.attention.parameters():
            param.requires_grad = True


# ==================== 7. EWC模块 ====================
class EWC:
    def __init__(self, model, dataloader, device, lambda_ewc=Config.LAMBDA_EWC):
        self.model = model
        self.device = device
        self.lambda_ewc = lambda_ewc
        self.params = {
            n: p for n, p in model.named_parameters()
            if p.requires_grad and ('conv' in n or 'attention' in n or 'scale_fusion' in n)
        }
        self.fisher = self._compute_fisher(dataloader)
        self.old_params = {n: p.clone().detach() for n, p in self.params.items()}

    def _compute_fisher(self, dataloader):
        fisher = {n: torch.zeros_like(p).to(self.device) for n, p in self.params.items()}
        self.model.eval()
        for batch in dataloader:
            if len(batch) != 3:
                continue
            x_s, x_m, y = batch
            x_s, x_m, y = x_s.to(self.device), x_m.to(self.device), y.to(self.device)
            self.model.zero_grad()
            pred, _, _, _, _, _, _ = self.model(x_s, x_m)
            loss = F.cross_entropy(torch.log(pred + 1e-8), y)
            loss.backward()
            for n, p in self.params.items():
                if p.grad is not None:
                    fisher[n] += p.grad.data.pow(2) / len(dataloader)
        return fisher

    def penalty(self):
        loss = 0.0
        for n, p in self.model.named_parameters():
            if n in self.fisher and n in self.old_params:
                if p.shape == self.old_params[n].shape and p.shape == self.fisher[n].shape:
                    loss += (self.fisher[n] * (p - self.old_params[n]) ** 2).sum()
        return self.lambda_ewc * loss / 2

    def update_ewc(self, new_dataloader):
        new_fisher = self._compute_fisher(new_dataloader)
        for n in self.fisher:
            if n in new_fisher and self.fisher[n].shape == new_fisher[n].shape:
                self.fisher[n] = 0.8 * self.fisher[n] + 0.2 * new_fisher[n]
        for n, p in self.params.items():
            if n in self.old_params and p.shape == self.old_params[n].shape:
                self.old_params[n] = p.clone().detach()


# ==================== 8. 训练逻辑模块（精简打印） ====================
def train_initial(model, train_loader, val_loader, graph, pos_pairs, neg_pairs, device):
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=Config.INITIAL_LR, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
    class_counts = get_class_counts(train_loader)
    focal_loss = FocalLoss(gamma=2, class_counts=class_counts)
    best_acc = 0.0
    replay_buffer = {"signal": [], "multi": [], "label": []}
    best_model_state = None

    for epoch in range(Config.INITIAL_EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        epoch_buffer = {"signal": [], "multi": [], "label": []}
        for batch in train_loader:
            if len(batch) != 3:
                continue
            x_s, x_m, y = batch
            x_s, x_m, y = x_s.to(device), x_m.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred, _, contrast_loss, center_loss, margin_loss, _, _ = model(x_s, x_m, y, pos_pairs, neg_pairs,
                                                                           update_center=True)
            loss_cls = focal_loss(torch.log(pred + 1e-8), y)
            loss = Config.W_CLS * loss_cls + Config.W_CONTRAST * contrast_loss + Config.W_CENTER * center_loss + Config.W_MARGIN * margin_loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (pred.argmax(dim=1) == y).sum().item()
            total += y.size(0)
            epoch_buffer["signal"].append(x_s.cpu())
            epoch_buffer["multi"].append(x_m.cpu())
            epoch_buffer["label"].append(y.cpu())
        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) != 3:
                    continue
                x_s, x_m, y = batch
                x_s, x_m, y = x_s.to(device), x_m.to(device), y.to(device)
                pred, _, _, _, _, _, _ = model(x_s, x_m)
                val_correct += (pred.argmax(dim=1) == y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct / val_total if val_total > 0 else 0.0

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            replay_buffer["signal"] = torch.cat(epoch_buffer["signal"], dim=0)
            replay_buffer["multi"] = torch.cat(epoch_buffer["multi"], dim=0)
            replay_buffer["label"] = torch.cat(epoch_buffer["label"], dim=0)

        print(
            f"[初始训练] Epoch {epoch + 1:2d} | Loss: {total_loss / len(train_loader):.4f} | Val Acc: {val_acc:.4f} | Best: {best_acc:.4f}")

    model.load_state_dict(best_model_state)
    model.to(device)
    ewc = EWC(model, train_loader, device)
    old_channel_mask = torch.ones(model.input_layer.attention.in_channels, device=device)
    with torch.no_grad():
        for batch in train_loader:
            x_s, x_m, y = batch
            x_s, x_m = x_s.to(device), x_m.to(device)
            x_conv = model.input_layer.conv(x_s)
            channel_energy = x_conv.abs().mean(dim=[0, 2])
            old_channel_mask = (channel_energy > channel_energy.median()).float()
            break
    print(f"[初始训练完成] 最佳验证准确率: {best_acc:.4f}")
    return model, replay_buffer, ewc, old_channel_mask


def init_new_class_prototype(model, new_loader, old_num_classes, device):
    model.eval()
    new_proj_feats = []
    with torch.no_grad():
        for batch in new_loader:
            if len(batch) != 3:
                continue
            x_s, x_m, _ = batch
            x_s, x_m = x_s.to(device), x_m.to(device)
            causal_feat = model.input_layer(x_s, x_m)
            proj_feat = model.mapping_layer.proj(causal_feat)
            new_proj_feats.append(proj_feat)
    if len(new_proj_feats) == 0:
        return
    new_proj_feats = torch.cat(new_proj_feats, dim=0)
    new_proto = new_proj_feats.mean(dim=0)
    proto_shape = model.mapping_layer.prototypes.shape

    cos_sim = 1.0
    if old_num_classes > 0:
        normal_proto = model.mapping_layer.prototypes.data[0]
        normal_proto_norm = F.normalize(normal_proto.unsqueeze(0), dim=1)
        new_proto_norm = F.normalize(new_proto.unsqueeze(0), dim=1)
        for i in range(100):
            cos_sim = torch.matmul(new_proto_norm, normal_proto_norm.t()).item()
            if cos_sim < Config.NORMAL_OUTER_MARGIN_THRESHOLD:
                break
            new_proto = new_proto - 0.05 * normal_proto
            new_proto_norm = F.normalize(new_proto.unsqueeze(0), dim=1)

    if old_num_classes < proto_shape[0]:
        model.mapping_layer.prototypes.data[old_num_classes:] = new_proto
    print(f"[原型初始化] 与Normal类余弦相似度: {cos_sim:.4f}")


def train_incremental_round(model, replay_buffer, ewc, new_loader, val_new_loader, val_all_old_loader, graph,
                            old_num_classes, current_all_classes, device, round_idx, old_channel_mask):
    model.to(device)
    model.set_incremental_mode(True, old_channel_mask)
    model.freeze_input_layer(freeze_ratio=Config.FREEZE_RATIO)
    optimizer = optim.AdamW([
        {'params': model.mapping_layer.parameters(), 'lr': Config.INCREMENTAL_LR_MAPPING},
        {'params': model.reasoning_layer.parameters(), 'lr': Config.INCREMENTAL_LR_REASONING},
        {'params': model.input_layer.attention.parameters(), 'lr': Config.INCREMENTAL_LR_ATTENTION},
        {'params': model.input_layer.conv[2:].parameters(), 'lr': Config.INCREMENTAL_LR_ATTENTION}
    ], weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.INCREMENTAL_EPOCHS)
    replay_loader = build_balanced_replay_loader(replay_buffer, batch_size=Config.INCREMENTAL_BATCH_SIZE)
    if replay_loader is None:
        replay_loader = new_loader

    all_new_labels = []
    for batch in new_loader:
        if len(batch) == 3:
            all_new_labels.append(batch[2].numpy() + old_num_classes)
    if len(all_new_labels) > 0:
        all_new_labels = np.concatenate(all_new_labels)
        all_labels = np.concatenate([replay_buffer["label"].numpy(), all_new_labels])
    else:
        all_labels = replay_buffer["label"].numpy()
    class_counts = np.bincount(all_labels)
    focal_loss = FocalLoss(gamma=2, class_counts=class_counts)
    new_pos_pairs = graph.get_positive_pairs(current_all_classes)
    new_neg_pairs = graph.get_negative_pairs(current_all_classes, num_pairs=len(new_pos_pairs) * 2)

    best_old_acc, best_new_acc = 0.0, 0.0
    best_avg_acc = 0.0
    best_model_state = None

    for epoch in range(Config.INCREMENTAL_EPOCHS):
        model.train()
        total_loss = 0.0
        iter_new = iter(new_loader)
        iter_replay = iter(replay_loader)
        max_iter = max(len(new_loader), len(replay_loader))
        for _ in range(max_iter):
            try:
                batch_new = next(iter_new)
                if len(batch_new) != 3:
                    raise StopIteration
                x_s_new, x_m_new, y_new = batch_new
            except StopIteration:
                iter_new = iter(new_loader)
                batch_new = next(iter_new)
                x_s_new, x_m_new, y_new = batch_new
            y_new = torch.clamp(y_new + old_num_classes, 0, len(current_all_classes) - 1)

            try:
                batch_replay = next(iter_replay)
                if len(batch_replay) != 3:
                    raise StopIteration
                x_s_old, x_m_old, y_old = batch_replay
            except StopIteration:
                iter_replay = iter(replay_loader)
                batch_replay = next(iter_replay)
                x_s_old, x_m_old, y_old = batch_replay
            y_old = torch.clamp(y_old, 0, old_num_classes - 1)

            min_batch = min(len(x_s_new), len(x_s_old))
            if min_batch < 2:
                continue
            x_s = torch.cat([x_s_new[:min_batch], x_s_old[:min_batch]], dim=0).to(device, non_blocking=True)
            x_m = torch.cat([x_m_new[:min_batch], x_m_old[:min_batch]], dim=0).to(device, non_blocking=True)
            y = torch.cat([y_new[:min_batch], y_old[:min_batch]], dim=0).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred, _, contrast_loss, center_loss, margin_loss, _, _ = model(x_s, x_m, y, new_pos_pairs, new_neg_pairs,
                                                                           update_center=True)
            loss_cls = focal_loss(torch.log(pred + 1e-8), y)
            loss_ewc = ewc.penalty()
            loss_proto = model.mapping_layer.prototype_regularization(old_num_classes)
            loss = Config.W_CLS * loss_cls + Config.W_EWC * loss_ewc + Config.W_CONTRAST * contrast_loss + Config.W_CENTER * center_loss + Config.W_PROTO * loss_proto + Config.W_MARGIN * margin_loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if device == 'cuda':
                torch.cuda.empty_cache()
        scheduler.step()

        model.eval()
        old_correct, old_total = 0, 0
        with torch.no_grad():
            for batch in val_all_old_loader:
                if len(batch) != 3:
                    continue
                x_s, x_m, y = batch
                x_s, x_m, y = x_s.to(device), x_m.to(device), y.to(device)
                pred, _, _, _, _, _, _ = model(x_s, x_m)
                old_correct += (pred.argmax(dim=1) == y).sum().item()
                old_total += y.size(0)
        old_acc = old_correct / old_total if old_total > 0 else 0.0

        new_correct, new_total = 0, 0
        with torch.no_grad():
            for batch in val_new_loader:
                if len(batch) != 3:
                    continue
                x_s, x_m, y = batch
                y = torch.clamp(y + old_num_classes, 0, len(current_all_classes) - 1)
                x_s, x_m, y = x_s.to(device), x_m.to(device), y.to(device)
                pred, _, _, _, _, _, _ = model(x_s, x_m)
                new_correct += (pred.argmax(dim=1) == y).sum().item()
                new_total += y.size(0)
        new_acc = new_correct / new_total if new_total > 0 else 0.0

        avg_acc = (old_acc + new_acc) / 2
        if avg_acc > best_avg_acc:
            best_avg_acc = avg_acc
            best_old_acc, best_new_acc = old_acc, new_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[增量轮次 {round_idx}] Epoch {epoch + 1:2d} | Old Acc: {old_acc:.4f} | New Acc: {new_acc:.4f} | Avg: {avg_acc:.4f}")
        if device == 'cuda':
            torch.cuda.empty_cache()

    model.load_state_dict(best_model_state)
    model.to(device)
    new_samples = {"signal": [], "multi": [], "label": []}
    with torch.no_grad():
        for batch in new_loader:
            x_s_new, x_m_new, y_new = batch
            y_new = y_new + old_num_classes
            new_samples["signal"].append(x_s_new)
            new_samples["multi"].append(x_m_new)
            new_samples["label"].append(y_new)
    new_samples["signal"] = torch.cat(new_samples["signal"], dim=0)
    new_samples["multi"] = torch.cat(new_samples["multi"], dim=0)
    new_samples["label"] = torch.cat(new_samples["label"], dim=0)
    replay_buffer["signal"] = torch.cat([replay_buffer["signal"], new_samples["signal"]], dim=0)
    replay_buffer["multi"] = torch.cat([replay_buffer["multi"], new_samples["multi"]], dim=0)
    replay_buffer["label"] = torch.cat([replay_buffer["label"], new_samples["label"]], dim=0)

    unique_labels = torch.unique(replay_buffer["label"])
    min_samples = min([(replay_buffer["label"] == l).sum().item() for l in unique_labels])
    balanced_signal, balanced_multi, balanced_label = [], [], []
    for l in unique_labels:
        mask = replay_buffer["label"] == l
        idx = torch.where(mask)[0][:min_samples]
        balanced_signal.append(replay_buffer["signal"][idx])
        balanced_multi.append(replay_buffer["multi"][idx])
        balanced_label.append(replay_buffer["label"][idx])
    replay_buffer["signal"] = torch.cat(balanced_signal, dim=0)
    replay_buffer["multi"] = torch.cat(balanced_multi, dim=0)
    replay_buffer["label"] = torch.cat(balanced_label, dim=0)
    print(f"[增量轮次 {round_idx} 完成] 最佳平均准确率: {best_avg_acc:.4f}")

    all_old_loader = build_balanced_replay_loader(replay_buffer, batch_size=Config.INCREMENTAL_BATCH_SIZE)
    if all_old_loader is not None:
        ewc.update_ewc(all_old_loader)
    return model, replay_buffer, ewc, best_old_acc, best_new_acc


def visualize_current_state(model, val_loaders, all_classes, dataset_choice, stage_name, device, save_dir):
    model.eval()
    model.set_incremental_mode(False)
    all_proj, all_lbl, all_pred = [], [], []
    with torch.no_grad():
        for loader, label_offset in val_loaders:
            if loader is None:
                continue
            for batch in loader:
                if len(batch) != 3:
                    continue
                x_s, x_m, y = batch
                y = torch.clamp(y + label_offset, 0, len(all_classes) - 1)
                x_s, x_m, y = x_s.to(device), x_m.to(device), y.to(device)
                pred, _, _, _, _, _, proj_feat = model(x_s, x_m)
                all_proj.append(proj_feat.cpu().numpy())
                all_lbl.append(y.cpu().numpy())
                all_pred.append(pred.argmax(dim=1).cpu().numpy())
    if len(all_proj) == 0:
        return
    all_proj = np.concatenate(all_proj, axis=0)
    all_lbl = np.concatenate(all_lbl, axis=0)
    all_pred = np.concatenate(all_pred, axis=0)
    cm_path = os.path.join(save_dir, f'confusion_{stage_name}_{dataset_choice}.png')
    tsne_path = os.path.join(save_dir, f'tsne_{stage_name}_{dataset_choice}.png')
    plot_confusion_matrix(all_lbl, all_pred, all_classes,
                          title=f'Confusion Matrix ({stage_name})',
                          save_path=cm_path, normalize=True)
    visualize_tsne(all_proj, all_lbl, all_classes,
                   title=f't-SNE Projected Features ({stage_name})',
                   save_path=tsne_path)


# ==================== 9. 主函数 ====================
def main():
    set_global_seed()
    os.makedirs(Config.SAVE_DIR, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = Config.CUDA_VISIBLE_DEVICES
    device = Config.DEVICE
    print(f"[全局配置] 使用设备: {device}，保存目录: {Config.SAVE_DIR}")

    if Config.DATASET_CHOICE == 'CWRU':
        load_data = load_data_cwru
    else:
        raise ValueError("仅支持CWRU数据集")

    if Config.INCREMENTAL_SCENARIO == "2+1+1":
        initial_classes = Config.INITIAL_CLASSES
        incremental_rounds = Config.INCREMENTAL_ROUNDS
    else:
        raise ValueError("仅支持2+1+1增量场景")

    graph = FaultMultiDimGraph()

    print(f"\n{'=' * 50}")
    print(f"[数据加载] 初始类: {initial_classes}")
    print(f"{'=' * 50}")
    init_sig, init_feat, init_label = load_data(Config.DATA_ROOT, initial_classes)
    if len(init_sig) == 0:
        raise ValueError("初始类数据加载失败，请检查数据路径")
    init_dataset = TensorDataset(torch.from_numpy(init_sig), torch.from_numpy(init_feat), torch.from_numpy(init_label))
    train_init, val_init = random_split(init_dataset, [int(Config.TRAIN_VAL_SPLIT * len(init_dataset)),
                                                       len(init_dataset) - int(
                                                           Config.TRAIN_VAL_SPLIT * len(init_dataset))])
    train_init_loader = DataLoader(train_init, batch_size=Config.INITIAL_BATCH_SIZE, shuffle=True, num_workers=0,
                                   pin_memory=False)
    val_init_loader = DataLoader(val_init, batch_size=Config.INITIAL_BATCH_SIZE, shuffle=False, num_workers=0,
                                 pin_memory=False)
    print(f"[数据加载完成] 初始类总样本数: {len(init_dataset)}")

    pos_pairs_init = graph.get_positive_pairs(initial_classes)
    neg_pairs_init = graph.get_negative_pairs(initial_classes, num_pairs=len(pos_pairs_init) * 2)
    print(f"\n{'=' * 50}")
    print(f"[初始训练] 开始")
    print(f"{'=' * 50}")
    model = AnalogyReasoningModel(num_classes=len(initial_classes))
    model, replay_buffer, ewc, old_channel_mask = train_initial(model, train_init_loader, val_init_loader, graph,
                                                                pos_pairs_init, neg_pairs_init, device)
    print(f"\n[可视化] 初始训练结果")
    visualize_current_state(model, [(val_init_loader, 0)], initial_classes,
                            Config.DATASET_CHOICE, f"initial_{Config.INCREMENTAL_SCENARIO}", device, Config.SAVE_DIR)

    current_all_classes = initial_classes.copy()
    val_loaders = [(val_init_loader, 0)]
    all_acc_results = []
    for round_idx, new_classes_round in enumerate(incremental_rounds, 1):
        print(f"\n{'=' * 50}")
        print(f"[增量轮次 {round_idx}] 新增类别: {new_classes_round}")
        print(f"{'=' * 50}")
        old_num_classes = len(current_all_classes)
        new_sig, new_feat, new_label = load_data(Config.DATA_ROOT, new_classes_round)
        if len(new_sig) == 0:
            print(f"[增量轮次 {round_idx}] 警告：{new_classes_round} 类数据加载失败，跳过本轮")
            continue
        new_dataset = TensorDataset(torch.from_numpy(new_sig), torch.from_numpy(new_feat), torch.from_numpy(new_label))
        train_new, val_new = random_split(new_dataset, [int(Config.TRAIN_VAL_SPLIT * len(new_dataset)),
                                                        len(new_dataset) - int(
                                                            Config.TRAIN_VAL_SPLIT * len(new_dataset))])
        train_new_labels = [train_new[i][2].item() for i in range(len(train_new))]
        new_sampler = create_balanced_sampler(np.array(train_new_labels))
        train_new_loader = DataLoader(train_new, batch_size=Config.INCREMENTAL_BATCH_SIZE, sampler=new_sampler,
                                      num_workers=0, pin_memory=False)
        val_new_loader = DataLoader(val_new, batch_size=Config.INCREMENTAL_BATCH_SIZE, shuffle=False, num_workers=0,
                                    pin_memory=False)
        print(f"[增量轮次 {round_idx}] 新增类总样本数: {len(new_dataset)}")

        model.safe_incremental_update(old_num_classes + len(new_classes_round), device)
        init_new_class_prototype(model, train_new_loader, old_num_classes, device)
        val_all_old_loader = DataLoader(
            TensorDataset(replay_buffer["signal"], replay_buffer["multi"], replay_buffer["label"]),
            batch_size=Config.INCREMENTAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False
        )
        model, replay_buffer, ewc, old_acc, new_acc = train_incremental_round(
            model, replay_buffer, ewc, train_new_loader, val_new_loader, val_all_old_loader, graph,
            old_num_classes, current_all_classes + new_classes_round, device, round_idx, old_channel_mask
        )
        all_acc_results.append({
            "round": round_idx,
            "new_classes": new_classes_round,
            "old_acc": old_acc,
            "new_acc": new_acc,
            "avg_acc": (old_acc + new_acc) / 2
        })
        current_all_classes += new_classes_round
        val_loaders.append((val_new_loader, old_num_classes))
        print(f"\n[可视化] 增量轮次 {round_idx} 结果")
        visualize_current_state(model, val_loaders, current_all_classes,
                                Config.DATASET_CHOICE, f"incremental_round{round_idx}_{Config.INCREMENTAL_SCENARIO}",
                                device, Config.SAVE_DIR)
        if device == 'cuda':
            torch.cuda.empty_cache()

    print(f"\n{'=' * 50}")
    print(f"[最终结果汇总]")
    print(f"{'=' * 50}")
    print(f"初始类别: {initial_classes}")
    for idx, res in enumerate(all_acc_results):
        print(
            f"第 {res['round']} 轮增量 - 新增类别: {res['new_classes']} | "
            f"旧类准确率: {res['old_acc']:.4f} | 新类准确率: {res['new_acc']:.4f} | 平均: {res['avg_acc']:.4f}"
        )
    final_all_correct, final_all_total = 0, 0
    model.eval()
    model.set_incremental_mode(False)
    with torch.no_grad():
        for loader, label_offset in val_loaders:
            if loader is None:
                continue
            for batch in loader:
                if len(batch) != 3:
                    continue
                x_s, x_m, y = batch
                y = torch.clamp(y + label_offset, 0, len(current_all_classes) - 1)
                x_s, x_m, y = x_s.to(device), x_m.to(device), y.to(device)
                pred, _, _, _, _, _, _ = model(x_s, x_m)
                final_all_correct += (pred.argmax(dim=1) == y).sum().item()
                final_all_total += y.size(0)
    final_total_acc = final_all_correct / final_all_total if final_all_total > 0 else 0.0
    print(f"\n所有类别最终整体准确率: {final_total_acc:.4f}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[程序错误] {e}")
        import traceback

        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise