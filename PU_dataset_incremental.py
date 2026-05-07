import os, re
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split, WeightedRandomSampler
import scipy.io as sio
from scipy.fftpack import fft
from scipy.signal import hilbert
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

# ==================== 全局配置（与西储对齐）====================
class Config:
    SEED = 42
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    DATA_ROOT = r"D:\西储大学+渥太华\德国帕德博恩轴承数据集\德国帕德博恩轴承数据集"
    SIGNAL_LEN = 2048
    STRIDE = 512
    FS = 64000

    # 多工况支持：初始+增量1用 N15(1500RPM)，增量2混合故障用 N09(900RPM)
    INITIAL_CONDITION = 'N15'
    INCR_CONDITIONS = ['N15', 'N09']

    INITIAL_CLASSES = ['normal', 'inner_art']
    INCREMENTAL_ROUNDS = [['outer_art'], ['multi_damage']]   # 2+1+1

    MAX_SAMPLES = {'normal': 4000, 'inner_art': 4000, 'outer_art': 4000, 'multi_damage': 4000}

    # 模型参数
    FEAT_DIM = 128
    PROJ_DIM = 64
    TEMPERATURE = 0.07
    NUM_SCALES = 3
    REDUCTION = 8

    # 学习率（对齐西储）
    INIT_LR = 5e-5
    INCR_LR_MAP = 2e-5
    INCR_LR_REASON = 5e-5
    INCR_LR_ATT = 1e-5
    WEIGHT_DECAY = 1e-5

    # 训练轮次与批次
    INIT_EPOCHS = 30
    INCR_EPOCHS = 40
    INIT_BATCH = 32
    INCR_BATCH = 16
    GRAD_CLIP = 1.0

    # 损失权重（对齐西储）
    W_CLS = 1.0
    W_CONTRAST = 0.6
    W_CENTER = 0.6
    W_EWC = 0.8
    W_PROTO = 1.0
    W_MARGIN = 3.0

    LAMBDA_EWC = 1000
    FREEZE_RATIO = 0.3
    NORMAL_OUTER_MARGIN = -0.2
    MANDATORY_NEG_RATIO = 0.9

    # 可视化
    SAVE_DIR = "./paderborn_results"

# ==================== 工具函数 ====================
def set_seed(seed=Config.SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==================== 可视化 ====================
def plot_cm(y_true, y_pred, classes, title='CM', save=None):
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(8,6))
    disp.plot(ax=ax, cmap='Blues', values_format='.2f')
    plt.title(title)
    if save: plt.savefig(save, dpi=300, bbox_inches='tight')
    plt.close()

def plot_tsne(feats, labels, classes, title='t-SNE', save=None):
    if len(feats) == 0: return
    n = min(50, len(feats)-1)
    if feats.shape[1] > n:
        pca = PCA(n_components=n, random_state=Config.SEED)
        feats = pca.fit_transform(feats)
    n_samples = len(feats)
    perp = min(40, n_samples // 20)
    perp = max(5, perp)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=Config.SEED, init='pca',
                n_iter=1500, learning_rate=200, metric='cosine')
    f2d = tsne.fit_transform(feats)
    plt.figure(figsize=(8,6))
    for i, cls in enumerate(classes):
        idx = labels == i
        if idx.sum()>0:
            plt.scatter(f2d[idx,0], f2d[idx,1], label=cls, alpha=0.6, s=8)
    plt.legend(); plt.title(title)
    if save: plt.savefig(save, dpi=300, bbox_inches='tight')
    plt.close()

# ==================== 手工特征提取（9维，帕德博恩）====================
def extract_feat(signal, fs=Config.FS):
    signal = signal.flatten()
    amp_m = np.mean(np.abs(signal)); amp_s = np.std(signal)
    rms = np.sqrt(np.mean(signal**2))
    fftv = fft(signal); freq = np.fft.fftfreq(len(signal),1/fs)
    pos = freq>=0; ffta = np.abs(fftv[pos])
    dom = freq[pos][np.argmax(ffta)] if len(ffta)>0 else 0
    fe = np.sum(ffta**2)
    an = hilbert(signal); ph = np.angle(an)
    phm = np.mean(ph); phs = np.std(ph)
    kurt = np.mean((signal - np.mean(signal))**4) / (np.std(signal)**4 + 1e-8)
    crest = np.max(np.abs(signal)) / (rms + 1e-8)
    return np.array([amp_m, amp_s, rms, dom, fe, phm, phs, kurt, crest], dtype=np.float32)

# ==================== 帕德博恩类别映射 ====================
BEARING_CLASS = {
    'K001':'normal','K002':'normal','K003':'normal','K004':'normal','K005':'normal','K006':'normal',
    'KA01':'outer_art','KA03':'outer_art','KA05':'outer_art','KA06':'outer_art',
    'KA07':'outer_art','KA08':'outer_art','KA09':'outer_art',
    'KI01':'inner_art','KI03':'inner_art','KI05':'inner_art','KI07':'inner_art','KI08':'inner_art',
    'KA04':'outer_art','KA15':'outer_art','KA16':'outer_art','KA22':'outer_art','KA30':'outer_art',
    'KI04':'inner_art','KI14':'inner_art','KI16':'inner_art','KI17':'inner_art','KI18':'inner_art','KI21':'inner_art',
    'KB23':'multi_damage','KB24':'multi_damage','KB27':'multi_damage'
}

# ==================== 数据加载（保留原有稳健递归逻辑） ====================
def load_paderborn(root, classes, max_smp, condition, sig_len=Config.SIGNAL_LEN, stride=Config.STRIDE):
    def rec_arrays(obj, prefix='', depth=0):
        res = []
        if depth>10: return res
        if isinstance(obj, dict):
            for k,v in obj.items(): res.extend(rec_arrays(v, f'{prefix}/{k}', depth+1))
        elif isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.number):
                arr = np.atleast_2d(obj)
                if arr.shape[0]<arr.shape[1] and arr.shape[1]>10: arr = arr.T
                res.append((arr, prefix))
            elif obj.dtype.names is not None:
                for f in obj.dtype.names:
                    val = obj[f];
                    if val.ndim==0: val=val[()]
                    res.extend(rec_arrays(val, f'{prefix}/{f}', depth+1))
            elif obj.dtype==object:
                for i,el in enumerate(obj.flat):
                    if isinstance(el,(np.ndarray,np.void)): res.extend(rec_arrays(el, f'{prefix}[{i}]', depth+1))
        elif isinstance(obj, np.void):
            if obj.dtype.names:
                for f in obj.dtype.names: res.extend(rec_arrays(obj[f], f'{prefix}/{f}', depth+1))
        elif isinstance(obj, list):
            for i,el in enumerate(obj): res.extend(rec_arrays(el, f'{prefix}[{i}]', depth+1))
        return res

    def select_vib(cands):
        for arr,name in cands:
            if arr.shape[0]<sig_len: continue
            if any(k in name.lower() for k in ['vib','acc','ai']):
                return arr[:,0].flatten().astype(np.float32) if arr.shape[1]>1 else arr.flatten().astype(np.float32)
        for arr,name in cands:
            if arr.shape[0]<sig_len: continue
            col = arr[:,0] if arr.shape[1]>1 else arr.flatten()
            if np.ptp(col)<10.0:
                return col.astype(np.float32)
        for arr,name in cands:
            if arr.shape[0]<sig_len: continue
            return arr[:,0].flatten().astype(np.float32) if arr.shape[1]>1 else arr.flatten().astype(np.float32)
        return None

    signals, feats, labels = [], [], []
    cls_cnt = {c:0 for c in classes}
    used = 0
    for rt,_,files in os.walk(root):
        for f in files:
            if not f.endswith('.mat') or not f.startswith(condition): continue
            m = re.search(r'_([K][A-Z0-9]{2,3})_(\d+)\.mat$', f)
            if not m: continue
            bear = m.group(1)
            if bear not in BEARING_CLASS: continue
            cls = BEARING_CLASS[bear]
            if cls not in classes or cls_cnt[cls]>=max_smp.get(cls,0): continue
            fp = os.path.join(rt, f)
            mat = None
            try: mat = sio.loadmat(fp)
            except:
                try:
                    import h5py
                    with h5py.File(fp,'r') as hf:
                        mat = {k:np.array(v) for k,v in hf.items() if isinstance(v,h5py.Dataset)}
                        for k in mat:
                            if mat[k].ndim==2 and mat[k].shape[1]>1: mat[k]=mat[k].T
                except: pass
            if mat is None: continue
            rkeys = [k for k in mat if not k.startswith('__')]
            if not rkeys: continue
            cands = []
            for k in rkeys: cands.extend(rec_arrays(mat[k], prefix=k))
            if not cands: continue
            sig = select_vib(cands)
            if sig is None: continue
            need = max_smp[cls] - cls_cnt[cls]
            for st in range(0, len(sig)-sig_len+1, stride):
                if cls_cnt[cls]>=max_smp[cls]: break
                seg = sig[st:st+sig_len]
                signals.append(seg.reshape(1,-1))
                feats.append(extract_feat(seg))
                labels.append(classes.index(cls))
                cls_cnt[cls] += 1
            used += 1
    print(f"加载完成: 条件{condition}, 文件{used}, 样本{cls_cnt}")
    if sum(cls_cnt.values())==0: raise RuntimeError("无数据")
    signals = np.array(signals, dtype=np.float32)
    feats = np.array(feats, dtype=np.float32)
    feats = (feats-feats.mean(0))/(feats.std(0)+1e-8)
    return signals, feats, np.array(labels,dtype=np.int64)

# ==================== 故障多维关系图（帕德博恩版本） ====================
class FaultGraph:
    def __init__(self):
        self.edges = [
            ('inner_art','multi_damage','因果'),
            ('outer_art','multi_damage','因果'),
            ('normal','inner_art','类属'),
            ('normal','outer_art','类属'),
            ('normal','multi_damage','类属'),
            ('inner_art','outer_art','互斥')
        ]
        self.mandatory_neg = [('normal','outer_art'),('normal','inner_art'),('normal','multi_damage')]

    def pos_pairs(self, class_names):
        n2i = {n:i for i,n in enumerate(class_names)}
        pos = []
        for u,v,rel in self.edges:
            if rel in ('因果','类属') and u in n2i and v in n2i:
                pos.append((n2i[u],n2i[v])); pos.append((n2i[v],n2i[u]))
        return np.array(pos) if pos else np.empty((0,2),dtype=np.int64)

    def neg_pairs(self, class_names, num):
        n2i = {n:i for i,n in enumerate(class_names)}
        all_i = list(n2i.values())
        pos_set = set((u,v) for u,v,_ in self.edges if u in n2i and v in n2i)
        pos_set.update((v,u) for u,v,_ in self.edges if u in n2i and v in n2i)
        neg = []
        man_num = int(num*Config.MANDATORY_NEG_RATIO)
        for u,v in self.mandatory_neg:
            if u in n2i and v in n2i:
                u_,v_ = n2i[u],n2i[v]
                for _ in range(man_num//len(self.mandatory_neg)):
                    neg.append((u_,v_)); neg.append((v_,u_))
        tries=0
        while len(neg)<num and tries<num*100:
            a,b = np.random.choice(all_i,2,replace=False)
            if (a,b) not in pos_set and (a,b) not in neg:
                neg.append((a,b))
            tries+=1
        if len(neg)<num: neg = (neg*(num//len(neg)+1))[:num]
        return np.array(neg)

# ==================== 模型组件（对齐西储） ====================
class BearingAttention(nn.Module):
    def __init__(self, in_ch, sig_len=Config.SIGNAL_LEN//8, fs=Config.FS, scales=3, reduction=8):
        super().__init__()
        self.in_ch = in_ch
        self.sig_len = sig_len
        self.scale_convs = nn.ModuleList([
            nn.Conv1d(in_ch, in_ch, 2*i+1, padding=i, groups=in_ch) for i in range(1,scales+1)
        ])
        self.scale_fusion = nn.Conv1d(in_ch*scales, in_ch, 1)
        self.time_att = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Conv1d(in_ch, in_ch//reduction,1), nn.ReLU(),
            nn.Conv1d(in_ch//reduction, in_ch,1), nn.Sigmoid()
        )
        self.freq_att = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Conv1d(in_ch, in_ch//reduction,1), nn.ReLU(),
            nn.Conv1d(in_ch//reduction, in_ch,1), nn.Sigmoid()
        )
        fft_len = sig_len//2 + 1
        self.register_buffer('fault_mask', torch.ones(fft_len))
        down_fs = fs/(2**3)
        bins = np.fft.rfftfreq(sig_len, 1/down_fs)
        for i, freq in enumerate(bins):
            if i>=fft_len: break
            if 1000<freq<2000: self.fault_mask[i]=2.5
            elif freq<50: self.fault_mask[i]=1.5
            else: self.fault_mask[i]=0.5
        self.gate = nn.Sequential(
            nn.Linear(in_ch*2, in_ch), nn.LayerNorm(in_ch), nn.Sigmoid()
        )
        self.register_buffer('old_ch_mask', torch.ones(in_ch))

    def set_old_mask(self, mask):
        self.old_ch_mask = mask.to(self.fault_mask.device)

    def forward(self, x, incremental=False):
        B,C,L = x.shape
        scales = [conv(x) for conv in self.scale_convs]
        x_m = self.scale_fusion(torch.cat(scales, dim=1))
        tw = self.time_att(x_m); x_t = x_m * tw
        xf = torch.fft.rfft(x_m, dim=-1)
        xf = xf * self.fault_mask[:xf.shape[-1]]
        fw = self.freq_att(torch.abs(xf)); x_f = x_m * fw
        gw = self.gate(torch.cat([x_t.mean(-1), x_f.mean(-1)], dim=1))
        out = x_m * gw.unsqueeze(-1)
        if incremental:
            out = out * self.old_ch_mask.unsqueeze(0).unsqueeze(-1) + \
                  x_m * (1 - self.old_ch_mask.unsqueeze(0).unsqueeze(-1))
        return out

class FeatExtractor(nn.Module):
    def __init__(self, sig_len=Config.SIGNAL_LEN, feat_dim=Config.FEAT_DIM):
        super().__init__()
        feat_half = feat_dim // 2
        self.conv = nn.Sequential(
            nn.Conv1d(1,32,7,2,3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32,64,5,2,2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64,128,3,2,1), nn.BatchNorm1d(128), nn.ReLU()
        )
        self.att = BearingAttention(128, sig_len//8)
        conv_out_len = 128 * (sig_len // 8)
        # 两条分支映射，对齐西储
        self.fc_signal = nn.Linear(conv_out_len, feat_half)
        self.fc_multi = nn.Linear(9, feat_half)       # 帕德博恩手工特征9维
        self.decouple = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim)
        )
        self.inc_mode = False

    def set_inc(self, mode, old_mask=None):
        self.inc_mode = mode
        if old_mask is not None:
            self.att.set_old_mask(old_mask)

    def forward(self, xs, xm):
        x = self.conv(xs)
        xa = self.att(x, self.inc_mode)
        # 特征融合：0.6 attention + 0.4 conv
        x_fused = 0.6 * xa.view(xs.size(0), -1) + 0.4 * x.view(xs.size(0), -1)
        sig_feat = F.relu(self.fc_signal(x_fused))
        multi_feat = F.relu(self.fc_multi(xm))
        combined = torch.cat([sig_feat, multi_feat], dim=1)
        return self.decouple(combined)

class AnalogyMapping(nn.Module):
    def __init__(self, feat_dim=Config.FEAT_DIM, proj_dim=Config.PROJ_DIM, num_cls=0, temp=Config.TEMPERATURE):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim))
        self.temp = temp
        self.protos = nn.Parameter(torch.randn(num_cls, proj_dim) if num_cls>0 else torch.empty(0,proj_dim))
        self.register_buffer('centers', torch.zeros(num_cls, proj_dim))
        self.register_buffer('counts', torch.zeros(num_cls))

    def update_center(self, feats, labels):
        with torch.no_grad():
            for cl in torch.unique(labels):
                m = labels==cl
                if m.sum()>0 and cl<self.centers.shape[0]:
                    self.centers[cl] = (self.centers[cl]*self.counts[cl] + feats[m].mean(0))/(self.counts[cl]+m.sum())
                    self.counts[cl] += m.sum()

    def contrast_loss(self, q, p, n):
        q,p,n = map(lambda x: F.normalize(x,dim=1), [q,p,n])
        pos = torch.exp(torch.matmul(q,p.t())/self.temp)
        neg = torch.sum(torch.exp(torch.matmul(q,n.t())/self.temp), dim=1, keepdim=True)
        return -torch.log(pos/(pos+neg+1e-8)).mean()

    def center_loss(self, feats, labels):
        if self.counts.sum()==0: return torch.tensor(0.0, device=feats.device)
        fn, cn = F.normalize(feats,dim=1), F.normalize(self.centers[labels],dim=1)
        return 1-(fn*cn).sum(dim=1).mean()

    def proto_reg(self, old_n):
        if old_n>=self.protos.shape[0] or old_n==0: return torch.tensor(0.0, device=self.protos.device)
        old = F.normalize(self.protos[:old_n], dim=1)
        new = F.normalize(self.protos[old_n:], dim=1)
        if len(old)==0 or len(new)==0: return torch.tensor(0.0, device=self.protos.device)
        dist = torch.cdist(old, new, p=2)
        return torch.clamp(0.6-dist.min(), min=0).mean()*0.1

    def margin_loss(self):
        if self.protos.shape[0]<3: return torch.tensor(0.0, device=self.protos.device)
        n = F.normalize(self.protos[0:1], dim=1)
        o = F.normalize(self.protos[2:3], dim=1)
        cos = torch.matmul(n, o.t()).mean()
        return torch.clamp(cos - Config.NORMAL_OUTER_MARGIN, min=0.0)*10.0

    def forward(self, causal, labels=None, pos_pairs=None, neg_pairs=None, update_center=False):
        proj = self.proj(causal)
        if update_center and labels is not None: self.update_center(proj, labels)
        if self.protos.shape[0]==0:
            logits = torch.zeros(proj.shape[0],0,device=proj.device)
        else:
            logits = torch.matmul(F.normalize(proj,dim=1), F.normalize(self.protos,dim=1).t())/self.temp

        cont = torch.tensor(0.0, device=proj.device)
        cent = torch.tensor(0.0, device=proj.device)
        marg = torch.tensor(0.0, device=proj.device)

        # 始终计算辅助损失（与西储一致）
        if labels is not None and pos_pairs is not None and neg_pairs is not None:
            cl_dict = {}
            for f,l in zip(proj, labels):
                l_item = l.item()
                if l_item not in cl_dict: cl_dict[l_item] = []
                cl_dict[l_item].append(f)
            q,p,n=[],[],[]
            for u,v in pos_pairs:
                if u in cl_dict and v in cl_dict and len(cl_dict[u])>0 and len(cl_dict[v])>0:
                    q.append(torch.stack(cl_dict[u]).mean(0)); p.append(torch.stack(cl_dict[v]).mean(0))
            for u,v in neg_pairs[:len(q)*2]:
                if u in cl_dict and v in cl_dict and len(cl_dict[v])>0:
                    n.append(torch.stack(cl_dict[v]).mean(0))
            m = min(len(q),len(p),len(n))
            if m>0:
                cont = self.contrast_loss(torch.stack(q[:m]), torch.stack(p[:m]), torch.stack(n[:m]))
        if labels is not None and self.counts.sum()>0:
            cent = self.center_loss(proj, labels)
        marg = self.margin_loss()

        return logits, proj, cont, cent, marg

    def expand(self, n_new, device):
        old = self.protos.data.clone()
        new = torch.randn(n_new, old.shape[1] if old.shape[1]>0 else 64, device=device)
        if old.shape[0]>0:
            old_norm = F.normalize(old, dim=1)
            for i in range(n_new):
                for _ in range(100):
                    cand = torch.randn(old.shape[1], device=device)
                    if 1-torch.matmul(F.normalize(cand.unsqueeze(0)), old_norm.t()).max() > 0.6:
                        new[i]=cand; break
        self.protos = nn.Parameter(torch.cat([old, new], dim=0))
        self.centers = torch.cat([self.centers, torch.zeros(n_new, self.protos.size(1), device=device)])
        self.counts = torch.cat([self.counts, torch.zeros(n_new, device=device)])

class AnalogyModel(nn.Module):
    def __init__(self, sig_len=Config.SIGNAL_LEN, feat_dim=Config.FEAT_DIM, proj_dim=Config.PROJ_DIM, num_cls=0):
        super().__init__()
        self.input = FeatExtractor(sig_len, feat_dim)
        self.mapping = AnalogyMapping(feat_dim, proj_dim, num_cls)
        self._proj=proj_dim; self._nc=num_cls
        if num_cls>0:
            self.reason = nn.Sequential(
                nn.Linear(proj_dim + num_cls, num_cls),
                nn.LayerNorm(num_cls),
                nn.Softmax(dim=1)
            )
        else:
            self.reason = nn.Identity()

    def set_inc(self, mode, mask=None): self.input.set_inc(mode, mask)

    def forward(self, xs, xm, labels=None, pos_pairs=None, neg_pairs=None, update_center=False):
        c = self.input(xs, xm)
        logits, proj, cont, cent, marg = self.mapping(c, labels, pos_pairs, neg_pairs, update_center)
        if self._nc>0 and logits.shape[1]==self._nc:
            pred = self.reason(torch.cat([proj, logits], dim=1))
        else:
            pred = torch.softmax(logits, dim=1) if logits.shape[1]>0 else logits
        return pred, logits, cont, cent, marg, c, proj

    def inc_update(self, new_nc, device):
        old=self._nc
        if new_nc<=old: return
        self.mapping.expand(new_nc-old, device)
        nin = self._proj+new_nc
        new_rea = nn.Sequential(nn.Linear(nin, new_nc), nn.LayerNorm(new_nc), nn.Softmax(dim=1)).to(device)
        if old>0:
            ow=self.reason[0].weight.data; ob=self.reason[0].bias.data
            nn.init.xavier_uniform_(new_rea[0].weight); nn.init.zeros_(new_rea[0].bias)
            new_rea[0].weight.data[:old, :self._proj+old]=ow; new_rea[0].bias.data[:old]=ob
        self.reason=new_rea; self._nc=new_nc

    def freeze_input(self, ratio=Config.FREEZE_RATIO):
        conv_layers = list(self.input.conv.children())
        n = int(len(conv_layers)*ratio)
        for i,l in enumerate(conv_layers):
            for p in l.parameters(): p.requires_grad = i>=n
        for p in self.input.att.parameters(): p.requires_grad = True

# ==================== EWC ====================
class EWC:
    def __init__(self, model, loader, device, lambda_=Config.LAMBDA_EWC):
        self.model=model; self.device=device; self.lambda_=lambda_
        self.params = {n:p for n,p in model.named_parameters() if p.requires_grad and ('conv' in n or 'attention' in n or 'scale_fusion' in n)}
        self.fisher = self._fisher(loader)
        self.old = {n:p.clone().detach() for n,p in self.params.items()}

    def _fisher(self, loader):
        fisher = {n:torch.zeros_like(p) for n,p in self.params.items()}
        self.model.eval()
        for xs,xm,y in loader:
            xs,xm,y = xs.to(self.device),xm.to(self.device),y.to(self.device)
            self.model.zero_grad()
            pred,*_ = self.model(xs,xm)
            loss = F.cross_entropy(torch.log(pred+1e-8), y)
            loss.backward()
            for n,p in self.params.items():
                if p.grad is not None: fisher[n] += p.grad.data**2/len(loader)
        return fisher

    def penalty(self):
        loss=0.0
        for n,p in self.model.named_parameters():
            if n in self.fisher and n in self.old and p.shape==self.old[n].shape:
                loss += (self.fisher[n]*(p-self.old[n])**2).sum()
        return self.lambda_*loss/2

    def update(self, new_loader):
        nf = self._fisher(new_loader)
        for n in self.fisher:
            if n in nf: self.fisher[n] = 0.8*self.fisher[n]+0.2*nf[n]
        self.old = {n:p.clone().detach() for n,p in self.params.items()}

# ==================== Focal Loss ====================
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

# ==================== 工具：统计类别计数 ====================
def get_class_counts(loader):
    all_labels = []
    for batch in loader:
        if len(batch) >= 3:
            all_labels.append(batch[2].numpy())
    if not all_labels: return None
    all_labels = np.concatenate(all_labels)
    return np.bincount(all_labels)

# ==================== 训练函数 ====================
def train_initial(model, train_ld, val_ld, graph, pos, neg, device):
    model.to(device)
    class_counts = get_class_counts(train_ld)
    focal = FocalLoss(gamma=2, class_counts=class_counts)
    opt = optim.AdamW(model.parameters(), lr=Config.INIT_LR, weight_decay=Config.WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
    best=0.0; best_state=None; buffer={'signal':[],'multi':[],'label':[]}
    for ep in range(Config.INIT_EPOCHS):
        model.train(); tl=0; corr=0; tot=0
        eb_s,eb_m,eb_l=[],[],[]
        for xs,xm,y in train_ld:
            xs,xm,y = xs.to(device),xm.to(device),y.to(device)
            opt.zero_grad()
            pred,_,cont,cent,marg,*_ = model(xs,xm,y,pos,neg,update_center=True)
            loss_cls = focal(torch.log(pred+1e-8), y)
            loss = Config.W_CLS*loss_cls + Config.W_CONTRAST*cont + Config.W_CENTER*cent + Config.W_MARGIN*marg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)
            opt.step()
            tl+=loss.item(); corr+=(pred.argmax(1)==y).sum().item(); tot+=y.size(0)
            eb_s.append(xs.cpu()); eb_m.append(xm.cpu()); eb_l.append(y.cpu())
        sched.step()
        model.eval()
        vc,vt=0,0
        with torch.no_grad():
            for xs,xm,y in val_ld:
                xs,xm,y = xs.to(device),xm.to(device),y.to(device)
                pred,*_ = model(xs,xm)
                vc+=(pred.argmax(1)==y).sum().item(); vt+=y.size(0)
        val_acc = vc/vt
        if val_acc>best:
            best=val_acc
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            buffer['signal']=torch.cat(eb_s); buffer['multi']=torch.cat(eb_m); buffer['label']=torch.cat(eb_l)
        print(f"Init E{ep+1:2d} loss {tl/len(train_ld):.4f} acc {corr/tot:.4f} val {val_acc:.4f}")
    model.load_state_dict(best_state)
    ewc = EWC(model, train_ld, device)
    mask = torch.ones(model.input.att.in_ch, device=device)
    with torch.no_grad():
        for xs,xm,_ in train_ld:
            xs = xs.to(device)
            xc = model.input.conv(xs)
            eng = xc.abs().mean(dim=[0,2])
            mask = (eng>eng.median()).float(); break
    return model, buffer, ewc, mask

def init_proto(model, new_ld, old_nc, device):
    model.eval()
    feats = []
    with torch.no_grad():
        for xs,xm,_ in new_ld:
            xs,xm = xs.to(device),xm.to(device)
            feats.append(model.mapping.proj(model.input(xs,xm)))
    feats = torch.cat(feats).mean(0)
    if old_nc>0:
        normal = model.mapping.protos.data[0]
        for _ in range(100):
            sim = F.cosine_similarity(F.normalize(feats.unsqueeze(0)), F.normalize(normal.unsqueeze(0))).item()
            if sim < Config.NORMAL_OUTER_MARGIN: break
            feats = feats - 0.05*normal
    if old_nc<model.mapping.protos.shape[0]:
        model.mapping.protos.data[old_nc:] = feats

def train_incremental(model, buffer, ewc, new_ld, val_new_ld, val_old_ld, graph, old_nc, cur_cls, device, round_idx, old_mask):
    model.to(device); model.set_inc(True, old_mask); model.freeze_input()
    opt = optim.AdamW([
        {'params':model.mapping.parameters(),'lr':Config.INCR_LR_MAP},
        {'params':model.reason.parameters(),'lr':Config.INCR_LR_REASON},
        {'params':model.input.att.parameters(),'lr':Config.INCR_LR_ATT},
        {'params':model.input.conv[2:].parameters(),'lr':Config.INCR_LR_ATT}
    ], weight_decay=Config.WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=Config.INCR_EPOCHS)
    # 均衡重放
    replay_labels = buffer['label'].numpy()
    sampler = WeightedRandomSampler(1.0/(np.bincount(replay_labels)+1e-8)[replay_labels], len(replay_labels), replacement=True)
    rep_ds = TensorDataset(buffer['signal'], buffer['multi'], buffer['label'])
    rep_ld = DataLoader(rep_ds, batch_size=Config.INCR_BATCH, sampler=sampler)
    pos = graph.pos_pairs(cur_cls); neg = graph.neg_pairs(cur_cls, num=len(pos)*2)
    # 统一统计类别分布以构建FocalLoss
    all_new_labels = []
    for _,_,y in new_ld: all_new_labels.append(y.numpy()+old_nc)
    all_new_labels = np.concatenate(all_new_labels) if all_new_labels else np.array([])
    all_labels = np.concatenate([replay_labels, all_new_labels]) if len(all_new_labels)>0 else replay_labels
    class_counts = np.bincount(all_labels)
    focal = FocalLoss(gamma=2, class_counts=class_counts)

    best_avg=0.0; best_state=None
    for ep in range(Config.INCR_EPOCHS):
        model.train(); tl=0
        it_new, it_rep = iter(new_ld), iter(rep_ld)
        for _ in range(max(len(new_ld), len(rep_ld))):
            try: xs_n, xm_n, y_n = next(it_new)
            except: it_new=iter(new_ld); xs_n, xm_n, y_n=next(it_new)
            y_n = y_n+old_nc
            try: xs_o, xm_o, y_o = next(it_rep)
            except: it_rep=iter(rep_ld); xs_o, xm_o, y_o=next(it_rep)
            m = min(len(xs_n), len(xs_o))
            if m<2: continue
            xs = torch.cat([xs_n[:m], xs_o[:m]]).to(device)
            xm = torch.cat([xm_n[:m], xm_o[:m]]).to(device)
            y = torch.cat([y_n[:m], y_o[:m]]).to(device)
            opt.zero_grad()
            pred,_,cont,cent,marg,*_ = model(xs,xm,y,pos,neg,update_center=True)
            loss_cls = focal(torch.log(pred+1e-8), y)
            loss = (Config.W_CLS*loss_cls + Config.W_EWC*ewc.penalty() +
                    Config.W_CONTRAST*cont + Config.W_CENTER*cent +
                    Config.W_PROTO*model.mapping.proto_reg(old_nc) + Config.W_MARGIN*marg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.GRAD_CLIP)
            opt.step(); tl+=loss.item()
        sched.step()
        model.eval()
        oc,ot,nc,nt=0,0,0,0
        with torch.no_grad():
            for xs,xm,y in val_old_ld:
                xs,xm,y = xs.to(device),xm.to(device),y.to(device)
                pred,*_ = model(xs,xm); oc+=(pred.argmax(1)==y).sum().item(); ot+=y.size(0)
            for xs,xm,y in val_new_ld:
                y+=old_nc; xs,xm,y = xs.to(device),xm.to(device),y.to(device)
                pred,*_ = model(xs,xm); nc+=(pred.argmax(1)==y).sum().item(); nt+=y.size(0)
        oa=oc/ot if ot>0 else 0; na=nc/nt if nt>0 else 0; avg=(oa+na)/2
        if avg>best_avg: best_avg=avg; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        print(f"Round{round_idx} E{ep+1:2d} old {oa:.4f} new {na:.4f} avg {avg:.4f}")
    model.load_state_dict(best_state)
    # 更新缓冲区并均衡
    with torch.no_grad():
        for xs,xm,y in new_ld:
            y+=old_nc
            buffer['signal']=torch.cat([buffer['signal'], xs])
            buffer['multi']=torch.cat([buffer['multi'], xm])
            buffer['label']=torch.cat([buffer['label'], y])
    unique=torch.unique(buffer['label']); min_s=min((buffer['label']==l).sum() for l in unique)
    bal_s,bm,bl=[],[],[]
    for l in unique:
        idx=(buffer['label']==l).nonzero(as_tuple=True)[0][:min_s]
        bal_s.append(buffer['signal'][idx]); bm.append(buffer['multi'][idx]); bl.append(buffer['label'][idx])
    buffer['signal']=torch.cat(bal_s); buffer['multi']=torch.cat(bm); buffer['label']=torch.cat(bl)
    # 更新EWC
    all_old_ld = DataLoader(TensorDataset(buffer['signal'], buffer['multi'], buffer['label']),
                            batch_size=Config.INCR_BATCH, shuffle=True)
    ewc.update(all_old_ld)
    return model, buffer, ewc, oa, na

def evaluate_all(model, val_lds, classes, device):
    model.eval(); model.set_inc(False)
    correct=total=0
    for loader,offset in val_lds:
        for xs,xm,y in loader:
            y = y+offset; xs,xm,y = xs.to(device),xm.to(device),y.to(device)
            pred,*_ = model(xs,xm)
            correct+=(pred.argmax(1)==y).sum().item(); total+=y.size(0)
    return correct/total if total>0 else 0

# ==================== 主程序 ====================
def main():
    set_seed()
    os.makedirs(Config.SAVE_DIR, exist_ok=True)
    device = Config.DEVICE
    initial_classes = Config.INITIAL_CLASSES
    inc_rounds = Config.INCREMENTAL_ROUNDS
    graph = FaultGraph()

    print("加载初始类...")
    sig, fea, lab = load_paderborn(Config.DATA_ROOT, initial_classes, Config.MAX_SAMPLES, condition=Config.INITIAL_CONDITION)
    ds = TensorDataset(torch.from_numpy(sig), torch.from_numpy(fea), torch.from_numpy(lab))
    tr_sz = int(0.8*len(ds)); vl_sz = len(ds)-tr_sz
    tr_ds, vl_ds = random_split(ds, [tr_sz, vl_sz])
    tr_ld = DataLoader(tr_ds, batch_size=Config.INIT_BATCH, shuffle=True)
    vl_ld = DataLoader(vl_ds, batch_size=Config.INIT_BATCH, shuffle=False)

    pos = graph.pos_pairs(initial_classes); neg = graph.neg_pairs(initial_classes, num=len(pos)*2)
    model = AnalogyModel(num_cls=len(initial_classes))
    model, buffer, ewc, old_mask = train_initial(model, tr_ld, vl_ld, graph, pos, neg, device)
    all_cls = initial_classes.copy()
    val_lds = [(vl_ld, 0)]

    # 初始可视化
    model.eval()
    all_proj, all_lbl, all_pred = [], [], []
    with torch.no_grad():
        for xs,xm,y in vl_ld:
            xs,xm,y = xs.to(device),xm.to(device),y.to(device)
            pred,_,_,_,_,_,proj = model(xs,xm)
            all_proj.append(proj.cpu().numpy()); all_lbl.append(y.cpu().numpy()); all_pred.append(pred.argmax(1).cpu().numpy())
    if all_proj:
        all_proj = np.concatenate(all_proj); all_lbl = np.concatenate(all_lbl); all_pred = np.concatenate(all_pred)
        plot_cm(all_lbl, all_pred, initial_classes, title='Initial', save=os.path.join(Config.SAVE_DIR, 'cm_initial.png'))
        plot_tsne(all_proj, all_lbl, initial_classes, title='Initial t-SNE', save=os.path.join(Config.SAVE_DIR, 'tsne_initial.png'))

    for r, new_cls in enumerate(inc_rounds, 1):
        old_nc = len(all_cls)
        print(f"\n=== 增量轮次 {r}: 新增 {new_cls} ===")
        nsig, nfea, nlab = load_paderborn(Config.DATA_ROOT, new_cls, Config.MAX_SAMPLES, condition=Config.INCR_CONDITIONS[r-1])
        nds = TensorDataset(torch.from_numpy(nsig), torch.from_numpy(nfea), torch.from_numpy(nlab))
        tr_nsz = int(0.8*len(nds)); vl_nsz = len(nds)-tr_nsz
        tr_nds, vl_nds = random_split(nds, [tr_nsz, vl_nsz])
        sampler = WeightedRandomSampler(torch.ones(tr_nsz), tr_nsz, replacement=True)
        tr_nld = DataLoader(tr_nds, batch_size=Config.INCR_BATCH, sampler=sampler)
        vl_nld = DataLoader(vl_nds, batch_size=Config.INCR_BATCH, shuffle=False)
        cur_cls = all_cls + new_cls
        model.inc_update(old_nc+len(new_cls), device)
        init_proto(model, tr_nld, old_nc, device)
        vl_old_ld = DataLoader(TensorDataset(buffer['signal'], buffer['multi'], buffer['label']),
                               batch_size=Config.INCR_BATCH, shuffle=False)
        model, buffer, ewc, old_acc, new_acc = train_incremental(
            model, buffer, ewc, tr_nld, vl_nld, vl_old_ld, graph, old_nc, cur_cls, device, r, old_mask)
        all_cls = cur_cls
        val_lds.append((vl_nld, old_nc))
        print(f"  旧类准确率: {old_acc:.4f}, 新类准确率: {new_acc:.4f}")
        # 增量可视化
        model.eval()
        all_proj, all_lbl, all_pred = [], [], []
        with torch.no_grad():
            for loader,offset in val_lds:
                for xs,xm,y in loader:
                    y = y+offset
                    xs,xm,y = xs.to(device),xm.to(device),y.to(device)
                    pred,_,_,_,_,_,proj = model(xs,xm)
                    all_proj.append(proj.cpu().numpy()); all_lbl.append(y.cpu().numpy()); all_pred.append(pred.argmax(1).cpu().numpy())
        if all_proj:
            all_proj = np.concatenate(all_proj); all_lbl = np.concatenate(all_lbl); all_pred = np.concatenate(all_pred)
            plot_cm(all_lbl, all_pred, all_cls, title=f'Round{r}', save=os.path.join(Config.SAVE_DIR, f'cm_round{r}.png'))
            plot_tsne(all_proj, all_lbl, all_cls, title=f'Round{r} t-SNE', save=os.path.join(Config.SAVE_DIR, f'tsne_round{r}.png'))

    final_acc = evaluate_all(model, val_lds, all_cls, device)
    print(f"\n全部类别最终准确率: {final_acc:.4f}")

if __name__ == "__main__":
    main()