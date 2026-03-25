import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import random
import json
from sklearn.cluster import KMeans


seed = 2020
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# 1. 读取 bert 向量 json文件
with open('.bert_api_des.json', 'r') as f:
    bert_vectors = json.load(f)  # bert_vectors: dict, key=ApiName, value=list

# 2. 读取原始数据
df = pd.read_csv('.api_data.csv')

# 3. 获取每行 ApiName 对应的 bert 向量
vector_list = []
valid_indices = []

for idx, row in df.iterrows():
    name = row['ApiName']
    if name in bert_vectors:
        vector_list.append(bert_vectors[name])
        valid_indices.append(idx)
    else:
        # 有些 ApiName 可能找不到向量，可按需处理
        vector_list.append([0.0] * len(next(iter(bert_vectors.values()))))  # 或其它方式填充
        valid_indices.append(idx)
        print("--")

X = np.array(vector_list)  # shape: [样本数, 向量维度]

# 4. 用 KMeans 聚类
n_clusters = 50  # 你可以自行调整
kmeans = KMeans(n_clusters=n_clusters, random_state=0)
labels = kmeans.fit_predict(X)  # shape: [样本数]

# 5. 新增一列到原表：聚类标签
df['ApiTextCluster'] = labels

# 6. 保存新表
df.to_csv('.api_data_with_textcluster.csv', index=False)



#-------------------------------------一：数据准备与特征编码-------------------
single_fields = ['ApiSSLSupport', 'ApiProvider', 'ApiNonProprietary','ApiTextCluster']
multi_fields = ['ApiAuthModel', 'ApiTags']

# 1. 读入API属性
api_df = pd.read_csv('.api_data_with_textcluster.csv')

# 单值字段编码
single_encoders = {}
for col in single_fields:
    le = LabelEncoder()
    api_df[col] = le.fit_transform(api_df[col].astype(str))
    single_encoders[col] = le

def parse_multi(x):
    if pd.isna(x):
        return []
    if isinstance(x, str):
        if x.startswith('['):
            return eval(x)
        return [v.strip() for v in x.split(',')]
    return list(x)

multi_vocab = {}
multi_idmap = {}
multi_maxlen = {}
multi_arrays = {}
for col in multi_fields:
    api_df[col] = api_df[col].apply(parse_multi)
    # 构造词表
    all_tokens = sorted(set(token for row in api_df[col] for token in row))
    vocab = ['<PAD>'] + all_tokens  # 0做padding
    id_map = {v: i for i, v in enumerate(vocab)}
    multi_vocab[col] = vocab
    multi_idmap[col] = id_map
    # maxlen
    maxlen = max([len(x) for x in api_df[col]])
    multi_maxlen[col] = maxlen
    # padding+编码
    arr = []
    for vlist in api_df[col]:
        ids = [id_map[x] for x in vlist if x in id_map]
        if len(ids) < maxlen:
            ids += [0] * (maxlen - len(ids))
        arr.append(ids[:maxlen])
    multi_arrays[col] = np.array(arr)

# 单值特征矩阵
X_single_api = api_df[single_fields].values  # [API数, 单值字段数]
# 多值特征字典，每个字段是[API数, maxlen]
X_multi_api = {col: multi_arrays[col] for col in multi_fields}

# 2. 读交互数据
inter_df =  pd.read_csv('.Invoke_edge.csv')
inter_df = inter_df[inter_df['Relation'] == 'Invoke']

# 3. 构造正负样本
positive_samples = inter_df[['Mashup_ID', 'Api_ID']].copy()
positive_samples['label'] = 1

all_mashup_ids = positive_samples['Mashup_ID'].unique()
all_api_ids = set(range(len(api_df)))
neg_samples = []
for m_id in all_mashup_ids:
    pos_api_ids = set(positive_samples[positive_samples['Mashup_ID'] == m_id]['Api_ID'])
    neg_api_ids = list(all_api_ids - pos_api_ids)
    n_sample = len(pos_api_ids)
    if len(neg_api_ids) > 0:
        neg_api_ids = np.random.choice(neg_api_ids, size=n_sample, replace=len(neg_api_ids) < n_sample)
        for a_id in neg_api_ids:
            neg_samples.append({'Mashup_ID': m_id, 'Api_ID': a_id, 'label': 0})
neg_samples = pd.DataFrame(neg_samples)
all_samples = pd.concat([positive_samples, neg_samples], ignore_index=True)

# 4. 组织输入
X_mashup = all_samples['Mashup_ID'].values.reshape(-1, 1)
X_api_single = X_single_api[all_samples['Api_ID'].values]  # [样本数, 单值字段数]
X_api_multi = {col: X_multi_api[col][all_samples['Api_ID'].values] for col in multi_fields}
y_all = all_samples['label'].values

# 5. 划分训练/验证/测试集
X_idx = np.arange(len(all_samples))
X_train_idx, X_test_idx, y_train, y_test = train_test_split(X_idx, y_all, test_size=0.2, random_state=42, stratify=y_all)
X_train_idx, X_val_idx, y_train, y_val = train_test_split(X_train_idx, y_train, test_size=0.1, random_state=42, stratify=y_train)

# 组织批数据
def batch_input(X_idx):
    idx = X_idx
    batch = {
        'mashup': X_mashup[idx],  # [batch, 1]
        'single': X_api_single[idx],  # [batch, n_single_fields]
        'multi': {col: X_api_multi[col][idx] for col in multi_fields}  # 每个多值字段 [batch, maxlen]
    }
    return batch

train_batch = batch_input(X_train_idx)
val_batch = batch_input(X_val_idx)
test_batch = batch_input(X_test_idx)

# -------- Gumbel-Softmax采样 
def gumbel_softmax_sample(logits, tau=1.0, eps=1e-10):
    #生成一个和 logits 形状相同的张量 
    U = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(U + eps) + eps)
    y = logits + gumbel_noise
    return F.softmax(y / tau, dim=-1)


# -------- AutoField Controller --------
class FieldSelector(nn.Module):
    def __init__(self, num_fields, tau=1.0):
        super().__init__()
        # 每个field一个参数对(选/不选)
        self.alpha = nn.Parameter(torch.ones(num_fields, 2) * 0.5)
        self.tau = tau  # 温度参数

    def forward(self):
        # Gumbel-Softmax采样每个field的选择概率
        probs = gumbel_softmax_sample(self.alpha, tau=self.tau)  # shape: [num_fields, 2]
        select_probs = probs[:, 1]  # 1表示"选"
        return select_probs  # shape: [num_fields]
    

class DeepRecModel(nn.Module):
    def __init__(self, num_mashup, single_field_dims, multi_field_dims, multi_maxlen, embed_dim, mlp_dims):
        super().__init__()
        self.mashup_emb = nn.Embedding(num_mashup, embed_dim)
        self.embeddings_single = nn.ModuleList([nn.Embedding(dim, embed_dim) for dim in single_field_dims])
        self.embeddings_multi = nn.ModuleList([nn.Embedding(dim, embed_dim, padding_idx=0) for dim in multi_field_dims])
        self.multi_maxlen = multi_maxlen

        # 总字段数 = mashup + 单值 + 多值
        input_dim = (1 + len(single_field_dims) + len(multi_field_dims)) * embed_dim
        mlp_layers = []
        for dim in mlp_dims:
            mlp_layers.append(nn.Linear(input_dim, dim))
            mlp_layers.append(nn.ReLU())
            input_dim = dim
        mlp_layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, mashup_ids, x_single, x_multi_list, select_probs=None):
        embs = []
        m_emb = self.mashup_emb(mashup_ids.squeeze(-1))
        if select_probs is not None:
            m_emb = m_emb * select_probs[0]
        embs.append(m_emb)

        # 单值字段
        for i, emb in enumerate(self.embeddings_single):
            e = emb(x_single[:, i])
            if select_probs is not None:
                e = e * select_probs[1 + i]
            embs.append(e)

        # 多值字段
        base = 1 + len(self.embeddings_single)
        for j, emb in enumerate(self.embeddings_multi):
            x_m = x_multi_list[j]
            e_m = emb(x_m)  # [batch, maxlen, embed_dim]
            mask = (x_m != 0).unsqueeze(-1).float()
            e_m = e_m * mask
            pooled = e_m.sum(dim=1) / (mask.sum(dim=1) + 1e-8)
            if select_probs is not None:
                pooled = pooled * select_probs[base + j]   #平均池化
            embs.append(pooled)
        feat = torch.cat(embs, dim=1)
        out = self.mlp(feat)
        out = torch.sigmoid(out).squeeze(-1)
        return out

def train_autofield(
    train_batch, val_batch, y_train, y_val, 
    num_mashup, single_field_dims, multi_field_dims, multi_maxlens_list, 
    K=8, embed_dim=16, mlp_dims=[64,32], tau=1.0, lr=1e-3, max_epoch=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_fields = 1 + len(single_field_dims) + len(multi_field_dims)  # mashup + 单值 + 多值

    model = DeepRecModel(num_mashup, single_field_dims, multi_field_dims, multi_maxlens_list, embed_dim, mlp_dims).to(device)
    controller = FieldSelector(num_fields, tau).to(device)
    opt_model = torch.optim.Adam(model.parameters(), lr=lr)
    opt_ctrl = torch.optim.Adam(controller.parameters(), lr=lr)

    batch_size = 64
    train_size = len(y_train)
    for epoch in range(max_epoch):
        model.train()
        perm = np.random.permutation(train_size)
        for idx in range(0, train_size, batch_size):
            batch_idx = perm[idx:idx+batch_size]
            mashup_ids = torch.LongTensor(train_batch['mashup'][batch_idx]).to(device)
            x_single = torch.LongTensor(train_batch['single'][batch_idx]).to(device)
            x_multi_list = [torch.LongTensor(train_batch['multi'][col][batch_idx]).to(device) for col in multi_fields]
            y = torch.FloatTensor(y_train[batch_idx]).to(device)
            select_probs = controller()
            y_pred = model(mashup_ids, x_single, x_multi_list, select_probs)
            loss = F.binary_cross_entropy(y_pred, y)
            opt_model.zero_grad()
            loss.backward()
            opt_model.step()

            if idx % (batch_size * 5) == 0:
                # 验证集优化controller
                model.eval()
                val_batch_size = min(batch_size, len(y_val))
                val_ids = torch.LongTensor(val_batch['mashup'][:val_batch_size]).to(device)
                val_single = torch.LongTensor(val_batch['single'][:val_batch_size]).to(device)
                val_multi_list = [torch.LongTensor(val_batch['multi'][col][:val_batch_size]).to(device) for col in multi_fields]
                y_val_ = torch.FloatTensor(y_val[:val_batch_size]).to(device)
                select_probs_val = controller()
                y_val_pred = model(val_ids, val_single, val_multi_list, select_probs_val)
                val_loss = F.binary_cross_entropy(y_val_pred, y_val_)
                opt_ctrl.zero_grad()
                val_loss.backward()
                opt_ctrl.step()
                model.train()

    # retrain阶段
    with torch.no_grad():
        select_probs = controller().cpu().numpy()
        topk_idx = select_probs.argsort()[-K:]  # 选K个field
        # print('Selected field indices:', topk_idx)
    return topk_idx


num_mashup = int(X_mashup.max()) + 1
single_field_dims = [len(single_encoders[col].classes_) for col in single_fields]
multi_field_dims = [len(multi_vocab[col]) for col in multi_fields]
multi_maxlens_list = [multi_maxlen[col] for col in multi_fields]
# field_dims = [num_mashup] + single_field_dims + multi_field_dims  # 对应embedding/筛选字段顺序

field_dims = [num_mashup]
field_names = ['Mashup_ID']
for col in single_fields:
    field_dims.append(len(single_encoders[col].classes_))
    field_names.append(col)
for col in multi_fields:
    field_dims.append(len(multi_vocab[col]))
    field_names.append(col)


topk_idx = train_autofield(
    train_batch=train_batch, 
    val_batch=val_batch, 
    y_train=y_train, 
    y_val=y_val, 
    num_mashup=num_mashup,
    single_field_dims=single_field_dims,
    multi_field_dims=multi_field_dims,
    multi_maxlens_list=multi_maxlens_list,
    K=3,                  # 选出最重要的K个field
    embed_dim=128,         # embedding维度
    mlp_dims=[64, 32],    # MLP各层神经元数
    tau=0.99,              # Gumbel-Softmax温度
    lr=1e-3,              # 学习率
    max_epoch=100          # 训练轮数（可以调大）
)
# print("AutoField选出的字段索引：", topk_idx)
selected_names = [field_names[i] for i in topk_idx]
print("AutoField选中的字段编号：", topk_idx)
print("AutoField选中的字段名称：", selected_names)