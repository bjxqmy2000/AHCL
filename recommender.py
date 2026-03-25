import itertools
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_softmax, scatter_sum
from torch.nn.parameter import Parameter
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from time import time
from prettytable import PrettyTable
import logging
from utils.parser import parse_args
import dgl
import dgl.data
from utils.data_loader import *
import logging
from sklearn.metrics import precision_score,recall_score,ndcg_score


def edge_dropout(graph, drop_prob):
    # 获取原始边数
    num_edges = graph.num_edges()
    # 生成保留边的 mask（1 表示保留，0 表示丢弃）
    mask = torch.rand(num_edges, device=graph.device) > drop_prob
    # 用 mask 选出要保留的边
    edge_ids = mask.nonzero(as_tuple=False).squeeze()
    # edge_ids = torch.nonzero(mask, as_tuple=False).squeeze()
    # 构造新的子图（只保留被选中的边）
    subgraph = dgl.edge_subgraph(graph, edge_ids, relabel_nodes=False)
    return subgraph


def compute_auc(pos_score, neg_score):
    scores = torch.cat([pos_score, neg_score]).numpy()
    labels = torch.cat(
        [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])]
    ).numpy()
    return roc_auc_score(labels, scores)


def top_k_list(g,score,n_mashup,n_api,top_k=10):
    matrix=np.zeros((n_mashup,n_api))
    src,dst=g.edges()

    for i in range(len(src)):
        matrix[src[i].item(),dst[i].item()-n_mashup]=score[i].item()
    
    top_k_index=np.argpartition(matrix, -top_k, axis=1)[:, -top_k:]
        
    return top_k_index

def NDCG_k(g,pos_g,score,data_config,top_k):
   
    n_mashup = data_config['n_mashup']
    n_api = data_config['n_api']

    src1,dst1=pos_g.edges()
    label_matrix=np.zeros((n_mashup,n_api))

    for i in range(len(src1)):
        label_matrix[src1[i].item(),dst1[i].item()-n_mashup]=1

    src2,dst2=g.edges()
    score_matrix=np.zeros((n_mashup,n_api))
    for i in range(len(src2)):
        if score[i].item()<0:
            score_matrix[src2[i].item(),dst2[i].item()-n_mashup]=0
        else:
            score_matrix[src2[i].item(),dst2[i].item()-n_mashup]=score[i].item()

    ndcg=ndcg_score(label_matrix,score_matrix,k=top_k)
    return ndcg


def NDCG_k2(g,pos_g,score,data_config,top_k):

    src1,dst1 = pos_g.edges()
    unique_u = torch.unique(src1)
    unique_u=unique_u.tolist()
    mapped_u = {value: index for index, value in enumerate(unique_u)}

    n_mashup = len(unique_u)
    all_mashup = data_config['n_mashup']
    n_api = data_config['n_api']

    label_matrix=np.zeros((n_mashup,n_api))

    for i in range(len(src1)):
        label_matrix[mapped_u[src1[i].item()],dst1[i].item()-all_mashup]=1

    src2,dst2=g.edges()

    score_matrix=np.zeros((n_mashup,n_api))
    for i in range(len(src2)):
        if score[i].item()<0:
            score_matrix[mapped_u[src2[i].item()],dst2[i].item()-all_mashup]=0
        else:
            score_matrix[mapped_u[src2[i].item()],dst2[i].item()-all_mashup]=score[i].item()

    ndcg=ndcg_score(label_matrix,score_matrix,k=top_k)
    return ndcg


def hit_k(g,pos_g,score,data_config,top_k):

    n_mashup = data_config['n_mashup']
    n_api = data_config['n_api']

    top_k_index = top_k_list(g,score,n_mashup,n_api,top_k)
    
    src,dst=pos_g.edges()
    matrix=np.zeros((n_mashup,n_api))
    for i in range(len(src)):
        matrix[src[i].item(),dst[i].item()-n_mashup]=1
    
    # 计算hit@k
    R_rate=0    
    n=0
    for i in range(top_k_index.shape[0]):
        hit_count=0
        for j in top_k_index[i]:
            if matrix[i][j]==1:
                hit_count+=1
        if np.sum(matrix[i])!=0:
            n+=1
            R_rate+=hit_count/np.sum(matrix[i])
    hit = R_rate/n
    return hit

def compute_f1(pos_score,neg_score):

    scores = torch.cat([pos_score, neg_score]).numpy()
    labels = torch.cat(
        [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])]
    ).numpy()
    # >0.5 则预测正确
    scores=[1 if i>=0.0 else 0 for i in scores]
    f1=f1_score(labels, scores) 
   
    return f1
    

def evaluation_metrics(g,pos_g,score,data_config,pos_score, neg_score,top_k):

    hit=hit_k(g,pos_g,score,data_config,top_k)
    NDCG=NDCG_k2(g,pos_g,score,data_config,top_k)

    F1=compute_f1(pos_score,neg_score)
    AUC=compute_auc(pos_score, neg_score)

    return hit , NDCG ,F1,AUC


class MLPPredictor(nn.Module):
    def __init__(self, h_feats):
        super().__init__()
        self.W1 = nn.Linear(h_feats * 2, h_feats)
        self.W2 = nn.Linear(h_feats, 1)

    def apply_edges(self, edges):
        """
        为每个边产生一个标量分数.

        Parameters
        ----------
        edges :
            Has three members ``src``, ``dst`` and ``data``, each of
            which is a dictionary representing the features of the
            source nodes, the destination nodes, and the edges
            themselves.

        Returns
        -------
        dict
            A dictionary of new edge features.
        """
        h = torch.cat([edges.src["h"], edges.dst["h"]], 1)
        
        # 消除不必要的维度
        return {"score": self.W2(F.relu(self.W1(h))).squeeze(1)}

    def forward(self, g, h):
        with g.local_scope():
            g.ndata["h"] = h
            g.apply_edges(self.apply_edges)
            return g.edata["score"]


# ----------------计算的是节点表示----------------------

class LightGCNEncoder(nn.Module):
    def __init__(self, in_feats: int, h_feats: int, n_layers: int = 2,
                 aggregate: str = "sum", use_proj: bool = True, alpha: float=1):
        super().__init__()
        self.n_layers = n_layers
        self.aggregate = aggregate
        self.alpha = alpha
        self.use_proj = (use_proj or in_feats != h_feats)
        self.proj = nn.Linear(in_feats, h_feats) if self.use_proj else nn.Identity()

    def _get_norm(self, g: dgl.DGLGraph, device: torch.device):
        """返回 D^{-1/2}，缓存到 g.ndata['lgn_norm']"""
        if 'lgn_norm' not in g.ndata:
            deg = g.in_degrees().float().clamp_min(1)
            g.ndata['lgn_norm'] = deg.pow(-0.5)
        norm = g.ndata['lgn_norm']
        if norm.device != device:
            norm = norm.to(device)
            g.ndata['lgn_norm'] = norm
        if not torch.isfinite(norm).all():
            raise RuntimeError("LightGCN: norm 含 NaN/Inf，请检查图或度数。")
        return norm

    def forward(self, g: dgl.DGLGraph, in_feat: torch.Tensor):
        device = in_feat.device
        norm = self._get_norm(g, device)               # D^{-1/2}
        h = self.proj(in_feat)                         # [N, h_feats]
        layers = [h]                                   # 层0：输入自身

        # 轻图卷积：h^{l+1} = D^{-1/2} A D^{-1/2} h^{l}
        for _ in range(self.n_layers):
            with g.local_scope():
                g.ndata['h'] = h * norm.unsqueeze(-1)                 # 左乘 D^{-1/2}
                g.update_all(dgl.function.copy_u('h', 'm'),
                             dgl.function.sum('m', 'h_new'))           # A *
                # h = g.ndata['h_new'] * norm.unsqueeze(-1)             # 右乘 D^{-1/2}
                h_new = g.ndata['h_new'] * norm.unsqueeze(-1)
                h = (1 - self.alpha) * h_new + self.alpha * h

            layers.append(h)

        # 聚合各层表示（含层0）
        stack = torch.stack(layers, dim=0)             # [L+1, N, d]
        h_final = stack.mean(dim=0) if self.aggregate == 'mean' else stack.sum(dim=0)

        return  h_final
                      
    
class HyperGraphConv(nn.Module):
    def __init__(self, in_dim, out_dim, H, dropout=0.2):
        """
        H: torch.Tensor [n_attr, n_mashup]  # 属性数 × 超边数（mashup数量）
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.H = H   # 固定的超图结构
        self.dropout = dropout
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, attr_emb,H_override=None):
        """
        attr_emb: [n_attr, in_dim]  # 属性节点初始嵌入
        return: [n_attr, out_dim]   # 更新后属性嵌入
        """
        # 归一化超图结构
        H = self.H if H_override is None else H_override  # [n_attr, n_mashup]
        # H = F.dropout(H, p=self.dropout, training=self.training)
        Dv = H.sum(1)  # 每个属性被多少mashup超边覆盖
        De = H.sum(0)  # 每个mashup超边包含多少属性

        # 防止除0
        Dv[Dv == 0] = 1
        De[De == 0] = 1

        # HGNN-style传播: Z = Dv^{-1/2} H De^{-1} H^T Dv^{-1/2} X
        # 1. 从属性聚合到超边（mashup）：H^T attr_emb → [n_mashup, in_dim]
        attr2mashup = torch.mm(H.t()/De.unsqueeze(1), attr_emb)
        # 2. 再从超边聚合回属性节点
        agg_attr = torch.mm(H/ Dv.unsqueeze(1), attr2mashup)

        # 3. 线性映射 + 激活
        out = self.linear(agg_attr)
        out = F.relu(out)
        return out
    
class Recommender(nn.Module):
    
    def __init__(self, data_config,attr_dims, H_dict,api2allattrs,emb_size=64,n_layer=2):
        super(Recommender, self).__init__()

        self.n_mashup = data_config['n_mashup']
        self.n_api = data_config['n_api']
        self.n_nodes = data_config['n_nodes'] 
        self.emb_size=emb_size
        self.n_layer = n_layer
        self.api_attrs_map=api2allattrs
        self.keep_rate=0.8

        # API & Mashup 随机初始化
        self.api_emb = nn.Embedding(self.n_api, emb_size)
        self.mashup_emb = nn.Embedding(self.n_mashup, emb_size)

        # 属性节点嵌入
        self.attr_embs = nn.ModuleDict({
            key: nn.Embedding(n_attr, emb_size) for key, n_attr in attr_dims.items()
        })

        # 属性超图卷积层
        self.attr_hyper_convs = nn.ModuleDict({
            key: HyperGraphConv(emb_size, emb_size, H_dict[key]) for key in attr_dims
        })

        # 初始化，图卷积网络： 
        self.GCNEncoder = LightGCNEncoder(self.emb_size, self.emb_size)
        # 对比学习
        self.fc1 = nn.Sequential(
            nn.Linear(self.emb_size, self.emb_size, bias=True),
            nn.ReLU(),
            nn.Linear(self.emb_size, self.emb_size, bias=True),
            )
        
    # 计算两个输入向量之间的余弦相似度 ---输入向量归一化处理
    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
    
    def contrastive_a_loss(self,A_embedding,B_embedding):
        tau = 0.6    # default = 0.8
        f = lambda x: torch.exp(x / tau)
        A_embedding = self.fc1(A_embedding)
        B_embedding = self.fc1(B_embedding)
        refl_sim = f(self.sim(A_embedding, A_embedding))
        between_sim = f(self.sim(A_embedding, B_embedding))

        loss_1 = -torch.log(
            between_sim.diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
        
        refl_sim_1 = f(self.sim(B_embedding, B_embedding))
        between_sim_1 = f(self.sim(B_embedding, A_embedding))
        loss_2 = -torch.log(
            between_sim_1.diag()
            / (refl_sim_1.sum(1) + between_sim_1.sum(1) - refl_sim_1.diag()))
        ret = (loss_1 + loss_2) * 0.5
        ret = ret.mean()
        return ret
    
    def hyperedge_contrastive_loss(self, attr_emb, hyper_conv, H, drop_prob=0.2, temperature=0.5):
        # 1. 增强H生成两个扰动超图
        mask1 = (torch.rand_like(H) > drop_prob).float()
        mask2 = (torch.rand_like(H) > drop_prob).float()
        H1 = H * mask1
        H2 = H * mask2

        # 2. 两个视图下属性节点embedding
        node_z1 = hyper_conv(attr_emb, H_override=H1)  # [n_attr, emb_size]
        node_z2 = hyper_conv(attr_emb, H_override=H2)  # [n_attr, emb_size]

        # 3. 聚合为超边（mashup）embedding：mean pooling
        # H1: [n_attr, n_mashup] -> H1.T: [n_mashup, n_attr]
        # 为每个超边取对应属性节点的embedding的均值
        mask1_sum = H1.sum(dim=0).unsqueeze(1).clamp(min=1)  # 防止除0
        mask2_sum = H2.sum(dim=0).unsqueeze(1).clamp(min=1)
        # 超边embedding = 属性节点embedding * H（每列归一化平均）
        edge_z1 = torch.mm(H1.T, node_z1) / mask1_sum        # [n_mashup, emb_size]
        edge_z2 = torch.mm(H2.T, node_z2) / mask2_sum

        # 4. 对比损失（InfoNCE，超边为对比单元）
        z1 = F.normalize(edge_z1, dim=1)
        z2 = F.normalize(edge_z2, dim=1)
        sim_matrix = torch.matmul(z1, z2.t()) / temperature
        positives = torch.exp(torch.sum(z1 * z2, dim=1) / temperature)
        negatives = torch.exp(sim_matrix).sum(dim=1)
        cl_loss = -torch.log(positives / negatives).mean()
        return cl_loss
  
    def forward(self, g):
        #第一层初始嵌入
        # invoke_m_emb = self.mashup_emb.weight 
        # invoke_a_emb = self.api_emb.weight
        mashup_emb = self.mashup_emb.weight                 # [n_mashup, emb_size]
        api_emb = self.api_emb.weight 
        x = torch.cat([mashup_emb, api_emb], dim=0)
        h_final = self.GCNEncoder(g, x)

        final_gnn_um = h_final[:self.n_mashup]
        final_gnn_ia = h_final[self.n_mashup:]

        # hypergraph----
        attr_reprs = []
        for key in self.attr_embs:
            emb = self.attr_embs[key].weight     # [n_attr, emb_size]
            h_conv = self.attr_hyper_convs[key]
            attr_out = h_conv(emb)               # [n_attr, emb_size]
            attr_reprs.append(attr_out)          #每一项是该属性类型下，所有属性值的最终嵌入矩阵

        # 融合多个属性超图表征，映射到API空间
        api_attr_embeds = []
        for key, attr_out in zip(self.attr_embs, attr_reprs):
            api2attr = self.api_attrs_map[key]    # dict {api_id: [attr_idx,...]}
            api_attr_mat = []
            for api_id in range(self.n_api):
                if api_id in api2attr and api2attr[api_id]:
                    embed = attr_out[api2attr[api_id], :].mean(dim=0)  #平均池化
                else:
                    # 如果该API没有该属性，则为零向量
                    embed = torch.zeros(self.emb_size, device=attr_out.device)
                api_attr_mat.append(embed)
            api_attr_mat = torch.stack(api_attr_mat, dim=0)  # [n_api, emb_size]
            api_attr_embeds.append(api_attr_mat)

        # 拼接不同属性下的API嵌入，再融合
        api_hyper_embed = torch.stack(api_attr_embeds, dim=0).sum(dim=0)   #直接相加！

        # # # 超图mask对比学习 
        all_cl_loss = []
        for key in self.attr_embs:
            cl_loss = self.hyperedge_contrastive_loss(
                self.attr_embs[key].weight,
                self.attr_hyper_convs[key],
                self.attr_hyper_convs[key].H
            )
            all_cl_loss.append(cl_loss)
        final_cl_loss = sum(all_cl_loss) / len(all_cl_loss)
        # # # 对比损失（使用图 vs 超图）
        a_loss = self.contrastive_a_loss(final_gnn_ia, api_hyper_embed)
        # # # 拼接图和超图信息作为最终嵌入输出
        # node_emd = torch.cat([final_um_lat, final_ia_lat], dim=0)
        api_final_embed = final_gnn_ia + api_hyper_embed 
        return torch.cat([final_gnn_um, api_final_embed], dim=0),  final_cl_loss+a_loss

def compute_loss(pos_score, neg_score,loss_contrast,h,n_mashup,data_args):
    scores = torch.cat([pos_score, neg_score])
    labels = torch.cat(
        [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])]
    )
    decay=data_args.l2
    # bpr
    criteria = nn.BCEWithLogitsLoss()
    bce_loss = criteria(scores, labels)

    mashup_emb=h[:n_mashup,:]
    api_emb=h[n_mashup:,:]
    # L2范数的平方和
    regularizer = (torch.norm(mashup_emb) ** 2
                    + torch.norm(api_emb) ** 2) / 2
    emb_loss = decay * regularizer / n_mashup

    # 加入正则项 鼓励 不同功能的
    return bce_loss+0.1*loss_contrast+emb_loss , bce_loss+emb_loss

