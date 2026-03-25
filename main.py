import sys
sys.argv = ['run.py']

import itertools
import torch
import torch.nn as nn
import pandas as pd
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_softmax, scatter_sum
from torch.nn.parameter import Parameter
import numpy as np
from time import time
from prettytable import PrettyTable
import logging
from utils.parser import parse_args
# from utils.preprocess import *
import dgl
import dgl.data
import json
from torch.nn.utils.rnn import pad_sequence
from model import *


import random
seed = 2020
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


global args
args = parse_args()
device = torch.device("cuda:"+str(args.gpu_id)) if args.cuda else torch.device("cpu")


# 数据读入
from dgl.data.utils import load_graphs
glist,_ = load_graphs("./data/PWA/graph.bin") 
# bi_glist,_ = load_graphs("./data/PWA/bi_graph.bin") 
train_g,train_pos_g,train_neg_g,test_pos_g,test_neg_g = glist[:5]

H_all = torch.load('./data/PWA/hypergraph_all.pt')
api2allattrs = torch.load('./data/PWA/api2allattrs.pt')

attr_dims = {k: v.shape[0] for k, v in H_all.items()}
H_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in H_all.items()}


u, v = train_g.edges()
u = u.tolist()
v = v.tolist()
num_mashup=max(u)+1
num_api=max(v)-num_mashup+1
num_nodes=num_mashup+num_api


n_params={
"n_mashup":num_mashup,
"n_nodes":num_nodes,
"n_api":num_api,
}


#n-H 超边的数量
model = Recommender(n_params, attr_dims, H_dict,api_attrs_map)# .to(device)
# pred = MLPPredictor(256)
pred = MLPPredictor(int(64))

optimizer = torch.optim.Adam(
    itertools.chain(model.parameters(), pred.parameters()), lr=args.lr
)


# ----------- training -------------------------------- #
for e in range(100):
    # forward
    h,loss_contrast= model(train_g)
    
    # 使用lightGCN
    pos_score = pred(train_pos_g, h)
    neg_score = pred(train_neg_g, h)
    loss,bcr_loss= compute_loss(pos_score, neg_score,loss_contrast,h,n_params['n_mashup'],args)

    # backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if e % 5 == 0:
        print("In epoch {}, loss: {}".format(e, loss))

# ----------- check results ------------------------ #
from sklearn.metrics import roc_auc_score

with torch.no_grad():
    pos_score = pred(test_pos_g, h)
    neg_score = pred(test_neg_g, h) 
    score=pred(all_test_graph,h)

    hit,NDCG ,F1,AUC= evaluation_metrics(all_test_graph,test_pos_g,score,n_params,pos_score,neg_score,top_k=30)
    print("train loss is {}, val hit@k is {}, val ndcg is {}, val f1 is {}, val auc is {}".format(bcr_loss, hit, NDCG, F1, AUC))