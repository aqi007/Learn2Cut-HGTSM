import torch
import torch.nn as nn
import torch.autograd as autograd
from torch.autograd import Variable
import torch.nn.functional as F
import math
import numpy as np

from pointer_net import Encoder
from pointer_net import Attention
from gcn import GCNPolicy

from pyHGT.hgt_model import *

class CriticNetwork(nn.Module):
    """Useful as a baseline in REINFORCE updates"""
    def __init__(self,
            embedding_dim,
            hidden_dim,
            n_process_block_iters,
            tanh_exploration,
            use_tanh,
            use_cuda,
            # 构造hgt所需的字典
            node_dict,
            edge_dict
            ):
        super(CriticNetwork, self).__init__()

        # 超参
        self.node_dict = node_dict
        self.egde_dict = edge_dict
        self.hgt_out_dim = 128
        self.hidden_dim = hidden_dim
        self.n_process_block_iters = n_process_block_iters
        self.device = torch.device("cuda:0")
        # self.gcn = GCNPolicy()

        self.hgt = HGT(
            # 实际上，网络中没用上参数G，传入None
            None,
            node_dict=node_dict,
            edge_dict=edge_dict,
            # inp与之前不同，后续在网络中固定
            n_inp=0,
            n_hid=hidden_dim,
            n_out=self.hgt_out_dim,
            n_layers=2,
            n_heads=4,
            use_norm=True,
        )

        # self.grade = nn.Sequential(
        #     nn.Linear(self.hgt_out_dim, 1),
        #     nn.ReLU()
        # )
        # self.encoder = Encoder(
        #         embedding_dim,
        #         hidden_dim,
        #         use_cuda)
        #
        self.process_block = Attention(hidden_dim,
                use_tanh=use_tanh, C=tanh_exploration, use_cuda=use_cuda)

        self.sm = nn.Softmax()

        self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
        )

    def forward(self, inputs):
        """
            Args:
                inputs: [embedding_dim x batch_size x sourceL] of embedded inputs
        """

        hgt_output = self.hgt(inputs, "cut")

        process_block_state = torch.matmul(torch.ones(hgt_output.shape[0]).to(self.device) / hgt_output.shape[0],
                                           hgt_output)
        process_block_state = process_block_state.unsqueeze(0)

        enc_outputs = hgt_output.reshape(hgt_output.shape[0], 1, hgt_output.shape[1])
        # # grab the hidden state and process it via the process block
        for i in range(self.n_process_block_iters):
            ref, logits = self.process_block(process_block_state, enc_outputs)
            process_block_state = torch.bmm(ref, self.sm(logits).unsqueeze(2)).squeeze(2)
        # # produce the final scalar output
        out = self.decoder(process_block_state)
        return out