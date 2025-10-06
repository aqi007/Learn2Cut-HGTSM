import torch
import torch.nn as nn
from global_variable import VAR_FEATURE_NUM, CON_FEATURE_NUM, CUT_FEATURE_NUM


# 应该维护全局列表用来存储变量、约束以及割平面特征名字
# 还应该维护全局变量来存储变量、约束以及割平面特征种类数量


# 将输入数据转换为三分图
# 假设存在一维列表，其中每个元素为字典类型
#其中。字典类型具体如下：
# {
#     'var_feature': var_feature,                               二维张量 变量数×特征数17
#     'con_feature': con_feature,                               二维张量 约束数×特征数21
#     'cut_feature': cut_feature,                               二维张量 割平面数×特征数21
#     'edge_indices_var_con': edge_indices_var_con,             2D tensor 2 × num of edges between var&con
#     'edge_feature_var_con': edge_feature_var_con,
#     'edge_indices_var_cut': edge_indices_var_cut,             2D tensor 2 × num of edges between var&cut
#     'edge_feature_var_cut': edge_feature_var_cut,
#     'edge_indices_con_cut': edge_indices_con_cut,             2D tensor 2 × num of edges between con&cut
#     'edge_feature_con_cut': edge_feature_con_cut,
# }

class GraphConvolution(nn.Module):

    def __init__(self, left_feature_num, edge_feature_num, right_feature_num, emb_size, right_to_left):
        super(GraphConvolution, self).__init__()

        self.emb_size = emb_size
        self.right_to_left = right_to_left

        self.feature_module_left = nn.Sequential(
            nn.Linear(self.emb_size, self.emb_size, bias=True)
        )
        self.feature_module_edge = nn.Sequential(
            nn.Linear(edge_feature_num, self.emb_size)
        )
        self.feature_module_right = nn.Sequential(
            nn.Linear(self.emb_size, self.emb_size)
        )

        self.feature_module_final = nn.Sequential(
            nn.ReLU(),
            # batch normolized
            nn.BatchNorm1d(self.emb_size),
            nn.Linear(emb_size, emb_size, bias=True)
        )

        self.post_conv_module = nn.Sequential(
            # batch normolized
            nn.BatchNorm1d(self.emb_size)
        )

        self.output_module = nn.Sequential(
            nn.Linear(emb_size + (left_feature_num if right_to_left else right_feature_num), emb_size, bias=True),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size, bias=True)
        )

    def forward(self, inputs):

        left_features, edge_indices, edge_features, right_features, scatter_out_size = inputs
        if self.right_to_left:
            scatter_dim = 1
            prev_features = left_features
        else:
            scatter_dim = 0
            prev_features = right_features

        joint_features = self.feature_module_final(

            self.feature_module_left(left_features)[edge_indices[1], :]
            +
            self.feature_module_edge(edge_features)
            +
            self.feature_module_right(right_features)[edge_indices[0], :]

        )
        ###########################临时
        conv_output = torch.zeros(int(scatter_out_size), self.emb_size, dtype=joint_features.dtype).to('cuda:0')
        ###########################
        conv_output.scatter_add_(
            dim=0,
            src=joint_features,
            index=edge_indices[scatter_dim].unsqueeze(1).expand(-1, self.emb_size),
        )


        conv_output = self.post_conv_module(conv_output)

        output = self.output_module(torch.cat((
            conv_output,
            prev_features,
        ), dim=1))

        return output

class GCNPolicy(nn.Module):
    def __init__(self):
        super(GCNPolicy, self).__init__()
        self.emb_size = 32
        self.var_nfeats = VAR_FEATURE_NUM
        self.con_nfeats = CON_FEATURE_NUM
        self.cut_nfeats = CUT_FEATURE_NUM
        self.edge_nfeats = 1

        self.activation = nn.ReLU()

        self.var_embedding = nn.Sequential(
            # batch normolized
            nn.BatchNorm1d(self.var_nfeats),
            nn.Linear(self.var_nfeats, self.emb_size, bias=True),
            nn.ReLU(),
            nn.Linear(self.emb_size, self.emb_size, bias=True),
            nn.ReLU(),
        )
        self.con_embedding = nn.Sequential(
            # batch normolized
            nn.BatchNorm1d(self.con_nfeats),
            nn.Linear(self.con_nfeats, self.emb_size, bias=True),
            nn.ReLU(),
            nn.Linear(self.emb_size, self.emb_size, bias=True),
            nn.ReLU(),
        )
        self.cut_embedding = nn.Sequential(
            # batch normolized
            nn.BatchNorm1d(self.cut_nfeats),
            nn.Linear(self.cut_nfeats, self.emb_size, bias=True),
            nn.ReLU(),
            nn.Linear(self.emb_size, self.emb_size, bias=True),
            nn.ReLU(),
        )
        self.edge_embedding = nn.Sequential(
            # batch normolized
            nn.BatchNorm1d(1),
        )

        self.conv_var_to_con = GraphConvolution(self.emb_size, self.edge_nfeats, self.emb_size, self.emb_size, right_to_left=False)
        self.conv_con_to_var = GraphConvolution(self.emb_size, self.edge_nfeats, self.emb_size, self.emb_size, right_to_left=True)
        self.conv_var_to_cut = GraphConvolution(self.emb_size, self.edge_nfeats, self.emb_size, self.emb_size, right_to_left=False)
        self.conv_cut_to_var = GraphConvolution(self.emb_size, self.edge_nfeats, self.emb_size, self.emb_size, right_to_left=True)
        self.conv_con_to_cut = GraphConvolution(self.emb_size, self.edge_nfeats, self.emb_size, self.emb_size, right_to_left=True)
        self.conv_cut_to_con = GraphConvolution(self.emb_size, self.edge_nfeats, self.emb_size, self.emb_size, right_to_left=False)

        self.output_module = nn.Sequential(
            nn.Linear(self.emb_size, self.emb_size),
            nn.ReLU(),
        )

    def forward(self, inputs):
        var_features, con_features, cut_features, edge_features_var_con, edge_features_var_cut, edge_features_con_cut, \
            edge_indices_var_con, edge_indices_var_cut, edge_indices_con_cut, n_var_per_sample, n_con_per_sample, n_cut_per_sample = inputs
        edge_features_var_con = edge_features_var_con.reshape(-1, 1)
        edge_features_var_cut = edge_features_var_cut.reshape(-1, 1)
        edge_features_con_cut = edge_features_con_cut.reshape(-1, 1)

        n_var_total = torch.sum(n_var_per_sample)
        n_con_total = torch.sum(n_con_per_sample)
        n_cut_total = torch.sum(n_cut_per_sample)

        # embedding shape(n,64)
        var_features = self.var_embedding(var_features)
        con_features = self.con_embedding(con_features)
        cut_features = self.cut_embedding(cut_features)
        # embedding shape(n,1)
        edge_features_var_con = self.edge_embedding(edge_features_var_con)
        edge_features_var_cut = self.edge_embedding(edge_features_var_cut)
        edge_features_con_cut = self.edge_embedding(edge_features_con_cut)


        # graph convolution
        con_features = self.conv_var_to_con((var_features, edge_indices_var_con, edge_features_var_con, con_features, n_con_total))
        con_features = self.activation(con_features)
        var_features = self.conv_con_to_var((var_features, edge_indices_var_con, edge_features_var_con, con_features, n_var_total))
        var_features = self.activation(var_features)
        var_features = self.conv_cut_to_var((var_features, edge_indices_var_cut, edge_features_var_cut, cut_features, n_var_total))
        var_features = self.activation(var_features)
        cut_features = self.conv_var_to_cut((var_features, edge_indices_var_cut, edge_features_var_cut, cut_features, n_cut_total))
        cut_features = self.activation(cut_features)
        con_features = self.conv_cut_to_con((cut_features, edge_indices_con_cut, edge_features_con_cut, con_features, n_con_total))
        con_features = self.activation(con_features)
        cut_features = self.conv_con_to_cut((cut_features, edge_indices_con_cut, edge_features_con_cut, con_features, n_cut_total))
        cut_features = self.activation(cut_features)

        # output
        output = self.output_module(cut_features)

        # output shape(n_cut, emb_size=64)
        return output
