import pickle
import random

import dgl
import torch
import torch.nn as nn
import torch.autograd as autograd
from torch.autograd import Variable
import torch.nn.functional as F
import math
import numpy as np
import time
import pyscipopt as scip
from pyscipopt import SCIP_RESULT

# from beam_search import Beam`
from utils import cut_feature_generator, advanced_cut_feature_generator, Graph_feature_generator
# from utils_fix_isp_bug import cut_feature_generator
from logger import logger
import gzip

class CutSelectAgent(scip.Cutsel):
    def __init__(
        self,
        scip_model,
        pointer_net,
        value_net,
        sel_cuts_percent,
        device,
        decode_type,
        mean_std_var,
        mean_std_cons,
        mean_std_cut,
        policy_type
    ):
        super().__init__()
        self.scip_model = scip_model
        self.policy = pointer_net
        self.value = value_net
        self.sel_cuts_percent = sel_cuts_percent
        self.device = device
        self.decode_type = decode_type
        self.policy_type = policy_type

        self.data = {}
        # self.cuts_info ={}
        self.lp_info = {
            "lp_solution_value": [],
            "lp_solution_integer_var_value": []
        }
        self.mean_std_var = mean_std_var
        self.mean_std_cons = mean_std_cons
        self.mean_std_cut = mean_std_cut

    def _normalize(self, var_features, cons_features, cut_features):
        # print(f"debug log mean: {self.mean_std.mean}, std: {self.mean_std.std}")

        normalized_var_features = (var_features-self.mean_std_var.mean) / (self.mean_std_var.std + self.mean_std_var.epsilon)
        normalized_cons_features = (cons_features-self.mean_std_cons.mean) / (self.mean_std_cons.std + self.mean_std_cons.epsilon)
        normalized_cut_features = (cut_features-self.mean_std_cut.mean) / (self.mean_std_cut.std + self.mean_std_cut.epsilon)

        return (normalized_var_features, normalized_cons_features, normalized_cut_features)
    
    def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
        if self.policy_type == 'with_token':
            cuts_dict = self._cutselselect_with_token(cuts, forcedcuts, root, maxnselectedcuts)
        else:
            cuts_dict = self._cutselselect(cuts, forcedcuts, root, maxnselectedcuts)  

        return cuts_dict 
    
    def _cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
        '''first method called in each iteration in the main solving loop. '''
        # this method needs to be implemented by the user
        logger.log("cut selection policy without token!!!")
        logger.log(f"forcedcuts length: {len(forcedcuts)}")
        logger.log(f"len cuts: {len(cuts)}")
        num_cuts = len(cuts)
        # cur_lp_info = self._get_lp_info()
        # for k in cur_lp_info.keys():
        #     self.lp_info[k].append(cur_lp_info[k])
        if num_cuts <= 1:
            return {
                'cuts': cuts, # selected sorted cuts
                'nselectedcuts': 1, # num of selected cuts
                'result': SCIP_RESULT.SUCCESS
            }            
        sel_cuts_num = min(int(num_cuts * self.sel_cuts_percent), int(maxnselectedcuts))
        sel_cuts_num = max(sel_cuts_num, 2)
        st_before_input = time.time()
        cuts_features = advanced_cut_feature_generator(self.scip_model, cuts)
        et_feature_extractor = time.time()
        if self.mean_std is not None:
            # normalize cut features
            normalize_cut_features = self._normalize(cuts_features)
            input_cuts = torch.from_numpy(normalize_cut_features).to(self.device)
        else:
            input_cuts = torch.from_numpy(cuts_features).to(self.device)
        
        input_cuts = input_cuts.reshape(input_cuts.shape[0], 1, input_cuts.shape[1])
        st_end_input = time.time()
        # 只做选择动作的功能，不做计算梯度的功能
        with torch.no_grad():
            _, input_idxs =  self.policy(input_cuts.float(), sel_cuts_num, self.decode_type) # (list of tensor, list of tensor)
        st_end_inference = time.time()
        print(f"process input time: {st_end_input-st_before_input} s")
        print(f"input feature extractor time: {et_feature_extractor-st_before_input} s")
        print(f"input cpu data to gpu time: {st_end_input-et_feature_extractor} s")
        print(f"pointer net inference time: {st_end_inference - st_end_input} s")
        idxes = [input.cpu().detach().item() for input in input_idxs]
        assert len(set(idxes))==len(idxes) # 保证选择的idxes 没有重复的！
        all_idxes = list(range(num_cuts))
        not_sel_idxes = list(set(all_idxes).difference(idxes))
        sorted_cuts = [cuts[idx] for idx in idxes]
        not_sel_cuts = [cuts[n_idx] for n_idx in not_sel_idxes]
        sorted_cuts.extend(not_sel_cuts)
        # debug
        # sorted_cuts = cuts
        # 只log 第一次cut 处的state 和 action
        if not self.data:
            self.data = {
                "state": cuts_features,
                "action": idxes,
                "sel_cuts_num": sel_cuts_num,
            }
            # self.cuts_info = {
            #     "length_cuts": num_cuts,
            #     "length_forced_cuts": len(forcedcuts),
            #     "cut_features": cuts_features
            # }

        return {
            'cuts': sorted_cuts, # selected sorted cuts
            'nselectedcuts': sel_cuts_num, # num of selected cuts
            'result': SCIP_RESULT.SUCCESS
        }

    def _cutselselect_with_token(self, cuts, forcedcuts, root, maxnselectedcuts):
        '''first method called in each iteration in the main solving loop. '''
        # this method needs to be implemented by the user
        logger.log("cut selection policy with token!!!")
        logger.log(f"forcedcuts length: {len(forcedcuts)}")
        logger.log(f"len cuts: {len(cuts)}")
        num_cuts = len(cuts)
        # cur_lp_info = self._get_lp_info()
        # for k in cur_lp_info.keys():
        #     self.lp_info[k].append(cur_lp_info[k])
        if num_cuts <= 1:
            return {
                'cuts': cuts, # selected sorted cuts
                'nselectedcuts': 1, # num of selected cuts
                'result': SCIP_RESULT.SUCCESS
            }            
        max_sel_cuts_num = len(cuts) + 1 
        st_before_input = time.time()
        cuts_features = advanced_cut_feature_generator(self.scip_model, cuts)
        et_feature_extractor = time.time()
        if self.mean_std is not None:
            # normalize cut features
            normalize_cut_features = self._normalize(cuts_features)
            input_cuts = torch.from_numpy(normalize_cut_features).to(self.device)
        else:
            input_cuts = torch.from_numpy(cuts_features).to(self.device)
        
        input_cuts = input_cuts.reshape(input_cuts.shape[0], 1, input_cuts.shape[1])
        st_end_input = time.time()
        # 只做选择动作的功能，不做计算梯度的功能
        with torch.no_grad():
            _, input_idxs =  self.policy(input_cuts.float(), max_sel_cuts_num, self.decode_type) # (list of tensor, list of tensor)
        st_end_inference = time.time()
        print(f"process input time: {st_end_input-st_before_input} s")
        print(f"input feature extractor time: {et_feature_extractor-st_before_input} s")
        print(f"input cpu data to gpu time: {st_end_input-et_feature_extractor} s")
        print(f"pointer net inference time: {st_end_inference - st_end_input} s")

        idxes = [input.cpu().detach().item() for input in input_idxs]
        sel_cuts_num = len(idxes)
        if not self.data:
            self.data = {
                "state": cuts_features,
                "action": idxes,
                "sel_cuts_num": sel_cuts_num,
            }
        # select cuts 
        assert idxes[-1] == num_cuts
        true_idxes = idxes[:-1] # remove the last index which is end token
        assert len(set(true_idxes))==len(true_idxes) # 保证选择的idxes 没有重复的！
        all_idxes = list(range(num_cuts))
        not_sel_idxes = list(set(all_idxes).difference(true_idxes))
        sorted_cuts = [cuts[idx] for idx in true_idxes]
        not_sel_cuts = [cuts[n_idx] for n_idx in not_sel_idxes]
        sorted_cuts.extend(not_sel_cuts)

        return {
            'cuts': sorted_cuts, # selected sorted cuts
            'nselectedcuts': sel_cuts_num-1, # num of selected cuts
            'result': SCIP_RESULT.SUCCESS
        }

    def _get_lp_info(self):
        lp_info = {}
        lp_info['lp_solution_value'] = self.scip_model.getLPObjVal()
        cols = self.scip_model.getLPColsData()
        col_solution_value = [col.getPrimsol() for col in cols if col.isIntegral()]
        lp_info['lp_solution_integer_var_value'] = [val for val in col_solution_value if val != 0.]

        return lp_info

    def get_data(self):
        return self.data

    def get_lp_info(self):
        return self.lp_info

    # def get_cuts_info(self):
    #     return self.cuts_info
        
    def free_problem(self):
        self.scip_model.freeProb()

class HierarchyCutSelectAgent(CutSelectAgent):
    def __init__(
        self,
        scip_model,
        pointer_net,
        cutsel_percent_policy,
        value_net,
        sel_cuts_percent,
        device,
        decode_type,
        mean_std_var,
        mean_std_cons,
        mean_std_cut,
        policy_type
    ):
        CutSelectAgent.__init__(
            self,
            scip_model,
            pointer_net,
            value_net,
            sel_cuts_percent,
            device,
            decode_type,
            mean_std_var,
            mean_std_cons,
            mean_std_cut,
            policy_type
        )
        self.cutsel_percent_policy = cutsel_percent_policy
        self.high_level_data = {}

    def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
        '''first method called in each iteration in the main solving loop. '''
        # this method needs to be implemented by the user

        #cuts 候选的个平面
        #forecedcuts 强制留存的割平面，不允许被筛除
        #布尔值 表示当前选择策略是否在根节点执行
        #割平面的最大数量限制

        logger.log(f"forcedcuts length: {len(forcedcuts)}")
        logger.log(f"len cuts: {len(cuts)}")

        # # 验证是否受输入序列顺序影响
        # indexed_list = list(enumerate(cuts))
        # indexed_list = self.fisher_yates_shuffle(indexed_list, 5)
        #
        # # 获取随机打乱后的元素在打乱前的索引
        # indices_after_shuffle = [index for index, _ in indexed_list]
        # cuts = [_ for index, _ in indexed_list]

        num_cuts = len(cuts)

        # cur_lp_info = self._get_lp_info()
        # for k in cur_lp_info.keys():
        #     self.lp_info[k].append(cur_lp_info[k])
        if num_cuts <= 1:
            return {
                'cuts': cuts, # selected sorted cuts
                'nselectedcuts': 1, # num of selected cuts
                'result': SCIP_RESULT.SUCCESS
            }
        
        st_before_input = time.time()

        #####  原本获取特征的代码
        # compute states
        #获得割平面的特征
        # cuts_features = advanced_cut_feature_generator(self.scip_model, cuts)
        #####

        ##### 自定义的状态 包括：var con cut edge(between var&con var&cut con&cut) features
        # return (variable_features, constraint_features, cut_features, edge_features_var_con, edge_features_var_cut, edge_features_con_cut)
        # turple of dict

        variable_features, constraint_features, cut_features, edge_features_var_con, edge_features_var_cut, edge_features_con_cut = \
            Graph_feature_generator(self.scip_model, cuts)

        et_feature_extractor = time.time()

        # 下面每个 都是 2D nparray    shape(n_var/con/cut, num_feature)
        var_feats_val = variable_features['values']
        con_feats_val = constraint_features['values']
        cut_feats_val = cut_features['values']
        edge_feats_var_con = edge_features_var_con['values']
        edge_feats_var_cut = edge_features_var_cut['values']
        edge_feats_con_cut = edge_features_con_cut['values']
        # 下面几个也是2d ndarray      shape(2, num_edge)
        edge_idxs_var_con = edge_features_var_con['indices']
        edge_idxs_var_cut = edge_features_var_cut['indices']
        edge_idxs_con_cut = edge_features_con_cut['indices']

        n_var = np.array([var_feats_val.shape[0]])
        n_con = np.array([con_feats_val.shape[0]])
        n_cut = np.array([cut_feats_val.shape[0]])
        n_var = torch.from_numpy(n_var).to(self.device).int()
        n_con = torch.from_numpy(n_con).to(self.device).int()
        n_cut = torch.from_numpy(n_cut).to(self.device).int()

        new_cut_index = cut_features['new_cut_index']
        assert len(set(new_cut_index)) == len(new_cut_index)
        # print(new_cut_index)
        cuts = [cuts[i] for i in new_cut_index]
        # assert len(set(cuts)) == len(cuts)
        # debug存储上述的 列表
        state = [var_feats_val, con_feats_val, cut_feats_val, edge_feats_var_con, edge_feats_var_cut, edge_feats_con_cut,
                 edge_idxs_var_con, edge_idxs_var_cut, edge_idxs_con_cut]

        # normalize states
        ####### 2023-11-27 修改，鉴于数据需要输入到GCN，暂时先不在输入之前进行特征的 normalization
        if self.mean_std_var is not None:
            print("-----------------normalized-----------------------")
            # normalize cut features
            # 暂时保留normalization部分，处理指针网络的输入
            # normalize_cut_features = self._normalize(cuts_features)
            # input_cuts = torch.from_numpy(normalize_cut_features).to(self.device)
            # 无论normalization为何，都暂时不做处理
            var_features = state[0]
            cons_features = state[1]
            cut_features = state[2]


            normalize_features = self._normalize(var_features, cons_features, cut_features)

            normalize_state = state
            normalize_state[0] = normalize_features[0]
            normalize_state[1] = normalize_features[1]
            normalize_state[2] = normalize_features[2]

            state_tmp = []
            for i in range(len(normalize_state)):
                if i < 6:
                    state_tmp.append(torch.from_numpy(normalize_state[i]).to(self.device).float())
                else:
                    state_tmp.append(torch.from_numpy(normalize_state[i]).to(self.device).to(torch.int64))

            varfv, confv, cutfv, efvarcon, efvarcut, efconcut, eivarcon, eivarcut, eiconcut = state_tmp

            # 根据信息构建图
            G = dgl.heterograph(
                {
                    ("var", "be-contained-by-cons", "cons"): (eivarcon[1], eivarcon[0]),
                    ("cons", "cons-contain", "var"): (eivarcon[0], eivarcon[1]),
                    ("var", "be-contained-by-cut", "cut"): (eivarcut[1], eivarcut[0]),
                    ("cut", "cut-contain", "var"): (eivarcut[0], eivarcut[1]),
                    ("cons", "similar-to-cut", "cut"): (eiconcut[0], eiconcut[1]),
                    ("cut", "similar-to-cons", "cons"): (eiconcut[1], eiconcut[0]),
                }
            )
            # 字典中分别存储 不同节点和边的 id 从 1 开始
            # 将 G.edges[etype].data["id"] 按照边的id和数量设置为 1 1 1 1 .... 2 2 2 2 2 2 ...... 的形式
            node_dict = {}
            edge_dict = {}
            for ntype in G.ntypes:
                node_dict[ntype] = len(node_dict)
            for etype in G.etypes:
                edge_dict[etype] = len(edge_dict)
                G.edges[etype].data["id"] = (
                        torch.ones(G.num_edges(etype), dtype=torch.long).to(self.device) * edge_dict[etype]
                )
            # 将特征添加到节点上
            # 注意：特征未embedding
            for ntype in G.ntypes:
                if ntype == 'var':
                    G.nodes[ntype].data["inp"] = varfv
                elif ntype == 'cons':
                    G.nodes[ntype].data["inp"] = confv
                elif ntype == 'cut':
                    G.nodes[ntype].data["inp"] = cutfv



            G = G.to(self.device)

            # input_state = (varfv, confv, cutfv, efvarcon, efvarcut,
            #                efconcut, eivarcon, eivarcut, eiconcut, n_var, n_con, n_cut)
            pass
        else:
            # 2023-11-27 将所有特征 移动到 device,state: list of tensor
            #将一个 NumPy 数组 cuts_features 转换为 PyTorch 张量（tensor）并将其移动到指定的计算设备
            state_tmp = []
            for i in range(len(state)):
                if i < 6:
                    state_tmp.append(torch.from_numpy(state[i]).to(self.device).float())
                else:
                    state_tmp.append(torch.from_numpy(state[i]).to(self.device).to(torch.int64))
            varfv, confv, cutfv, efvarcon, efvarcut, efconcut, eivarcon, eivarcut, eiconcut = state_tmp

            # 根据信息构建图
            G = dgl.heterograph(
                {
                    ("var", "be-contained-by-cons", "cons"): (eivarcon[1], eivarcon[0]),
                    ("cons", "cons-contain", "var"): (eivarcon[0], eivarcon[1]),
                    ("var", "be-contained-by-cut", "cut"): (eivarcut[1], eivarcut[0]),
                    ("cut", "cut-contain", "var"): (eivarcut[0], eivarcut[1]),
                    ("cons", "similar-to-cut", "cut"): (eiconcut[0], eiconcut[1]),
                    ("cut", "similar-to-cons", "cons"): (eiconcut[1], eiconcut[0]),
                }
            )
            # 字典中分别存储 不同节点和边的 id 从 1 开始
            # 将 G.edges[etype].data["id"] 按照边的id和数量设置为 1 1 1 1 .... 2 2 2 2 2 2 ...... 的形式
            node_dict = {}
            edge_dict = {}
            for ntype in G.ntypes:
                node_dict[ntype] = len(node_dict)
            # edge_dict = {'cons-contain': 0, 'similar-to-cut': 1, 'cut-contain': 2, 'similar-to-cons': 3,
            #              'be-contained-by-cons': 4, 'be-contained-by-cut': 5}

            for etype in G.etypes:
                edge_dict[etype] = len(edge_dict)
                G.edges[etype].data["id"] = (
                    torch.ones(G.num_edges(etype), dtype=torch.long).to(self.device) * edge_dict[etype]
                )
            # 将特征添加到节点上
            # 注意：特征未embedding
            for ntype in G.ntypes:
                if ntype == 'var':
                    G.nodes[ntype].data["inp"] = varfv
                elif ntype == 'cons':
                    G.nodes[ntype].data["inp"] = confv
                elif ntype == 'cut':
                    G.nodes[ntype].data["inp"] = cutfv

            G = G.to(self.device)


            # # tensor 的 turple
            # input_state = (varfv, confv, cutfv, efvarcon, efvarcut,
            #                efconcut, eivarcon, eivarcut, eiconcut, n_var, n_con, n_cut)


            # input_cuts = torch.from_numpy(cuts_features).to(self.device)
        # 具体地说，它将一个形状为 (cuts_size, features) 的二维张量（tensor）转换为一个形状为 (cuts, 1, features) 的三维张量
        # 这样，每个原始的割平面特征向量都被包装在一个额外的维度中
        # input_cuts = input_cuts.reshape(input_cuts.shape[0], 1, input_cuts.shape[1])
        #######

        st_end_input = time.time()

        # compute sel cuts percent
        with torch.no_grad():
            if self.decode_type == 'greedy':
                deterministic = True
            else:
                deterministic = False
            ###### 2023-11-27 修改，修改神经网络输入，希望数据首先通过GCN
            # state : list of tensor
            # ####debug
            # for _ in range(len(input_state)):
            #     print(input_state[_].shape)

            # raw_sel_cuts_percent = self.cutsel_percent_policy.action(input_state, deterministic=deterministic)
            # raw_sel_cuts_percent = self.cutsel_percent_policy.action(input_cuts.float(), deterministic=deterministic)
            raw_sel_cuts_percent = self.cutsel_percent_policy.action(G, deterministic=deterministic)
        st_end_highlevel_policy_inference = time.time()

        sel_cuts_percent = raw_sel_cuts_percent.item() * 0.5 + 0.5
        sel_cuts_num = min(int(num_cuts * sel_cuts_percent), int(maxnselectedcuts))
        sel_cuts_num = max(sel_cuts_num, 2)

        # 只做选择动作的功能，不做计算梯度的功能
        with torch.no_grad():
            # _, input_idxs =  self.policy(input_cuts.float(), sel_cuts_num, self.decode_type) # (list of tensor, list of tensor)
            # _, input_idxs =  self.policy(input_state, sel_cuts_num, self.decode_type)
            _, input_idxs = self.policy(G, sel_cuts_num, self.decode_type)
        st_end_pointer_net_inference = time.time()

        print(f"process input time: {st_end_input-st_before_input} s")
        print(f"input feature extractor time: {et_feature_extractor-st_before_input} s")
        print(f"input cpu data to gpu time: {st_end_input-et_feature_extractor} s")
        print(f"high level policy time: {st_end_highlevel_policy_inference-st_end_input} s")
        print(f"pointer net inference time: {st_end_pointer_net_inference - st_end_highlevel_policy_inference} s")

        idxes = [input.cpu().detach().item() for input in input_idxs]
        # print(idxes)

        # tmp = [new_cut_index[i] for i in idxes]
        # print([indices_after_shuffle[i] for i in tmp])

        assert len(set(idxes))==len(idxes) # 保证选择的idxes 没有重复的！
        all_idxes = list(range(num_cuts))
        not_sel_idxes = list(set(all_idxes).difference(idxes))
        sorted_cuts = [cuts[idx] for idx in idxes]
        not_sel_cuts = [cuts[n_idx] for n_idx in not_sel_idxes]
        sorted_cuts.extend(not_sel_cuts)
        # debug
        # sorted_cuts = cuts
        # 只log 第一次cut 处的state 和 action
        if not self.data:
            self.data = {
                "state": state,
                #"state": cuts_features,
                # "state": G,
                "action": idxes,
                "sel_cuts_num": sel_cuts_num,
            }
        if not self.high_level_data:
            self.high_level_data = {
                # "state": cuts_features,
                # list of array
                "state": state,
                # "state": G,
                "action": raw_sel_cuts_percent.item()
            }

        return {
            'cuts': sorted_cuts, # selected sorted cuts
            'nselectedcuts': sel_cuts_num, # num of selected cuts
            'result': SCIP_RESULT.SUCCESS
        }

    def get_high_level_data(self):
        return self.high_level_data

    def fisher_yates_shuffle(self, lst, seed):
        import time
        random_seed = int(seed)  # 使用当前时间作为种子
        n = len(lst)
        for i in range(n - 1, 0, -1):
            j = random_seed % (i + 1)  # 生成一个随机索引
            lst[i], lst[j] = lst[j], lst[i]  # 交换元素
            random_seed *= 2  # 更新种子
        return lst

