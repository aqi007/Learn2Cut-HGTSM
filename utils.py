import math 
import time

import numpy as np
import random 
import torch
import os
import gtimer as gt 
import datetime
import dateutil.tz

from os.path import join
import os.path as osp
from collections import OrderedDict
from numbers import Number

from logger import logger
from global_const import *
import scipy.sparse as sp
from scipy.sparse.linalg import norm

# 表示当前工作目录的父目录路径
_project_dir = join(os.getcwd(), os.pardir)
# 表示位于 _project_dir 目录下的 'data' 子目录的路径
_LOCAL_LOG_DIR = join(_project_dir, 'data_l2o')

################
# cut feature constructor utils
def _get_integral_support(cut, model):
    nonz_coeff_cut = cut.getNNonz()
    # cols = cut.getCols()
    # cols_cur_lp = [col for col in cols if col.getLPPos() != -1]
    # nonz_coeff_integer = sum([1 for col in cols_cur_lp if col.isIntegral()])
    nonz_coeff_integer = model.getRowNumIntCols(cut)
    
    return float(nonz_coeff_integer / (nonz_coeff_cut + 1e-3))

def _get_cut_coeff_stats(cut):
    coeffs = cut.getVals()
    
    return np.mean(coeffs), np.max(coeffs), np.min(coeffs), np.std(coeffs)

def _get_obj_coeff_stats(scip_cutsel_env):
    vars = scip_cutsel_env.getVars()
    obj_coeffs = [var.getObj() for var in vars]
    
    return np.mean(obj_coeffs), np.max(obj_coeffs), np.min(obj_coeffs), np.std(obj_coeffs)

def compute_normalized_violation_scores(cut):
    lhs = cut.getLhs()
    rhs = cut.getRhs()
    cons = cut.getConstant()
    coeffs = cut.getVals()
    cols = cut.getCols()
    col_solution_value = [col.getPrimsol() for col in cols]
    lp_cut_value = np.dot(coeffs, col_solution_value) + cons
    if lp_cut_value < lhs:
        violation = (lhs - lp_cut_value) / abs(lhs+1e-1+1e-2)
        # violation = (lhs - lp_cut_value)
    elif lp_cut_value > rhs:
        violation = (lp_cut_value - rhs) / abs(rhs+1e-1+1e-2)
        # violation = (lp_cut_value - rhs)
    else:
        violation = 0.

    violation = max(0, violation)
    return violation

def advanced_cut_feature_generator(scip_cutsel_env, cuts):
    # add normalized violation feature
    #创建 割平面数量×特征 的数组，每行表示一个割平面
    cut_features = np.zeros((len(cuts), AdvancedCutFeatureNum))
    #得到所有变量系数的均值、最大值、最小值、标准差
    mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj = _get_obj_coeff_stats(scip_cutsel_env)

    for i, cut in enumerate(cuts):
        ##################################################################################################################
        #原文章使用的状态的13种特征，分别为：
        # cut coefficients           4           均值、最大、最小、标准差
        # objective coessicients     4           均值、最大、最小、标准差
        # parallelism                1           目标函数系数以及割平面系数之间的平行系数
        # efficacy                   1           割超平面到当前 LP 解的欧氏距离
        # support                    1           割平面的非零系数的比例
        # integral support           1           非零系数相对于割平面的整数变量的比例
        # normalized violation       1

        #获得每个割平面（约束）目标函数平行系数， 目标函数平行系数告诉您约束中的每个变量对目标函数的贡献程度
        obj_parall = scip_cutsel_env.getRowObjParallelism(cut)
        #获得每个割平面的效果，表示对于改善整数规划问题的解的贡献程度
        eff = scip_cutsel_env.getCutEfficacy(cut)
        # directed_cut_off_distance = scip_cutsel_env.getCutLPSolCutoffDistance(cut, best_primal_sol)
        # nonz_coeff_cut = cut.getNLPNonz()

        nonz_coeff_cut = cut.getNNonz()
        num_vars = scip_cutsel_env.getNVars()
        support = float(nonz_coeff_cut / (num_vars + 1e-3))
        # st_int_support = time.time()
        integral_support = _get_integral_support(cut, scip_cutsel_env)
        # time test debug
        # st_nv_end_int_support = time.time()
        normalized_violation = compute_normalized_violation_scores(cut)
        # et_nv = time.time()
        
        mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut = _get_cut_coeff_stats(cut) # 统计量包不包括0 系数呢？
        # et_cut_coeff = time.time()
        # mean_obj_coeff = time.time()
        # print(f"steps: {i}, time_int_support: {st_nv_end_int_support-st_int_support}")
        # print(f"steps: {i}, time_nv: {et_nv-st_nv_end_int_support}")
        # print(f"steps: {i}, time cut coeff: {et_cut_coeff - et_nv}")
        # print(f"steps: {i}, time obj coeff: {mean_obj_coeff - et_cut_coeff}")
        ##################################################################################################################
        cut_feature = [
            #parallelism
            obj_parall,
            #effcacy
            eff,
            #support
            support,
            #integral support
            integral_support,
            #normalized violation
            normalized_violation,
            #
            mean_coeff_cut,
            max_coeff_cut,
            min_coeff_cut,
            std_coeff_cut,
            #
            mean_coeff_obj,
            max_coeff_obj,
            min_coeff_obj,
            std_coeff_obj
        ]
        cut_features[i,:] = np.array(cut_feature)    
    return cut_features
def Graph_feature_generator(scip_cutsel_env, cuts):

    state_var_con = scip_cutsel_env.getVarConState()

    # 目标函数系数的L2范数
    obj_norm = np.linalg.norm(state_var_con['col']['coefs'])
    obj_norm = 1 if obj_norm <= 0 else obj_norm

    row_norms = state_var_con['row']['norms']
    row_norms[row_norms == 0] = 1

    # column features
    n_cols = len(state_var_con['col']['types'])

    col_feats = {}

    # 共11种特征，其中type与status为 one-hot ，每个4维，因此特征总维度为17

    # 将对应的type列设为1
    col_feats['type'] = np.zeros((n_cols, 4))  # BINARY INTEGER IMPLINT CONTINUOUS
    col_feats['type'][np.arange(n_cols), state_var_con['col']['types']] = 1
    # coef normalized
    col_feats['coef_normalized'] = state_var_con['col']['coefs'].reshape(-1, 1) / obj_norm
    # 每个col如果有上下界就设为1
    col_feats['has_lb'] = ~np.isnan(state_var_con['col']['lbs']).reshape(-1, 1)
    col_feats['has_ub'] = ~np.isnan(state_var_con['col']['ubs']).reshape(-1, 1)
    # 每个col的解如果在上下界就设为1
    col_feats['sol_is_at_lb'] = state_var_con['col']['sol_is_at_lb'].reshape(-1, 1)
    col_feats['sol_is_at_ub'] = state_var_con['col']['sol_is_at_ub'].reshape(-1, 1)
    # 每个col解的小数部分
    col_feats['sol_frac'] = state_var_con['col']['solfracs'].reshape(-1, 1)
    # 连续型的col不需要小数部分，设为0
    col_feats['sol_frac'][state_var_con['col']['types'] == 3] = 0  # continuous have no fractionality
    # 将对应的col状态设为1
    col_feats['basis_status'] = np.zeros((n_cols, 4))  # LOWER BASIC UPPER ZERO
    col_feats['basis_status'][np.arange(n_cols), state_var_con['col']['basestats']] = 1
    # redcosts normalized
    col_feats['reduced_cost'] = state_var_con['col']['redcosts'].reshape(-1, 1) / obj_norm
    # age normalized
    col_feats['age'] = state_var_con['col']['ages'].reshape(-1, 1) / (state_var_con['stats']['nlps'] + 5)
    # 每个col的解
    col_feats['sol_val'] = state_var_con['col']['solvals'].reshape(-1, 1)
    # 构建var features name 数组
    col_feat_names = [[k, ] if v.shape[1] == 1 else [f'{k}_{i}' for i in range(v.shape[1])] for k, v in
                      col_feats.items()]
    col_feat_names = [n for names in col_feat_names for n in names]
    # 构建var features values 数组
    col_feat_vals = np.concatenate(list(col_feats.values()), axis=-1)

    variable_features = {
        'names': col_feat_names,
        'values': col_feat_vals, }

    # row features
    # 按照Paulus2022原文内容，con与cut均有22种特征，但后7种以及type特征可能对cut更有效，因此con中不再提取，
    # 因此，cut和con特征选取并不一致，is_cut特征似乎也并不需要。因此，删减后的特征共有13种，其中basestat为one-hot，为4维
    # 因此，row features 特征共有16维
    row_feats = {}
    # row features 的构建中，Gasse2019 将有左界的con特征取负放在特征矩阵上方，有右界的放在下方
    # 分别获取有左界和右界的con索引
    has_lhs_con = np.nonzero(~np.isnan(state_var_con['row']['lhss']))[0]
    has_rhs_con = np.nonzero(~np.isnan(state_var_con['row']['rhss']))[0]
    # bias normalized
    row_feats['bias'] = np.concatenate((
        -(state_var_con['row']['lhss'] / row_norms)[has_lhs_con],
        +(state_var_con['row']['rhss'] / row_norms)[has_rhs_con])).reshape(-1, 1)
    # is_at_lhs
    row_feats['is_at_lhs'] = np.concatenate((
        state_var_con['row']['is_at_lhs'][has_lhs_con],
        state_var_con['row']['is_at_lhs'][has_rhs_con])).reshape(-1, 1)
    # is_at_rhs
    row_feats['is_at_rhs'] = np.concatenate((
        state_var_con['row']['is_at_rhs'][has_lhs_con],
        state_var_con['row']['is_at_rhs'][has_rhs_con])).reshape(-1, 1)
    # age normalized
    row_feats['age'] = np.concatenate((
        state_var_con['row']['ages'][has_lhs_con],
        state_var_con['row']['ages'][has_rhs_con])).reshape(-1, 1) / (state_var_con['stats']['nlps'] + 5)
    # dualsol normalized
    tmp = state_var_con['row']['dualsols'] / (row_norms * obj_norm)
    row_feats['dualsol_val_normalized'] = np.concatenate((
        -tmp[has_lhs_con],
        +tmp[has_rhs_con])).reshape(-1, 1)
    # is_removable
    row_feats['is_removable'] = np.concatenate((
        state_var_con['row']['is_removable'][has_lhs_con],
        state_var_con['row']['is_removable'][has_rhs_con])).reshape(-1, 1)
    # is_in_lp
    row_feats['is_in_lp'] = np.concatenate((
        state_var_con['row']['is_in_lp'][has_lhs_con],
        state_var_con['row']['is_in_lp'][has_rhs_con])).reshape(-1, 1)
    # is_integral
    row_feats['is_integral'] = np.concatenate((
        state_var_con['row']['is_integral'][has_lhs_con],
        state_var_con['row']['is_integral'][has_rhs_con])).reshape(-1, 1)
    # rank
    row_feats['rank'] = np.concatenate((
        state_var_con['row']['ranks'][has_lhs_con],
        state_var_con['row']['ranks'][has_rhs_con])).reshape(-1, 1)
    # basestat
    row_feats['basis_status'] = np.zeros(((len(has_lhs_con) + len(has_rhs_con)), 4))  # LOWER BASIC UPPER ZERO
    row_feats['basis_status'][np.arange(len(has_lhs_con)), state_var_con['row']['basestats'][has_lhs_con]] = 1
    row_feats['basis_status'][np.arange(len(has_lhs_con), len(has_lhs_con) + len(has_rhs_con)), state_var_con['row']['basestats'][has_rhs_con]] = 1
    # norm_nnzrs
    row_feats['norm_nnzrs'] = np.concatenate((
        (state_var_con['row']['nnzrs'] / n_cols)[has_lhs_con],
        (state_var_con['row']['nnzrs'] / n_cols)[has_rhs_con])).reshape(-1, 1)
    # norm_intcols
    row_feats['norm_intcols'] = np.concatenate((
        (state_var_con['row']['intcols'] / n_cols)[has_lhs_con],
        (state_var_con['row']['intcols'] / n_cols)[has_rhs_con])).reshape(-1, 1)
    # norm_nlp_cration
    row_feats['norm_nlp_creation'] = np.concatenate((
        (state_var_con['row']['nlp_creation'] / (state_var_con['stats']['nlps'] + 5))[has_lhs_con],
        (state_var_con['row']['nlp_creation'] / (state_var_con['stats']['nlps'] + 5))[has_rhs_con])).reshape(-1, 1)

    row_feat_names = [[k, ] if v.shape[1] == 1 else [f'{k}_{i}' for i in range(v.shape[1])] for k, v in
                      row_feats.items()]
    row_feat_names = [n for names in row_feat_names for n in names]
    row_feat_vals = np.concatenate(list(row_feats.values()), axis=-1)

    constraint_features = {
        'names': row_feat_names,
        'values': row_feat_vals, }

    # edge features between var and con
    # 特征维度为1维，值为var在con中的系数
    coef_matrix_var_con = sp.csr_matrix(
        (state_var_con['nzrcoef_var_con']['vals'] / row_norms[state_var_con['nzrcoef_var_con']['rowidxs']],
        (state_var_con['nzrcoef_var_con']['rowidxs'], state_var_con['nzrcoef_var_con']['colidxs'])),
        shape=(len(state_var_con['row']['nnzrs']), len(state_var_con['col']['types'])))
    coef_matrix_var_con = sp.vstack((
        -coef_matrix_var_con[has_lhs_con, :],
        coef_matrix_var_con[has_rhs_con, :])).tocoo(copy=False)

    con_idxs_var, var_idxs_con = coef_matrix_var_con.row, coef_matrix_var_con.col
    edge_var_con_feats = {}

    edge_var_con_feats['coef_normalized'] = coef_matrix_var_con.data.reshape(-1, 1)
    edge_feat_names_var_con = [[k, ] if v.shape[1] == 1 else [f'{k}_{i}' for i in range(v.shape[1])] for k, v in
                       edge_var_con_feats.items()]
    edge_feat_names_var_con = [n for names in edge_feat_names_var_con for n in names]
    edge_feat_indices_var_con = np.vstack([con_idxs_var, var_idxs_con])
    edge_feat_vals_var_con = np.concatenate(list(edge_var_con_feats.values()), axis=-1)

    edge_features_var_con = {
        'name': edge_feat_names_var_con,
        'indices': edge_feat_indices_var_con,
        'values': edge_feat_vals_var_con,
    }

    # edge features between var and cut
    # 特征维度为1维，值为var在cut中的系数
    coef_cutidxs_var_cut = np.empty(0, dtype=np.int32)
    coef_colidxs_var_cut = np.empty(0, dtype=np.int32)
    coef_vals_var_cut = np.empty(0, dtype=np.float32)
    cut_norms = np.empty(0, dtype=np.float32)
    cut_nnzrss = np.empty(0, dtype=np.int32)
    rhss_cut = np.empty(0, dtype=np.float32)
    lhss_cut = np.empty(0, dtype=np.float32)

    for i, cut in enumerate(cuts):

        # 调用自定义的方法，获取cut与var之间的参数信息
        coef_var_cut = scip_cutsel_env.getVarCutCoef(cut)
        nzrcoef_var_cut = coef_var_cut['nzrcoef_var_cut']

        # 获取每个cut中拥有非零参数的var的数量
        cut_nnzrs = coef_var_cut['stats']['cut_nnzrs']

        cut_nnzrss = np.concatenate((cut_nnzrss, cut_nnzrs))

        # 创建cut的索引数组
        coef_cutidxs_var_cut_single = np.full(cut_nnzrs[0], i, dtype=np.int32)
        # 获取var的索引数组
        coef_colidxs_var_cut_single = nzrcoef_var_cut['coef_colidxs_var_cut']


        # 获取 系数 数组
        coef_vals_var_cut_single = nzrcoef_var_cut['coef_vals_var_cut']

        coef_cutidxs_var_cut = np.concatenate((coef_cutidxs_var_cut, coef_cutidxs_var_cut_single))
        coef_colidxs_var_cut = np.concatenate((coef_colidxs_var_cut, coef_colidxs_var_cut_single))
        coef_vals_var_cut = np.concatenate((coef_vals_var_cut, coef_vals_var_cut_single))

        # debug

        # 获取 L2-norm
        cut_norm = coef_var_cut['stats']['cut_norm']

        cut_norms = np.concatenate((cut_norms, cut_norm))

        # 获取rhss与lhss
        cut_rhss = coef_var_cut['stats']['cut_rhss']
        rhss_cut = np.concatenate((rhss_cut,cut_rhss))

        cut_lhss = coef_var_cut['stats']['cut_lhss']
        lhss_cut = np.concatenate((lhss_cut, cut_lhss))

    has_rhs_cut = np.nonzero(~np.isnan(rhss_cut))[0]
    has_lhs_cut = np.nonzero(~np.isnan(lhss_cut))[0]

    cut_norms[cut_norms == 0] = 1

    # 构建了 cut×var 的系数矩阵
    coef_matrix_var_cut = sp.csr_matrix(
        (coef_vals_var_cut / cut_norms[coef_cutidxs_var_cut],
         (coef_cutidxs_var_cut, coef_colidxs_var_cut)),
        shape=(len(cuts), len(state_var_con['col']['types'])))
    # 将拥有 左界 的cut放在系数矩阵的上半部分并取负数，拥有 右界 的cut放在系数矩阵的下半部分

    coef_matrix_var_cut = sp.vstack((
        -coef_matrix_var_cut[has_lhs_cut, :],
        coef_matrix_var_cut[has_rhs_cut, :])).tocoo(copy=False)

    cut_idxs_var, var_idxs_cut = coef_matrix_var_cut.row, coef_matrix_var_cut.col
    edge_var_cut_feats = {}
    edge_var_cut_feats['coef_normalized_var_cut'] = coef_matrix_var_cut.data.reshape(-1, 1)

    edge_feat_indices_var_cut = np.vstack([cut_idxs_var, var_idxs_cut])
    edge_feat_vals_var_cut = np.concatenate(list(edge_var_cut_feats.values()), axis=-1)
    edge_feat_names_var_cut = [[k, ] if v.shape[1] == 1 else [f'{k}_{i}' for i in range(v.shape[1])] for k, v in
                       edge_var_cut_feats.items()]
    edge_feat_names_var_cut = [n for names in edge_feat_names_var_cut for n in names]

    edge_features_var_cut = {
        'name': edge_feat_names_var_cut,
        'indices': edge_feat_indices_var_cut,
        'values': edge_feat_vals_var_cut,
    }

    # edge features between con and cut
    # 特征维度为1维，值为con与cut 中var系数向量的余弦相似度

    # 计算 con系数矩阵 与 cut系数矩阵转置 的乘积
    matrix_dot_con_cut = coef_matrix_var_con.dot(coef_matrix_var_cut.transpose())
    # 计算 con系数矩阵 与 cut系数矩阵每行的 L2范数
    con_L2norm = norm(coef_matrix_var_con, axis=1)
    cut_L2norm = norm(coef_matrix_var_cut, axis=1)

    con_L2norm = con_L2norm.reshape(-1, 1)
    cut_L2norm = cut_L2norm.reshape(1, -1)

    con_cut_L2norm = con_L2norm.dot(cut_L2norm)
    coef_matrix_con_cut = matrix_dot_con_cut / con_cut_L2norm
    coef_matrix_con_cut = sp.csr_matrix(coef_matrix_con_cut).tocoo(copy=False)
    con_idxs_cut, cut_idxs_con = coef_matrix_con_cut.row, coef_matrix_con_cut.col

    edge_con_cut_feats = {}
    edge_con_cut_feats['cos_sim'] = coef_matrix_con_cut.data.reshape(-1, 1)
    edge_feat_indices_con_cut = np.vstack([con_idxs_cut, cut_idxs_con])
    edge_feat_vals_con_cut = np.concatenate(list(edge_con_cut_feats.values()), axis=-1)
    edge_feat_names_con_cut = [[k, ] if v.shape[1] == 1 else [f'{k}_{i}' for i in range(v.shape[1])] for k, v in
                       edge_con_cut_feats.items()]
    edge_feat_names_con_cut = [n for names in edge_feat_names_con_cut for n in names]

    edge_features_con_cut = {
        'name': edge_feat_names_con_cut,
        'indices': edge_feat_indices_con_cut,
        'values': edge_feat_vals_con_cut,
    }

    # 利用原文章的 cut feature
    cut_feats_vals = advanced_cut_feature_generator(scip_cutsel_env, cuts)
    cut_feats_vals[:, [0, 5, 6, 7, 8, 9, 10, 11, 12]] = -cut_feats_vals[:, [0, 5, 6, 7, 8, 9, 10, 11, 12]]

    cut_feats_vals = np.concatenate((
        cut_feats_vals[has_lhs_cut],
        cut_feats_vals[has_rhs_cut])).reshape(-1, AdvancedCutFeatureNum)

    new_cut_index = np.concatenate((has_lhs_cut, has_rhs_cut))
    cut_features = {
        'values': cut_feats_vals,
        'new_cut_index': new_cut_index
    }

    return (variable_features, constraint_features, cut_features, edge_features_var_con, edge_features_var_cut, edge_features_con_cut)

def cut_feature_generator(scip_cutsel_env, cuts):
    """
    Input: scip_model static information + cuts dynamic information
    Output: the sequence of cut features
    """
    cut_features = np.zeros((len(cuts), CutFeatureNum))
    # scip_cutsel_env.getLPSol()
    # best_primal_sol = scip_cutsel_env.getBestSol()
    mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj = _get_obj_coeff_stats(scip_cutsel_env)
    for i, cut in enumerate(cuts):
        obj_parall = scip_cutsel_env.getRowObjParallelism(cut)
        eff = scip_cutsel_env.getCutEfficacy(cut)
        # directed_cut_off_distance = scip_cutsel_env.getCutLPSolCutoffDistance(cut, best_primal_sol)
        # nonz_coeff_cut = cut.getNLPNonz()
        nonz_coeff_cut = cut.getNNonz()
        num_vars = scip_cutsel_env.getNVars()
        support = float(nonz_coeff_cut / (num_vars + 1e-3))
        integral_support = _get_integral_support(cut, scip_cutsel_env)
        mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut = _get_cut_coeff_stats(cut) # 统计量包不包括0 系数呢？
        
        cut_feature = [
            obj_parall,
            eff,
            support,
            integral_support,
            mean_coeff_cut,
            max_coeff_cut,
            min_coeff_cut,
            std_coeff_cut,
            mean_coeff_obj,
            max_coeff_obj,
            min_coeff_obj,
            std_coeff_obj
        ]
        cut_features[i,:] =np.array(cut_feature)    
    return cut_features
################

################
# set seed utils
def set_global_seed(seed=None):
    if seed is None:
        seed = int(time.time())%4096
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed) #cpu
    torch.cuda.manual_seed_all(seed)  #并行gpu
    # torch.backends.cudnn.deterministic = True  #cpu/gpu结果一致    
    # torch.backends.cudnn.benchmark = True 
    return seed
################

################
# logger utils
def create_exp_name(exp_prefix, exp_id=0, seed=0):
    """
    Create a semi-unique experiment name that has a timestamp
    :param exp_prefix:
    :param exp_id:
    :return:
    """
    now = datetime.datetime.now(dateutil.tz.tzlocal())
    timestamp = now.strftime('%Y_%m_%d_%H_%M_%S')
    return "%s_%s_%04d--s-%d" % (exp_prefix, timestamp, exp_id, seed)

def create_log_dir(
        exp_prefix,
        exp_id=0,
        seed=0,
        base_log_dir=None,
):
    """
    Creates and returns a unique log directory.
    :param exp_prefix: All experiments with this prefix will have log directories be under this directory.
    :param exp_id: The number of the specific experiment run within this experiment.
    :param base_log_dir: The directory where all log should be saved.
    :return:
    """
    exp_name = create_exp_name(exp_prefix, exp_id, seed)

    if base_log_dir is None:
        base_log_dir = _LOCAL_LOG_DIR
    # 当前工作路径+exp_prefix+exp_name
    log_dir = join(base_log_dir, exp_prefix, exp_name)

    if osp.exists(log_dir):
        logger.log("WARNING: Log directory already exists {}".format(log_dir))
    os.makedirs(log_dir, exist_ok=True)

    return log_dir

def setup_logger(
        exp_prefix="default",
        variant=None,
        text_log_file="debug.log",
        variant_log_file="variant.json",
        tabular_log_file="progress.csv",
        snapshot_mode="last",
        snapshot_gap=1,
        log_tabular_only=False,
        log_dir=None,
        script_name=None,
        **create_log_dir_kwargs
):
    """
    Set up logger to have some reasonable default settings.
    Will save log output to

        base_log_dir/exp_prefix/exp_name.

    exp_name will be auto-generated to be unique.
    If log_dir is specified, then that directory is used as the output dir.

    :param exp_prefix: The sub-directory for this specific experiment.
    :param variant: 实验参数字典
    :param text_log_file:
    :param variant_log_file:
    :param tabular_log_file:
    :param snapshot_mode:
    :param log_tabular_only:
    :param snapshot_gap:
    :param log_dir:
    :param script_name: If set, save the script name to this.
    :return:
    """

    first_time = log_dir is None
    if first_time:
        log_dir = create_log_dir(exp_prefix, **create_log_dir_kwargs)

    if variant is not None:
        logger.log("Variant:")
        # logger.log(json.dumps(dict_to_safe_json(variant), indent=2))
        variant_log_path = join(log_dir, variant_log_file)
        logger.log_variant(variant_log_path, variant)

    tabular_log_path = join(log_dir, tabular_log_file)
    text_log_path = join(log_dir, text_log_file)
    logger.add_text_output(text_log_path)

    if first_time:
        logger.add_tabular_output(tabular_log_path)

    else:
        logger._add_output(tabular_log_path, logger._tabular_outputs, logger._tabular_fds, mode='a')
        for tabular_fd in logger._tabular_fds:
            logger._tabular_header_written.add(tabular_fd)

    logger.set_snapshot_dir(log_dir)
    logger.set_snapshot_mode(snapshot_mode)
    logger.set_snapshot_gap(snapshot_gap)
    logger.set_log_tabular_only(log_tabular_only)
    exp_name = log_dir.split("/")[-1]
    logger.push_prefix("[%s] " % exp_name)

    if script_name is not None:
        with open(join(log_dir, "script_name.txt"), "w") as f:
            f.write(script_name)
    return log_dir

def create_stats_ordered_dict(
        name,
        data,
        stat_prefix=None,
        always_show_all_stats=True,
        exclude_max_min=False,
):
    if stat_prefix is not None:
        name = "{}{}".format(stat_prefix, name)
    if isinstance(data, Number):
        return OrderedDict({name: data})

    if len(data) == 0:
        return OrderedDict()

    if isinstance(data, tuple):
        ordered_dict = OrderedDict()
        for number, d in enumerate(data):
            sub_dict = create_stats_ordered_dict(
                "{0}_{1}".format(name, number),
                d,
            )
            ordered_dict.update(sub_dict)
        return ordered_dict

    if isinstance(data, list):
        try:
            iter(data[0])
        except TypeError:
            pass
        else:
            data = np.concatenate(data)

    if (isinstance(data, np.ndarray) and data.size == 1
            and not always_show_all_stats):
        return OrderedDict({name: float(data)})

    stats = OrderedDict([
        (name + ' Mean', np.mean(data)),
        (name + ' Std', np.std(data)),
    ])
    if not exclude_max_min:
        stats[name + ' Max'] = np.max(data)
        stats[name + ' Min'] = np.min(data)
    return stats
################

# get average weight of multiple models
def get_average_models(models_state_dict):
    average_model_state_dict = OrderedDict()
    for key in models_state_dict[0].keys():
        if 'net' in key:
            # pointer_net and cut_percent_policy
            average_model_state_dict[key] = OrderedDict()
            for model_key in models_state_dict[0][key].keys():
                weight_sum = 0
                for i in range(len(models_state_dict)):
                    weight_sum += models_state_dict[i][key][model_key]
                average_model_state_dict[key][model_key] = weight_sum / len(models_state_dict)
        else:
            # w_sum = 0
            # for i in range(len(models_state_dict)):
            #     w_sum += models_state_dict[i][key] 
            # average_model_state_dict[key] = w_sum / len(models_state_dict)
            average_model_state_dict[key] = models_state_dict[-1][key]
    return average_model_state_dict

# if __name__ == '__main__':
#     from ipdb import set_trace
#     data_base_path = "/datasets/code_run_experiments/code_220422_norstate_rewardscale_valid/data/parallel_reinforce_with_baseline_fix_logprobs_clamp_logp_all_anonymous/parallel_reinforce_with_baseline_fix_logprobs_clamp_logp_all_anonymous_2022_04_22_19_44_44_0000--s-1324"
#     test_model =  ["itr_70.pkl", "itr_112.pkl", "itr_140.pkl"]
#     models_state_dict = [torch.load(os.path.join(data_base_path, model_file)) for model_file in test_model]

#     state_dict = get_average_models(models_state_dict)
#     set_trace()