import argparse
import os
import pickle
import sys

import dgl
from sqlalchemy import all_
from tqdm import tqdm 
import torch
import numpy as np
import json 
import copy 
import os.path as osp
import math
import gzip
import torch.optim as optim
from torch.optim import lr_scheduler

from cutsel_agent_parallel import CutSelectAgent, HierarchyCutSelectAgent
from logger import logger

from utils import setup_logger, create_stats_ordered_dict, set_global_seed
from utilss.mean_std import RunningMeanStd

class ReinforceBaselineAlg():
    def __init__(
        self,
        env,
        pointer_net, # policy net in cutsel_agent
        value_net,
        sel_cuts_percent,
        device,
        evaluate_freq=1,
        evaluate_samples=1,
        optimizer_class='AdamW',
        actor_net_lr=1e-4,
        critic_net_lr=1e-4,
        reward_scale=1,
        num_epochs=100,
        max_grad_norm=2.0,
        batch_size=32,
        train_decode_type='stochastic',
        evaluate_decode_type='greedy',
        reward_type='solving_time',
        baseline_type="no_baseline", # ['no_baseline', 'simple', 'net']
        critic_beta=0.9,
        train_steps_per_epoch=1,
        lr_decay=False,
        lr_decay_step=5,
        lr_decay_rate=0.96,
        normalize=False,
        normalize_reward=True
    ):
        self.env = env
        self.pointer_net = pointer_net
        self.sel_cuts_percent = sel_cuts_percent
        self.value_net = value_net
        self.actor_net_lr = actor_net_lr
        self.critic_net_lr = critic_net_lr
        self.reward_scale = reward_scale
        self.num_epochs = num_epochs
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.device = device
        self.reward_type = reward_type
        self.train_steps_per_epoch = train_steps_per_epoch

        # decode type
        self.train_decode_type = train_decode_type
        self.evaluate_decode_type = evaluate_decode_type

        # evaluate 
        self.evaluate_freq = evaluate_freq
        self.evaluate_samples = evaluate_samples
        
        # optimizer
        if isinstance(optimizer_class, str):
            optimizer_class = eval('optim.'+optimizer_class)
            self.optimizer_class = optimizer_class
        
        # self.policy_optimizer = optimizer_class(
        #     self.pointer_net.parameters(),
        #     lr=self.actor_net_lr
        # )
        self.policy_optimizer = torch.optim.AdamW(
            self.pointer_net.parameters(),
            eps=1e-06
        )

        # optimizer = torch.optim.AdamW(optimizer_grouped_parameters, eps=1e-06)

        self.baseline_type = baseline_type
        self.critic_beta = critic_beta
        if self.baseline_type == 'net':
            # using critic net as a baseline function
            # self.value_optimizer = optimizer_class(
            #     self.value_net.parameters(),
            #     lr=self.critic_net_lr
            # )
            self.value_optimizer = torch.optim.AdamW(
                self.value_net.parameters(),
                eps=1e-06
            )

            self.critic_mse = torch.nn.MSELoss()

        elif self.baseline_type == 'simple':
            self.critic_exp_mvg_avg = torch.zeros(1)
            # .to(self.device)
        
        # lr scheduler
        self.lr_decay = lr_decay
        self.lr_decay_step = lr_decay_step
        self.lr_decay_rate = lr_decay_rate

        if self.lr_decay:
            # self.policy_lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            #     self.policy_optimizer,
            #     total_steps=100,
            #     max_lr=self.actor_net_lr
            # )
            self.policy_lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.policy_optimizer,
                pct_start=0.1,
                anneal_strategy='linear',
                final_div_factor=10,
                max_lr=self.actor_net_lr,
                total_steps=2 * 100 + 1
            )

            # self.policy_lr_scheduler = lr_scheduler.StepLR(
            #     self.policy_optimizer,
            #     self.lr_decay_step,
            #     gamma=self.lr_decay_rate
            # )
        
        # normalizer
        self.normalize = normalize
        if normalize:
            # 对于三种节点 分别创建normalization的准备
            var_shape = (17,)
            cons_shape = (16,)
            cut_shape = (13,)

            self.mean_std_var = RunningMeanStd(var_shape)
            self.mean_std_cons = RunningMeanStd(cons_shape)
            self.mean_std_cut = RunningMeanStd(cut_shape)

            # feature_shape = (self.pointer_net.embedding_dim,)
            # self.mean_std = RunningMeanStd(feature_shape)

        self.normalize_reward = normalize_reward

    def _prob_to_logp(self, prob):
        logprob = 0
        for p in prob:
            logp = torch.log(p)
            logprob += logp
        # logprob[(logprob < -10000).detach()] = 0.
        
        return logprob

    def evaluate(self, epoch):
        logger.log(f"evaluating...  epoch: {epoch}")
        neg_solving_time = np.zeros((1, self.evaluate_samples))
        neg_total_nodes = np.zeros((1, self.evaluate_samples))
        for i in range(self.evaluate_samples):
            self.env.reset()
            cutsel_agent = CutSelectAgent(
                self.env.m,
                self.pointer_net,
                self.value_net,
                self.sel_cuts_percent,
                self.device,
                self.evaluate_decode_type,
                self.baseline_type
            )
            env_step_info = self.env.step(cutsel_agent)
            neg_solving_time[:,i] = env_step_info['solving_time']
            neg_total_nodes[:,i] = env_step_info['ntotal_nodes']
        logger.record_tabular('evaluating/Neg Solving time', np.mean(neg_solving_time))
        logger.record_tabular('evaluating/Neg Total Nodes', np.mean(neg_total_nodes))

    def save_checkpoint(self, epoch):
        state_dict = {}
        state_dict['pointer_net'] = self.pointer_net.state_dict()
        if self.normalize:
            state_dict['mean_var'] = self.mean_std_var.mean
            state_dict['std_var'] = self.mean_std_var.std
            state_dict['epsilon_var'] = self.mean_std_var.epsilon

            state_dict['mean_con'] = self.mean_std_cons.mean
            state_dict['std_con'] = self.mean_std_cons.std
            state_dict['epsilon_con'] = self.mean_std_cons.epsilon

            state_dict['mean_cut'] = self.mean_std_cut.mean
            state_dict['std_cut'] = self.mean_std_cut.std
            state_dict['epsilon_cut'] = self.mean_std_cut.epsilon

        logger.save_itr_params(epoch, state_dict)

    def _process_env_info(self, env_step_infos):
        env_info = {}
        for k in env_step_infos[0].keys():
            env_info[k] = []
            for info in env_step_infos:
                env_info[k].extend(info[k])

        return env_info

    def _normalize_state(self, state, type):
        if type == 'var':
            mean = self.mean_std_var.mean
            std = self.mean_std_var.std
            epsilon = self.mean_std_var.epsilon
        elif type == 'cons':
            mean = self.mean_std_cons.mean
            std = self.mean_std_cons.std
            epsilon = self.mean_std_cons.epsilon
        elif type == 'cut':
            mean = self.mean_std_cut.mean
            std = self.mean_std_cut.std
            epsilon = self.mean_std_cut.epsilon

        return (state - mean) / (std+epsilon)

    def _process_data(self, raw_results):
        env_step_infos = [result[0] for result in raw_results]
        training_datasets = [result[1] for result in raw_results] # list of dict 
        states = []
        actions = []
        sel_cuts_nums = []
        neg_rewards = []
        new_step_infos = {}
        for dict_data in training_datasets:
            states.extend(dict_data['state']) # list of numpy
            actions.extend(dict_data['action']) # list of list
            sel_cuts_nums.extend(dict_data['sel_cuts_num'])
            neg_rewards.extend(dict_data['neg_reward'])
        print(f"debug log neg_rewards: {neg_rewards}")
        print(f"debug log states len: {len(states)}")
        neg_rewards = np.vstack(neg_rewards)
        neg_rewards = self.reward_scale * neg_rewards
        if self.normalize_reward:
            # log raw neg rewards
            logger.record_dict(create_stats_ordered_dict('training/Nonnormalize Neg Reward', neg_rewards))
            neg_rewards_mean = np.mean(neg_rewards)
            neg_rewards_std = np.std(neg_rewards)
            neg_rewards = (neg_rewards - neg_rewards_mean) / (neg_rewards_std + 1e-3)

        for k in env_step_infos[0].keys():
            new_step_infos[k] = []
        for step_info in env_step_infos:
            for k in step_info.keys():
                new_step_infos[k].extend(step_info[k])

        # state = [var_feats_val, con_feats_val, cut_feats_val, edge_feats_var_con, edge_feats_var_cut,
        #          edge_feats_con_cut,
        #          edge_idxs_var_con, edge_idxs_var_cut, edge_idxs_con_cut]

        if self.normalize:
            # update mean_std
            logger.log("normalizing data .....")

            states_var = [state[0] for state in states]
            states_cons = [state[1] for state in states]
            states_cut = [state[2] for state in states]

            stack_states_var = np.vstack(states_var)
            stack_states_cons = np.vstack(states_cons)
            stack_states_cut = np.vstack(states_cut)

            self.mean_std_var.update(stack_states_var)
            self.mean_std_cons.update(stack_states_cons)
            self.mean_std_cut.update(stack_states_cut)

            # log non-normalize states
            feature_len_var = stack_states_var.shape[1]
            for i in range(feature_len_var):
                logger.record_dict(create_stats_ordered_dict(f'training/var {i + 1} th non-normalize feature',
                                                             stack_states_var[:, i:i + 1]))
            feature_len_cons = stack_states_cons.shape[1]
            for i in range(feature_len_cons):
                logger.record_dict(create_stats_ordered_dict(f'training/cons {i + 1} th non-normalize feature',
                                                             stack_states_var[:, i:i + 1]))
            feature_len_cut = stack_states_cut.shape[1]
            for i in range(feature_len_cut):
                logger.record_dict(create_stats_ordered_dict(f'training/cut {i + 1} th non-normalize feature',
                                                             stack_states_var[:, i:i + 1]))

            # normalize states
            normalize_states_var = [self._normalize_state(state, 'var') for state in states_var]
            normalize_states_cons = [self._normalize_state(state, 'cons') for state in states_cons]
            normalize_states_cut = [self._normalize_state(state, 'cut') for state in states_cut]

            for i in range(len(states)):
                states[i][0] = normalize_states_var[i]
                states[i][1] = normalize_states_cons[i]
                states[i][2] = normalize_states_cut[i]

            normalize_states = states

            return neg_rewards, normalize_states, actions, sel_cuts_nums, new_step_infos

            # stack_states = np.vstack(states)
            # self.mean_std.update(stack_states)
            #
            # # log non-normalize states
            # feature_len = stack_states.shape[1]
            # for i in range(feature_len):
            #     logger.record_dict(create_stats_ordered_dict(f'training/cut {i+1} th non-normalize feature', stack_states[:,i:i+1]))
            # # normalize states
            # normalize_states = [self._normalize_state(state) for state in states]
            # return neg_rewards, normalize_states, actions, sel_cuts_nums, new_step_infos

        return neg_rewards, states, actions, sel_cuts_nums, new_step_infos

    def _compute_sm_entropy(self, probs):
        probs = torch.squeeze(probs)
        entropy = 0
        for prob in probs:
            entropy -= prob * torch.log(prob)
        return entropy

    def train(self, raw_results, epoch):
        neg_rewards, states, actions, sel_cuts_nums, env_step_infos = self._process_data(raw_results)
        # states to torch
        ### compute policy gradient 
        # compute baseline function 
        total_num_samples = len(states)
        if total_num_samples < self.batch_size:
            train_loop = 1
        elif total_num_samples % self.batch_size == 0:
            train_loop =  int(total_num_samples / self.batch_size)
        else:
            train_loop =  int(total_num_samples / self.batch_size) + 1

        if self.baseline_type == 'simple':
            if epoch == 1:
                self.critic_exp_mvg_avg = neg_rewards.mean()
            else:
                self.critic_exp_mvg_avg = (self.critic_exp_mvg_avg * self.critic_beta) + ((1. - self.critic_beta) * neg_rewards.mean())

        for i in range(train_loop):
            if i == (train_loop - 1):
                batch_size = len(states[i*self.batch_size:])
            else:
                batch_size = self.batch_size
            logger.log(f"training epoch: {epoch}, training loop: {train_loop}")
            log_prefix = f"training epoch: {epoch}, training loop: {train_loop}"
            logprobs = torch.zeros((batch_size, 1)).to(self.device)
            if self.baseline_type == 'net':
                neg_baseline_value = torch.zeros((batch_size, 1)).to(self.device)
            for j in range(batch_size):
                logger.log(f"{log_prefix} step {j}: cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                logger.log(f"{log_prefix} step {j}: cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
                if (torch.cuda.memory_cached(0)/1024**3) > 4.5:
                    # empty torch cache
                    torch.cuda.empty_cache()
                cur_index = int(i * self.batch_size + j)

                state = states[cur_index]

                state_tmp = []
                for k in range(len(state)):
                    if k < 6:
                        state_tmp.append(torch.from_numpy(state[k]).to(self.device).float())
                    else:
                        state_tmp.append(torch.from_numpy(state[k]).to(self.device).to(torch.int64))
                # # ####debug
                # # # for _ in range(len(state_tmp)):
                # # #     print(state_tmp[_].shape)
                # # #############state_tmp 不正常了
                # #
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

                state = G.to(self.device)

                # n_var = np.array([varfv.shape[0]])
                # n_con = np.array([confv.shape[0]])
                # n_cut = np.array([cutfv.shape[0]])
                # n_var = torch.from_numpy(n_var).to(self.device).int()
                # n_con = torch.from_numpy(n_con).to(self.device).int()
                # n_cut = torch.from_numpy(n_cut).to(self.device).int()
                # # # tensor 的 turple
                # input_state = (varfv, confv, cutfv, efvarcon, efvarcut, efconcut, eivarcon, eivarcut, eiconcut,
                #                n_var, n_con, n_cut)

                # state = torch.from_numpy(states[cur_index]).float().to(self.device)
                # state = state.reshape(state.shape[0], 1, state.shape[1])

                action = actions[cur_index]
                sel_cuts_num = sel_cuts_nums[cur_index]
                # pointer_probs, logprob = self.pointer_net.logprobs(
                #     state, sel_cuts_num, action
                # )
                pointer_probs, logprob = self.pointer_net.logprobs(
                    state, sel_cuts_num, action
                )
                if logprob.item() < -4000:
                    logprobs[j,:] = logprob.detach()
                    logger.log('warning: logprob too small, we drop it!!!')
                else:
                    logprobs[j,:] = logprob
                if self.baseline_type == 'net':
                    neg_baseline_value[j,:] = self.value_net(state).squeeze()
                if i == 0 and j == 0:
                    # log tensorboard 
                    logger.tb_logger.add_histogram("selected_idxes", np.array(action), global_step=epoch)
                    for pos, prob_distribution in enumerate(pointer_probs):   
                        logger.tb_logger.add_histogram(f"position {pos} probability distribution", prob_distribution, global_step=epoch)
            pos_1_entropy = self._compute_sm_entropy(pointer_probs[0])
            logger.record_tabular('pos_1_entropy', pos_1_entropy.item())

            if i == (train_loop - 1) :
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.batch_size:]).float().to(self.device)
            else:
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.batch_size:(i+1)*self.batch_size]).float().to(self.device)
            
            if self.baseline_type == 'simple':
                neg_advantage = minibatch_neg_rewards - torch.tensor([self.critic_exp_mvg_avg], dtype=torch.float, device=self.device)
            elif self.baseline_type == 'no_baseline':
                neg_advantage = minibatch_neg_rewards
            elif self.baseline_type == 'net':
                neg_advantage = minibatch_neg_rewards - neg_baseline_value.detach()
            # compute policy loss
            reinforce_loss = (neg_advantage * logprobs).mean()
            self.policy_optimizer.zero_grad()
            reinforce_loss.backward() # compute gradient
            # clip gradient norms
            torch.nn.utils.clip_grad_norm(self.pointer_net.parameters(),
                    float(self.max_grad_norm), norm_type=2)            
            self.policy_optimizer.step()
            # compute value loss 
            if self.baseline_type == 'net':
                critic_loss = self.critic_mse(neg_baseline_value, minibatch_neg_rewards)
                self.value_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm(self.value_net.parameters(),
                        float(self.max_grad_norm), norm_type=2)  
                self.value_optimizer.step()

            torch.cuda.empty_cache()
        # lr update
        if self.lr_decay:
            self.policy_lr_scheduler.step()
            logger.log(f"epoch: {epoch}, policy optimizer lr: {self.policy_optimizer.param_groups[0]['lr']}")
        # save model            
        self.save_checkpoint(epoch)

        # log data
        logger.tb_logger.add_histogram("neg_rewards", neg_rewards, global_step=epoch)
        logger.record_tabular('Epoch', epoch)
        logger.record_dict(create_stats_ordered_dict('training/Neg Reward', neg_rewards))
        # logger.record_tabular('training/Neg Reward', neg_rewards.mean().item())
        logger.record_tabular('training/Neg Advantage', neg_advantage.mean().item())
        logger.record_dict(create_stats_ordered_dict('training/logprobs',logprobs.cpu().detach().numpy()))
        logger.record_tabular('training/reinforce loss', reinforce_loss.item())
        # logger.record_tabular('training/Critic Value', self.critic_exp_mvg_avg.item())
        if self.baseline_type == 'net':
            logger.record_tabular('training/Critic Loss', critic_loss.item())
            logger.record_tabular('training/Critic Value', neg_baseline_value.mean().item())
        
        # log states
        logger.record_dict(create_stats_ordered_dict('training/len cuts', [len(state[2]) for state in states]))

        feature_len = states[0][2].shape[1]
        #feature_len = states[0].shape[1]
        for i in range(feature_len):
            logger.record_dict(create_stats_ordered_dict(f'training/cut {i+1} th feature', np.vstack([state[2][:,i:i+1] for state in states])))
        logger.record_dict(create_stats_ordered_dict('training/sel cuts num', sel_cuts_nums))

        stats = {}
        for k in env_step_infos:
            stats.update(create_stats_ordered_dict(
                'training/'+k,
                env_step_infos[k]
            ))
        logger.record_dict(stats)

    def log_evaluate_stats(self, evaluate_results):
        neg_solving_time = np.vstack([result[0] for result in evaluate_results])
        neg_total_nodes = np.vstack([result[1] for result in evaluate_results])
        primaldualintegral = np.vstack([result[2] for result in evaluate_results])
        primal_dual_gap = np.vstack([result[4] for result in evaluate_results])
        stats = {}
        stats.update(
            create_stats_ordered_dict('evaluating/Neg Solving time', neg_solving_time)
        )
        stats.update(
            create_stats_ordered_dict('evaluating/Neg Total Nodes', neg_total_nodes)
        )        
        stats.update(
            create_stats_ordered_dict('evaluating/PrimalDualIntegral', primaldualintegral)
        )
        stats.update(
            create_stats_ordered_dict('evaluating/primal_dual_gap', primal_dual_gap)
        )
        if self.reward_type == "lp_solution_value":
            lp_solution_value = []
            for result in evaluate_results:
                lp_solution_value.extend(result[3])        
            stats.update(
                create_stats_ordered_dict('evaluating/lp_solution_value', lp_solution_value)
            )
        return stats

class HRLReinforceAlg(ReinforceBaselineAlg):
    def __init__(
        self,
        env,
        pointer_net,
        value_net,
        cutsel_percent_policy,
        sel_cuts_percent,
        device,
        train_highlevel_policy_freq,
        train_highlevel_batch_size,
        highlevel_actor_lr,
        **alg_kwargs
    ):
        ReinforceBaselineAlg.__init__(
            self,
            env,
            pointer_net,
            value_net,
            sel_cuts_percent,
            device,
            **alg_kwargs
        )

        self.highlevel_actor_lr = highlevel_actor_lr
        self.cutsel_percent_policy = cutsel_percent_policy
        self.cutsel_percent_policy_optimizer = torch.optim.AdamW(
            self.cutsel_percent_policy.parameters(),
            eps=1e-06
        )
        if self.lr_decay:
            self.cutsel_percent_policy_lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.cutsel_percent_policy_optimizer,
                pct_start=0.1,
                anneal_strategy='linear',
                final_div_factor=10,
                max_lr=self.highlevel_actor_lr,
                total_steps=2 * 50 + 1
            )
            # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, pct_start=0.05, anneal_strategy='linear',
            #                                                 final_div_factor=10, \
            #                                                 max_lr=5e-4, total_steps=args.n_batch * args.n_epoch + 1)
            # self.cutsel_percent_policy_lr_scheduler = lr_scheduler.StepLR(
            #     self.cutsel_percent_policy_optimizer,
            #     self.lr_decay_step,
            #     gamma=self.lr_decay_rate
            # )

        self.train_highlevel_policy_freq = train_highlevel_policy_freq
        self.train_highlevel_batch_size = train_highlevel_batch_size
        self.train_highlevel_epoch = 1
        self.training_highlevel_dataset = {
            'states': [],
            'actions': [],
            'neg_rewards': []
        }
        self.critic_exp_mvg_avg_high_level = torch.zeros(1)
        # .to(self.device)

    def train_highlevel_policy(self, raw_results, epoch):
        stats = {}
        if epoch % self.train_highlevel_policy_freq == 0:
            self._update_highlevel_dataset(raw_results)
            stats = self._train_highlevel()
            self.train_highlevel_epoch += 1
            # clear old dataset
            self.training_highlevel_dataset = {
                'states': [],
                'actions': [],
                'neg_rewards': []
            }
        return stats

    # def _update_highlevel_dataset(self, raw_results):
    #     training_highlevel_dataset = [result[2] for result in raw_results]
    #     for dict_data in training_highlevel_dataset:
    #         self.training_highlevel_dataset['states'].extend(dict_data['state']) # list of array
    #         self.training_highlevel_dataset['actions'].extend(dict_data['action']) # list of int 
    #         self.training_highlevel_dataset['neg_rewards'].extend(dict_data['neg_reward']) # list of int

    def _update_highlevel_dataset(self, raw_results):
        # clear past data
        self.training_highlevel_dataset = {
            'states': [],
            'actions': [],
            'neg_rewards': []
        }
        training_highlevel_dataset = [result[2] for result in raw_results] # 字典的列表
        for dict_data in training_highlevel_dataset:
            self.training_highlevel_dataset['states'].extend(dict_data['state']) # list of array 二维np数组的列表
                                                                                 # 2023-11-27 二维np数组 列表 的 列表
            self.training_highlevel_dataset['actions'].extend(dict_data['action']) # list of int
            self.training_highlevel_dataset['neg_rewards'].extend(dict_data['neg_reward']) # list of int

    def save_checkpoint(self, epoch):
        model_state_dict = self.pointer_net.state_dict()
        cutsel_percent_state_dict = self.cutsel_percent_policy.state_dict()
        state_dict = {
            "pointer_net": model_state_dict,
            "cutsel_percent_net": cutsel_percent_state_dict
        }

        if self.baseline_type == 'net':
            state_dict['value_net'] = self.value_net.state_dict()

        if self.normalize:
            state_dict['mean_var'] = self.mean_std_var.mean
            state_dict['std_var'] = self.mean_std_var.std
            state_dict['epsilon_var'] = self.mean_std_var.epsilon

            state_dict['mean_con'] = self.mean_std_cons.mean
            state_dict['std_con'] = self.mean_std_cons.std
            state_dict['epsilon_con'] = self.mean_std_cons.epsilon

            state_dict['mean_cut'] = self.mean_std_cut.mean
            state_dict['std_cut'] = self.mean_std_cut.std
            state_dict['epsilon_cut'] = self.mean_std_cut.epsilon

        logger.save_itr_params(epoch, state_dict)

    def _train_highlevel(self):
        # get data
        # states 是 [[],[],[]...]    其中每个列表形似 [2D array, 2D array, ....]
        states = self.training_highlevel_dataset['states']
        actions = self.training_highlevel_dataset['actions']
        # 变成shape(len(states), 1)
        neg_rewards = np.vstack(self.training_highlevel_dataset['neg_rewards'])
        neg_rewards = neg_rewards * self.reward_scale

        # 2023-11-27 暂时不考虑
        if self.normalize:
            # update mean_std
            # logger.log("normalizing data .....")
            # stack_states = np.vstack(states)
            # self.mean_std.update(stack_states)
            # # log non-normalize states
            # # feature_len = stack_states.shape[1]
            # # for i in range(feature_len):
            # #     logger.record_dict(create_stats_ordered_dict(f'training/cut {i+1} th non-normalize feature', stack_states[:,i:i+1]))
            # # normalize states
            # states = [self._normalize_state(state) for state in states]
            logger.log("normalizing data .....")

            states_var = [state[0] for state in states]
            states_cons = [state[1] for state in states]
            states_cut = [state[2] for state in states]

            stack_states_var = np.vstack(states_var)
            stack_states_cons = np.vstack(states_cons)
            stack_states_cut = np.vstack(states_cut)

            self.mean_std_var.update(stack_states_var)
            self.mean_std_cons.update(stack_states_cons)
            self.mean_std_cut.update(stack_states_cut)

            # # log non-normalize states
            # feature_len_var = stack_states_var.shape[1]
            # for i in range(feature_len_var):
            #     logger.record_dict(create_stats_ordered_dict(f'training/var {i + 1} th non-normalize feature',
            #                                                  stack_states_var[:, i:i + 1]))
            # feature_len_cons = stack_states_cons.shape[1]
            # for i in range(feature_len_cons):
            #     logger.record_dict(create_stats_ordered_dict(f'training/cons {i + 1} th non-normalize feature',
            #                                                  stack_states_var[:, i:i + 1]))
            # feature_len_cut = stack_states_cut.shape[1]
            # for i in range(feature_len_cut):
            #     logger.record_dict(create_stats_ordered_dict(f'training/cut {i + 1} th non-normalize feature',
            #                                                  stack_states_var[:, i:i + 1]))

            # normalize states
            normalize_states_var = [self._normalize_state(state, 'var') for state in states_var]
            normalize_states_cons = [self._normalize_state(state, 'cons') for state in states_cons]
            normalize_states_cut = [self._normalize_state(state, 'cut') for state in states_cut]

            for i in range(len(states)):
                states[i][0] = normalize_states_var[i]
                states[i][1] = normalize_states_cons[i]
                states[i][2] = normalize_states_cut[i]

        total_num_samples = len(states)

        if total_num_samples < self.train_highlevel_batch_size:
            train_loop = 1
        elif total_num_samples % self.train_highlevel_batch_size == 0:
            train_loop = int(total_num_samples / self.train_highlevel_batch_size)
        else:
            train_loop = int(total_num_samples / self.train_highlevel_batch_size) + 1
        
        if self.train_highlevel_epoch == 1:
            # 计算 neg_rewards 均值
            self.critic_exp_mvg_avg_high_level = neg_rewards.mean()
        else:
            # 2023-11-27 没理解含义，总之是一个数字
            self.critic_exp_mvg_avg_high_level = (self.critic_exp_mvg_avg_high_level * self.critic_beta) + ((1. - self.critic_beta) * neg_rewards.mean())
        infos = {}

        for i in range(train_loop):
            if i == (train_loop - 1):
                batch_size = len(states[i*self.train_highlevel_batch_size:])
            else:
                batch_size = self.train_highlevel_batch_size
            logger.log(f"training epoch: {self.train_highlevel_epoch}, training loop: {i}/{train_loop}")
            log_prefix = f"training epoch: {self.train_highlevel_epoch}, training loop: {i}/{train_loop}"
            logprobs = torch.zeros((batch_size, 1)).to(self.device)

            for j in range(batch_size):
                logger.log(f"{log_prefix} step {j}: cuda memory: {torch.cuda.memory_allocated(0)/1024**3} GB")
                logger.log(f"{log_prefix} step {j}: cuda cached: {torch.cuda.memory_cached(0)/1024**3} GB")
                #当前训练数据的索引
                cur_index = int(i * self.train_highlevel_batch_size + j)

                state = states[cur_index]

                state_tmp = []
                for k in range(len(state)):
                    if k < 6:
                        state_tmp.append(torch.from_numpy(state[k]).to(self.device).float())
                    else:
                        state_tmp.append(torch.from_numpy(state[k]).to(self.device).to(torch.int64))
                # # ####debug
                # # # for _ in range(len(state_tmp)):
                # # #     print(state_tmp[_].shape)
                # # #############state_tmp 不正常了
                # #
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

                state = G.to(self.device)
                # n_var = np.array([varfv.shape[0]])
                # n_con = np.array([confv.shape[0]])
                # n_cut = np.array([cutfv.shape[0]])
                # n_var = torch.from_numpy(n_var).to(self.device).int()
                # n_con = torch.from_numpy(n_con).to(self.device).int()
                # n_cut = torch.from_numpy(n_cut).to(self.device).int()
                # # # tensor 的 turple
                # input_state = (varfv, confv, cutfv, efvarcon, efvarcut, efconcut, eivarcon, eivarcut, eiconcut,
                #                n_var, n_con, n_cut)

                # state = torch.from_numpy(states[cur_index]).float().to(self.device)
                # state = state.reshape(state.shape[0], 1, state.shape[1])
                action = torch.tensor(actions[cur_index], dtype=torch.float, device=self.device)
                # logprob 是该 action 的对数概率
                # info存放了 经过action 经过tanh之前的对数概率，正态分布的均值、标准差、熵

                logprob, info = self.cutsel_percent_policy.log_prob(state, action=action)

                if logprob.item() < -1e5:
                    logprobs[j,:] = logprob.detach()
                    logger.log('warning: high level policy logprob too small, we detach it to drop it!!!')
                else:
                    logprobs[j,:] = logprob

                #######debug
                #print('i:', i,'j:', j)
                if i == 0 and j == 0:
                    #######debug
                    #print(info)
                    for k in info.keys():
                        infos[k] = []
                for k in info.keys():
                    infos[k].append(info[k].item())

            if i == (train_loop - 1) :
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.train_highlevel_batch_size:]).float().to(self.device)
            else:
                minibatch_neg_rewards = torch.from_numpy(neg_rewards[i*self.train_highlevel_batch_size:(i+1)*self.train_highlevel_batch_size]).float().to(self.device)
            
            if self.baseline_type == 'simple':
                neg_advantage = minibatch_neg_rewards - torch.tensor([self.critic_exp_mvg_avg_high_level], dtype=torch.float, device=self.device)
            else:
                neg_advantage = minibatch_neg_rewards - torch.tensor([self.critic_exp_mvg_avg_high_level], dtype=torch.float, device=self.device)
            
            reinforce_loss = (neg_advantage * logprobs).mean()

            self.cutsel_percent_policy_optimizer.zero_grad()
            reinforce_loss.backward() # compute gradient
            # clip gradient norms
            torch.nn.utils.clip_grad_norm(self.cutsel_percent_policy.parameters(),
                    float(self.max_grad_norm), norm_type=2)            
            self.cutsel_percent_policy_optimizer.step()

            torch.cuda.empty_cache()
        # lr update
        if self.lr_decay:
            self.cutsel_percent_policy_lr_scheduler.step()
            logger.log(f"high level policy epoch: {self.train_highlevel_epoch}, policy optimizer lr: {self.cutsel_percent_policy_optimizer.param_groups[0]['lr']}")
        
        # log data
        stats = {}
        Prefix = 'training_highlevel_policy'
        stats.update(create_stats_ordered_dict(f'{Prefix}/Neg Reward', neg_rewards))
        stats.update(create_stats_ordered_dict(f'{Prefix}/Neg Advantage', neg_advantage.mean().item()))
        stats.update(create_stats_ordered_dict(f'{Prefix}/logprobs', logprobs.cpu().detach().numpy()))
        stats.update(create_stats_ordered_dict(f'{Prefix}/cut_percent_actions', actions))
        stats[f'{Prefix}/reinforce loss'] = reinforce_loss.item()
        stats[f'{Prefix}/Critic Value'] = self.critic_exp_mvg_avg_high_level.item()
        for k in infos.keys():
            stats.update(create_stats_ordered_dict(
                Prefix+"/"+k,
                infos[k]
            ))

        return stats