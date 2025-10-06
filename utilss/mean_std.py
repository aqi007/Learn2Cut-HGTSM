import numpy as np



# 该类主要是用来处理特征 normalized,据我的理解，是对输入特征输入之前进行的预归一化，可能与Gasse2019中的prenorm层类似
# 2023-11-27 先按照该方式进行pre normalization， 之后看能否进行batch normalization
# 该类针对的是原文中 只有 cut feature 的情况，现在，我的输入数据 变成了 var con cut edge between var&con&cut 6类特征，每类特征维度不同，必须修改
class RunningMeanStd(object):
    # https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
    # usage: return (x-self.mean) / (self.std + self.epsilon)

    # 计划__init__参数为()
    def __init__(self, shape=(), epsilon=1e-5):
        self.mean = np.zeros(shape, 'float64') # shape 1 dim, e.g. (13,)
        self.var = np.ones(shape, 'float64')
        self.std = np.ones(shape, 'float64')
        self.count = epsilon
        self.epsilon = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        self.mean, self.var, self.count = update_mean_var_count_from_moments(
            self.mean, self.var, self.count, batch_mean, batch_var, batch_count)
        self.std = np.sqrt(self.var)

    def set_mean_std(self, mean, std):
        self.mean = mean
        self.std = std
        self.var = std ** 2
        
def update_mean_var_count_from_moments(mean, var, count, batch_mean, batch_var, batch_count):
    delta = batch_mean - mean
    tot_count = count + batch_count

    new_mean = mean + delta * batch_count / tot_count
    m_a = var * count
    m_b = batch_var * batch_count
    M2 = m_a + m_b + np.square(delta) * count * batch_count / tot_count
    new_var = M2 / tot_count
    new_count = tot_count

    return new_mean, new_var, new_count