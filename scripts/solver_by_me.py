import random
import time

import matplotlib.pyplot as plt
import numpy as np
from torch.utils import data
from torch.utils.tensorboard import SummaryWriter  # 导入SummaryWriter

from grid_world import GridWorld
from model import *

class Solve(object):
    def __init__(self, env: GridWorld):
        self.gama = 0.5
        self.env = env
        self.state_space_size = self.env.num_states
        self.action_space_size = len(self.env.action_space)
        self.reward_space_size = 3
        self.reward_list = [self.env.reward_target, self.env.reward_forbidden, self.env.reward_step]
        self.writer = SummaryWriter("logs")

        self.state_value = np.zeros(shape=self.state_space_size)
        self.qvalue = np.zeros(shape=(self.state_space_size, self.action_space_size))
        self.mean_policy = np.ones(shape=(self.state_space_size, self.action_space_size)) / self.action_space_size
        self.policy = self.mean_policy.copy()
    
    def calculate_qvalue(self, state, action, state_value):
        """
        calculate q(s,a)
        :param state: int(0:num_states)
        :param action: int(0:5)
        :param state_value
        return q(s,a)
        """
        qvalue = 0
        for i in range(self.reward_space_size):
            qvalue += self.reward_list[i]* self.env.Rsa[state, action, i]
        for next_state in range(self.state_space_size):
            qvalue += self.gama * self.env.Psa[state, action, next_state] * state_value[next_state]
        return qvalue

    def random_greed_policy(self):
        """
        genera greedy policy
        return: policy_matrix (num_states, action_size)
        """
        policy = np.zeros(shape=(self.state_space_size, self.action_space_size))
        for state_index in range(self.state_space_size):
            action = np.random.choice(range(self.action_space_size))
            policy[state_index, action] = 1
        return policy
    
    def policy_evaluation(self, policy, tolerance=0.001, steps=20):
        """
        迭代求解 bellman function
        :param policy: 需要求解的policy
        :param tolerance: 当 前后 state_value 的范数小于tolerance 则认为state_value 已经收敛
        :param steps: 当迭代次数大于step时 停止计算 此时若是policy iteration 则算法变为 truncated iteration
        :return: state value
        """
        state_value_k = np.ones(self.state_space_size)
        state_value = np.zeros(self.state_space_size)
        while np.linalg.norm(state_value_k - state_value, ord=1) > tolerance:
            state_value = state_value_k.copy()
            for state in range(self.state_space_size):
                value = 0
                for action in range(self.action_space_size):
                    value += policy[state, action] * self.calculate_qvalue(state_value=state_value_k.copy(),
                                                                           state=state,
                                                                           action=action)  # bootstrapping
                state_value_k[state] = value
        return state_value_k

    def policy_improvement(self, state_value):
        """
        通过state_value得到提升后的策略
        """
        policy = np.zeros(shape=(self.state_space_size, self.action_space_size))
        state_value_next = state_value.copy()
        for state_index in range(self.state_space_size):
            q_value_list = []
            for action_index in range(self.action_space_size):
                q_sa = self.calculate_qvalue(state_index, action_index, state_value.copy())
                q_value_list.append(q_sa)
            state_value_next[state_index] = max(q_value_list)
            max_index = q_value_list.index(max(q_value_list))
            policy[state_index, max_index] = 1
        return policy, state_value_next
    
    def value_iteration(self, steps=100, tolerance=0.001):
        """
        值迭代算法,计算bellman optimal function
        """
        state_value_k = np.ones(shape=self.state_space_size)       
        while np.linalg.norm(state_value_k-self.state_value, ord=1) > tolerance:
            policy, state_value_next = self.policy_improvement(self.state_value)
            self.policy = policy.copy()
            self.state_value = state_value_k.copy()
            state_value_k = state_value_next.copy()
            steps -= 1

            #for visualize
            # self.env.render()
            # self.env.add_policy(policy)
            # self.env.add_state_values(state_value_next)
            # self.env.render(animation_interval=1)
        return steps

    def policy_iteration(self, policy_initial, tolerance=0.001):
        """
        策略迭代算法, 计算bellman optimal function
        :params: policy_initial: 初始的策略
        """
        state_value_next = np.zeros(self.state_space_size)
        state_value = self.policy_evaluation(policy_initial)
        policy_star = np.zeros(shape=(self.state_space_size, self.action_space_size))
        while np.linalg.norm(state_value- state_value_next) > tolerance:
            policy_next, _ = self.policy_improvement(state_value)
            state_value = state_value_next.copy()
            state_value_next = self.policy_evaluation(policy_next)
        policy_star = policy_next.copy()
        return policy_star, state_value_next

    def obtain_episode(self, policy, start_state, start_action, length):
        """
        获得一个序列 {s_t, a_t, r_t, s_t+1, a_t+1}
        :params policy: 指定的策略
        :params start_state: 初始状态 e.g. 0
        :params start_action: 初始动作 e.g. 0 or 1 or 2 ... 4
        :params length: 长度
        """
        self.env.start_state = self.env.state2pos(start_state)
        self.env.reset() #调整agent位置等于start_state
        episode = []
        next_state = start_state
        next_action = start_action
        for _ in range(length):
            state = next_state
            action = next_action
            next_state, reward, done, _ = self.env.step(self.env.action_space[action])
            next_state = self.env.pos2state(next_state)
            next_action = np.random.choice(np.arange(len(policy[next_state])), p=policy[next_state])
            episode.append({"state": state, "action": action, "reward": reward, "next_state": next_state, "next_action": next_action})
        return episode

    def mc_basic(self, length, epochs):
        """
        mc_basic算法, 采样所有的state-action回合, 返回最优策略
        :params length: 每个回合的长度
        :params epochs: 策略提升次数
        """
        for epoch in range(epochs):
            for state in range(self.state_space_size):
                for action in range(self.action_space_size):
                    episode = self.obtain_episode(self.policy, state, action, length)
                    g = 0
                    for i in range(length-1, -1, -1):
                        g = episode[i]["reward"] + self.gama * g
                    self.qvalue[state][action] = g
                qvalue_max = self.qvalue[state].max()
                action_max = self.qvalue[state].tolist().index(qvalue_max)
                self.policy[state] = np.zeros(len(self.policy[state]))
                self.policy[state, action_max] = 1
        return self.policy

    def mc_exploring_starts(self, length):
        """
        mc_exploring_starts算法, 利用之前的经历
        :params length: 每个回合的长度
        """
        t1 = time.time()
        policy = self.random_greed_policy()
        returns = [[[0] for i in range(self.action_space_size)] for j in range(self.state_space_size)]
        # while np.linalg.norm(policy - self.policy, ord=1) > 0.001:
        for count in range(50):
            policy = self.policy.copy()
            for state in range(self.state_space_size):
                for action in range(self.action_space_size):
                    visit_list = []
                    g = 0
                    eposide = self.obtain_episode(self.policy, state, action, length)
                    for i in range(length-1, -1, -1):
                        i_state = eposide[i]["state"]
                        i_action = eposide[i]["action"]
                        g = eposide[i]["reward"] + self.gama * g
                        if [i_state, i_action] not in visit_list:
                            visit_list.append([i_state, i_action])
                            returns[i_state][i_action].append(g)
                            self.qvalue[i_state, i_action] = np.array(returns[state][action]).mean()
                            qvalue_star = self.qvalue[i_state].max()
                            action_star = self.qvalue[i_state].tolist().index(qvalue_star)
                            self.policy[i_state] = np.zeros(len(self.policy[i_state]))
                            self.policy[i_state, action_star] = 1
        
        t2 = time.time()
        print("mc_exploring_starts cost time:", t2-t1)
        return self.policy



if __name__=="__main__":
    env = GridWorld()
    state = env.reset()
    solver = Solve(env)
    env.render()
    # policy_matrix = solver.random_greed_policy()
    # env.add_policy(policy_matrix=policy_matrix)

    # state_value = solver.policy_evaluation(policy_matrix)
    # env.add_state_values(state_value)

    # 值迭代求解贝尔曼最优方程
    # solver.value_iteration()
    # env.add_policy(policy_matrix=solver.policy)
    # env.add_state_values(solver.state_value)
    
    # 策略迭代求解贝尔曼最优方程
    # policy_initial = solver.random_greed_policy()
    # policy_star, state_value_star = solver.policy_iteration(policy_initial)
    # env.add_policy(policy_star)
    # env.add_state_values(state_value_star)

    # MC采样
    # length = 50
    # policy = solver.mc_basic(20, 10)
    # env.add_policy(policy)

    # MC_exploring_starts
    length = 10
    policy = solver.mc_exploring_starts(length)
    env.add_policy(policy)
    

    # Render the environment
    env.render(animation_interval=15)