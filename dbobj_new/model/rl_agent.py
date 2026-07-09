"""
强化学习动态调权模块

使用 Deep Q-Network (DQN) 动态调整特征权重。
实现自适应特征加权，根据任务表现自动优化准确率、召回率和时延。

核心组件:
1. DQN 网络: 状态 -> Q值
2. 经验回放缓冲区: Experience Replay Buffer
3. 权重调度器: 将权重动作映射到特征融合权重
"""

import random
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import cfg

# ============================================================
# DQN 网络
# ============================================================


class DQNetwork(nn.Module):
    """
    Deep Q-Network
    输入: 状态 (准确率, 召回率, 时延)
    输出: 每个动作的 Q 值
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (batch_size, state_dim) 状态

        Returns:
            (batch_size, action_dim) Q值
        """
        return self.net(state)


# ============================================================
# 经验回放缓冲区
# ============================================================


class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """存储经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """采样批量经验"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))

        states = torch.FloatTensor([b[0] for b in batch])
        actions = torch.LongTensor([b[1] for b in batch])
        rewards = torch.FloatTensor([b[2] for b in batch])
        next_states = torch.FloatTensor([b[3] for b in batch])
        dones = torch.FloatTensor([b[4] for b in batch])

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


# ============================================================
# 权重调度器
# ============================================================


class WeightScheduler:
    """
    权重调度器
    将 DQN 的动作映射到三个特征的权重 (w_stat, w_struct, w_sem)

    动作空间设计:
    - 每个权重有3种离散值: {0.2, 0.5, 0.8}
    - 总共 3^3 = 27 种动作组合
    """

    def __init__(self):
        self.weight_choices = [0.2, 0.5, 0.8]
        self.action_to_weights = self._build_mapping()

    def _build_mapping(self) -> Dict[int, Tuple[float, float, float]]:
        """构建动作 -> 权重的映射"""
        mapping = {}
        idx = 0
        for w1 in self.weight_choices:
            for w2 in self.weight_choices:
                for w3 in self.weight_choices:
                    total = w1 + w2 + w3
                    mapping[idx] = (w1 / total, w2 / total, w3 / total)
                    idx += 1
        return mapping

    @property
    def num_actions(self) -> int:
        return len(self.action_to_weights)

    def get_weights(self, action: int) -> Tuple[float, float, float]:
        """
        获取动作对应的权重组合

        Returns:
            (w_stat, w_struct, w_sem) 归一化权重
        """
        return self.action_to_weights.get(
            action % self.num_actions, (1 / 3, 1 / 3, 1 / 3)
        )

    def get_action_from_weights(
        self, w_stat: float, w_struct: float, w_sem: float
    ) -> int:
        """根据权重找到最接近的动作 (用于初始化)"""
        weights = [w_stat, w_struct, w_sem]
        best_action = 0
        best_dist = float("inf")

        for action, (w1, w2, w3) in self.action_to_weights.items():
            dist = abs(w1 - w_stat) + abs(w2 - w_struct) + abs(w3 - w_sem)
            if dist < best_dist:
                best_dist = dist
                best_action = action

        return best_action


# ============================================================
# DQN 训练器
# ============================================================


class DQNTrainer:
    """
    DQN 训练器

    状态: (accuracy, recall, latency)
    动作: 27种权重组合
    奖励: R = alpha * Acc + beta * Recall - gamma * Latency
    """

    def __init__(self, config=None):
        cfg_rl = config or cfg.rl

        self.state_dim = cfg_rl.state_dim
        self.action_dim = cfg_rl.action_dim
        self.hidden_dim = cfg_rl.hidden_dim
        self.lr = cfg_rl.learning_rate
        self.gamma = cfg_rl.gamma
        self.epsilon = cfg_rl.epsilon_start
        self.epsilon_end = cfg_rl.epsilon_end
        self.epsilon_decay = cfg_rl.epsilon_decay
        self.batch_size = cfg_rl.batch_size
        self.target_update_freq = cfg_rl.target_update_freq

        # 奖励函数系数
        self.alpha = cfg_rl.reward_alpha
        self.beta = cfg_rl.reward_beta
        self.gamma_coeff = cfg_rl.reward_gamma

        # 主网络和目标网络
        self.policy_net = DQNetwork(self.state_dim, self.action_dim, self.hidden_dim)
        self.target_net = DQNetwork(self.state_dim, self.action_dim, self.hidden_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)

        # 经验回放
        self.replay_buffer = ReplayBuffer(cfg_rl.buffer_capacity)

        # 权重调度器
        self.weight_scheduler = WeightScheduler()

        # 训练步数
        self.steps = 0

        # 当前权重
        self.current_weights = (1 / 3, 1 / 3, 1 / 3)

    def compute_reward(self, accuracy: float, recall: float, latency: float) -> float:
        """
        计算奖励
        R = alpha * Acc + beta * Recall - gamma * Latency

        Args:
            accuracy: 准确率 [0, 1]
            recall: 召回率 [0, 1]
            latency: 时延 (秒)

        Returns:
            奖励值
        """
        reward = self.alpha * accuracy + self.beta * recall - self.gamma_coeff * latency
        return reward

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """
        epsilon-greedy 动作选择

        Args:
            state: (state_dim,) 当前状态
            eval_mode: True时使用贪心策略

        Returns:
            action: 动作索引
        """
        if not eval_mode and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(dim=1).item()

    def get_weights(self, action: int) -> Tuple[float, float, float]:
        """获取动作对应的特征融合权重"""
        weights = self.weight_scheduler.get_weights(action)
        self.current_weights = weights
        return weights

    def update(self) -> float:
        """
        更新 DQN 网络

        Returns:
            loss: 训练损失
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        # 采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        # 计算当前 Q 值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # 计算目标 Q 值
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards.unsqueeze(1) + self.gamma * next_q * (
                1 - dones.unsqueeze(1)
            )

        # 损失
        loss = F.mse_loss(current_q, target_q)

        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # 更新 epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 更新目标网络
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def store_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """存储经验到回放缓冲区"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def save(self, path: str):
        """保存模型"""
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps": self.steps,
            },
            path,
        )

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location="cpu")
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon)
        self.steps = checkpoint.get("steps", self.steps)


# ============================================================
# 固定权重的对照策略
# ============================================================


class FixedWeightStrategy:
    """
    固定权重策略 (对比实验用)
    不使用强化学习，使用固定权重
    """

    def __init__(
        self, w_stat: float = 1 / 3, w_struct: float = 1 / 3, w_sem: float = 1 / 3
    ):
        total = w_stat + w_struct + w_sem
        self.weights = (w_stat / total, w_struct / total, w_sem / total)

    @property
    def current_weights(self) -> Tuple[float, float, float]:
        """返回当前权重"""
        return self.weights

    def get_weights(self, action: int = 0) -> Tuple[float, float, float]:
        """返回固定权重"""
        return self.weights

    def compute_reward(self, *args, **kwargs):
        return 0.0

    def select_action(self, *args, **kwargs):
        return 0

    def update(self, *args, **kwargs):
        return 0.0

    def store_experience(self, *args, **kwargs):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass
