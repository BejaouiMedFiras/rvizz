"""
🧠 RL AGENT MODULE — PPO Actor-Critic (100% NumPy)
Proximal Policy Optimization avec réseau Actor-Critic partagé.
Aucune dépendance externe hormis NumPy.
"""
import numpy as np
import pickle


# ═══════════════════════════════════════════════════════════════════════════
# OPTIMISEUR ADAM
# ═══════════════════════════════════════════════════════════════════════════

class AdamOptimizer:
    def __init__(self, shape_W, shape_b, lr=3e-4,
                 beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.beta1 = beta1; self.beta2 = beta2; self.eps = eps
        self.t  = 0
        self.mW = np.zeros(shape_W); self.vW = np.zeros(shape_W)
        self.mb = np.zeros(shape_b); self.vb = np.zeros(shape_b)

    def step(self, W, b, dW, db):
        self.t += 1
        bc1 = 1 - self.beta1 ** self.t
        bc2 = 1 - self.beta2 ** self.t
        self.mW = self.beta1 * self.mW + (1 - self.beta1) * dW
        self.vW = self.beta2 * self.vW + (1 - self.beta2) * dW ** 2
        W -= self.lr * (self.mW / bc1) / (np.sqrt(self.vW / bc2) + self.eps)
        self.mb = self.beta1 * self.mb + (1 - self.beta1) * db
        self.vb = self.beta2 * self.vb + (1 - self.beta2) * db ** 2
        b -= self.lr * (self.mb / bc1) / (np.sqrt(self.vb / bc2) + self.eps)
        return W, b


# ═══════════════════════════════════════════════════════════════════════════
# COUCHE DENSE
# ═══════════════════════════════════════════════════════════════════════════

class DenseLayer:
    def __init__(self, in_dim, out_dim, activation='relu', lr=3e-4):
        scale = (np.sqrt(2.0 / in_dim) if activation == 'relu'
                 else np.sqrt(1.0 / in_dim))
        self.W = np.random.randn(in_dim, out_dim).astype(np.float32) * scale
        self.b = np.zeros(out_dim, dtype=np.float32)
        self.activation = activation
        self.opt = AdamOptimizer(self.W.shape, self.b.shape, lr=lr)
        self._x = None; self._z = None

    def forward(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        self._x = x
        self._z = x @ self.W + self.b
        if self.activation == 'relu':   return np.maximum(0.0, self._z)
        if self.activation == 'tanh':   return np.tanh(self._z)
        return self._z   # linear

    def backward(self, grad):
        grad = np.atleast_2d(grad)
        if self.activation == 'relu':
            dz = grad * (self._z > 0).astype(np.float32)
        elif self.activation == 'tanh':
            dz = grad * (1.0 - np.tanh(self._z) ** 2)
        else:
            dz = grad
        dW = self._x.T @ dz / len(self._x)
        db = dz.mean(axis=0)
        dx = dz @ self.W.T
        self.W, self.b = self.opt.step(self.W, self.b, dW, db)
        return dx

    def get_weights(self):
        return {'W': self.W.copy(), 'b': self.b.copy()}

    def set_weights(self, d):
        self.W = d['W'].copy().astype(np.float32)
        self.b = d['b'].copy().astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# RÉSEAU ACTOR-CRITIC
# ═══════════════════════════════════════════════════════════════════════════

class ActorCriticNetwork:
    """
    Réseau Actor-Critic partagé pour PPO.
    Architecture : Input → Shared(256,256) → Actor(64,action_dim) / Critic(64,1)
    """

    def __init__(self, state_dim, action_dim, hidden=256, actor_hidden=64, lr=3e-4):
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.sh1    = DenseLayer(state_dim,    hidden,        'relu', lr)
        self.sh2    = DenseLayer(hidden,       hidden,        'relu', lr)
        self.a1     = DenseLayer(hidden,       actor_hidden,  'relu', lr)
        self.a_out  = DenseLayer(actor_hidden, action_dim,    'tanh', lr)
        self.c1     = DenseLayer(hidden,       actor_hidden,  'relu', lr)
        self.c_out  = DenseLayer(actor_hidden, 1,             'linear', lr)
        self.log_std = np.full(action_dim, -0.5, dtype=np.float32)
        self.log_std_opt = AdamOptimizer((action_dim,), (action_dim,), lr=lr)

    def _shared_forward(self, x):
        return self.sh2.forward(self.sh1.forward(x))

    def forward_both(self, x):
        h   = self._shared_forward(x)
        ha  = self.a1.forward(h);   mean = self.a_out.forward(ha)
        hc  = self.c1.forward(h);   val  = self.c_out.forward(hc).squeeze(-1)
        return mean, val

    def sample_action(self, state_1d):
        x    = state_1d.reshape(1, -1).astype(np.float32)
        mean, val = self.forward_both(x)
        std  = np.exp(np.clip(self.log_std, -3.0, 1.0))
        noise = np.random.randn(*mean.shape).astype(np.float32)
        action = mean + std * noise
        log_prob = ActorCriticNetwork._log_prob(action, mean, std)
        return (action.squeeze(),
                float(log_prob.squeeze()),
                float(np.atleast_1d(val).squeeze()))

    def evaluate_batch(self, states, actions):
        mean, val = self.forward_both(states)
        std  = np.exp(np.clip(self.log_std, -3.0, 1.0))
        lp   = ActorCriticNetwork._log_prob(actions, mean, std)
        ent  = float(np.sum(self.log_std + 0.5 * (1.0 + np.log(2 * np.pi))))
        return lp, val, ent

    @staticmethod
    def _log_prob(actions, mean, std):
        return -0.5 * np.sum(
            ((actions - mean) / (std + 1e-8)) ** 2
            + 2.0 * np.log(std + 1e-8) + np.log(2.0 * np.pi), axis=-1)

    def save(self, path):
        data = {
            'sh1': self.sh1.get_weights(), 'sh2': self.sh2.get_weights(),
            'a1':  self.a1.get_weights(),  'a_out': self.a_out.get_weights(),
            'c1':  self.c1.get_weights(),  'c_out': self.c_out.get_weights(),
            'log_std': self.log_std.copy(),
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f'✅ Modèle sauvegardé : {path}')

    def load(self, path):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.sh1.set_weights(d['sh1']); self.sh2.set_weights(d['sh2'])
        self.a1.set_weights(d['a1']);   self.a_out.set_weights(d['a_out'])
        self.c1.set_weights(d['c1']);   self.c_out.set_weights(d['c_out'])
        self.log_std = d['log_std'].copy()
        print('✅ Poids du modèle chargés.')


# ═══════════════════════════════════════════════════════════════════════════
# ROLLOUT BUFFER
# ═══════════════════════════════════════════════════════════════════════════

class RolloutBuffer:
    def __init__(self, capacity=2048):
        self.capacity = capacity
        self.clear()

    def clear(self):
        self.states    = []; self.actions   = []
        self.rewards   = []; self.values    = []
        self.log_probs = []; self.dones     = []

    def add(self, state, action, reward, value, log_prob, done):
        self.states.append(state.astype(np.float32))
        self.actions.append(action.astype(np.float32))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))
        self.dones.append(float(done))

    def __len__(self):
        return len(self.states)

    def is_ready(self, min_size=512):
        return len(self) >= min_size


# ═══════════════════════════════════════════════════════════════════════════
# AGENT PPO
# ═══════════════════════════════════════════════════════════════════════════

class PPOAgent:
    def __init__(self, state_dim=42, action_dim=2):
        self.network     = ActorCriticNetwork(state_dim, action_dim)
        self.buffer      = RolloutBuffer(capacity=2048)
        self.gamma       = 0.99;  self.gae_lam    = 0.95
        self.clip_eps    = 0.2;   self.vf_coef    = 0.5
        self.ent_coef    = 0.01;  self.ppo_epochs = 8
        self.batch_size  = 128
        self.total_steps   = 0
        self.update_count  = 0
        self.episode_count = 0
        self.recent_losses = []

    def act(self, state):
        return self.network.sample_action(state)

    def remember(self, state, action, reward, value, log_prob, done):
        self.buffer.add(state, action, reward, value, log_prob, done)
        self.total_steps += 1

    def update(self, last_value=0.0):
        if not self.buffer.is_ready(self.batch_size):
            return None
        states  = np.array(self.buffer.states,    dtype=np.float32)
        actions = np.array(self.buffer.actions,   dtype=np.float32)
        old_lp  = np.array(self.buffer.log_probs, dtype=np.float32)
        advantages, returns = self._compute_gae(last_value)
        adv = ((advantages - advantages.mean())
               / (advantages.std() + 1e-8)).astype(np.float32)
        ret = returns.astype(np.float32)
        total_loss = 0.0; n_updates = 0
        for _ in range(self.ppo_epochs):
            idx = np.random.permutation(len(states))
            for start in range(0, len(states) - self.batch_size + 1, self.batch_size):
                bi = idx[start:start + self.batch_size]
                total_loss += self._ppo_step(
                    states[bi], actions[bi], adv[bi], ret[bi], old_lp[bi])
                n_updates  += 1
        self.buffer.clear()
        self.update_count += 1
        avg_loss = total_loss / max(n_updates, 1)
        self.recent_losses.append(avg_loss)
        if len(self.recent_losses) > 50:
            self.recent_losses.pop(0)
        return avg_loss

    def _compute_gae(self, last_value):
        rewards = np.array(self.buffer.rewards, dtype=np.float32)
        values  = np.array(self.buffer.values,  dtype=np.float32)
        dones   = np.array(self.buffer.dones,   dtype=np.float32)
        n = len(rewards); adv = np.zeros(n, dtype=np.float32); gae = 0.0
        for t in reversed(range(n)):
            nv = values[t + 1] if t < n - 1 else last_value
            nd = dones[t + 1]  if t < n - 1 else 0.0
            delta = rewards[t] + self.gamma * nv * (1 - nd) - values[t]
            gae   = delta + self.gamma * self.gae_lam * (1 - nd) * gae
            adv[t] = gae
        return adv, adv + values

    def _ppo_step(self, states, actions, advantages, returns, old_log_probs):
        net = self.network; n = len(states)
        h_sh1 = net.sh1.forward(states);  h_sh2 = net.sh2.forward(h_sh1)
        h_a1  = net.a1.forward(h_sh2);    means = net.a_out.forward(h_a1)
        h_c1  = net.c1.forward(h_sh2);    vals  = net.c_out.forward(h_c1).squeeze(-1)
        std   = np.exp(np.clip(net.log_std, -3.0, 1.0)).astype(np.float32)
        log_probs = ActorCriticNetwork._log_prob(actions, means, std)
        ratio     = np.exp(np.clip(log_probs - old_log_probs, -10.0, 10.0))
        clipped   = np.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        policy_loss = -np.mean(np.minimum(ratio * advantages, clipped))
        value_loss  = np.mean((vals - returns) ** 2)
        entropy     = float(np.sum(net.log_std + 0.5 * (1.0 + np.log(2 * np.pi))))
        total_loss  = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
        unclipped   = (ratio * advantages) <= clipped
        d_lp_d_mean = (actions - means) / (std ** 2 + 1e-8)
        grad_mean   = (-(advantages * ratio)[:, None]
                       * d_lp_d_mean * unclipped[:, None] / n)
        g  = net.a_out.backward(grad_mean); g  = net.a1.backward(g)
        g2 = net.c_out.backward(
            (2.0 * self.vf_coef * (vals - returns) / n).reshape(-1, 1))
        g2 = net.c1.backward(g2)
        gs = net.sh2.backward(g + g2); net.sh1.backward(gs)
        d_ls = (-(advantages * ratio)[:, None]
                * ((actions - means) ** 2 / (std ** 2 + 1e-8) - 1.0)
                * unclipped[:, None] / n)
        d_ls = np.mean(d_ls, axis=0) - self.ent_coef
        net.log_std, _ = net.log_std_opt.step(
            net.log_std, np.zeros_like(net.log_std),
            d_ls, np.zeros_like(net.log_std))
        net.log_std = np.clip(net.log_std, -3.0, 1.0)
        return float(total_loss)
