import numpy as np
from environment import N_STATES, N_A


# ------------------------------------------------------------- Value Iteration
def value_iteration(P, R, gamma=0.95, theta=1e-6, max_iter=100_000):
    """Vectorised Bellman optimality updates on the full model (P, R).

    Returns V*, the greedy policy, and the Bellman-residual history
    (used to plot/analyse convergence)."""
    V = np.zeros(N_STATES)
    residuals = []
    for _ in range(max_iter):
        Q = R + gamma * (P @ V)              # shape (A, S)
        V_new = Q.max(axis=0)
        res = np.abs(V_new - V).max()        # Bellman residual  max|V' - V|
        residuals.append(res)
        V = V_new
        if res < theta:
            break
    policy = (R + gamma * (P @ V)).argmax(axis=0)
    return V, policy, np.array(residuals)


# ----------------------------------------------------------------- Q-learning
def q_learning(env, episodes, alpha=0.1, gamma=0.95,
               eps_start=1.0, eps_min=0.05, fixed_eps=None,
               seed=0, horizon=24, env_switch=None):
   
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_A))
    visits = np.zeros(N_STATES, dtype=int)
    ep_rewards = np.zeros(episodes)
    decay = None if fixed_eps is not None else (eps_min / eps_start) ** (1.0 / (0.7 * episodes))
    eps = fixed_eps if fixed_eps is not None else eps_start
    cur = env
    for ep in range(episodes):
        if env_switch is not None and ep == env_switch[0]:
            cur = env_switch[1]
        s = cur.reset(rng)
        total = 0.0
        for _ in range(horizon):
            a = int(rng.integers(N_A)) if rng.random() < eps else int(Q[s].argmax())
            s2, r = cur.step(a, rng)
            Q[s, a] += alpha * (r + gamma * Q[s2].max() - Q[s, a])   # TD update
            visits[s] += 1
            s = s2
            total += r
        ep_rewards[ep] = total
        if fixed_eps is None:
            eps = max(eps_min, eps * decay)
    return Q, ep_rewards, visits


def greedy_policy(Q):
    return Q.argmax(axis=1)


# ------------------------------------------------------------------ evaluation
def evaluate(env, policy, episodes=500, seed=12345, horizon=24):
    
    rng = np.random.default_rng(seed)
    m = dict(reward=0.0, cost=0.0, revenue=0.0, bought=0.0, sold=0.0,
             solar=0.0, solar_used=0.0, demand=0.0, throughput=0.0)
    for _ in range(episodes):
        s = env.reset(rng)
        for _ in range(horizon):
            a = int(policy[s])
            su, du = env.SU[s], env.DU[s]
            m['reward']     += env.R[s, a]
            m['cost']       += env.BUY[s, a] * env.PRICE[s]
            m['revenue']    += env.SOLD[s, a] * env.sell_ratio * env.PRICE[s]
            m['bought']     += env.BUY[s, a]
            m['sold']       += env.SOLD[s, a]
            m['solar']      += su
            m['demand']     += du
            m['solar_used'] += min(su, du) + env.CH[s, a]   # self-consumed + stored
            m['throughput'] += env.CH[s, a] + env.DIS[s, a]
            s, _ = env.step(a, rng)
    for k in m:
        m[k] /= episodes
    m['solar_util'] = m['solar_used'] / m['solar'] if m['solar'] > 0 else 0.0
    m['grid_dep']   = m['bought'] / m['demand'] if m['demand'] > 0 else 0.0
    return m
