import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from environment import (SolarBatteryEnv, DEFAULT_PRICES, SHIFTED_PRICES,
                         SOLAR_TRANS, DEMAND_TRANS, N_STATES, N_A, N_B, N_H,
                         encode, hour_block, ACTION_NAMES)
from agents import value_iteration, q_learning, greedy_policy, evaluate

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
GAMMA = 0.95
_lines = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _lines.append(line)


def ma(x, w=200):
    """Trailing moving average of window w."""
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    return (c[w:] - c[:-w]) / w


# =============================================================== Experiment 1
def experiment_main(env, P, R):
    log("=" * 72)
    log("EXPERIMENT 1 — Value Iteration vs Q-learning (main comparison)")
    log("=" * 72)

    t0 = time.time()
    _, pi_vi, res = value_iteration(P, R, GAMMA, theta=1e-6)
    t_vi = time.time() - t0
    log(f"Value Iteration : {len(res)} iterations, {t_vi:.2f} s")

    seeds, episodes = [0, 1, 2, 3, 4], 10_000
    curves, policies = [], []
    visits_total = np.zeros(N_STATES)
    t0 = time.time()
    for sd in seeds:
        Q, rew, vis = q_learning(env, episodes, alpha=0.1, gamma=GAMMA, seed=sd)
        curves.append(ma(rew))
        policies.append(greedy_policy(Q))
        visits_total += vis
    log(f"Q-learning      : {episodes} episodes x {len(seeds)} seeds, "
        f"{(time.time() - t0) / len(seeds):.2f} s per seed")

    m_vi = evaluate(env, pi_vi)
    m_ql = [evaluate(env, p) for p in policies]

    def agg(key):
        v = [m[key] for m in m_ql]
        return float(np.mean(v)), float(np.std(v))

    log("")
    log(f"{'metric (per day)':<22}{'VI':>10}{'QL mean':>10}{'QL std':>9}")
    keys = ["reward", "cost", "revenue", "bought", "sold",
            "solar_util", "grid_dep", "throughput"]
    for k in keys:
        mu, sd = agg(k)
        log(f"{k:<22}{m_vi[k]:>10.3f}{mu:>10.3f}{sd:>9.3f}")

    # ---- learning curve -----------------------------------------------------
    C = np.array(curves)
    x = np.arange(C.shape[1])
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, C.mean(0), color="tab:blue", label="Q-learning (mean of 5 seeds)")
    plt.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0),
                     color="tab:blue", alpha=0.25, label="±1 std")
    plt.axhline(m_vi["reward"], color="k", ls="--",
                label=f"VI optimal policy ({m_vi['reward']:.2f})")
    plt.xlabel("Episode")
    plt.ylabel("Reward per day (moving avg, w=200)")
    plt.title("Q-learning learning curve vs Value Iteration optimum")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig1_learning_curve.png", dpi=150)
    plt.close()

    # ---- metrics bar chart --------------------------------------------------
    bars = ["cost", "revenue", "solar_util", "grid_dep"]
    vi_v = [m_vi[k] for k in bars]
    ql_v = [agg(k)[0] for k in bars]
    ql_e = [agg(k)[1] for k in bars]
    xpos = np.arange(len(bars))
    plt.figure(figsize=(7, 4))
    plt.bar(xpos - 0.18, vi_v, 0.36, label="Value Iteration")
    plt.bar(xpos + 0.18, ql_v, 0.36, yerr=ql_e, capsize=4, label="Q-learning")
    plt.xticks(xpos, ["grid cost ($)", "revenue ($)", "solar util.", "grid dep."])
    plt.title("Per-day metrics on 500 identical test days")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig2_metrics.png", dpi=150)
    plt.close()

    # ---- policy heatmap + agreement -----------------------------------------
    typ_solar = {0: 0, 1: 1, 2: 2, 3: 0}      # typical solar level per block
    typ_dem   = {0: 0, 1: 1, 2: 1, 3: 2}      # typical demand level per block

    def slice_policy(pol):
        M = np.zeros((N_B, N_H), int)
        for b in range(N_B):
            for h in range(N_H):
                blk = hour_block(h)
                M[b, h] = pol[encode(b, typ_solar[blk], typ_dem[blk], h)]
        return M

    cmap = ListedColormap(["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    for ax, M, name in zip(axes,
                           [slice_policy(pi_vi), slice_policy(policies[0])],
                           ["Value Iteration", "Q-learning (seed 0)"]):
        im = ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
        ax.set_yticks(range(N_B))
        ax.set_ylabel("Battery level")
        ax.set_title(name, fontsize=10)
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_xlabel("Hour of day (typical solar/demand for each block)")
    cbar = fig.colorbar(im, ax=axes, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(ACTION_NAMES)
    plt.savefig(f"{FIG}/fig3_policy_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Agreement is measured by FUNCTIONAL equivalence: in many states several
    # actions produce the exact same energy flows (e.g. at night there is no
    # surplus, so Store+X == Sell+X). Counting those as disagreement would be
    # unfair to Q-learning, which breaks such ties arbitrarily.
    def same_effect(s, a1, a2):
        return (env.BN[s, a1] == env.BN[s, a2] and env.CH[s, a1] == env.CH[s, a2]
                and env.DIS[s, a1] == env.DIS[s, a2]
                and env.SOLD[s, a1] == env.SOLD[s, a2]
                and env.BUY[s, a1] == env.BUY[s, a2])

    mask = visits_total >= 10
    idx = np.where(mask)[0]
    raw, fn = [], []
    for p in policies:
        raw.append(100.0 * (p[idx] == pi_vi[idx]).mean())
        fn.append(100.0 * np.mean([same_effect(s, p[s], pi_vi[s]) for s in idx]))
    log("")
    log(f"Well-visited states (>=10 visits): n={int(mask.sum())}")
    log(f"Policy agreement with VI (raw action index) : "
        f"{np.mean(raw):.1f}% ± {np.std(raw):.1f}%")
    log(f"Policy agreement with VI (functional)       : "
        f"{np.mean(fn):.1f}% ± {np.std(fn):.1f}%")
    return pi_vi, policies, m_vi, m_ql


# =============================================================== Experiment 2
def experiment_vi_convergence(P, R):
    log("")
    log("=" * 72)
    log("EXPERIMENT 2 — Value Iteration convergence")
    log("=" * 72)
    log(f"{'gamma':>6} | iterations to reach theta = 1e-2 / 1e-4 / 1e-6")
    plt.figure(figsize=(7.5, 4.5))
    for g in [0.80, 0.90, 0.95, 0.99]:
        _, _, res = value_iteration(P, R, g, theta=1e-8)
        its = []
        for th in [1e-2, 1e-4, 1e-6]:
            hit = np.argmax(res < th) + 1 if (res < th).any() else -1
            its.append(str(hit))
        log(f"{g:>6} | {' / '.join(its)}   (total {len(res)} to 1e-8)")
        plt.semilogy(res, label=f"gamma = {g}")
    plt.xlabel("Iteration")
    plt.ylabel("Bellman residual  max|V' − V|")
    plt.title("VI convergence for different discount factors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig4_vi_convergence.png", dpi=150)
    plt.close()


# =============================================================== Experiment 3
def experiment_hyperparams(env, vi_reward):
    log("")
    log("=" * 72)
    log("EXPERIMENT 3 — Q-learning hyperparameters (3 seeds x 5000 episodes)")
    log("=" * 72)
    episodes, seeds = 5000, [0, 1, 2]

    def run_set(configs, fname, title):
        plt.figure(figsize=(8, 4.5))
        for label, kw in configs:
            cs = [ma(q_learning(env, episodes, gamma=GAMMA, seed=sd, **kw)[1])
                  for sd in seeds]
            C = np.array(cs)
            plt.plot(C.mean(0), label=label)
            plt.fill_between(np.arange(C.shape[1]),
                             C.mean(0) - C.std(0), C.mean(0) + C.std(0), alpha=0.15)
            final = C[:, -1000:].mean()
            log(f"  {label:<28} final-1000-episode mean reward = {final:.3f}")
        plt.axhline(vi_reward, color="k", ls="--", lw=1, label="VI optimum")
        plt.xlabel("Episode")
        plt.ylabel("Reward per day (moving avg)")
        plt.title(title)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(f"{FIG}/{fname}", dpi=150)
        plt.close()

    log("alpha (learning rate):")
    run_set([(f"alpha = {a}", dict(alpha=a)) for a in [0.05, 0.1, 0.3, 0.5]],
            "fig5_alpha.png", "Effect of learning rate alpha")

    log("gamma (discount factor):")
    plt.figure(figsize=(8, 4.5))
    for g in [0.80, 0.95, 0.99]:
        cs = [ma(q_learning(env, episodes, alpha=0.1, gamma=g, seed=sd)[1])
              for sd in seeds]
        C = np.array(cs)
        plt.plot(C.mean(0), label=f"gamma = {g}")
        plt.fill_between(np.arange(C.shape[1]),
                         C.mean(0) - C.std(0), C.mean(0) + C.std(0), alpha=0.15)
        # judge by undiscounted evaluation of the learned greedy policy
        pol = greedy_policy(q_learning(env, episodes, alpha=0.1, gamma=g, seed=0)[0])
        log(f"  gamma = {g:<5} evaluated greedy-policy reward = "
            f"{evaluate(env, pol)['reward']:.3f}")
    plt.xlabel("Episode")
    plt.ylabel("Reward per day (moving avg)")
    plt.title("Effect of discount factor gamma")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig6_gamma.png", dpi=150)
    plt.close()

    log("epsilon (exploration):")
    run_set([("eps = 0.05 (fixed)", dict(alpha=0.1, fixed_eps=0.05)),
             ("eps = 0.10 (fixed)", dict(alpha=0.1, fixed_eps=0.10)),
             ("eps = 0.30 (fixed)", dict(alpha=0.1, fixed_eps=0.30)),
             ("eps decay 1.0 -> 0.05", dict(alpha=0.1))],
            "fig7_epsilon.png", "Fixed vs decaying exploration rate")


# =============================================================== Experiment 4
def experiment_shift(env, pi_vi_old):
    log("")
    log("=" * 72)
    log("EXPERIMENT 4 — Environment shift (tariff peak moves evening -> afternoon)")
    log("=" * 72)
    env_new = SolarBatteryEnv(buy_prices=SHIFTED_PRICES)
    P2, R2 = env_new.build_model()
    _, pi_vi_new, _ = value_iteration(P2, R2, GAMMA, 1e-6)

    m_stale = evaluate(env_new, pi_vi_old)     # old plan on new world
    m_fresh = evaluate(env_new, pi_vi_new)     # re-planned with new model
    log(f"VI policy planned on OLD tariff, run on NEW tariff : "
        f"{m_stale['reward']:.3f} per day  (stale model!)")
    log(f"VI re-planned with NEW tariff                      : "
        f"{m_fresh['reward']:.3f} per day")

    episodes, switch = 12_000, 6_000
    curves, final_pols = [], []
    for sd in [0, 1, 2]:
        Q, rew, _ = q_learning(env, episodes, alpha=0.1, gamma=GAMMA, seed=sd,
                               fixed_eps=0.1, env_switch=(switch, env_new))
        curves.append(ma(rew))
        final_pols.append(greedy_policy(Q))
    m_adapt = [evaluate(env_new, p)['reward'] for p in final_pols]
    log(f"Q-learning after adapting through the shift        : "
        f"{np.mean(m_adapt):.3f} ± {np.std(m_adapt):.3f} per day")
    log("=> VI needs the new model + full re-planning; QL adapts from experience.")

    C = np.array(curves)
    x = np.arange(C.shape[1])
    plt.figure(figsize=(8.5, 4.5))
    plt.plot(x, C.mean(0), color="tab:blue", label="Q-learning (eps = 0.1 fixed)")
    plt.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0),
                     color="tab:blue", alpha=0.25)
    plt.axvline(switch, color="gray", ls=":", label="tariff change")
    plt.hlines(m_stale['reward'], switch, x[-1], color="tab:red", ls="--",
               label=f"VI stale plan ({m_stale['reward']:.2f})")
    plt.hlines(m_fresh['reward'], switch, x[-1], color="tab:green", ls="--",
               label=f"VI re-planned ({m_fresh['reward']:.2f})")
    plt.xlabel("Episode")
    plt.ylabel("Reward per day (moving avg)")
    plt.title("Model-free adaptation to a tariff change")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig8_env_shift.png", dpi=150)
    plt.close()


# =============================================================== Experiment 5
def experiment_model_error(env, m_ql_rewards):
    log("")
    log("=" * 72)
    log("EXPERIMENT 5 — Planning with a WRONG model")
    log("=" * 72)
    log("VI plans on transition tables mixed with uniform noise, "
        "then is evaluated on the TRUE environment.")

    def noisy(T, e):
        return (1 - e) * T + e * (np.ones_like(T) / T.shape[-1])

    levels, scores = [0.0, 0.1, 0.2, 0.3, 0.5], []
    for e in levels:
        env_wrong = SolarBatteryEnv(solar_trans=noisy(SOLAR_TRANS, e),
                                    demand_trans=noisy(DEMAND_TRANS, e))
        Pw, Rw = env_wrong.build_model()
        _, pw, _ = value_iteration(Pw, Rw, GAMMA, 1e-6)
        r = evaluate(env, pw)['reward']
        scores.append(r)
        log(f"  model noise {int(e * 100):>3}% : VI reward on true env = {r:.3f}")
    ql_mu = float(np.mean(m_ql_rewards))
    log(f"  Q-learning (learns the true env directly)         = {ql_mu:.3f}")

    plt.figure(figsize=(7, 4))
    plt.plot([100 * e for e in levels], scores, "o-", label="VI with wrong model")
    plt.axhline(ql_mu, color="tab:orange", ls="--", label="Q-learning (model-free)")
    plt.xlabel("Transition-model noise (%)")
    plt.ylabel("Reward per day on the true environment")
    plt.title("Cost of model misspecification for model-based planning")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig9_model_error.png", dpi=150)
    plt.close()


# ==================================================================== run all
def main():
    t_start = time.time()
    env = SolarBatteryEnv()
    P, R = env.build_model()
    log(f"MDP built: {N_STATES} states, {N_A} actions, gamma = {GAMMA}")

    pi_vi, ql_pols, m_vi, m_ql = experiment_main(env, P, R)
    experiment_vi_convergence(P, R)
    experiment_hyperparams(env, m_vi['reward'])
    experiment_shift(env, pi_vi)
    experiment_model_error(env, [m['reward'] for m in m_ql])

    log("")
    log(f"Total runtime: {time.time() - t_start:.1f} s")
    with open("results.txt", "w") as f:
        f.write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
