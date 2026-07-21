import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

random.seed(42)                 

NAMES = [
    "mProject_1", "mProject_2", "mProject_3",       # 0,1,2  reproject (heavy)
    "mDiffFit_12", "mDiffFit_23",                   # 3,4    fit differences
    "mConcatFit", "mBgModel",                       # 5,6    aggregate + model
    "mBackground_1", "mBackground_2",               # 7,8    correct
    "mAdd",                                          # 9      co-add (needs cloud RAM)
]
SUCC = {0: [3, 7], 1: [3, 4, 8], 2: [4, 8], 3: [5], 4: [5],
        5: [6], 6: [7, 8], 7: [9], 8: [9], 9: []}
N = len(SUCC)
PRED = {t: [] for t in SUCC}
for u, ch in SUCC.items():
    for v in ch:
        PRED[v].append(u)

WORK = [8, 7, 8, 4, 4, 2, 3, 5, 5, 9]               # compute weight per task
MEM  = [8, 8, 8, 4, 4, 2, 3, 6, 6, 16]              # memory (GB) per task
DATA = {(0, 3): 5, (0, 7): 5, (1, 3): 5, (1, 4): 5, (1, 8): 5,
        (2, 4): 5, (2, 8): 5, (3, 5): 2, (4, 5): 2, (5, 6): 1,
        (6, 7): 2, (6, 8): 2, (7, 9): 6, (8, 9): 6}

MACHINES = [
    {"name": "Edge-0",  "speed": 1.0, "power": 1.0, "idle": 0.30, "mem": 8,  "kind": "edge"},
    {"name": "Edge-1",  "speed": 1.2, "power": 1.1, "idle": 0.35, "mem": 8,  "kind": "edge"},
    {"name": "Cloud-0", "speed": 3.0, "power": 4.0, "idle": 1.50, "mem": 64, "kind": "cloud"},
    {"name": "Cloud-1", "speed": 3.5, "power": 4.5, "idle": 1.70, "mem": 64, "kind": "cloud"},
]
M = len(MACHINES)
COMM = 0.4


def exec_time(task, machine):
    return WORK[task] / MACHINES[machine]["speed"]


def fits(task, machine):
    """Memory feasibility: the task must fit on the machine."""
    return MEM[task] <= MACHINES[machine]["mem"]


# ===========================================================================
# 2. EVALUATING A SCHEDULE  (makespan + energy)  -- used by ants and baselines
# ===========================================================================
def simulate(order, assign):
    """List-scheduling pass: place tasks in `order`, each at the earliest legal
    time (machine free AND parents' data arrived). Returns schedule, makespan,
    energy (active + windowed idle)."""
    finish = [0.0] * N
    machine_free = [0.0] * M
    busy = [0.0] * M
    first_start = [None] * M
    schedule = []
    active_energy = 0.0
    for task in order:
        mac = assign[task]
        ready_time = 0.0
        for p in PRED[task]:
            arr = finish[p] + (DATA[(p, task)] * COMM if assign[p] != mac else 0.0)
            ready_time = max(ready_time, arr)
        start = max(machine_free[mac], ready_time)
        dur = exec_time(task, mac)
        end = start + dur
        if first_start[mac] is None:
            first_start[mac] = start
        finish[task] = end
        machine_free[mac] = end
        busy[mac] += dur
        active_energy += dur * MACHINES[mac]["power"]
        schedule.append((task, mac, start, end))
    makespan = max(finish)
    idle_energy = sum(MACHINES[m]["idle"] * ((machine_free[m] - first_start[m]) - busy[m])
                      for m in range(M) if busy[m] > 0)
    return schedule, makespan, active_energy + idle_energy


# Topological order + reference values (all tasks on the fastest cloud node).
_topo, _done = [], [False] * N
while len(_topo) < N:
    for t in range(N):
        if not _done[t] and all(_done[p] for p in PRED[t]):
            _topo.append(t); _done[t] = True
_, _REF_MK, _REF_EN = simulate(_topo, [3] * N)


def cost(makespan, energy, w_time=0.5, w_energy=0.5):
    return w_time * (makespan / _REF_MK) + w_energy * (energy / _REF_EN)


#heuristic information
def build_eta(w_time=0.5, w_energy=0.5):
    eta = [[0.0] * M for _ in range(N)]
    for i in range(N):
        for k in range(M):
            if fits(i, k):
                t = exec_time(i, k)
                e = t * MACHINES[k]["power"]
                eta[i][k] = 1.0 / (w_time * t + w_energy * e)
    return eta


def roulette(items, weights):
    total = sum(weights)
    if total <= 0:
        return random.choice(items)
    r = random.uniform(0, total)
    acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if acc >= r:
            return it
    return items[-1]


def construct_ant(tau, eta, alpha, beta):
    """One ant builds a complete, valid schedule by local probabilistic choices.
    Returns its order, assignment, cost, and the (task, machine) pairs it used."""
    scheduled = [False] * N
    assign = [None] * N
    order, used = [], []
    for _ in range(N):
        ready = [i for i in range(N)
                 if not scheduled[i] and all(scheduled[p] for p in PRED[i])]
        cand = [(i, k) for i in ready for k in range(M) if fits(i, k)]
        weights = [(tau[i][k] ** alpha) * (eta[i][k] ** beta) for (i, k) in cand]
        i, k = roulette(cand, weights)
        assign[i] = k
        order.append(i)
        used.append((i, k))
        scheduled[i] = True
    _, mk, en = simulate(order, assign)
    return order, assign, cost(mk, en), used


def ant_colony(num_ants=40, iterations=120, alpha=1.0, beta=5.0,
               rho=0.12, Q=1.0, tau0=1.0, w_time=0.5, w_energy=0.5,
               snapshot_iters=None):
    """The colony loop. Each iteration: all ants build schedules, pheromone
    evaporates, and the best ants reinforce their trails. Logs per-iteration
    best-so-far / iteration-best / average / spread, and snapshots the pheromone
    table at requested iterations (for the convergence analysis)."""
    snapshot_iters = set(snapshot_iters or [])
    eta = build_eta(w_time, w_energy)
    tau = [[tau0] * M for _ in range(N)]
    best, best_cost = None, float("inf")
    hist_best, hist_itbest, hist_avg, hist_std = [], [], [], []
    first_avg, snapshots = None, {}

    def c(order, assign):
        _, mk, en = simulate(order, assign)
        return cost(mk, en, w_time, w_energy)

    for it in range(iterations):
        ants = [construct_ant(tau, eta, alpha, beta) for _ in range(num_ants)]
        costs = [c(o, a) for (o, a, _, _) in ants]
        avg = sum(costs) / len(costs)
        std = (sum((x - avg) ** 2 for x in costs) / len(costs)) ** 0.5
        if first_avg is None:
            first_avg = avg

        it_best_idx = min(range(num_ants), key=lambda j: costs[j])
        if costs[it_best_idx] < best_cost:
            best_cost, best = costs[it_best_idx], ants[it_best_idx]

        if it in snapshot_iters:                          # photograph BEFORE update
            snapshots[it] = [row[:] for row in tau]

        # --- stigmergy: evaporate everywhere, then reinforce good trails -------
        for i in range(N):
            for k in range(M):
                tau[i][k] *= (1 - rho)                    # evaporation
        for (i, k) in ants[it_best_idx][3]:               # iteration-best ant
            tau[i][k] += Q / costs[it_best_idx]           # reinforcement 
        for (i, k) in best[3]:                            # elitist: best-so-far
            tau[i][k] += Q / best_cost

        hist_best.append(best_cost)
        hist_itbest.append(costs[it_best_idx])
        hist_avg.append(avg)
        hist_std.append(std)

    return {"best": best, "best_cost": best_cost, "hist_best": hist_best,
            "hist_itbest": hist_itbest, "hist_avg": hist_avg, "hist_std": hist_std,
            "first_avg": first_avg, "snapshots": snapshots}


# ===========================================================================
# 4. BASELINES  (to prove the swarm adds value)
# ===========================================================================
def single_ant_baseline(trials=300, w_time=0.5, w_energy=0.5):
    """One ant, ALONE: flat pheromone (no colony has learned anything), so its
    choices come only from local instinct + randomness. Averaged over many lone
    ants. This is the 'an individual cannot solve it' number."""
    eta = build_eta(w_time, w_energy)
    tau = [[1.0] * M for _ in range(N)]
    total = 0.0
    for _ in range(trials):
        order, assign, _, _ = construct_ant(tau, eta, 1.0, 5.0)
        _, mk, en = simulate(order, assign)
        total += cost(mk, en, w_time, w_energy)
    return total / trials


def random_search(evaluations):
    """Best of many random feasible schedules -- the 'no learning' baseline."""
    best, best_cost = None, float("inf")
    for _ in range(evaluations):
        assign = [random.choice([k for k in range(M) if fits(i, k)]) for i in range(N)]
        _, mk, en = simulate(_topo, assign)
        c = cost(mk, en)
        if c < best_cost:
            best, best_cost = (_topo, assign), c
    return best, best_cost


def greedy_heft():
    """Greedy: each task onto the memory-feasible machine giving earliest finish.
    Time-only (ignores energy) -- the sensible heuristic for the swarm to beat."""
    order, finish, machine_free = [], [0.0] * N, [0.0] * M
    assign, scheduled = [0] * N, [False] * N
    for _ in range(N):
        ready = [t for t in range(N)
                 if not scheduled[t] and all(scheduled[p] for p in PRED[t])]
        task = ready[0]
        best_m, best_f = None, float("inf")
        for m in range(M):
            if not fits(task, m):
                continue
            rt = 0.0
            for p in PRED[task]:
                a = finish[p] + (DATA[(p, task)] * COMM if assign[p] != m else 0)
                rt = max(rt, a)
            f = max(machine_free[m], rt) + exec_time(task, m)
            if f < best_f:
                best_f, best_m = f, m
        assign[task], finish[task] = best_m, best_f
        machine_free[best_m] = best_f
        scheduled[task] = True
        order.append(task)
    return order, assign


# ===========================================================================
# 5. TRADE-OFF VIEW  (weight sweep -> approximate Pareto front)
# ===========================================================================
def pareto_sweep():
    pts = []
    for w in [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]:
        res = ant_colony(w_time=w, w_energy=1 - w)
        _, mk, en = simulate(res["best"][0], res["best"][1])
        pts.append((mk, en, w))
    return pts


def non_dominated(points):
    front = [(mk, en, w) for mk, en, w in points
             if not any(o_mk <= mk and o_en <= en and (o_mk < mk or o_en < en)
                        for o_mk, o_en, _ in points)]
    return sorted(front)


# ===========================================================================
# 6. RUN, REPORT, PLOT  (everything from this single file)
# ===========================================================================
if __name__ == "__main__":
    ANTS, ITERS = 40, 120
    SNAPS = [0, 5, 15, 40, 119]

    res = ant_colony(ANTS, ITERS, snapshot_iters=SNAPS)
    best, best_cost = res["best"], res["best_cost"]
    hist_best, hist_itbest = res["hist_best"], res["hist_itbest"]
    hist_avg, hist_std = res["hist_avg"], res["hist_std"]
    snapshots = res["snapshots"]

    rnd, rnd_cost = random_search(ANTS * ITERS)
    grd = greedy_heft(); grd_cost = cost(*simulate(grd[0], grd[1])[1:])
    single_cost = single_ant_baseline()

    # ---------------- individual vs collective (the headline) -----------------
    print("=" * 72)
    print("Ant Colony Optimization — Energy-Aware Edge-Cloud Workflow Scheduling")
    print(f"{N} tasks, {M} machines, {ANTS} ants x {ITERS} iterations")
    print("=" * 72)
    print("INDIVIDUAL vs COLLECTIVE  (lower score = better)")
    print(f"  {'Single Ant (alone)':22s}: {single_cost:6.3f}")
    print(f"  {'Random Search':22s}: {rnd_cost:6.3f}")
    print(f"  {'Greedy':22s}: {grd_cost:6.3f}")
    print(f"  {'Full Ant Colony':22s}: {best_cost:6.3f}")
    print(f"-> A single ant ({single_cost:.3f}) is no better than random search "
          f"({rnd_cost:.3f}); the colony ({best_cost:.3f}) is "
          f"{100*(single_cost-best_cost)/single_cost:.0f}% better. Intelligence is collective.")
    print("=" * 72)
    print("Best schedule found by the colony:")
    sched, _, _ = simulate(best[0], best[1])
    for t, m, s, e in sorted(sched):
        print(f"  {NAMES[t]:14s} ({MEM[t]:2d}GB) -> {MACHINES[m]['name']:8s} "
              f"start={s:5.2f} end={e:5.2f}")

    # ---------------- per-iteration convergence table -------------------------
    final = hist_best[-1]
    converged_at = next(i for i, v in enumerate(hist_best) if v <= final * 1.01)
    print("=" * 72)
    print("CONVERGENCE PER ITERATION")
    print(f"{'iter':>4} | {'best-so-far':>11} | {'iter-best':>9} | {'avg ant':>8} | "
          f"{'spread':>7} | {'Δbest':>7}")
    print("-" * 62)
    prev = None
    for it in [0, 1, 2, 3, 5, 10, 15, 20, 30, 50, 80, ITERS - 1]:
        d = "" if prev is None else f"{prev - hist_best[it]:+.3f}"
        print(f"{it:>4} | {hist_best[it]:>11.3f} | {hist_itbest[it]:>9.3f} | "
              f"{hist_avg[it]:>8.3f} | {hist_std[it]:>7.3f} | {d:>7}")
        prev = hist_best[it]
    print("-" * 62)
    print(f"Best-so-far within 1% of final ({final:.3f}) by iteration {converged_at}; "
          f"afterwards avg-ant and spread keep shrinking as the colony converges.")

    # ======================= FIGURES ==========================================
    # (1) method comparison bar chart
    methods = ["Single Ant\n(alone)", "Random\nSearch", "Greedy", "Full Ant\nColony"]
    scores = [single_cost, rnd_cost, grd_cost, best_cost]
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(methods, scores, color=["#C0504D", "#8C8C8C", "#E8A33D", "#4C9F70"],
                   edgecolor="black", width=0.62)
    for b, s in zip(bars, scores):
        plt.text(b.get_x() + b.get_width() / 2, s + 0.02, f"{s:.2f}",
                 ha="center", va="bottom", fontweight="bold")
    plt.axhline(single_cost, ls="--", color="#C0504D", alpha=0.5)
    plt.ylabel("Score  (lower is better)"); plt.ylim(0, max(scores) * 1.18)
    plt.title("A single ant ≈ random guessing; the COLONY is the optimizer")
    plt.tight_layout(); plt.savefig("comparison.png", dpi=120); plt.close()

    # (2) convergence vs baselines
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(hist_avg, lw=1.6, color="mediumpurple", label="average lone ant (per iter)")
    plt.plot(hist_best, lw=2.6, color="#1f4e79", label="colony best-so-far")
    plt.fill_between(range(len(hist_best)), hist_best, hist_avg, color="mediumpurple", alpha=0.12)
    plt.axhline(single_cost, ls="--", color="#C0504D", label=f"single ant alone ({single_cost:.2f})")
    plt.axhline(rnd_cost, ls="--", color="gray", label=f"random search ({rnd_cost:.2f})")
    plt.axhline(grd_cost, ls=":", color="#E8A33D", label=f"greedy ({grd_cost:.2f})")
    plt.xlabel("Iteration"); plt.ylabel("Cost (lower is better)")
    plt.title("Collective learning: simple agents, emergent optimization")
    plt.legend(fontsize=8, loc="upper right"); plt.tight_layout()
    plt.savefig("convergence.png", dpi=120); plt.close()

    # (3) annotated iteration convergence with phases
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.scatter(range(ITERS), hist_itbest, s=14, color="#c9b6e4",
               label="iteration-best ant (exploration)", zorder=2)
    ax.plot(hist_avg, color="mediumpurple", lw=1.4, label="average ant", zorder=3)
    ax.plot(hist_best, color="#1f4e79", lw=2.6, label="colony best-so-far", zorder=4)
    ax.axvspan(0, 8, color="#f2d5d5", alpha=0.5)
    ax.axvspan(8, converged_at if converged_at > 8 else 30, color="#f5ecd2", alpha=0.5)
    ax.axvspan(converged_at if converged_at > 8 else 30, ITERS, color="#d8ecd8", alpha=0.5)
    ymax = max(hist_itbest) * 1.02
    ax.text(4, ymax, "explore", ha="center", va="top", fontsize=9)
    ax.text(20, ymax, "reinforce", ha="center", va="top", fontsize=9)
    ax.text((max(converged_at, 30) + ITERS) / 2, ymax, "converge", ha="center", va="top", fontsize=9)
    ax.axvline(converged_at, ls=":", color="gray")
    ax.annotate(f"within 1% of final\nby iter {converged_at}",
                xy=(converged_at, hist_best[converged_at]),
                xytext=(converged_at + 12, hist_best[converged_at] + 0.12),
                arrowprops=dict(arrowstyle="->", color="gray"), fontsize=8)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Cost (lower is better)")
    ax.set_title("How each iteration helps: explore → reinforce → converge")
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout(); plt.savefig("iteration_convergence.png", dpi=120); plt.close()

    # (4) pheromone-table evolution (the mechanism)
    vmax = max(max(r) for snap in snapshots.values() for r in snap)
    fig, axes = plt.subplots(1, len(SNAPS), figsize=(3.0 * len(SNAPS), 4.2))
    mach_names = [m["name"] for m in MACHINES]
    for ax, it in zip(axes, SNAPS):
        im = ax.imshow(snapshots[it], cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
        ax.set_title(f"iteration {it}", fontsize=10)
        ax.set_xticks(range(M)); ax.set_xticklabels(mach_names, rotation=45, fontsize=7)
        if ax is axes[0]:
            ax.set_yticks(range(N)); ax.set_yticklabels([f"T{t}" for t in range(N)], fontsize=7)
            ax.set_ylabel("task")
        else:
            ax.set_yticks([])
    fig.suptitle("Pheromone over time: flat at first, then trails concentrate on good task→machine choices",
                 fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.7, label="pheromone τ")
    plt.savefig("pheromone_evolution.png", dpi=120); plt.close()

    # (5) Gantt of the best schedule
    plt.figure(figsize=(9, 4))
    colors = {"edge": "#4C9F70", "cloud": "#3B6EA5"}
    for t, m, s, e in sched:
        plt.barh(m, e - s, left=s, height=0.6, color=colors[MACHINES[m]["kind"]], edgecolor="black")
        plt.text((s + e) / 2, m, f"T{t}", ha="center", va="center",
                 color="white", fontweight="bold", fontsize=8)
    plt.yticks(range(M), [mm["name"] for mm in MACHINES])
    plt.xlabel("Time")
    plt.title("Best schedule (Gantt) — green=edge, blue=cloud   [T0..T9 = pipeline stages]")
    plt.tight_layout(); plt.savefig("gantt.png", dpi=120); plt.close()

    # (6) time-vs-energy trade-off
    pts = pareto_sweep(); front = non_dominated(pts)
    plt.figure(figsize=(7, 5))
    plt.scatter([p[0] for p in pts], [p[1] for p in pts], c="lightgray", s=60,
                label="colony runs (various weights)")
    plt.plot([p[0] for p in front], [p[1] for p in front], "-o", color="crimson",
             label="approx. Pareto front")
    plt.xlabel("Makespan (time)"); plt.ylabel("Energy")
    plt.title("Time vs Energy trade-off (weight sweep)")
    plt.legend(); plt.tight_layout(); plt.savefig("pareto.png", dpi=120); plt.close()

    print("\nSaved: comparison.png, convergence.png, iteration_convergence.png,")
    print("       pheromone_evolution.png, gantt.png, pareto.png")
