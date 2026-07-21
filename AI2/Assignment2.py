import random
import math
import time
import csv
import os
from collections import defaultdict, deque
from enum import Enum

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SEED = 42          
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 1: DATA MODELS
# ─────────────────────────────────────────────────────────────────────────────

class VehicleType(Enum):
    BIKE = 0.5
    SEDAN = 1.0
    SUV = 1.3
    TRUCK = 1.5


class Priority(Enum):
    EMERGENCY = 1     # ambulance / fire  
    HIGH = 2          # police / government
    NORMAL = 3        # civilians


class Player:
  
    def __init__(self, pid, x, y, base_demand, deadline, rationality,
                 priority, vehicle_type, current_hour, rng):
        self.id = pid
        self.x, self.y = x, y
        self.base_demand = base_demand
        self.deadline = deadline
        self.rationality = rationality
        self.priority = priority
        self.vehicle_type = vehicle_type
        self.current_hour = current_hour

        # traffic factor from time of day 
        h = current_hour % 24
        if 7 <= h < 10:
            self.traffic_factor = 1.8       # morning rush
        elif 17 <= h < 20:
            self.traffic_factor = 2.0       # evening rush
        elif h >= 20 or h < 7:
            self.traffic_factor = 0.8       # night
        else:
            self.traffic_factor = 1.0

        # panic factor from irrationality
        if rationality < 0.3:
            panic = rng.uniform(1.2, 1.6)   # panic buying
        elif rationality < 0.6:
            panic = rng.uniform(1.0, 1.25)
        else:
            panic = 1.0

        # FIXED effective demand — deterministic for the rest of the run
        self.demand = int(base_demand * vehicle_type.value * panic)

    def __repr__(self):
        tag = {Priority.EMERGENCY: "EMERG", Priority.HIGH: "HIGH",
               Priority.NORMAL: "NORM"}[self.priority]
        return (f"P{self.id:02d}({self.x:.1f},{self.y:.1f}) demand={self.demand}L "
                f"deadline={self.deadline} [{tag}]")


class FuelStation:
    def __init__(self, sid, name, x, y, capacity, deployed, service_rate):
        self.id = sid
        self.name = name
        self.x, self.y = x, y
        self.capacity = capacity
        self.deployed = deployed
        self.service_rate = service_rate      # litres per time unit

    def __repr__(self):
        tag = "DEPLOYED" if self.deployed else "REAL"
        return f"S{self.id:02d}({self.name}) cap={self.capacity}L [{tag}]"


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 2: CSP FORMULATION  
# ─────────────────────────────────────────────────────────────────────────────

class FuelCrisisCSP:
    """
    V:  one variable per player  → which station serves them
    D:  D[p] = stations reachable within max_travel (pruned further by AC-3)
    C:  C1..C5 (see module docstring)
    """

    def __init__(self, players, stations, max_travel=6.0, fairness_cap=0.35):
        self.players = players
        self.stations = stations
        self.max_travel = max_travel
        self.fairness_cap = fairness_cap

        self._pmap = {p.id: p for p in players}
        self._smap = {s.id: s for s in stations}

        self.variables = [p.id for p in players]
        self.domains = self._initial_domains()

        # per-station max players allowed by fairness constraint C4
        self.max_per_station = max(1, int(fairness_cap * len(players)))

        # statistics
        self.constraint_checks = 0

    # ---------- geometry / timing ----------
    @staticmethod
    def _dist(x1, y1, x2, y2):
        return math.hypot(x1 - x2, y1 - y2)

    def travel_time(self, p, s):
        return self._dist(p.x, p.y, s.x, s.y) * p.traffic_factor

    def wait_time(self, sid, assignment):
        """Wait = (demand already queued at station) / service_rate."""
        s = self._smap[sid]
        queued = sum(self._pmap[pid].demand
                     for pid, sv in assignment.items() if sv == sid)
        return queued / s.service_rate

    # ---------- domains ----------
    def _initial_domains(self):
        domains = {}
        for p in self.players:
            reach = [s.id for s in self.stations
                     if self._dist(p.x, p.y, s.x, s.y) <= self.max_travel]
            if not reach:  # guarantee non-empty domain: nearest station
                reach = [min(self.stations,
                             key=lambda s: self._dist(p.x, p.y, s.x, s.y)).id]
            domains[p.id] = reach
        return domains

    # ---------- consistency check used by all systematic solvers ----------
    def is_consistent(self, assignment, pid, sid):
        """Would assigning pid → sid keep the partial assignment consistent?"""
        self.constraint_checks += 1
        p, s = self._pmap[pid], self._smap[sid]

        # C3: individual demand must fit the station at all
        if p.demand > s.capacity:
            return False

        # C1: total load on this station (existing + new) ≤ capacity
        load = p.demand
        count = 1
        for opid, osid in assignment.items():
            if osid == sid:
                load += self._pmap[opid].demand
                count += 1
        if load > s.capacity:
            return False

        # C4: fairness — station may not serve more than max_per_station players
        if count > self.max_per_station:
            return False

        # C2: deadline for THIS player (travel + wait including himself)
        #     (old code only checked this for emergencies → hidden violations)
        wait = load / s.service_rate
        if self.travel_time(p, s) + wait > p.deadline:
            return False

        # C2 (ripple): adding p must not push an already-assigned player at
        # this station past *their* deadline
        for opid, osid in assignment.items():
            if osid == sid:
                op = self._pmap[opid]
                if self.travel_time(op, s) + wait > op.deadline:
                    return False

        
        return True

    def is_complete(self, assignment):
        return len(assignment) == len(self.variables)

    def validate(self, assignment):
        """Return (valid, violations dict) checking C1..C5 on a full assignment."""
        v = defaultdict(list)

        load = defaultdict(int)
        count = defaultdict(int)
        for pid, sid in assignment.items():
            load[sid] += self._pmap[pid].demand
            count[sid] += 1

        for sid, tot in load.items():
            if tot > self._smap[sid].capacity:                       # C1
                v['C1_capacity'].append(sid)
        for pid, sid in assignment.items():
            p, s = self._pmap[pid], self._smap[sid]
            if p.demand > s.capacity:                                # C3
                v['C3_demand'].append(pid)
            wait = load[sid] / s.service_rate
            if self.travel_time(p, s) + wait > p.deadline:           # C2
                v['C2_deadline'].append(pid)
                if p.priority == Priority.EMERGENCY:                 # C5
                    v['C5_priority'].append(pid)
        for sid, c in count.items():
            if c > self.max_per_station:                             # C4
                v['C4_fairness'].append(sid)

        return (len(v) == 0), dict(v)

    def conflicts(self, assignment, pid, sid):
        """Number of constraint violations caused by pid → sid (for Min-Conflicts)."""
        p, s = self._pmap[pid], self._smap[sid]
        n = 0

        load = p.demand
        cnt = 1
        for opid, osid in assignment.items():
            if opid != pid and osid == sid:
                load += self._pmap[opid].demand
                cnt += 1

        if p.demand > s.capacity:
            n += 1
        if load > s.capacity:
            n += 1
        if cnt > self.max_per_station:
            n += 1
        wait = load / s.service_rate
        if self.travel_time(p, s) + wait > p.deadline:
            n += 2 if p.priority == Priority.EMERGENCY else 1   # C5 weighted
        return n

    def evaluate(self, assignment):
        m = {'total_assigned': len(assignment)}
        if not assignment:
            return m
        load = defaultdict(int)
        for pid, sid in assignment.items():
            load[sid] += self._pmap[pid].demand

        satisfied = 0
        travel_sum = 0.0
        weighted_cost = 0.0
        emer_tot = emer_ok = 0
        weights = {Priority.EMERGENCY: 10.0, Priority.HIGH: 5.0, Priority.NORMAL: 1.0}

        for pid, sid in assignment.items():
            p, s = self._pmap[pid], self._smap[sid]
            t = self.travel_time(p, s)
            w = load[sid] / s.service_rate
            travel_sum += t
            weighted_cost += t * weights[p.priority]
            ok = (t + w) <= p.deadline
            satisfied += ok
            if p.priority == Priority.EMERGENCY:
                emer_tot += 1
                emer_ok += ok

        util = [100.0 * load[s.id] / s.capacity for s in self.stations]
        m.update({
            'satisfaction_rate': round(100 * satisfied / len(assignment), 1),
            'deadline_violations': len(assignment) - satisfied,
            'avg_travel_time': round(travel_sum / len(assignment), 2),
            'avg_station_util': round(sum(util) / len(util), 1),
            'priority_weighted_cost': round(weighted_cost, 2),
            'emergency_satisfaction': round(100 * emer_ok / emer_tot, 1) if emer_tot else 100.0,
        })
        return m


def ac3(csp, domains=None, verbose=False):

    D = {v: list(vals) for v, vals in (domains or csp.domains).items()}
    revisions = 0

    # -- node consistency (unary pruning) --
    for pid in csp.variables:
        p = csp._pmap[pid]
        keep = []
        for sid in D[pid]:
            s = csp._smap[sid]
            if p.demand > s.capacity:
                revisions += 1
                continue
            best_wait = p.demand / s.service_rate   # alone at the pump
            if csp.travel_time(p, s) + best_wait > p.deadline:
                revisions += 1
                continue
            keep.append(sid)
        D[pid] = keep
        if not keep:
            return D, revisions, False

    # -- arc consistency on pairwise capacity --
    def revise(xi, xj):
        removed = False
        new = []
        for si in D[xi]:
            cap = csp._smap[si].capacity
            di = csp._pmap[xi].demand
            # exists a value for xj compatible with xi=si ?
            ok = any(sj != si or di + csp._pmap[xj].demand <= cap
                     for sj in D[xj])
            if ok:
                new.append(si)
            else:
                removed = True
        D[xi] = new
        return removed

    queue = deque((xi, xj) for xi in csp.variables
                  for xj in csp.variables if xi != xj)
    while queue:
        xi, xj = queue.popleft()
        if revise(xi, xj):
            revisions += 1
            if not D[xi]:
                return D, revisions, False
            for xk in csp.variables:
                if xk != xi and xk != xj:
                    queue.append((xk, xi))

    if verbose:
        before = sum(len(v) for v in csp.domains.values())
        after = sum(len(v) for v in D.values())
        print(f"    AC-3: domain values {before} → {after} "
              f"({revisions} revisions)")
    return D, revisions, True


class BacktrackingSolver:
  

    def __init__(self, csp, use_mrv=False, use_degree=False, use_lcv=False,
                 use_fc=False, use_ac3=False, max_time=30.0):
        self.csp = csp
        self.use_mrv = use_mrv
        self.use_degree = use_degree
        self.use_lcv = use_lcv
        self.use_fc = use_fc
        self.use_ac3 = use_ac3
        self.max_time = max_time
        self.backtracks = 0
        self.assignments_made = 0
        self.ac3_revisions = 0
        self._deadline = None

    # -- variable ordering --
    def _select_var(self, assignment, domains):
        unassigned = [v for v in self.csp.variables if v not in assignment]
        if not self.use_mrv:
            return unassigned[0]                       # static order
        if self.use_degree:
            # MRV, ties broken by Degree = number of unassigned players that
            # share at least one candidate station (higher degree first)
            def degree(v):
                mine = set(domains[v])
                return sum(1 for u in unassigned
                           if u != v and mine & set(domains[u]))
            return min(unassigned, key=lambda v: (len(domains[v]), -degree(v)))
        return min(unassigned, key=lambda v: len(domains[v]))

    # -- value ordering --
    def _order_values(self, var, assignment, domains):
        vals = list(domains[var])
        if not self.use_lcv:
            return vals
        p = self.csp._pmap[var]
        neighbours = [u for u in self.csp.variables
                      if u != var and u not in assignment]

        def eliminations(sid):
            # cheap LCV: how many neighbour options would sid knock out?
            cap_left = self.csp._smap[sid].capacity - p.demand
            n = 0
            for u in neighbours:
                if sid in domains[u] and self.csp._pmap[u].demand > cap_left:
                    n += 1
            return n
        vals.sort(key=eliminations)
        return vals

    # -- forward checking --
    def _forward_check(self, var, sid, assignment, domains):
        """Prune neighbour domains after var=sid; return pruned dict or None if wipeout."""
        pruned = defaultdict(list)
        p = self.csp._pmap[var]
        cap_left = self.csp._smap[sid].capacity - p.demand - sum(
            self.csp._pmap[opid].demand for opid, osid in assignment.items()
            if osid == sid and opid != var)
        cnt = sum(1 for osid in assignment.values() if osid == sid)
        for u in self.csp.variables:
            if u in assignment or u == var:
                continue
            if sid in domains[u]:
                up = self.csp._pmap[u]
                kill = (up.demand > cap_left) or (cnt + 1 > self.csp.max_per_station)
                if kill:
                    domains[u].remove(sid)
                    pruned[u].append(sid)
                    if not domains[u]:
                        # WIPEOUT — must undo partial prunes before failing,
                        # otherwise domains stay corrupted for sibling branches
                        self._restore(domains, pruned)
                        return None
        return pruned

    @staticmethod
    def _restore(domains, pruned):
        for u, vals in pruned.items():
            domains[u].extend(vals)

    # -- search --
    def _backtrack(self, assignment, domains):
        if time.time() > self._deadline_ts:
            raise TimeoutError
        if self.csp.is_complete(assignment):
            return assignment

        var = self._select_var(assignment, domains)
        for sid in self._order_values(var, assignment, domains):
            if self.csp.is_consistent(assignment, var, sid):
                assignment[var] = sid
                self.assignments_made += 1
                pruned = None
                ok = True
                if self.use_fc:
                    pruned = self._forward_check(var, sid, assignment, domains)
                    ok = pruned is not None
                if ok:
                    result = self._backtrack(assignment, domains)
                    if result is not None:
                        return result
                if pruned:
                    self._restore(domains, pruned)
                del assignment[var]
                self.backtracks += 1
        return None

    def solve(self):
        t0 = time.time()
        self._deadline_ts = t0 + self.max_time
        domains = {v: list(d) for v, d in self.csp.domains.items()}

        feasible = True
        if self.use_ac3:
            domains, self.ac3_revisions, feasible = ac3(self.csp, domains)

        solution = None
        timed_out = False
        if feasible:
            try:
                solution = self._backtrack({}, domains)
            except TimeoutError:
                timed_out = True

        elapsed = time.time() - t0
        return solution, {
            'solved': solution is not None,
            'timed_out': timed_out,
            'time_sec': elapsed,
            'backtracks': self.backtracks,
            'assignments': self.assignments_made,
            'constraint_checks': self.csp.constraint_checks,
            'ac3_revisions': self.ac3_revisions,
        }


class MinConflictsSolver:
    def __init__(self, csp, max_iters=20000, rng=None):
        self.csp = csp
        self.max_iters = max_iters
        self.rng = rng or random.Random(SEED)
        self.iterations = 0

    def _conflicted_vars(self, assignment):
        return [pid for pid, sid in assignment.items()
                if self.csp.conflicts(assignment, pid, sid) > 0]

    def _initial(self, greedy):
        """Greedy least-relative-load init (or random init for restarts)."""
        csp, rng = self.csp, self.rng
        assignment, load = {}, defaultdict(int)
        order = list(csp.variables)
        rng.shuffle(order)
        for pid in order:
            if greedy:
                sid = min(csp.domains[pid],
                          key=lambda s: (load[s] + csp._pmap[pid].demand)
                          / csp._smap[s].capacity)
            else:
                sid = rng.choice(csp.domains[pid])
            assignment[pid] = sid
            load[sid] += csp._pmap[pid].demand
        return assignment

    def solve(self, restarts=5, noise=0.08):
       
        t0 = time.time()
        csp, rng = self.csp, self.rng
        total_iters = 0
        per_restart = max(1, self.max_iters // restarts)

        for r in range(restarts):
            assignment = self._initial(greedy=(r == 0))
            for _ in range(per_restart):
                total_iters += 1
                conflicted = self._conflicted_vars(assignment)
                if not conflicted:
                    self.iterations = total_iters
                    valid, _ = csp.validate(assignment)
                    return (assignment if valid else None), {
                        'solved': valid, 'time_sec': time.time() - t0,
                        'iterations': total_iters, 'backtracks': 0}
                pid = rng.choice(conflicted)
                if rng.random() < noise:                     # random walk step
                    assignment[pid] = rng.choice(csp.domains[pid])
                else:                                        # min-conflicts step
                    scores = [(csp.conflicts(assignment, pid, sid),
                               rng.random(), sid) for sid in csp.domains[pid]]
                    _, _, assignment[pid] = min(scores)

        self.iterations = total_iters
        return None, {'solved': False, 'time_sec': time.time() - t0,
                      'iterations': total_iters, 'backtracks': 0}


class ScenarioGenerator:
   

    @staticmethod
    def generate(n_players=25, n_stations=35, grid=10.0, tightness=0.85,
                 max_travel=6.0, seed=SEED):
        rng = random.Random(seed)

        # ---- players (10% emergency, 30% high, rest normal) ----
        n_e = max(1, n_players // 10)
        n_h = max(1, n_players * 3 // 10)
        n_n = n_players - n_e - n_h
        players = []
        pid = 0
        specs = ([(Priority.EMERGENCY, (25, 40), (14, 20), (0.7, 1.0),
                   [VehicleType.SEDAN, VehicleType.SUV])] * n_e +
                 [(Priority.HIGH, (20, 35), (16, 26), (0.6, 0.9),
                   [VehicleType.SEDAN, VehicleType.SUV, VehicleType.TRUCK])] * n_h +
                 [(Priority.NORMAL, (15, 30), (20, 36), (0.2, 0.8),
                   list(VehicleType))] * n_n)
        for prio, dr, dl, ra, vts in specs:
            players.append(Player(
                pid=pid,
                x=rng.uniform(0, grid), y=rng.uniform(0, grid),
                base_demand=rng.randint(*dr),
                deadline=rng.randint(*dl),
                rationality=rng.uniform(*ra),
                priority=prio,
                vehicle_type=rng.choice(vts),
                current_hour=rng.randint(7, 20),
                rng=rng))
            pid += 1

        total_demand = sum(p.demand for p in players)
        max_demand = max(p.demand for p in players)
        floor = int(1.25 * max_demand)
        total_capacity = max(total_demand / tightness, n_stations * floor * 1.05)
        n_dep = int(n_stations * 0.3)
        weights = [1.5 if i < n_dep else 1.0 for i in range(n_stations)]
        wsum = sum(weights)
        stations = []
        for i in range(n_stations):
            cap = max(floor, int(total_capacity * weights[i] / wsum))
            stations.append(FuelStation(
                sid=i, name=(f"DEPLOYED_{i}" if i < n_dep else f"REAL_{i}"),
                x=rng.uniform(0, grid), y=rng.uniform(0, grid),
                capacity=cap, deployed=(i < n_dep),
                service_rate=100 if i < n_dep else 60))

        return players, stations


METHODS = [
    ("Backtracking (Baseline)",  dict()),
    ("BT + MRV",                 dict(use_mrv=True)),
    ("BT + MRV + Degree",        dict(use_mrv=True, use_degree=True)),
    ("BT + MRV + LCV",           dict(use_mrv=True, use_lcv=True)),
    ("BT + MRV + LCV + FC",      dict(use_mrv=True, use_lcv=True, use_fc=True)),
    ("BT + AC-3 + MRV + LCV",    dict(use_mrv=True, use_lcv=True, use_ac3=True)),
]


def run_benchmark(sizes=(5, 10, 20, 50, 100), trials=3, tightness=0.95,
                  fairness_cap=0.25, max_time=5.0,
                  csv_path=os.path.join(OUT_DIR, "results.csv")):
    """
    For each size × method × trial: solve a scarce instance, record metrics.
    Data stored to CSV 
    """
    rows = []
    print(f"\n{'='*80}\nBENCHMARK  (tightness={tightness}, {trials} trials/size)\n{'='*80}")

    for n in sizes:
       
        per_station = max(1, int(fairness_cap * n))
        n_stations = max(n // 3, math.ceil(n / per_station) + 2)
        print(f"\n--- {n} players / {n_stations} stations ---")
        for trial in range(trials):
            players, stations = ScenarioGenerator.generate(
                n_players=n, n_stations=n_stations,
                tightness=tightness, seed=SEED + trial * 1000 + n)

            for name, kw in METHODS:
                csp = FuelCrisisCSP(players, stations, fairness_cap=fairness_cap)
                solver = BacktrackingSolver(csp, max_time=max_time, **kw)
                sol, m = solver.solve()
                rows.append(dict(method=name, n_players=n, trial=trial,
                                 solved=int(m['solved']),
                                 time_sec=m['time_sec'],
                                 backtracks=m['backtracks'],
                                 iterations=0,
                                 constraint_checks=m['constraint_checks']))

            csp = FuelCrisisCSP(players, stations, fairness_cap=fairness_cap)
            mc = MinConflictsSolver(csp, rng=random.Random(SEED + trial))
            sol, m = mc.solve()
            rows.append(dict(method="Min-Conflicts (Local)", n_players=n,
                             trial=trial, solved=int(m['solved']),
                             time_sec=m['time_sec'], backtracks=0,
                             iterations=m['iterations'],
                             constraint_checks=0))

        # progress print for this size
        for name in [m[0] for m in METHODS] + ["Min-Conflicts (Local)"]:
            rs = [r for r in rows if r['method'] == name and r['n_players'] == n]
            t = sum(r['time_sec'] for r in rs) / len(rs)
            b = sum(r['backtracks'] for r in rs) / len(rs)
            sr = 100 * sum(r['solved'] for r in rs) / len(rs)
            it = sum(r['iterations'] for r in rs) / len(rs)
            print(f"  {name:26s} time={t*1000:9.2f}ms  backtracks={b:8.1f}  "
                  f"iters={it:7.1f}  success={sr:5.1f}%")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n✓ Raw data stored: {csv_path}  ({len(rows)} rows)")
    return rows


def _agg(rows, method, field):
    xs = sorted({r['n_players'] for r in rows})
    ys = []
    for n in xs:
        vals = [r[field] for r in rows if r['method'] == method and r['n_players'] == n]
        ys.append(sum(vals) / len(vals) if vals else 0)
    return xs, ys


def make_graphs(rows):
    methods = [m[0] for m in METHODS]
    all_methods = methods + ["Min-Conflicts (Local)"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_methods)))

    # G1: execution time, log-log
    plt.figure(figsize=(11, 6))
    for c, m in zip(colors, all_methods):
        xs, ys = _agg(rows, m, 'time_sec')
        plt.loglog(xs, [max(y, 1e-6) for y in ys], 'o-', color=c, label=m)
    plt.xlabel("Number of Variables (players)"); plt.ylabel("Time (s)")
    plt.title("G1. Execution Time vs Problem Size [log-log]")
    plt.legend(fontsize=8); plt.grid(True, which='both', alpha=0.3)
    plt.savefig(f"{OUT_DIR}/G1_time_loglog.png", dpi=130, bbox_inches='tight'); plt.close()

    # G2: backtracks (systematic only)
    plt.figure(figsize=(11, 6))
    for c, m in zip(colors, methods):
        xs, ys = _agg(rows, m, 'backtracks')
        plt.semilogx(xs, ys, 'o-', color=c, label=m)
    plt.xlabel("Number of Variables"); plt.ylabel("Avg Backtracks")
    plt.title("G2. Backtracks vs Problem Size (heuristics reduce search)")
    plt.legend(fontsize=8); plt.grid(True, alpha=0.3)
    plt.savefig(f"{OUT_DIR}/G2_backtracks.png", dpi=130, bbox_inches='tight'); plt.close()

    # G3: constraint checks
    plt.figure(figsize=(11, 6))
    for c, m in zip(colors, methods):
        xs, ys = _agg(rows, m, 'constraint_checks')
        plt.loglog(xs, [max(y, 1) for y in ys], 'o-', color=c, label=m)
    plt.xlabel("Number of Variables"); plt.ylabel("Avg Constraint Checks")
    plt.title("G3. Constraint Checks vs Problem Size [log-log]")
    plt.legend(fontsize=8); plt.grid(True, which='both', alpha=0.3)
    plt.savefig(f"{OUT_DIR}/G3_checks.png", dpi=130, bbox_inches='tight'); plt.close()

    # G4: success rate grouped bars
    sizes = sorted({r['n_players'] for r in rows})
    plt.figure(figsize=(12, 6))
    width = 0.8 / len(all_methods)
    for i, (c, m) in enumerate(zip(colors, all_methods)):
        xs, ys = _agg(rows, m, 'solved')
        plt.bar([j + i * width for j in range(len(sizes))],
                [100 * y for y in ys], width, color=c, label=m)
    plt.xticks([j + 0.4 for j in range(len(sizes))], sizes)
    plt.xlabel("Number of Variables"); plt.ylabel("Success Rate (%)")
    plt.title("G4. Success Rate by Method & Problem Size (within time limit)")
    plt.ylim(0, 118); plt.legend(fontsize=8, ncol=2); plt.grid(True, axis='y', alpha=0.3)
    plt.savefig(f"{OUT_DIR}/G4_success.png", dpi=130, bbox_inches='tight'); plt.close()

    # G5: min-conflicts iterations
    plt.figure(figsize=(11, 5))
    xs, ys = _agg(rows, "Min-Conflicts (Local)", 'iterations')
    plt.plot(xs, ys, 'X-', color='teal', lw=2)
    plt.xlabel("Number of Variables"); plt.ylabel("Iterations to Converge")
    plt.title("G5. Min-Conflicts Convergence vs Problem Size")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{OUT_DIR}/G5_minconflicts.png", dpi=130, bbox_inches='tight'); plt.close()

    # G6: systematic vs local at largest size
    n = sizes[-1]
    plt.figure(figsize=(11, 5))
    names, ts = [], []
    for m in all_methods:
        vals = [r['time_sec'] for r in rows if r['method'] == m and r['n_players'] == n]
        names.append(m); ts.append(1000 * sum(vals) / len(vals))
    plt.barh(names, ts, color=colors)
    plt.xlabel("Avg Time (ms)")
    plt.title(f"G6. Time Comparison at Largest Size ({n} variables)")
    plt.grid(True, axis='x', alpha=0.3)
    plt.savefig(f"{OUT_DIR}/G6_time_at_largest.png", dpi=130, bbox_inches='tight'); plt.close()

    print(f"✓ Graphs G1–G6 saved in {OUT_DIR}/")


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 9: SOLUTION MAP VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def visualize_solution(players, stations, solution, path=f"{OUT_DIR}/solution_map.png"):
    fig, ax = plt.subplots(figsize=(12, 10))
    pmap = {p.id: p for p in players}
    smap = {s.id: s for s in stations}

    # assignment lines first (under the markers)
    for pid, sid in solution.items():
        p, s = pmap[pid], smap[sid]
        ax.plot([p.x, s.x], [p.y, s.y], '--', color='gray', alpha=0.35, lw=0.8)

    used = set(solution.values())
    for s in stations:
        color = 'red' if s.deployed else 'royalblue'
        marker = '*' if s.deployed else 'o'
        size = 600 if s.id in used else 250
        alpha = 0.9 if s.id in used else 0.35
        ax.scatter(s.x, s.y, s=size, c=color, marker=marker,
                   alpha=alpha, edgecolors='black', lw=1.5, zorder=3)

    style = {Priority.EMERGENCY: ('crimson', '^', 220),
             Priority.HIGH: ('orange', 's', 160),
             Priority.NORMAL: ('gray', 'o', 120)}
    for p in players:
        c, m, sz = style[p.priority]
        ax.scatter(p.x, p.y, s=sz, c=c, marker=m, alpha=0.85,
                   edgecolors='black', lw=1, zorder=4)

    handles = [
        plt.scatter([], [], s=180, c='crimson', marker='^', label='Emergency'),
        plt.scatter([], [], s=140, c='orange', marker='s', label='High Priority'),
        plt.scatter([], [], s=110, c='gray', marker='o', label='Normal'),
        plt.scatter([], [], s=250, c='royalblue', marker='o', label='Real Station'),
        plt.scatter([], [], s=350, c='red', marker='*', label='Deployed Station'),
    ]
    ax.legend(handles=handles, loc='upper right', fontsize=10)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title("Fuel Crisis CSP — Assignment Solution\n"
                 "(unused stations faded; lines = player→station assignment)",
                 fontweight='bold')
    ax.grid(True, alpha=0.3); ax.set_aspect('equal')
    plt.tight_layout(); plt.savefig(path, dpi=140, bbox_inches='tight'); plt.close()
    print(f"✓ Solution map saved: {path}")


def main():
    random.seed(SEED)
    print("=" * 80)
    print("FUEL CRISIS CSP — IMPROVED PIPELINE (Lab Task 2)")
    print("=" * 80)

    # [1] Problem formulation
    print("\n[1] PROBLEM FORMULATION (V, D, C)")
    players, stations = ScenarioGenerator.generate(
        n_players=25, n_stations=8, tightness=0.95, seed=SEED)
    csp = FuelCrisisCSP(players, stations, max_travel=6.0, fairness_cap=0.25)
    dsize = [len(csp.domains[p.id]) for p in players]
    print(f"    Variables : {len(csp.variables)} players")
    print(f"    Domains   : avg {sum(dsize)/len(dsize):.1f} stations/player "
          f"(min {min(dsize)}, max {max(dsize)})")
    print(f"    Constraints: C1 capacity, C2 deadline, C3 demand, "
          f"C4 fairness (≤{csp.max_per_station} players/station), C5 priority")
    print(f"    Scarcity  : total demand {sum(p.demand for p in players)}L vs "
          f"capacity {sum(s.capacity for s in stations)}L")

    # [2] AC-3 preprocessing
    print("\n[2] AC-3 ARC CONSISTENCY (preprocessing)")
    pruned, revisions, feasible = ac3(csp, verbose=True)
    print(f"    Feasible after AC-3: {feasible}")

    # [3] Systematic search with heuristics
    print("\n[3] BACKTRACKING + AC-3 + MRV + Degree + LCV + Forward Checking")
    solver = BacktrackingSolver(csp, use_mrv=True, use_degree=True,
                                use_lcv=True, use_fc=True, use_ac3=True)
    solution, m = solver.solve()
    if solution:
        print(f"    ✓ SOLVED in {m['time_sec']*1000:.2f} ms | "
              f"backtracks={m['backtracks']} | checks={m['constraint_checks']}")
        valid, viol = csp.validate(solution)
        print(f"    ✓ Full validation of C1..C5: {'PASS' if valid else viol}")
        q = csp.evaluate(solution)
        print("    Quality:", ", ".join(f"{k}={v}" for k, v in q.items()))
        visualize_solution(players, stations, solution)
    else:
        print("    ✗ no solution (timed out or infeasible)")

    # [4] Local search
    print("\n[4] LOCAL SEARCH — MIN-CONFLICTS")
    csp2 = FuelCrisisCSP(players, stations, max_travel=6.0, fairness_cap=0.25)
    mc = MinConflictsSolver(csp2)
    sol2, m2 = mc.solve()
    if sol2:
        print(f"    ✓ SOLVED in {m2['time_sec']*1000:.2f} ms | "
              f"iterations={m2['iterations']}")
        q2 = csp2.evaluate(sol2)
        print("    Quality:", ", ".join(f"{k}={v}" for k, v in q2.items()))
    else:
        print(f"    ✗ did not converge in {mc.max_iters} iterations")

    # [5] Benchmark & data storage
    rows = run_benchmark(sizes=(5, 10, 20, 50, 100), trials=5)

    # [6] Graphs
    print("\n[6] GENERATING REPORT GRAPHS")
    make_graphs(rows)

    print("\nDONE — everything needed for the 7–8 page lab report is in ./output/")


if __name__ == "__main__":
    main()