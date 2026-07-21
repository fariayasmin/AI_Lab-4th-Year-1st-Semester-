import osmnx as ox
import networkx as nx
import random
import heapq
import math
import matplotlib.pyplot as plt
from collections import deque
import time
import sys

sys.setrecursionlimit(5000)
random.seed(42)  # reproducible results for the report


center = (23.7337, 90.3928)  # Dhaka University
G = ox.graph_from_point(center, dist=2000, network_type='drive')
G = nx.convert_node_labels_to_integers(G)


SPEED_BY_TYPE = {
    'motorway': 16.7, 'trunk': 13.9, 'primary': 11.1,      # 60/50/40 km/h
    'secondary': 9.7, 'tertiary': 8.3,                     # 35/30 km/h
    'residential': 6.9, 'unclassified': 6.9,               # 25 km/h
    'living_street': 4.2, 'service': 4.2                   # 15 km/h
}
DEFAULT_SPEED = 6.9

# Base risk by road class (big roads in Dhaka: fast but accident-prone;
# small alleys: crime/encroachment risk). Random noise = daily variation.
BASE_RISK = {
    'motorway': 3, 'trunk': 3, 'primary': 2, 'secondary': 2,
    'tertiary': 2, 'residential': 3, 'living_street': 4, 'service': 4
}

def road_type(data):
    hw = data.get('highway', 'residential')
    if isinstance(hw, list):
        hw = hw[0]
    return hw if hw in SPEED_BY_TYPE else 'residential'

V_MAX = max(SPEED_BY_TYPE.values())   # fastest possible speed anywhere
R_MIN = 1                             # minimum possible risk level

for u, v, k, data in G.edges(keys=True, data=True):
    rt = road_type(data)
    length = data.get('length', 1.0)                    # meters
    congestion = random.uniform(1.0, 2.0)               # 1 = free flow, 2 = jam
    speed = SPEED_BY_TYPE.get(rt, DEFAULT_SPEED)

    data['congestion'] = congestion
    data['risk'] = min(5, max(1, BASE_RISK.get(rt, 3) + random.randint(-1, 1)))
    data['time'] = (length / speed) * congestion        # seconds (realistic!)
    # RISK EXPOSURE: danger level x how long you are exposed to it.
    # A risky 500 m road must cost more than a risky 50 m alley.
    data['risk_exposure'] = data['risk'] * (length / 100.0)

# ================================
# 4. IMPROVED EVALUATION (COST) FUNCTION
#    C(u,v) = alpha * time + beta * risk_exposure
# ================================
ALPHA = 1.0   # weight for travel time
BETA = 2.0    # weight for safety

def edge_data(u, v):
    """Cheapest parallel edge between u and v (G is a MultiDiGraph)."""
    return min(G[u][v].values(),
               key=lambda d: ALPHA * d['time'] + BETA * d['risk_exposure'])

def cost(u, v):
    d = edge_data(u, v)
    return ALPHA * d['time'] + BETA * d['risk_exposure']

# ================================
# 5. IMPROVED HEURISTICS
# ================================
# --- 5a. Haversine great-circle distance in METERS (not degrees!) ---
def haversine(a, b):
    lat1, lon1 = math.radians(G.nodes[a]['y']), math.radians(G.nodes[a]['x'])
    lat2, lon2 = math.radians(G.nodes[b]['y']), math.radians(G.nodes[b]['x'])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def h_scaled(n, goal):
    d = haversine(n, goal)
    return d * (ALPHA / V_MAX + BETA * R_MIN / 100.0)


def h_manhattan(n, goal):
    # dx: distance moving only east-west, dy: only north-south
    lat_n, lon_n = G.nodes[n]['y'], G.nodes[n]['x']
    lat_g, lon_g = G.nodes[goal]['y'], G.nodes[goal]['x']
    # temporary fake points sharing one coordinate
    import math as _m
    R = 6371000
    dy = _m.radians(abs(lat_g - lat_n)) * R
    dx = _m.radians(abs(lon_g - lon_n)) * R * _m.cos(_m.radians((lat_n + lat_g) / 2))
    d = dx + dy
    return d * (ALPHA / V_MAX + BETA * R_MIN / 100.0)

def weight_fn(u, v, d):
    dd = min(d.values(), key=lambda x: ALPHA * x['time'] + BETA * x['risk_exposure']) \
        if isinstance(d, dict) and 0 in d else d
    return ALPHA * dd['time'] + BETA * dd['risk_exposure']

def _multi_weight(u, v, d):
    # networkx passes the dict of parallel edges for MultiDiGraph
    best = min(d.values(), key=lambda x: ALPHA * x['time'] + BETA * x['risk_exposure'])
    return ALPHA * best['time'] + BETA * best['risk_exposure']

class LandmarkHeuristic:
    def __init__(self, graph, n_landmarks=6):
        nodes = list(graph.nodes)
        # farthest-point selection: spread landmarks across the map border
        self.landmarks = [random.choice(nodes)]
        for _ in range(n_landmarks - 1):
            far = max(nodes, key=lambda n: min(haversine(n, l) for l in self.landmarks))
            self.landmarks.append(far)
        # cost-to-all-nodes from each landmark (undirected view so the
        # bound is valid in both directions on one-way streets)
        UG = graph.to_undirected(as_view=True)
        self.dist = []
        for L in self.landmarks:
            self.dist.append(nx.single_source_dijkstra_path_length(
                UG, L, weight=_multi_weight))

    def __call__(self, n, goal):
        best = 0.0
        for dl in self.dist:
            if n in dl and goal in dl:
                est = abs(dl[goal] - dl[n])
                if est > best:
                    best = est
        return best

print("Precomputing landmark heuristic (one-time cost)...")
h_landmark = LandmarkHeuristic(G, n_landmarks=6)

# ================================
# 6. BFS
# ================================
def bfs(start, goal):
    visited = {start}
    queue = deque([start])
    parent = {start: None}
    explored = 0
    while queue:
        node = queue.popleft()
        explored += 1
        if node == goal:
            return reconstruct(parent, goal), explored
        for nbr in G.neighbors(node):
            if nbr not in visited:
                visited.add(nbr)
                parent[nbr] = node
                queue.append(nbr)
    return None, explored

def reconstruct(parent, goal):
    path, n = [], goal
    while n is not None:
        path.append(n)
        n = parent[n]
    return path[::-1]

# ================================
# 7. DFS
# ================================
def dfs(start, goal):
    stack = [start]
    parent = {start: None}
    visited = {start}
    explored = 0
    while stack:
        node = stack.pop()
        explored += 1
        if node == goal:
            return reconstruct(parent, goal), explored
        for nbr in G.neighbors(node):
            if nbr not in visited:
                visited.add(nbr)
                parent[nbr] = node
                stack.append(nbr)
    return None, explored

# ================================
# 8. DLS
# ================================
def dls(node, goal, limit, path, explored, visited_depths=None):
    if visited_depths is None:
        visited_depths = {node: 0}
    explored[0] += 1
    if node == goal:
        return path
    if limit <= 0:
        return None
    for nbr in G.neighbors(node):
        current_depth = len(path)
        if nbr not in visited_depths or visited_depths[nbr] > current_depth:
            visited_depths[nbr] = current_depth
            res = dls(nbr, goal, limit - 1, path + [nbr], explored, visited_depths)
            if res:
                return res
    return None

# ================================
# 9. IDS
# ================================
def ids(start, goal, max_depth=1000):
    explored_total = 0
    for depth in range(max_depth):
        explored = [0]
        path = dls(start, goal, depth, [start], explored, {start: 0})
        explored_total += explored[0]
        if path:
            return path, explored_total
    return None, explored_total

# ================================
# 10. UCS  (optimality baseline)
# ================================
def ucs(start, goal):
    pq = [(0.0, start)]
    parent = {start: None}
    best_g = {start: 0.0}
    visited = set()
    explored = 0
    while pq:
        g, node = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        explored += 1
        if node == goal:
            return reconstruct(parent, goal), g, explored
        for nbr in G.neighbors(node):
            ng = g + cost(node, nbr)
            if nbr not in best_g or ng < best_g[nbr]:
                best_g[nbr] = ng
                parent[nbr] = node
                heapq.heappush(pq, (ng, nbr))
    return None, None, explored

# ================================
# 11. BIDIRECTIONAL BFS
# ================================
def bidirectional(start, goal):
    if start == goal:
        return [start], 1
    q1, q2 = deque([start]), deque([goal])
    p1, p2 = {start: None}, {goal: None}
    explored = 0

    def build(meet):
        a, n = [], meet
        while n is not None:
            a.append(n); n = p1[n]
        a = a[::-1]
        n = p2[meet]
        while n is not None:
            a.append(n); n = p2[n]
        return a

    while q1 and q2:
        for q, mine, other in ((q1, p1, p2), (q2, p2, p1)):
            if not q:
                continue
            node = q.popleft()
            explored += 1
            for nbr in G.neighbors(node):
                if nbr not in mine:
                    mine[nbr] = node
                    if nbr in other:
                        return build(nbr), explored
                    q.append(nbr)
    return None, explored

# ================================
# 12. GREEDY BEST-FIRST (takes any heuristic)
# ================================
def greedy(start, goal, h=h_scaled):
    pq = [(h(start, goal), start)]
    parent = {start: None}
    visited = set()
    explored = 0
    while pq:
        _, node = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        explored += 1
        if node == goal:
            return reconstruct(parent, goal), explored
        for nbr in G.neighbors(node):
            if nbr not in visited and nbr not in parent:
                parent[nbr] = node
                heapq.heappush(pq, (h(nbr, goal), nbr))
    return None, explored

# ================================
# 13. A* SEARCH (takes any heuristic, optional weight w for Weighted A*)
# ================================
def astar(start, goal, h=h_scaled, w=1.0):
    pq = [(w * h(start, goal), 0.0, start)]
    parent = {start: None}
    best_g = {start: 0.0}
    visited = set()
    explored = 0
    while pq:
        f, g, node = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        explored += 1
        if node == goal:
            return reconstruct(parent, goal), g, explored
        for nbr in G.neighbors(node):
            ng = g + cost(node, nbr)
            if nbr not in best_g or ng < best_g[nbr]:
                best_g[nbr] = ng
                parent[nbr] = node
                heapq.heappush(pq, (ng + w * h(nbr, goal), ng, nbr))
    return None, None, explored

# ================================
# 14. PATH METRICS (for richer report tables)
# ================================
def path_metrics(path):
    if not path or len(path) < 2:
        return {}
    t = r = c = 0.0
    for u, v in zip(path, path[1:]):
        d = edge_data(u, v)
        t += d['time']
        r += d['risk_exposure']
        c += ALPHA * d['time'] + BETA * d['risk_exposure']
    return {'travel_time_s': round(t, 1),
            'risk_exposure': round(r, 1),
            'total_cost': round(c, 2)}

# ================================
# 15. VISUALIZATION
# ================================
def plot_individual_paths(results):
    for algo, res in results.items():
        if not res['path']:
            continue
        fig = plt.figure(figsize=(14, 11))
        ax = plt.subplot(111)
        ox.plot_graph(G, show=False, close=False, node_size=0,
                      edge_color='lightgray', edge_linewidth=0.5, ax=ax)
        xs = [G.nodes[n]['x'] for n in res['path']]
        ys = [G.nodes[n]['y'] for n in res['path']]
        ax.plot(xs, ys, 'r-', linewidth=5, label='Path', zorder=3, alpha=0.8)
        ax.scatter(xs[0], ys[0], c='lime', s=400, label='START', zorder=5,
                   edgecolors='darkgreen', linewidths=3, marker='o')
        ax.annotate('START', xy=(xs[0], ys[0]), xytext=(15, 15),
                    textcoords='offset points', fontsize=11, fontweight='bold',
                    color='darkgreen',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lime',
                              alpha=0.8, edgecolor='darkgreen', linewidth=2),
                    arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2))
        ax.scatter(xs[-1], ys[-1], c='yellow', s=400, label='GOAL', zorder=5,
                   edgecolors='darkred', linewidths=3, marker='s')
        ax.annotate('GOAL', xy=(xs[-1], ys[-1]), xytext=(15, -25),
                    textcoords='offset points', fontsize=11, fontweight='bold',
                    color='darkred',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow',
                              alpha=0.8, edgecolor='darkred', linewidth=2),
                    arrowprops=dict(arrowstyle='->', color='darkred', lw=2))
        m = path_metrics(res['path'])
        fig.text(0.5, 0.97, f'{algo.upper()} Algorithm', ha='center',
                 fontsize=18, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue',
                           edgecolor='black', linewidth=2))
        stats = (f'Path: {len(res["path"])} nodes | Explored: {res["explored"]} | '
                 f'Time: {res["time"]:.4f}s | Travel: {m.get("travel_time_s","-")}s | '
                 f'RiskExp: {m.get("risk_exposure","-")} | Cost: {m.get("total_cost","-")}')
        fig.text(0.5, 0.93, stats, ha='center', fontsize=11, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow', alpha=0.8))
        ax.legend(fontsize=13, loc='upper right', framealpha=0.95)
        ax.set_aspect('equal')
        plt.subplots_adjust(top=0.91)
        fname = f'{algo.lower().replace("*","star").replace(" ","_")}_path.png'
        plt.savefig(fname, dpi=300, bbox_inches='tight')
        print(f"   saved {fname}")
        plt.close('all')

def plot_complexity_analysis(complexity_results):
    algorithms = list(complexity_results.keys())
    avg_explored = [sum(d['explored']) / len(d['explored'])
                    for d in complexity_results.values()]
    avg_time = [sum(d['time']) / len(d['time'])
                for d in complexity_results.values()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    b1 = ax1.bar(algorithms, avg_explored, color='skyblue', alpha=0.8)
    ax1.set_title('Space Complexity - Avg Nodes Explored', fontweight='bold')
    ax1.set_ylabel('Average Nodes Explored', fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', alpha=0.3)
    for bar, val in zip(b1, avg_explored):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{val:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    b2 = ax2.bar(algorithms, avg_time, color='lightcoral', alpha=0.8)
    ax2.set_title('Time Complexity - Avg Execution Time', fontweight='bold')
    ax2.set_ylabel('Average Time (s)', fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(axis='y', alpha=0.3)
    for bar, val in zip(b2, avg_time):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig('complexity_analysis.png', dpi=300, bbox_inches='tight')
    plt.close('all')

# ================================
# 16. NEW: HEURISTIC COMPARISON EXPERIMENT
#     (this is the section that answers sir's criticism)
# ================================
def old_euclidean(a, b):  # kept ONLY to demonstrate why it was bad
    x1, y1 = G.nodes[a]['x'], G.nodes[a]['y']
    x2, y2 = G.nodes[b]['x'], G.nodes[b]['y']
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

def heuristic_comparison(pairs):
    variants = {
        'UCS (baseline)': lambda s, g: ucs(s, g),
        'A* old Euclidean(deg)': lambda s, g: astar(s, g, h=old_euclidean),
        'A* Scaled Haversine': lambda s, g: astar(s, g, h=h_scaled),
        'A* Manhattan (class)': lambda s, g: astar(s, g, h=h_manhattan),
        'A* Landmark (ALT)': lambda s, g: astar(s, g, h=h_landmark),
        'Weighted A* (w=1.5)': lambda s, g: astar(s, g, h=h_scaled, w=1.5),
    }
    agg = {k: {'explored': 0, 'cost': 0.0, 'optimal_hits': 0, 'n': 0}
           for k in variants}
    for s, g in pairs:
        base_path, base_cost, _ = ucs(s, g)
        if base_path is None:
            continue
        for name, fn in variants.items():
            path, c, explored = fn(s, g)
            if path is None:
                continue
            a = agg[name]
            a['explored'] += explored
            a['cost'] += c
            a['n'] += 1
            if abs(c - base_cost) < 1e-6:
                a['optimal_hits'] += 1

    print(f"\n{'Variant':<24}{'AvgExplored':>12}{'AvgCost':>12}{'Optimal%':>10}")
    rows = []
    for name, a in agg.items():
        if a['n'] == 0:
            continue
        row = (name, a['explored']/a['n'], a['cost']/a['n'],
               100.0*a['optimal_hits']/a['n'])
        rows.append(row)
        print(f"{row[0]:<24}{row[1]:>12.1f}{row[2]:>12.2f}{row[3]:>9.0f}%")

    names = [r[0] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.bar(names, [r[1] for r in rows], color='mediumseagreen', alpha=0.85)
    ax1.set_title('Avg Nodes Explored per Heuristic', fontweight='bold')
    ax1.tick_params(axis='x', rotation=30)
    ax1.grid(axis='y', alpha=0.3)
    ax2.bar(names, [r[3] for r in rows], color='steelblue', alpha=0.85)
    ax2.set_title('% of Runs Returning the Optimal Cost', fontweight='bold')
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis='x', rotation=30)
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('heuristic_comparison.png', dpi=300, bbox_inches='tight')
    plt.close('all')
    print("saved heuristic_comparison.png")

# ================================
# 17. RUN ALL ALGORITHMS
# ================================
def run_algorithms(start, goal, include_slow=True):
    results = {}

    t0 = time.time(); path, explored = bfs(start, goal)
    results['BFS'] = {'path': path, 'explored': explored, 'time': time.time()-t0}

    t0 = time.time(); path, explored = dfs(start, goal)
    results['DFS'] = {'path': path, 'explored': explored, 'time': time.time()-t0}

    if include_slow:
        t0 = time.time(); e = [0]
        path = dls(start, goal, 1000, [start], e)
        results['DLS'] = {'path': path, 'explored': e[0], 'time': time.time()-t0}

        t0 = time.time(); path, explored = ids(start, goal)
        results['IDS'] = {'path': path, 'explored': explored, 'time': time.time()-t0}

    t0 = time.time(); path, c, explored = ucs(start, goal)
    results['UCS'] = {'path': path, 'cost': c, 'explored': explored, 'time': time.time()-t0}

    t0 = time.time(); path, explored = bidirectional(start, goal)
    results['Bidirectional'] = {'path': path, 'explored': explored, 'time': time.time()-t0}

    t0 = time.time(); path, explored = greedy(start, goal, h=h_scaled)
    results['Greedy'] = {'path': path, 'explored': explored, 'time': time.time()-t0}

    t0 = time.time(); path, c, explored = astar(start, goal, h=h_scaled)
    results['A*'] = {'path': path, 'cost': c, 'explored': explored, 'time': time.time()-t0}

    t0 = time.time(); path, c, explored = astar(start, goal, h=h_landmark)
    results['A* (ALT)'] = {'path': path, 'cost': c, 'explored': explored, 'time': time.time()-t0}

    return results

# ================================
# 18. WEIGHT (BETA) IMPACT ANALYSIS
# ================================
def plot_risk_weight_impact(start, goal):
    global BETA
    beta_values = [0.1, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5]
    ge, ae, ac, apl, atime, arisk = [], [], [], [], [], []
    original = BETA
    for b in beta_values:
        BETA = b
        p1, e1 = greedy(start, goal, h=h_scaled)
        p2, c2, e2 = astar(start, goal, h=h_scaled)
        m = path_metrics(p2)
        ge.append(e1); ae.append(e2); ac.append(c2 or 0)
        apl.append(len(p2) if p2 else 0)
        atime.append(m.get('travel_time_s', 0))
        arisk.append(m.get('risk_exposure', 0))
    BETA = original

    fig = plt.figure(figsize=(18, 12))
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(beta_values, ge, 'o-', label='Greedy'); ax1.plot(beta_values, ae, 's-', label='A*')
    ax1.set_title('Nodes Explored vs β', fontweight='bold'); ax1.set_xlabel('β'); ax1.legend(); ax1.grid(alpha=0.3)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(beta_values, ac, 'o-'); ax2.set_title('A* Total Cost vs β', fontweight='bold')
    ax2.set_xlabel('β'); ax2.grid(alpha=0.3)
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(beta_values, atime, 'o-', label='Travel time (s)')
    ax3.set_title('A* Travel Time vs β (safety costs time)', fontweight='bold')
    ax3.set_xlabel('β'); ax3.legend(); ax3.grid(alpha=0.3)
    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(beta_values, arisk, '^-', color='crimson', label='Risk exposure')
    ax4.set_title('A* Risk Exposure vs β (higher β → safer path)', fontweight='bold')
    ax4.set_xlabel('β'); ax4.legend(); ax4.grid(alpha=0.3)
    plt.suptitle('Impact of Safety Weight (β) with the Improved Cost Function',
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('risk_weight_impact_detailed.png', dpi=300, bbox_inches='tight')
    plt.close('all')

# ================================
# 19. MAIN
# ================================
if __name__ == "__main__":
    nodes = list(G.nodes)
    print(f"Graph: {len(nodes)} nodes, {len(G.edges)} edges")

    start = random.choice(nodes)
    goal = random.choice(nodes)
    print(f"Start: {start}  Goal: {goal}")

    results = run_algorithms(start, goal)

    print("\n--- ALGORITHM RESULTS ---")
    for algo, res in results.items():
        m = path_metrics(res['path'])
        print(f"{algo}: len={len(res['path']) if res['path'] else 0}, "
              f"explored={res['explored']}, time={res['time']:.4f}s, "
              f"cost={m.get('total_cost','-')}, travel={m.get('travel_time_s','-')}s, "
              f"riskExp={m.get('risk_exposure','-')}")

    print("\nGenerating path visualizations...")
    plot_individual_paths(results)

    # ---- complexity over 100 random pairs (skip slow DLS/IDS variants
    #      only if you are in a hurry: include_slow=False) ----
    print("\n--- COMPLEXITY ANALYSIS (100 random pairs) ---")
    num_tests = 100
    complexity = None
    for _ in range(num_tests):
        s, g = random.choice(nodes), random.choice(nodes)
        res = run_algorithms(s, g)
        if complexity is None:
            complexity = {a: {'explored': [], 'time': []} for a in res}
        for a, r in res.items():
            complexity[a]['explored'].append(r['explored'])
            complexity[a]['time'].append(r['time'])
    for a, d in complexity.items():
        print(f"{a}: avg explored={sum(d['explored'])/num_tests:.1f}, "
              f"avg time={sum(d['time'])/num_tests:.4f}s")
    plot_complexity_analysis(complexity)

    # ---- the key new experiment: heuristic quality ----
    print("\n--- HEURISTIC COMPARISON (30 random pairs) ---")
    pairs = [(random.choice(nodes), random.choice(nodes)) for _ in range(30)]
    heuristic_comparison(pairs)

    # ---- beta impact ----
    print("\n--- IMPACT OF SAFETY WEIGHT (beta) ---")
    plot_risk_weight_impact(start, goal)
    print("Done.")