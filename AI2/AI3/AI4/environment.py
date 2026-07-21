import numpy as np

# ----------------------------------------------------------------- dimensions
N_B, N_S, N_D, N_H, N_A = 5, 3, 3, 24, 4
N_STATES = N_B * N_S * N_D * N_H

SOLAR_UNITS  = (0, 1, 2)          # Low / Medium / High solar generation per hour
DEMAND_UNITS = (0, 1, 2)          # Low / Medium / High household demand per hour
BATT_MAX, CHG_LIM, DIS_LIM = N_B - 1, 2, 2   # capacity 4 units, 2 units/hour rate

ACTION_NAMES = ["Store+Grid", "Sell+Grid", "Store+Batt", "Sell+Batt"]
#                 (surplus -> store?, deficit -> battery?)
ACTION_SPEC  = {0: (True, False), 1: (False, False),
                2: (True, True),  3: (False, True)}

# ------------------------------------------------------------- time structure
BLOCK_NAMES = ["Night", "Morning", "Afternoon", "Evening"]

def hour_block(h):
    """Map hour 0-23 to a time-of-day block."""
    if h < 6 or h >= 22:
        return 0                     # Night   22:00-06:00
    if h < 12:
        return 1                     # Morning 06:00-12:00
    if h < 17:
        return 2                     # Afternoon 12:00-17:00
    return 3                         # Evening 17:00-22:00  (demand peak)

# Time-of-Use tariff: buy price per unit, indexed by block.
DEFAULT_PRICES = [0.10, 0.20, 0.20, 0.35]   # evening peak (baseline tariff)
SHIFTED_PRICES = [0.10, 0.20, 0.35, 0.15]   # tariff reform: peak moves to afternoon

# P(solar' | solar, block of the NEXT hour) — weather variability is absorbed
# into these probabilities, keeping the observed state exactly Markov.
SOLAR_TRANS = np.array([
    [[1.00, 0.00, 0.00], [1.00, 0.00, 0.00], [1.00, 0.00, 0.00]],  # Night: no sun
    [[0.30, 0.55, 0.15], [0.10, 0.50, 0.40], [0.05, 0.35, 0.60]],  # Morning: rising
    [[0.20, 0.40, 0.40], [0.10, 0.40, 0.50], [0.05, 0.25, 0.70]],  # Afternoon: strong
    [[0.90, 0.10, 0.00], [0.60, 0.35, 0.05], [0.40, 0.45, 0.15]],  # Evening: fading
])

# P(demand' | demand, block of the NEXT hour)
DEMAND_TRANS = np.array([
    [[0.80, 0.18, 0.02], [0.55, 0.40, 0.05], [0.45, 0.40, 0.15]],  # Night: low
    [[0.30, 0.50, 0.20], [0.20, 0.55, 0.25], [0.15, 0.45, 0.40]],  # Morning
    [[0.35, 0.45, 0.20], [0.25, 0.50, 0.25], [0.20, 0.45, 0.35]],  # Afternoon
    [[0.10, 0.35, 0.55], [0.05, 0.30, 0.65], [0.05, 0.20, 0.75]],  # Evening: peak
])

# ----------------------------------------------------------- state <-> index
def encode(b, s, d, h):
    return ((b * N_S + s) * N_D + d) * N_H + h

def decode(i):
    h = i % N_H; i //= N_H
    d = i % N_D; i //= N_D
    s = i % N_S; b = i // N_S
    return b, s, d, h


class SolarBatteryEnv:
    def __init__(self, buy_prices=None, sell_ratio=0.7, wear_cost=0.05,
                 solar_trans=SOLAR_TRANS, demand_trans=DEMAND_TRANS):
        self.buy_prices  = np.array(DEFAULT_PRICES if buy_prices is None else buy_prices)
        self.sell_ratio  = sell_ratio           # feed-in tariff = 70% of buy price
        self.wear        = wear_cost            # $ per unit of battery throughput
        self.solar_trans  = np.array(solar_trans)
        self.demand_trans = np.array(demand_trans)
        self._precompute()

    # ------------------------------------------------ deterministic energy flow
    def _flows(self, b, su, du, action):
        """Energy bookkeeping for one hour. Demand is always met."""
        store, batt = ACTION_SPEC[action]
        ch = dis = sold = buy = 0
        net = su - du                                   # solar surplus (+) / deficit (-)
        if net >= 0:
            if store:
                ch   = min(net, CHG_LIM, BATT_MAX - b)  # what the battery can absorb
                sold = net - ch                         # overflow is sold anyway
            else:
                sold = net
        else:
            deficit = -net
            if batt:
                dis = min(deficit, DIS_LIM, b)          # what the battery can supply
                buy = deficit - dis                     # remainder from the grid
            else:
                buy = deficit
        return ch, dis, sold, buy

    def _precompute(self):
        """Tabulate reward and deterministic parts for every (state, action)."""
        S, A = N_STATES, N_A
        self.R    = np.zeros((S, A))          # immediate reward
        self.BN   = np.zeros((S, A), int)     # next battery level (deterministic)
        self.CH   = np.zeros((S, A)); self.DIS  = np.zeros((S, A))
        self.SOLD = np.zeros((S, A)); self.BUY  = np.zeros((S, A))
        self.SU   = np.zeros(S, int); self.DU = np.zeros(S, int)
        self.SLV  = np.zeros(S, int); self.DLV = np.zeros(S, int)
        self.PRICE = np.zeros(S)              # buy price at this state's hour
        self.H2   = np.zeros(S, int)          # next hour
        self.HB2  = np.zeros(S, int)          # block of next hour
        for i in range(S):
            b, s, d, h = decode(i)
            su, du = SOLAR_UNITS[s], DEMAND_UNITS[d]
            bp = self.buy_prices[hour_block(h)]
            self.SU[i], self.DU[i] = su, du
            self.SLV[i], self.DLV[i] = s, d
            self.PRICE[i] = bp
            self.H2[i]  = (h + 1) % N_H
            self.HB2[i] = hour_block(self.H2[i])
            for a in range(A):
                ch, dis, sold, buy = self._flows(b, su, du, a)
                self.CH[i, a], self.DIS[i, a]  = ch, dis
                self.SOLD[i, a], self.BUY[i, a] = sold, buy
                self.BN[i, a] = b + ch - dis
                self.R[i, a]  = (sold * self.sell_ratio * bp   # feed-in revenue
                                 - buy * bp                    # grid purchase
                                 - self.wear * (ch + dis))     # battery wear
        # cumulative tables for fast sampling in step()
        self.solar_cum  = np.cumsum(self.solar_trans,  axis=2)
        self.demand_cum = np.cumsum(self.demand_trans, axis=2)

    # ================= MODEL INTERFACE — used ONLY by Value Iteration =========
    def build_model(self):
        """Return the full MDP: P[a, s, s'] and R[a, s].

        Factored construction:
            P(s'|s,a) = 1[b' = f(b,s,d,a)] * P(solar'|solar, block')
                        * P(demand'|demand, block') * 1[h' = h+1]
        """
        P = np.zeros((N_A, N_STATES, N_STATES))
        for i in range(N_STATES):
            b, s, d, h = decode(i)
            h2 = (h + 1) % N_H
            blk2 = hour_block(h2)
            ps, pd = self.solar_trans[blk2, s], self.demand_trans[blk2, d]
            for a in range(N_A):
                b2 = self.BN[i, a]
                for s2 in range(N_S):
                    if ps[s2] == 0.0:
                        continue
                    for d2 in range(N_D):
                        if pd[d2] == 0.0:
                            continue
                        P[a, i, encode(b2, s2, d2, h2)] += ps[s2] * pd[d2]
        return P, self.R.T.copy()             # R with shape (A, S)

    # ============== SIMULATOR INTERFACE — the ONLY thing Q-learning sees ======
    def reset(self, rng):
        """Start of a day: midnight, no sun, half-charged battery."""
        u = rng.random()
        d = 0 if u < 0.70 else (1 if u < 0.95 else 2)
        self._s = encode(2, 0, d, 0)
        return self._s

    def step(self, action, rng):
        i = self._s
        r = self.R[i, action]
        blk2 = self.HB2[i]
        s2 = int(np.searchsorted(self.solar_cum[blk2, self.SLV[i]],  rng.random()))
        d2 = int(np.searchsorted(self.demand_cum[blk2, self.DLV[i]], rng.random()))
        self._s = ((self.BN[i, action] * N_S + s2) * N_D + d2) * N_H + self.H2[i]
        return self._s, r
