"""Multi-source match prediction model.

Each source gives a pair of expected goals (home, away):
  1. Sportradar match model - its win/draw/loss chances, turned into expected
     goals by fitting an independent-Poisson score grid.
  2. Season xG model - each team's attack and defence from season xG for and
     against (per game, shrunk toward league average), with home advantage.
  3. Table & form model - points per game gap plus home advantage, over the
     league's average goals.
  4. Opta supercomputer - its win/draw/loss chances, fitted like (1), when published.
The final expected goals are a weighted average of the sources. Every result
(win chances, scorelines, totals, margins, both-teams-score, goal timing) comes
from the final score grid, and each source's own win chances are kept for comparison.

Goal timing uses a typical top-flight split of goals across 15-minute periods.
"""
import json, math, sys
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
from inputs import FIXTURES, STANDINGS, NEWS, XG, XG_SOURCES, OPTA, SHORT

MAXG = 10
# Typical share of goals per 15-minute period (stoppage time included in 45 and 90).
PERIODS = ["0-15", "16-30", "31-45", "46-60", "61-75", "76-90"]
SHARE = np.array([0.13, 0.15, 0.17, 0.16, 0.18, 0.21])
MYT = timezone(timedelta(hours=8))
HOME_ADV = 1.10      # home teams create ~10% more, away teams ~8% less
AWAY_ADV = 0.92
SHRINK = 5           # games of league-average added to each team's xG record
WEIGHTS = {"sportradar": 0.45, "xg": 0.35, "table": 0.20}
WEIGHTS_OPTA = {"sportradar": 0.35, "opta": 0.25, "xg": 0.25, "table": 0.15}
LEAGUE_OF = {f[2]: f[0] for f in FIXTURES} | {f[3]: f[0] for f in FIXTURES}
LEAGUE_MEAN = {}
for t, (g, f, a) in XG.items():
    lg = LEAGUE_OF.get(t)
    if lg:
        LEAGUE_MEAN.setdefault(lg, []).append(f / g)
LEAGUE_MEAN = {k: sum(v) / len(v) for k, v in LEAGUE_MEAN.items()}


def grid(lh, la):
    h = poisson.pmf(np.arange(MAXG + 1), lh)
    a = poisson.pmf(np.arange(MAXG + 1), la)
    g = np.outer(h, a)
    return g / g.sum()


def outcome(g):
    return np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()


def fit(pH, pD, pA):
    t = np.array([pH, pD, pA]) / (pH + pD + pA)

    def loss(x):
        lh, la = np.exp(x)
        return float(((np.array(outcome(grid(lh, la))) - t) ** 2).sum())

    best = None
    for s in [(0.3, 0.0), (0.0, 0.0), (0.5, -0.5), (-0.5, 0.5)]:
        r = minimize(loss, s, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return tuple(np.exp(best.x))


def xg_model(lg, home, away):
    m = LEAGUE_MEAN[lg]
    def rate(t):
        g, f, a = XG[t]
        att = (f + SHRINK * m) / (g + SHRINK) / m
        dfn = (a + SHRINK * m) / (g + SHRINK) / m
        return att, dfn
    ah, dh = rate(home)
    aa, da = rate(away)
    return m * ah * da * HOME_ADV, m * aa * dh * AWAY_ADV


def table_model(lg, hs, as_):
    ppg_h = hs[4] / (hs[1] + hs[2] + hs[3])
    ppg_a = as_[4] / (as_[1] + as_[2] + as_[3])
    total = 2 * LEAGUE_MEAN.get(lg, 1.4)
    sup = 0.75 * (ppg_h - ppg_a) + 0.30
    return max(0.2, (total + sup) / 2), max(0.2, (total - sup) / 2)


def ordinal(n):
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def pct(x):
    return round(100 * float(x), 1)


rows = []
for (lg, ko, home, away, pH, pD, pA) in FIXTURES:
    hs, as_ = STANDINGS[home], STANDINGS[away]
    key = f"{home}|{away}"
    src = {"sportradar": fit(pH, pD, pA), "table": table_model(lg, hs, as_)}
    if home in XG and away in XG and lg in LEAGUE_MEAN:
        src["xg"] = xg_model(lg, home, away)
    if key in OPTA:
        src["opta"] = fit(*OPTA[key])
    W = WEIGHTS_OPTA if "opta" in src else WEIGHTS
    wsum = sum(W[k] for k in src)  # renormalise when a source is missing
    lh = sum(W[k] * src[k][0] for k in src) / wsum
    la = sum(W[k] * src[k][1] for k in src) / wsum
    g = grid(lh, la)
    mH, mD, mA = outcome(g)
    sp = {}  # each source's own win/draw/loss chances
    for k, (a1, b1) in src.items():
        sp[k] = outcome(grid(a1, b1))
    sp["sportradar"] = tuple(np.array([pH, pD, pA]) / (pH + pD + pA))
    if "opta" in src:
        sp["opta"] = tuple(np.array(OPTA[key]) / sum(OPTA[key]))
    tot = np.zeros(2 * MAXG + 1)
    margin = {}
    for i in range(MAXG + 1):
        for j in range(MAXG + 1):
            tot[i + j] += g[i, j]
            d = i - j
            margin[d] = margin.get(d, 0) + g[i, j]
    order = np.dstack(np.unravel_index(np.argsort(-g.ravel()), g.shape))[0]
    top = [(int(i), int(j), float(g[i, j])) for i, j in order[:5]]

    probs = {"Home win": mH, "Draw": mD, "Away win": mA}
    pick = max(probs, key=probs.get)
    pickp = probs[pick]
    conf_i = 2 if pickp >= 0.60 else (1 if pickp >= 0.45 else 0)
    idx = ["Home win", "Draw", "Away win"].index(pick)
    picks = [max(range(3), key=lambda i: v[i]) for v in sp.values()]
    spread = max(v[idx] for v in sp.values()) - min(v[idx] for v in sp.values())
    if all(p == idx for p in picks) and spread < 0.12:
        agree = "Sources agree"
    elif all(p == idx for p in picks) and spread < 0.22:
        agree = "Sources mostly agree"
    else:
        agree = "Sources disagree"
        conf_i = max(0, conf_i - 1)
    conf = ["Low", "Medium", "High"][conf_i]
    pick_team = home if pick == "Home win" else (away if pick == "Away win" else "Draw")
    # predicted score: most likely scoreline within the predicted outcome
    for i, j, p in [(int(i), int(j), g[i, j]) for i, j in order]:
        if (pick == "Home win" and i > j) or (pick == "Draw" and i == j) or (pick == "Away win" and j > i):
            pred = f"{i}-{j}"
            break

    lam = lh + la
    exp_period = lam * SHARE
    p_goal_1h = 1 - math.exp(-lam * SHARE[:3].sum())
    p_goal_2h = 1 - math.exp(-lam * SHARE[3:].sum())
    p_goal_by30 = 1 - math.exp(-lam * SHARE[:2].sum())
    # expected minute of first goal, given there is one (piecewise-constant rate)
    rates = lam * SHARE / 15.0
    surv, num = 1.0, 0.0
    for k, r in enumerate(rates):
        a0 = 15 * k
        for m in range(15):
            t = a0 + m + 0.5
            pm = surv * (1 - math.exp(-r))
            num += pm * t
            surv *= math.exp(-r)
    first_min = num / (1 - surv)
    p_home_first = lh / lam * (1 - math.exp(-lam))

    hp = hs[1] + hs[2] + hs[3]
    ap = as_[1] + as_[2] + as_[3]
    kdt = datetime.fromisoformat(ko.replace("Z", "+00:00")).astimezone(MYT)

    # Short written analysis built from the numbers
    gap = abs(hs[0] - as_[0])
    fav, dog = (home, away) if lh >= la else (away, home)
    lines = []
    if pick == "Draw":
        lines.append(f"Too close to call: the blended model leans slightly to a draw.")
    else:
        lines.append(f"{pick_team} are favourites ({pct(pickp)}%), confidence {conf.lower()}.")
    names = {"sportradar": "Sportradar", "xg": "the xG model", "table": "the table model", "opta": "Opta"}
    if agree == "Sources disagree":
        others = [names[k] for k, v in sp.items() if max(range(3), key=lambda i: v[i]) != idx]
        lines.append(f"Treat with care: {', '.join(others) or 'some sources'} see this differently.")
    else:
        lines.append(f"{agree} ({len(sp)} sources, {round(100*spread)}-point spread on this result).")
    hx = XG.get(home)
    ax = XG.get(away)
    if hx and ax:
        lines.append(f"Season xG per game — {home}: {hx[1]/hx[0]:.2f} created, {hx[2]/hx[0]:.2f} allowed; {away}: {ax[1]/ax[0]:.2f} created, {ax[2]/ax[0]:.2f} allowed.")
    lines.append(f"League table: {home} {ordinal(hs[0])} on {hs[4]} pts ({hs[4]/hp:.2f} per game) vs {away} {ordinal(as_[0])} on {as_[4]} pts ({as_[4]/ap:.2f} per game).")
    lines.append(f"Last match — {home}: {hs[5]}; {away}: {as_[5]}.")
    if lam >= 3.0:
        lines.append(f"Expect goals: {lam:.1f} projected in total, over 2.5 goals is {pct(1 - tot[:3].sum())}% likely.")
    elif lam <= 2.3:
        lines.append(f"Projected as a tight, low-scoring game ({lam:.1f} goals expected).")
    else:
        lines.append(f"About {lam:.1f} goals expected in total.")
    analysis = " ".join(l for l in lines if l)

    rows.append({
        "id": f"{home}|{away}",
        "league": lg,
        "kickoff_utc": ko,
        "kickoff_myt": kdt.strftime("%a %d %b, %I:%M %p").replace(" 0", " "),
        "day_myt": kdt.strftime("%a %d %b"),
        "home": home, "away": away,
        "home_short": SHORT.get(home, home), "away_short": SHORT.get(away, away),
        "home_rank": hs[0], "away_rank": as_[0],
        "home_record": f"{hs[1]}W {hs[2]}D {hs[3]}L", "away_record": f"{as_[1]}W {as_[2]}D {as_[3]}L",
        "home_pts": hs[4], "away_pts": as_[4],
        "home_ppg": round(hs[4] / hp, 2), "away_ppg": round(as_[4] / ap, 2),
        "home_last": hs[5], "away_last": as_[5],
        "p_home": pct(mH), "p_draw": pct(mD), "p_away": pct(mA),
        "agree": agree, "spread": round(100 * spread, 1), "n_sources": len(sp),
        "sr_home": pct(sp["sportradar"][0]), "sr_draw": pct(sp["sportradar"][1]), "sr_away": pct(sp["sportradar"][2]),
        "xgm_home": pct(sp["xg"][0]) if "xg" in sp else None, "xgm_draw": pct(sp["xg"][1]) if "xg" in sp else None, "xgm_away": pct(sp["xg"][2]) if "xg" in sp else None,
        "tab_home": pct(sp["table"][0]), "tab_draw": pct(sp["table"][1]), "tab_away": pct(sp["table"][2]),
        "opta_home": pct(sp["opta"][0]) if "opta" in sp else None, "opta_draw": pct(sp["opta"][1]) if "opta" in sp else None, "opta_away": pct(sp["opta"][2]) if "opta" in sp else None,
        "sr_xg": f"{src['sportradar'][0]:.2f}-{src['sportradar'][1]:.2f}", "xgm_xg": f"{src['xg'][0]:.2f}-{src['xg'][1]:.2f}" if "xg" in src else None, "tab_xg": f"{src['table'][0]:.2f}-{src['table'][1]:.2f}",
        "home_xg_pg": round(hx[1] / hx[0], 2) if hx else None, "home_xga_pg": round(hx[2] / hx[0], 2) if hx else None,
        "away_xg_pg": round(ax[1] / ax[0], 2) if ax else None, "away_xga_pg": round(ax[2] / ax[0], 2) if ax else None,
        "xg_source": XG_SOURCES.get(lg, "not available for this match"),
        "pick": pick, "pick_team": pick_team, "pick_conf": conf,
        "predicted_score": pred,
        "xg_home": round(lh, 2), "xg_away": round(la, 2), "xg_total": round(lam, 2),
        "p_over_1_5": pct(1 - tot[:2].sum()), "p_over_2_5": pct(1 - tot[:3].sum()), "p_over_3_5": pct(1 - tot[:4].sum()),
        "p_btts": pct((1 - g[0, :].sum()) - g[1:, 0].sum()),
        "p_nil_nil": pct(g[0, 0]),
        "goals_0": pct(tot[0]), "goals_1": pct(tot[1]), "goals_2": pct(tot[2]), "goals_3": pct(tot[3]), "goals_4": pct(tot[4]), "goals_5plus": pct(tot[5:].sum()),
        "score1": f"{top[0][0]}-{top[0][1]}", "score1_p": pct(top[0][2]),
        "score2": f"{top[1][0]}-{top[1][1]}", "score2_p": pct(top[1][2]),
        "score3": f"{top[2][0]}-{top[2][1]}", "score3_p": pct(top[2][2]),
        "score4": f"{top[3][0]}-{top[3][1]}", "score4_p": pct(top[3][2]),
        "score5": f"{top[4][0]}-{top[4][1]}", "score5_p": pct(top[4][2]),
        "m_home3": pct(sum(v for d, v in margin.items() if d >= 3)), "m_home2": pct(margin.get(2, 0)), "m_home1": pct(margin.get(1, 0)),
        "m_draw": pct(margin.get(0, 0)),
        "m_away1": pct(margin.get(-1, 0)), "m_away2": pct(margin.get(-2, 0)), "m_away3": pct(sum(v for d, v in margin.items() if d <= -3)),
        "p_goal_1h": pct(p_goal_1h), "p_goal_2h": pct(p_goal_2h), "p_goal_by30": pct(p_goal_by30),
        "first_goal_min": round(first_min), "p_home_scores_first": pct(p_home_first), "p_away_scores_first": pct(la / lam * (1 - math.exp(-lam))),
        "t_0_15": round(float(exp_period[0]), 2), "t_16_30": round(float(exp_period[1]), 2), "t_31_45": round(float(exp_period[2]), 2),
        "t_46_60": round(float(exp_period[3]), 2), "t_61_75": round(float(exp_period[4]), 2), "t_76_90": round(float(exp_period[5]), 2),
        "news": NEWS.get(f"{home}|{away}", "No significant absences found in this week's reports — check team news close to kickoff."),
        "analysis": analysis,
    })

rows.sort(key=lambda r: r["kickoff_utc"])
src = open(__file__).read()
out = {
    "rows": rows,
    "meta": [
        {"label": "model.py", "value": src, "type": "code", "lang": "python"},
        {"label": "Inputs", "value": "Fixtures, standings and Sportradar win chances from the Sportradar feed; season xG tables: " + "; ".join(sorted(set(XG_SOURCES.values()))) + "; Opta supercomputer match predictions where published (" + str(len(OPTA)) + " matches); team news from club and press reports gathered on the build date"},
        {"label": "Built", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    ],
}
json.dump(out, open("predictions.json", "w"), ensure_ascii=False, indent=1)
print(len(rows), "matches")
for r in rows:
    print(f'{r["home_short"]:>12} v {r["away_short"]:<12} SR {r["sr_home"]:>4}/{r["sr_draw"]:>4}/{r["sr_away"]:>4}  xG {str(r["xgm_home"]):>4}/{str(r["xgm_draw"]):>4}/{str(r["xgm_away"]):>4}  TAB {r["tab_home"]:>4}/{r["tab_draw"]:>4}/{r["tab_away"]:>4}  => {r["p_home"]:>4}/{r["p_draw"]:>4}/{r["p_away"]:>4} {r["predicted_score"]} {r["pick_conf"]:<6} {r["agree"]}')
