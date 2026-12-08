"""
WeekendETH Straddle: pages for zembihf.xyz (Strategies > Crypto, next to CandleCTA ETH).

  python3 site/build_site.py        # backtest to the latest data + live Deribit index/DVOL -> results/site/...
  python3 site/deploy_site.py --dry-run
  python3 site/deploy_site.py

Writes
  results/site/Strategies/WeekendETH/index.html          full report (logic, sizing, backtest, risk, every weekend)
  results/site/Strategies/WeekendETH/status/index.html   what is on now (book, indicators we wait on, YTD/QTD, trades)
  results/site/desk_card.json, desk_entry.json           numbers for the strategies card and the front-page desk card
  results/site/book.json                                 the model book behind both pages

Model book: $100,000 on 27 Mar 2021, compounding (each leg is sized off the current account). Same rules and prices as
report/build_weekend_report.py. Refresh the data first:
  python3 -c "import sim.data as d; d.refresh_history()" && python3 sim/fetch_daily_iv.py
"""
from __future__ import annotations

import datetime as dt
import html
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "report"))
from build_weekend_report import build  # noqa: E402
from run_daily_vol import OPT_FEE, bs  # noqa: E402

CAP = 100_000.0
NAME, ID, BASE = "WeekendETH Straddle", "weekend-eth", "/Strategies/WeekendETH/"
SUB = "Sell Saturday straddle · buy Sunday straddle · 3% hedge"
OUT = os.path.join(ROOT, "results", "site")
CSS = open(os.path.join(ROOT, "site", "site.css")).read()
M = "\u2212"
LIVE = "https://www.deribit.com/api/v2/public/"


# ------------------------------------------------------------------ formatting
def pct(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if abs(x) < 0.5 * 10 ** -d:
        x = 0.0
    s = "+" if (sign and x > 0) else (M if x < 0 else "")
    return f"{s}{abs(x):.{d}f}%"


def usd(x, d=0, sign=False):
    if abs(x) < 0.5 * 10 ** -d:
        x = 0.0
    s = ("+" if x > 0 else "") if sign else ""
    s = M if x < 0 else s
    return f"{s}${abs(x):,.{d}f}"


def num(x, d=0):
    return (M if x < 0 else "") + f"{abs(x):,.{d}f}"


def cls(x):
    return "pos" if x > 0 else ("neg" if x < 0 else "")


MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def dstr(s, dow=False):
    d = pd.Timestamp(s)
    return (d.strftime("%a ") if dow else "") + f"{d.day} {MON[d.month - 1]} {d.year}"


def hh(h):
    return f"{(8 + int(h)) % 24:02d}:00"


def tag(d):
    return f"{d.day}{MON[d.month - 1].upper()}{d.strftime('%y')}"


def esc(s):
    return html.escape(str(s), quote=True)


# ------------------------------------------------------------------ live market (index, DVOL, listed expiries)
def live():
    def get(q):
        with urllib.request.urlopen(LIVE + q, timeout=20) as r:
            return json.load(r)["result"]
    out = dict(now=dt.datetime.now(dt.UTC))
    try:
        out["eth"] = float(get("get_index_price?index_name=eth_usd")["index_price"])
        t1 = int(out["now"].timestamp() * 1000)
        dv = get(f"get_volatility_index_data?currency=ETH&start_timestamp={t1 - 6 * 3600_000}&end_timestamp={t1}&resolution=3600")["data"]
        out["dvol"] = float(dv[-1][4]) if dv else None
        ins = get("get_instruments?currency=ETH&kind=option&expired=false")
        out["expiries"] = sorted({i["instrument_name"].split("-")[1] for i in ins})
    except Exception as e:  # page still builds from the backtest alone
        print("live data unavailable:", e)
    return out


# ------------------------------------------------------------------ model book
def make_book():
    data, r, days, paths = build(CAP, extras=True)
    W = pd.DataFrame(data["weeks"])
    W["hnet"] = W.hpnl - W.hcost
    W["satpct"] = W.satpnl / W.eq0 * 100
    W["sunpct"] = np.where(W.sun_eq0.notna(), W.sunpnl / W.sun_eq0 * 100, 0.0)
    W["optpct"] = W.opt / W.eq0 * 100
    S = data["stats"]
    e = r["equity"]
    full = W[W.sun_S0.notna()]
    last = full.iloc[-1]
    marked = pd.Timestamp(last.sun) + pd.Timedelta(days=1)             # Monday 08:00 settlement of the last Sunday leg

    # running high exactly as the simulator keeps it (after every settlement)
    marks = []
    for _, w in W.iterrows():
        marks += [(pd.Timestamp(w.sun), w.eq1)] + ([(pd.Timestamp(w.sun) + pd.Timedelta(days=1), w.eq2)] if not np.isnan(w.sun_S0) else [])
    mk = pd.Series([v for _, v in marks], index=[t for t, _ in marks])
    hwm = max(CAP, mk.max())
    acct = float(last.eq2)
    dd_now = acct / hwm - 1
    peak_t = mk.idxmax()

    # weekly-return risk statistics
    wr = W.wkpct / 100
    down = wr[wr < 0]
    wins, losses = W.wk[W.wk > 0].sum(), -W.wk[W.wk < 0].sum()
    var95 = float(np.percentile(W.wkpct, 5))
    cvar95 = float(W.wkpct[W.wkpct <= var95].mean())
    under = (e / e.cummax() - 1) < -1e-9
    longest_uw, run, start = 0, 0, None
    for t, u in under.items():
        if u:
            start = start or t
            longest_uw = max(longest_uw, (t - start).days)
        else:
            start = None
    yearly = {y["year"]: y for y in data["yearly"]}
    risk = dict(
        cagr=S["cagr"], vol=float(wr.std() * np.sqrt(52) * 100), sharpe=S["sharpe"],
        sortino=float(wr.mean() / np.sqrt((down ** 2).mean()) * np.sqrt(52)) if len(down) else float("nan"),
        maxdd=S["maxdd"], dd_peak=S["dd_peak"], dd_trough=S["dd_trough"], dd_rec=S["dd_rec"], longest_uw=longest_uw,
        mar=S["cagr"] / abs(S["maxdd"]), worst_wk=float(W.wkpct.min()), worst_wk_d=W.loc[W.wkpct.idxmin(), "sat"],
        best_wk=float(W.wkpct.max()), best_wk_d=W.loc[W.wkpct.idxmax(), "sat"], worst_sat=float(W.satpct.min()),
        worst_sat_d=W.loc[W.satpct.idxmin(), "sat"], worst_sun=float(full.sunpct.min()), worst_sun_d=full.loc[full.sunpct.idxmin(), "sat"],
        worst_day=S["worst_day"], var95=var95, cvar95=cvar95, win=S["win"], sat_win=S["sat_win"], sun_win=S["sun_win"],
        avg_win=S["avg_win"], avg_loss=S["avg_loss"], pf=float(wins / losses) if losses else float("nan"), longest=S["longest"],
        skew=float(W.wkpct.skew()), corr=float(full.satpct.corr(full.sunpct)), both_lose=float(((full.satpnl < 0) & (full.sunpnl < 0)).mean()),
        losing_years=[y for y, v in yearly.items() if v["ret"] < 0], rec_share=S["rec_share"], cap_share=S["cap_share"],
        max_margin=float((0.32 * W.notional / W.eq0).max() * 100), boot=S["boot"], fills=S["fills"], nohedge=S["nohedge"],
        norec=S["norec"], sat_only=S["sat_only"], sunrec=S["sunrec"], triggers=S["triggers"], trig_helped=float((W[W.trig.notna()].hnet > 0).mean()),
        hedge_net=float(W.hnet.sum()), spread_sat=S["spread_sat"], spread_sun=S["spread_sun"],
    )

    # period P&L by leg
    def period(start):
        g = W[W.sat >= start]
        if not len(g):
            return None
        base = float(g.eq0.iloc[0])
        sat_opt, hedge, sun = float(g.opt.sum()), float(g.hnet.sum()), float(g.sunpnl.sum())
        tot = sat_opt + hedge + sun
        return dict(start=start, base=base, total=tot, pct=tot / base * 100, sat=sat_opt, hedge=hedge, sun=sun, n=int(len(g)))
    y0 = f"{marked.year}-01-01"
    q0 = f"{marked.year}-{3 * ((marked.month - 1) // 3) + 1:02d}-01"
    m0 = f"{marked.year}-{marked.month:02d}-01"
    periods = dict(MTD=period(m0), QTD=period(q0), YTD=period(y0), Inception=period(W.sat.iloc[0]))

    # edge monitor: rolling 26 weekends of each leg, % of account
    roll = full.tail(26)
    edge = dict(sat=float(roll.satpct.sum()), sun=float(roll.sunpct.sum()), n=int(len(roll)), since=roll.sat.iloc[0])
    rs = full.satpct.rolling(26).sum()
    ru = full.sunpct.rolling(26).sum()
    edge_hist = dict(d=list(full.sat), sat=[None if np.isnan(v) else round(v, 2) for v in rs], sun=[None if np.isnan(v) else round(v, 2) for v in ru])

    # Saturday IV vs DVOL over the last 26 Saturdays -> expected Saturday IV next week
    dv = pd.read_csv(os.path.join(ROOT, "data", "eth_dvol.csv"), parse_dates=["date"]).set_index("date")["dvol"]
    sats = days[days.dow == 5].tail(26)
    ratio = float(np.nanmedian(sats.iv.to_numpy() * 100 / dv.reindex(sats.index).to_numpy()))
    return dict(data=data, W=W, full=full, last=last, marked=marked, hwm=hwm, peak_t=peak_t, acct=acct, dd_now=dd_now, risk=risk,
                periods=periods, edge=edge, edge_hist=edge_hist, sat_iv_ratio=ratio, sat_iv_last=float(sats.iv.iloc[-1] * 100),
                sat_rate_avg=S["sat_rate"], days=days)


# ------------------------------------------------------------------ what we wait for next
def outlook(B, L):
    now = L["now"]
    d = now.date()
    this_sat = d - dt.timedelta(days=(d.weekday() - 5) % 7)            # most recent Saturday (today if Saturday)
    t_this = dt.datetime(this_sat.year, this_sat.month, this_sat.day, 8, tzinfo=dt.UTC)
    in_weekend = t_this <= now < t_this + dt.timedelta(hours=48)       # Sat 08:00 -> Mon 08:00: a weekend is running
    sat = this_sat if now < t_this else this_sat + dt.timedelta(days=7)
    t_sat = dt.datetime(sat.year, sat.month, sat.day, 8, tzinfo=dt.UTC)
    sun, mon = sat + dt.timedelta(days=1), sat + dt.timedelta(days=2)
    eth = L.get("eth") or float(B["last"].sun_ST)
    dvol = L.get("dvol")
    exp_iv = (dvol * B["sat_iv_ratio"]) if dvol else B["sat_iv_last"]
    c, _ = bs(eth, eth, exp_iv / 100, 1 / 365, "call")
    p, _ = bs(eth, eth, exp_iv / 100, 1 / 365, "put")
    fee = min(OPT_FEE * eth, 0.125 * c) + min(OPT_FEE * eth, 0.125 * p)
    net = (c + p) * (1 - 0.015) - fee
    rate = net / eth
    gap = B["hwm"] - B["acct"]
    extra = gap / (8 * rate) if gap > 0 else 0.0
    size = min(1 + extra / B["acct"], 1.5)
    notional = size * B["acct"]
    sun_cost = (c + p) * 1.015 + fee
    up, dn = eth * 1.03, eth * 0.97
    listed = L.get("expiries") or []
    sat_exp, sun_exp = tag(sun), tag(mon)
    return dict(sat=sat, sun=sun, mon=mon, in_weekend=in_weekend, eth=eth, dvol=dvol, exp_iv=exp_iv, prem=c + p, net=net, rate=rate,
                gap=gap, extra=extra, size=size, notional=notional, contracts=notional / eth, sun_cost=sun_cost, sun_contracts=B["acct"] / eth,
                up=up, dn=dn, sat_exp=sat_exp, sun_exp=sun_exp, sat_listed=sat_exp in listed, sun_listed=sun_exp in listed,
                hours=(t_sat - now).total_seconds() / 3600, to_high=gap / B["acct"] * 100)


# ------------------------------------------------------------------ shared page bits
def head(title, desc):
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{esc(title)}</title><meta name="description" content="{esc(desc)}"><link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap">'
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script><style>\n' + CSS +
            '.kv td:first-child{white-space:normal;color:var(--ink2)}.kv td{white-space:normal}.kv td.n{white-space:nowrap;font-weight:600;color:var(--ink)}'
            '.formula{font-family:var(--mono);font-size:.82rem;background:color-mix(in srgb,var(--ink) 4%,transparent);border-radius:6px;padding:10px 12px;line-height:1.7;overflow-x:auto}'
            '.tl{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:8px 0}.tl div{border-top:3px solid var(--a);padding-top:6px;font-size:.86rem;color:var(--ink2)}'
            '.tl div.sun{border-color:var(--b)}.tl div.end{border-color:var(--cash)}.tl b{display:block;color:var(--ink);font-family:var(--mono);font-size:.82rem}'
            '.tall{max-height:640px;overflow:auto}details{margin:6px 0}summary{cursor:pointer;font-weight:600}'
            '</style></head>')


def nav(cur):
    a = 'class=cur' if cur == "full" else ''
    b = 'class=cur' if cur == "status" else ''
    return (f'<div class="eyebrow"><a href="/">ZembiHF</a> · <a href="/strategies/">Strategies</a> · Crypto · {NAME}</div>'
            f'<div class="tabs"><a href="{BASE}" {a}>Full report</a><a href="{BASE}status/" {b}>What is on now</a></div>')


def tail():
    return '</div><script src="/strategy-desk.js" defer></script></body></html>'


def rows(rs):
    return "".join(f'<tr><td>{k}</td><td class="n">{v}</td><td class="l note">{n}</td></tr>' for k, v, n in rs)


CHART_JS = """
const line='rgba(11,11,11,0.10)',A='#257de0',Bc='#f47230',C='#00a37a',NEG='#ec4647',GR='#8a94a0';
const usd=v=>(v<0?'\\u2212':'')+'$'+Math.abs(Math.round(v)).toLocaleString('en-US');
const kf=v=>Math.abs(v)>=1e6?(v<0?'\\u2212':'')+'$'+(Math.abs(v)/1e6).toFixed(1)+'M':(v<0?'\\u2212':'')+'$'+Math.round(Math.abs(v)/1e3)+'k';
const pf=v=>(v>0?'+':v<0?'\\u2212':'')+Math.abs(v).toFixed(1)+'%';
Chart.defaults.font.family="'IBM Plex Sans',system-ui,sans-serif";Chart.defaults.color='#52514e';
const base=(yf,tip)=>({responsive:true,maintainAspectRatio:false,interaction:{mode:'index',intersect:false},
 plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>c.dataset.label+': '+tip(c.parsed.y)}}},
 scales:{x:{grid:{display:false},ticks:{maxTicksLimit:8,autoSkip:true}},y:{grid:{color:line},ticks:{callback:yf}}}});
"""


# ------------------------------------------------------------------ full report
def full_page(B):
    D, W, R, S = B["data"], B["W"], B["risk"], B["data"]["stats"]
    last = B["last"]
    yrs = D["yearly"]
    first_y, last_y = yrs[0]["year"], yrs[-1]["year"]
    lose_years = R["losing_years"]
    lede = (f"Every weekend this book sells a one-day at-the-money ETH straddle on Saturday morning and buys one on Sunday morning, on Deribit. "
            f"Saturday options are priced for more movement than Saturdays deliver; Sunday options are priced as if Sunday were just as quiet, "
            f"but the Monday 08:00 expiry carries Sunday evening and the Asia open. The Saturday sale is sized up after losses (capped at 1.5×) "
            f"and gets a one-time perp hedge if ETH moves 3% from the strike. Backtest {dstr(S['start'])} to {dstr(B['marked'])} on real "
            f"Deribit traded implied vols and hourly prices: {pct(S['cagr'])} a year compounded, Sharpe {S['sharpe']:.2f}, largest drawdown "
            f"{pct(S['maxdd'])}. <a href=\"{BASE}status/\">What is on now →</a>")
    tiles = [
        ("Per year", pct(S["cagr"], 1), f"compounded · ${CAP/1e3:.0f}k → {usd(S['final'])}"),
        ("Sharpe", f"{S['sharpe']:.2f}", f"weekly P&amp;L, annualised · Sortino {R['sortino']:.2f}"),
        ("Largest drawdown", pct(S["maxdd"]), f"peak {S['dd_peak']} · " + (f"recovered {S['dd_rec']}" if S["dd_rec"] else "not yet recovered")),
        ("Worst weekend", pct(R["worst_wk"]), f"{R['worst_wk_d']} · 1-in-20 week {pct(R['var95'])}"),
        ("Losing years", f"{len(lose_years)} of {len(yrs)}", ", ".join(f"{y} {pct(next(v['ret'] for v in yrs if v['year'] == y))}" for y in lose_years) or "none"),
        ("Winning weekends", f"{R['win']*100:.0f}%", f"Saturday {R['sat_win']*100:.0f}% · Sunday {R['sun_win']*100:.0f}%"),
    ]
    tiles_html = '<div class="grid">' + "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>' for k, v, s in tiles) + "</div>"

    how = f"""
<h2>How it works</h2>
<div class="tl"><div><b>Sat 08:00 UTC</b>Sell the ATM call and put expiring Sunday 08:00.</div><div><b>Sat 09:00 → Sun 05:00</b>Hourly check: ETH 3% from the strike opens a one-time perp hedge.</div><div><b>Sun 06:00</b>Close the hedge.</div><div class="sun"><b>Sun 08:00</b>Saturday straddle settles. Buy the ATM call and put expiring Monday 08:00.</div><div class="end"><b>Mon 08:00</b>Sunday straddle settles. Flat until Saturday.</div></div>
<div class="two">
<div class="panel"><h3>Saturday leg · sell the straddle</h3><ol>
<li><b>When.</b> Saturday 08:00 UTC, right after the Saturday daily expiry. Sell the call and the put at the listed strike nearest to ETH, expiring Sunday 08:00 (24 hours).</li>
<li><b>Size.</b> Notional = the account. If the account is below its previous high, add extra notional whose premium alone would repay 1/8 of the gap: extra = gap ÷ (8 × premium rate). Total capped at 1.5× the account; back to 1× at a new high.</li>
<li><b>Hedge.</b> On each hourly close up to Sunday 05:00, the first time ETH is 3% or more from the strike, trade the perp against the straddle's delta: (Δcall + Δput) × contracts. Short after a fall, long after a rise. One hedge per Saturday, no re-balancing.</li>
<li><b>Exit.</b> Close the hedge at Sunday 06:00. The options settle at Sunday 08:00 (Deribit: 30-minute average of the index).</li>
<li><b>Costs.</b> Sold at mark − 1.5%, 0.03% fee per leg (capped at 12.5% of the option), perp 0.05% each way.</li>
</ol></div>
<div class="panel"><h3>Sunday leg · buy the straddle</h3><ol>
<li><b>When.</b> Sunday 08:00 UTC, the minute the Saturday straddle settles. Buy the call and the put at the strike nearest to ETH, expiring Monday 08:00.</li>
<li><b>Size.</b> Notional = the account after Saturday (1×). No recovery sizing: the same rule on this leg lifts the return to {pct(R['sunrec']['cagr'])} a year but deepens the drawdown to {pct(R['sunrec']['maxdd'])}.</li>
<li><b>Hedge.</b> None. The premium paid is the most this leg can lose.</li>
<li><b>Exit.</b> Hold to Monday 08:00 settlement.</li>
<li><b>Costs.</b> Bought at mark + 1.5% plus fees.</li>
</ol>
<p class="note">The two legs fail together rarely: both lost on the same weekend {R['both_lose']*100:.0f}% of the time, and their weekend results are {R['corr']:+.2f} correlated. Run alone, the Saturday leg makes {pct(R['sat_only']['cagr'])} a year.</p></div>
</div>"""

    # edge table
    et = "".join(
        f'<tr><td>{y["year"]}</td><td>{y["sat_rate"]:.2f}%</td><td>{y["sat_move"]:.2f}%</td><td class="{cls(y["sat_rate"]-y["sat_move"])}">{pct((y["sat_rate"]-y["sat_move"])/y["sat_rate"]*100,0)}</td>'
        f'<td>{y["sun_rate"]:.2f}%</td><td>{y["sun_move"]:.2f}%</td><td class="{cls(y["sun_move"]-y["sun_rate"])}">{pct((y["sun_move"]-y["sun_rate"])/y["sun_rate"]*100,0)}</td></tr>'
        for y in yrs)
    why = f"""
<h2>Why it works</h2>
<p>A straddle pays the absolute move from the strike to expiry, so the seller keeps premium − |move| and the buyer keeps |move| − premium. Premiums below are net of the 1.5% haircut and fees, as % of notional, averaged per weekend.</p>
<div class="panel tscroll"><table><thead><tr><th>Year</th><th>Sat premium</th><th>Sat avg |move|</th><th>Seller keeps</th><th>Sun premium</th><th>Sun avg |move|</th><th>Buyer gains</th></tr></thead><tbody>{et}</tbody></table>
<p class="note">Saturday as % of the premium kept by the seller; Sunday as % of the premium gained by the buyer. Other weekdays tested on the same data showed no edge either way.</p></div>"""

    # sizing worked example (latest weekend)
    w = last
    netp = w.call + w.put - w.haircut - w.fee
    sun_per = w.sun_cost / w.sun_eth
    sizing = f"""
<h2>Sizing, worked through on the latest weekend ({dstr(w.sat, True)})</h2>
<div class="two">
<div class="panel"><h3>Saturday</h3><div class="formula">net per ETH = (call + put) × (1 − 1.5%) − fees<br>rate = net ÷ ETH<br>extra = (high − account) ÷ (8 × rate)<br>notional = min(account + extra, 1.5 × account)<br>contracts = notional ÷ ETH</div>
<table class="kv"><tbody>{rows([
        ("Account at Sat 08:00", usd(w.eq0), f"previous high {usd(w.hwm)}" + (f", gap {usd(w.gap)}" if w.gap > 0.5 else "")),
        ("ETH = strike · IV", f"{usd(w.S0, 2)} · {w.iv:.0f}%", "24 hours to expiry"),
        ("Call + put mark", f"{usd(w.call, 2)} + {usd(w.put, 2)}", f"net {usd(netp, 2)} per ETH = {w.rate*100:.2f}% of notional"),
        ("Recovery extra", usd(min(w.extra_raw, 0.5 * w.eq0)), (f"{usd(w.gap)} ÷ (8 × {w.rate*100:.2f}%) = {usd(w.extra_raw)}" + (" → capped" if w.capped else "")) if w.gap > 0.5 else "at the high"),
        ("Notional · contracts", f"{usd(w.notional)} · {num(w.eth, 0)}", f"size {w['size']:.2f}× the account"),
        ("Premium received", usd(w.prem), f"margin ≈ 32% of notional = {usd(0.32*w.notional)}"),
    ])}</tbody></table></div>
<div class="panel"><h3>Hedge and Sunday</h3><div class="formula">hedge ETH = (Δcall + Δput) × contracts<br>Sunday contracts = account ÷ ETH<br>Sunday max loss = contracts × (call + put) × 1.015 + fees</div>
<table class="kv"><tbody>{rows([
        ("Hedge", ("not triggered" if pd.isna(w.trig) else f"{'sold' if w.heth < 0 else 'bought'} {num(abs(w.heth), 0)} ETH at {hh(w.trig)} UTC"),
         ("max move " + pct(w.maxmove, 1, False)) if pd.isna(w.trig) else f"ETH {usd(w.tprice, 2)} = {pct((w.tprice/w.S0-1)*100)} from strike · Δ {abs(w.hdelta):.2f}"),
        ("Hedge result", usd(w.hnet, 0, True) if not pd.isna(w.trig) else "–", "closed Sun 06:00" + (f" at {usd(w.path_sat[22], 2)}" if not pd.isna(w.trig) else "")),
        ("Saturday result", usd(w.satpnl, 0, True), f"settled {usd(w.ST, 2)} ({pct(w.move)}) · options {usd(w.opt, 0, True)}"),
        ("Sunday: ETH = strike · IV", f"{usd(w.sun_S0, 2)} · {w.sun_iv:.0f}%", f"cost {usd(sun_per, 2)} per ETH = {sun_per/w.sun_S0*100:.2f}% of notional"),
        ("Sunday contracts · paid", f"{num(w.sun_eth, 0)} · {usd(w.sun_cost)}", "1× the account after Saturday"),
        ("Sunday result", usd(w.sunpnl, 0, True), f"settled {usd(w.sun_ST, 2)} ({pct(w.sun_move)})"),
    ])}</tbody></table></div></div>"""

    # risk statistics
    b = R["boot"]
    risk = f"""
<h2>Risk statistics</h2>
<div class="panel tscroll"><table class="kv"><tbody>{rows([
        ("Return per year (compounded)", pct(R['cagr']), f"${CAP/1e3:.0f}k on {dstr(S['start'])} → {usd(S['final'])} on {dstr(B['marked'])}"),
        ("Volatility (annualised)", pct(R['vol'], 1, False), "standard deviation of weekend results × √52"),
        ("Sharpe · Sortino", f"{R['sharpe']:.2f} · {R['sortino']:.2f}", "weekly, annualised, no risk-free rate"),
        ("Largest drawdown", pct(R['maxdd']), f"peak {R['dd_peak']}, low {R['dd_trough']}, " + (f"recovered {R['dd_rec']}" if R['dd_rec'] else "not yet recovered")),
        ("Return ÷ max drawdown", f"{R['mar']:.2f}", ""),
        ("Longest time below a high", f"{R['longest_uw']} days", ""),
        ("Worst / best weekend", f"{pct(R['worst_wk'])} / {pct(R['best_wk'])}", f"{R['worst_wk_d']} / {R['best_wk_d']}"),
        ("Worst Saturday / worst Sunday", f"{pct(R['worst_sat'])} / {pct(R['worst_sun'])}", f"{R['worst_sat_d']} / weekend of {R['worst_sun_d']}"),
        ("1-in-20 weekend (5% VaR) · average beyond it", f"{pct(R['var95'])} · {pct(R['cvar95'])}", "historical, % of the account"),
        ("Weekends won", f"{R['win']*100:.0f}%", f"Saturday {R['sat_win']*100:.0f}%, Sunday {R['sun_win']*100:.0f}%"),
        ("Average win / loss", f"{pct(R['avg_win'])} / {pct(R['avg_loss'])}", f"profit factor {R['pf']:.2f}, skew {R['skew']:+.2f}"),
        ("Longest losing streak", f"{R['longest']} weekends", ""),
        ("Recovery sizing active", f"{R['rec_share']*100:.0f}% of Saturdays", f"at the 1.5× cap {R['cap_share']*100:.0f}% · peak margin ≈ {R['max_margin']:.0f}% of the account"),
        ("3% hedge", f"{R['triggers']} Saturdays", f"helped {R['trig_helped']*100:.0f}% of the time · net {usd(R['hedge_net'], 0, True)} · without it {pct(R['nohedge']['cagr'])}/yr, max DD {pct(R['nohedge']['maxdd'])}, worst day {pct(R['nohedge']['worst'])}"),
        ("Fills", f"{pct(R['fills']['0.000']['cagr'])} / {pct(R['fills']['0.030']['cagr'])} / {pct(R['fills']['0.050']['cagr'])}", "return per year with fills at the mark / 3% / 5% from the mark (base case 1.5%)"),
        ("Random 2-year resample (300 paths, 10-day blocks)", f"median {pct(b['cagr_median'])}/yr", f"worst 5% {pct(b['cagr_p5'])}/yr · {b['loss_2y']*100:.1f}% of paths lost · median DD {pct(b['dd_median'])}, worst 5% DD {pct(b['dd_p5'])}"),
    ])}</tbody></table></div>"""

    # yearly table
    yt = "".join(
        f'<tr><td>{y["year"]}{" (from Mar)" if y["year"] == first_y else (" (YTD)" if y["year"] == last_y else "")}</td><td class="{cls(y["ret"])}">{pct(y["ret"])}</td><td>{y["n"]}</td>'
        f'<td>{y["win"]*100:.0f}%</td><td class="{cls(y["sat"]-hn)}">{usd(y["sat"]-hn, 0, True)}</td><td class="{cls(hn)}">{usd(hn, 0, True)}</td><td class="{cls(y["sun"])}">{usd(y["sun"], 0, True)}</td>'
        f'<td>{y["trig"]}</td><td>{y["rec"]*100:.0f}%</td><td>{usd(y["end"])}</td></tr>'
        for y in yrs for hn in [float(W[W.sat.str[:4] == str(y["year"])].hnet.sum())])
    # monthly heatmap
    mh = ""
    allv = [v for y in D["monthly"].values() for v in y.values()]
    mx = max(abs(v) for v in allv)
    for y in sorted(D["monthly"]):
        cells = ""
        for m in range(1, 13):
            v = D["monthly"][y].get(str(m))
            if v is None:
                cells += "<td></td>"
            else:
                a = min(abs(v) / mx, 1) * 0.45
                col = f"rgba(0,138,23,{a:.2f})" if v >= 0 else f"rgba(236,70,71,{a:.2f})"
                cells += f'<td class="c" style="background:{col}">{pct(v)}</td>'
        yv = next(x["ret"] for x in yrs if str(x["year"]) == y)
        mh += f"<tr><td>{y}</td>{cells}<td class=\"{cls(yv)}\"><b>{pct(yv)}</b></td></tr>"
    # all weekends
    def hedge_cell(x):
        return "–" if pd.isna(x.trig) else f"{'short' if x.heth < 0 else 'long'} {num(abs(x.heth))} @ {hh(x.trig)}"
    at = "".join(
        f'<tr><td>{x.sat}</td><td>{num(x.S0)}</td><td>{x.iv:.0f}%</td><td>{x.size:.2f}×</td><td>{num(x.eth)}</td><td>{usd(x.prem)}</td><td>{pct(x.move)}</td>'
        f'<td class="l">{hedge_cell(x)}</td><td class="{cls(x.hnet)}">{"–" if pd.isna(x.trig) else usd(x.hnet, 0, True)}</td><td class="{cls(x.satpnl)}">{usd(x.satpnl, 0, True)}</td>'
        + (f'<td>{x.sun_iv:.0f}%</td><td>{usd(x.sun_cost)}</td><td>{pct(x.sun_move)}</td><td class="{cls(x.sunpnl)}">{usd(x.sunpnl, 0, True)}</td>' if not pd.isna(x.sun_S0) else "<td>–</td>" * 4)
        + f'<td class="{cls(x.wk)}"><b>{pct(x.wkpct)}</b></td><td>{usd(x.eq2)}</td></tr>'
        for x in W.iloc[::-1].itertuples())
    charts_data = dict(
        t=list(W.sun), eq=[round(v) for v in W.eq2], dd=[round(v, 2) for v in ((W.eq2 / np.maximum.accumulate(np.maximum(W.eq2, CAP)) - 1) * 100)],
        years=[y["year"] for y in yrs], ysat=[round(y["sat"] - float(W[W.sat.str[:4] == str(y["year"])].hnet.sum())) for y in yrs],
        yhedge=[round(float(W[W.sat.str[:4] == str(y["year"])].hnet.sum())) for y in yrs], ysun=[round(y["sun"]) for y in yrs],
        hist=np.histogram(np.clip(W.wkpct, -10, 17.99), bins=np.arange(-10, 19, 1))[0].tolist(), edge=B["edge_hist"],
    )
    js = CHART_JS + "const D=" + json.dumps(charts_data) + ";" + """
new Chart(document.getElementById('eq'),{type:'line',data:{labels:D.t,datasets:[{label:'Account',data:D.eq,borderColor:A,backgroundColor:A,borderWidth:1.8,pointRadius:0,tension:0}]},options:base(kf,usd)});
new Chart(document.getElementById('dd'),{type:'line',data:{labels:D.t,datasets:[{label:'Below previous high',data:D.dd,borderColor:NEG,backgroundColor:'rgba(236,70,71,0.15)',fill:true,borderWidth:1.2,pointRadius:0,tension:0}]},options:base(v=>v+'%',pf)});
const oy=base(kf,usd);oy.scales.x.stacked=true;oy.scales.y.stacked=true;oy.plugins.legend={display:true,position:'bottom',labels:{boxWidth:10}};
new Chart(document.getElementById('yr'),{type:'bar',data:{labels:D.years,datasets:[{label:'Saturday options',data:D.ysat,backgroundColor:A},{label:'3% hedge',data:D.yhedge,backgroundColor:C},{label:'Sunday options',data:D.ysun,backgroundColor:Bc}]},options:oy});
const hl=D.hist.map((_,i)=>(i-10<0?'\\u2212':i-10>0?'+':'')+Math.abs(i-10)+'%');
const oh=base(v=>v,v=>v+' weekends');oh.plugins.tooltip.callbacks.title=c=>c[0].label+' to '+(parseInt(c[0].label.replace('\\u2212','-'))+1)+'%';
new Chart(document.getElementById('hist'),{type:'bar',data:{labels:hl,datasets:[{label:'Weekends',data:D.hist,backgroundColor:D.hist.map((_,i)=>i<10?NEG:A)}]},options:oh});
const oe=base(v=>v+'%',pf);oe.plugins.legend={display:true,position:'bottom',labels:{boxWidth:10}};
new Chart(document.getElementById('edge'),{type:'line',data:{labels:D.edge.d,datasets:[{label:'Saturday leg, last 26 weekends',data:D.edge.sat,borderColor:A,borderWidth:1.5,pointRadius:0},{label:'Sunday leg, last 26 weekends',data:D.edge.sun,borderColor:Bc,borderWidth:1.5,pointRadius:0}]},options:oe});
"""
    keep = f"""
<h2>What to keep in mind</h2>
<ul>
<li><b>Fills decide the result.</b> Base case: sell 1.5% under the mark, buy 1.5% over it. At 3% from the mark the return falls to {pct(R['fills']['0.030']['cagr'])} a year, at 5% to {pct(R['fills']['0.050']['cagr'])}. Across all next-day trades the median gap between trade price and mark was {R['spread_sat']*100:.0f}% on Saturdays and {R['spread_sun']*100:.0f}% on Sundays (inflated by cheap out-of-the-money options).</li>
<li><b>Losing years happen.</b> {", ".join(f"{y} returned {pct(next(v['ret'] for v in yrs if v['year'] == y))}" for y in lose_years) or "No losing year so far"}; 2023 and 2024 were weak. Most of the profit came in three years.</li>
<li><b>The hedge is tail insurance.</b> It lost money in total and costs about {R['nohedge']['cagr'] - R['cagr']:.1f} points a year, but cuts the worst day from {pct(R['nohedge']['worst'])} to {pct(R['worst_day'])}. It is weakest when ETH gaps far past 3% in one hour and snaps back before Sunday 06:00.</li>
<li><b>Margin.</b> A short ATM straddle needs about 32% of notional under Deribit standard margin; at the 1.5× cap that is ~48% of the account plus the perp.</li>
<li><b>Capacity.</b> At $1M the trade is several hundred ETH per leg, a large share of a quiet Saturday's daily-option volume. Split orders above a few million.</li>
<li><b>Model.</b> Premiums are Black-Scholes at the median traded IV of the next-day expiry around 08:00 UTC; strike = ETH at 08:00 (real strikes sit on a grid); settlement uses the hourly perp close instead of Deribit's 30-minute average.</li>
</ul>"""
    body = (head(f"{NAME} — ZembiHF", SUB) + '<body><div class="wrap">' + nav("full") + f"<h1>{NAME}</h1><p class=\"lede\">{lede}</p>" + tiles_html + how + why + sizing +
            f'<h2>Cumulative profit</h2><div class="panel"><div class="chart"><canvas id="eq" aria-label="Account value after each weekend"></canvas></div><p class="note">Model account after every weekend, ${CAP/1e3:.0f}k on {dstr(S["start"])}, compounding.</p></div>'
            f'<h2>Drawdown</h2><div class="panel"><div class="chart sm"><canvas id="dd" aria-label="Drawdown from the previous high"></canvas></div></div>'
            f'<h2>Profit by year</h2><div class="panel"><div class="chart sm"><canvas id="yr" aria-label="Profit by year and leg"></canvas></div>'
            f'<div class="tscroll"><table><thead><tr><th>Year</th><th>Return</th><th>Weekends</th><th>Won</th><th>Saturday options</th><th>3% hedge</th><th>Sunday options</th><th>Hedges</th><th>Recovery on</th><th>Account at end</th></tr></thead><tbody>{yt}</tbody></table></div></div>'
            + risk +
            f'<h2>How weekends turned out</h2><div class="two"><div class="panel"><div class="chart sm"><canvas id="hist" aria-label="Distribution of weekend results"></canvas></div><p class="note">Weekend result, % of the account at Saturday 08:00.</p></div>'
            f'<div class="panel"><div class="chart sm"><canvas id="edge" aria-label="Rolling 26-weekend result of each leg"></canvas></div><p class="note">Edge monitor: each leg over the last 26 weekends, % of the account. Both below zero is a warning to review, not a sizing rule: halving size on that signal changed little in the backtest (fired 12 of 298 weekends).</p></div></div>'
            f'<h2>Monthly profit, % of the account</h2><div class="panel tscroll"><table class="heat"><thead><tr><th>Year</th>{"".join(f"<th>{m}</th>" for m in MON)}<th>Year</th></tr></thead><tbody>{mh}</tbody></table></div>'
            f'<h2>All trades</h2><p class="note">Every weekend, newest first. Size above 1× = recovery sizing. Hedge = direction, perp size in ETH and the UTC hour it opened.</p>'
            f'<div class="panel tscroll tall"><table><thead><tr><th>Saturday</th><th>ETH</th><th>Sat IV</th><th>Size</th><th>Contracts</th><th>Premium</th><th>Sat move</th><th class="l">Hedge</th><th>Hedge P&amp;L</th><th>Saturday</th><th>Sun IV</th><th>Sun paid</th><th>Sun move</th><th>Sunday</th><th>Weekend</th><th>Account</th></tr></thead><tbody>{at}</tbody></table></div>'
            + keep +
            f'<p class="note">Data: Deribit ETH daily-option trades (history API), hourly ETH-PERPETUAL bars, DVOL. Model book, not a live account. Built {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC by DailyETHStrangle site/build_site.py.</p>'
            f"<script>{js}</script>" + tail())
    return body


# ------------------------------------------------------------------ status page
def status_page(B, O, L):
    W, P, E = B["W"], B["periods"], B["edge"]
    last, acct, hwm = B["last"], B["acct"], B["hwm"]
    marked = B["marked"]
    yr = str(marked.year)
    ytd, qtd = P["YTD"], P["QTD"]
    book_state = ("Weekend in progress" if O["in_weekend"] else "Flat")
    lede = (f"Model book on a ${CAP/1e3:.0f}k account started {dstr(W.sat.iloc[0])}, marked at the {dstr(marked, True)} 08:00 UTC settlement: {usd(acct)}. "
            f"ETH {num(O['eth'], 0)}" + (f", DVOL {O['dvol']:.0f}" if O["dvol"] else "") + f". "
            + ("A weekend is running; this page updates after the Monday settlement. " if O["in_weekend"] else
               f"The book is flat until {dstr(O['sat'], True)} 08:00 UTC, when it sells the {O['sat_exp']} straddle. ")
            + f"Prices as of {L['now']:%Y-%m-%d %H:%M} UTC.")
    rec_txt = f"{-B['dd_now']*100:.1f}% below the high" if O["gap"] > 0 else "at the high"
    tiles = [
        ("Book", f'<span class="pill {"watch" if O["in_weekend"] else "off"}">{book_state}</span>', f"last settlement {dstr(marked, True)} 08:00"),
        ("Next trade", f'<span class="pill on">Sell {O["sat_exp"]}</span>', f"{dstr(O['sat'], True)} 08:00 UTC · then buy {O['sun_exp']} Sunday"),
        ("Next size", f'<span class="pill {"watch" if O["size"] > 1.001 else "off"}">×{O["size"]:.2f}</span>', f"{rec_txt} · {num(O['contracts'], 0)} contracts at today's ETH"),
        ("Drawdown", pct(B["dd_now"] * 100), f"high {usd(hwm)} on {B['peak_t']:%Y-%m-%d}"),
        ("Year to date", f'<span class="{cls(ytd["pct"])}">{pct(ytd["pct"])}</span>', f"{usd(ytd['total'], 0, True)} · QTD {pct(qtd['pct'])}"),
    ]
    tiles_html = '<div class="grid">' + "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>' for k, v, s in tiles) + "</div>"

    # what the book played last
    w = last
    hedge_row = ("" if pd.isna(w.trig) else
                 f'<tr><td>Saturday · hedge</td><td class="l">{"Short" if w.heth < 0 else "Long"} {num(abs(w.heth))} ETH-PERP</td><td>{w.sat} {hh(w.trig)}</td><td>{num(w.tprice, 1)}</td><td>{num(w.path_sat[22], 1)}</td><td class="l">closed Sun 06:00</td><td class="{cls(w.hnet)}">{usd(w.hnet, 0, True)}</td></tr>')
    played = f"""
<h2>What the book played last</h2>
<div class="panel tscroll"><table><thead><tr><th>Leg</th><th class="l">Position</th><th>Opened (UTC)</th><th>ETH in</th><th>ETH out</th><th class="l">Result</th><th>P&amp;L</th></tr></thead><tbody>
<tr><td>Saturday · sell</td><td class="l">Short {num(w.eth)} × {num(w.S0)} straddle, {tag(pd.Timestamp(w.sun))} ({w['size']:.2f}×)</td><td>{w.sat} 08:00</td><td>{num(w.S0, 1)}</td><td>{num(w.ST, 1)}</td><td class="l">premium {usd(w.prem)} · paid {usd(w.payout)}</td><td class="{cls(w.opt)}">{usd(w.opt, 0, True)}</td></tr>
{hedge_row}
<tr><td>Sunday · buy</td><td class="l">Long {num(w.sun_eth)} × {num(w.sun_S0)} straddle, {tag(pd.Timestamp(w.sun) + pd.Timedelta(days=1))}</td><td>{w.sun} 08:00</td><td>{num(w.sun_S0, 1)}</td><td>{num(w.sun_ST, 1)}</td><td class="l">paid {usd(w.sun_cost)} · received {usd(w.sun_payout)}</td><td class="{cls(w.sunpnl)}">{usd(w.sunpnl, 0, True)}</td></tr>
</tbody></table><p class="note">Weekend of {dstr(w.sat)}: {usd(w.wk, 0, True)} ({pct(w.wkpct)}). Between Monday 08:00 and Saturday 08:00 the book holds nothing.</p></div>"""

    # indicators we are waiting on
    def gauge(frac, mark=None):
        frac = max(0.0, min(1.0, frac))
        m = "" if mark is None else f'<b style="left:{max(0, min(100, mark*100)):.1f}%"></b>'
        return f'<div class="gauge"><i style="width:{frac*100:.1f}%"></i>{m}</div>'
    week_frac = 1 - O["hours"] / (7 * 24) if not O["in_weekend"] else 1.0
    exp_iv, rate = O["exp_iv"], O["rate"]
    avg_rate = B["sat_rate_avg"]
    both_neg = E["sat"] < 0 and E["sun"] < 0
    ind = f"""
<h2>Indicators we are waiting on</h2>
<div class="panel">
<p><b>Entry clock: {dstr(O['sat'], True)} 08:00 UTC</b> — sell the at-the-money call and put of the {O['sat_exp']} expiry (24 hours){'' if O['sat_listed'] else ' — not listed yet; Deribit lists dailies a few days ahead'}. Then {dstr(O['sun'], True)} 08:00 UTC: buy the {O['sun_exp']} straddle. {'Opens in ' + f"{O['hours']/24:.1f} days." if O['hours'] > 0 else ''}</p>
{gauge(week_frac)}
<p><b>Recovery size: ×{O['size']:.2f}</b> — account {usd(acct)} vs high {usd(hwm)} ({rec_txt}). The extra notional whose premium repays 1/8 of the gap would be {usd(O['extra'])} at today's expected premium{', so the 1.5× cap applies' if O['size'] >= 1.4999 else ''}. Size returns to 1× once the account closes above {usd(hwm)}, which needs +{O['to_high']:.1f}%.</p>
{gauge(acct / hwm, 1.0)}
<p><b>Saturday premium: about {rate*100:.2f}% of notional</b> — {'DVOL ' + f"{O['dvol']:.0f}" + ' × the recent Saturday/DVOL ratio ' + f"{B['sat_iv_ratio']:.2f}" if O['dvol'] else 'last Saturday IV'} ≈ {exp_iv:.0f}% IV for the Saturday option, a straddle of about {usd(O['prem'], 0)} at ETH {num(O['eth'], 0)} (last Saturday traded at {B['sat_iv_last']:.0f}%). The backtest average is {avg_rate:.2f}%; a richer Saturday means more cushion against a move.</p>
{gauge(rate*100 / (2*avg_rate), 0.5)}
<p><b>Hedge triggers: strike ± 3%</b> — set at Saturday 08:00. At today's ETH that is a strike near {num(O['eth'], 0)} with triggers at <b>{num(O['up'], 0)}</b> and <b>{num(O['dn'], 0)}</b> on an hourly close until Sunday 05:00. If hit: perp = (Δcall + Δput) × contracts, about 0.9–1.0 × {num(O['contracts'], 0)} ETH; close at Sunday 06:00.</p>
<p><b>Edge monitor: last {E['n']} weekends</b> — Saturday leg {pct(E['sat'])}, Sunday leg {pct(E['sun'])} of the account (since {dstr(E['since'])}). If both stay below zero the edge may be fading: an alarm to review the strategy, not a sizing rule. Halving size on that signal was tested and changed little (+42.6% a year vs +42.5%, same max drawdown; it fired on 12 of 298 weekends), so the book keeps its normal size. {'<span class="pill watch">Both negative: review</span>' if both_neg else '<span class="pill on">Not triggered</span>'}</p>
</div>"""

    # performance table
    prow = ""
    for k, lab in (("MTD", "MTD"), ("QTD", "QTD"), ("YTD", "YTD"), ("Inception", f"Since {W.sat.iloc[0][:7]}")):
        p = P[k]
        if p is None:
            prow += f"<tr><td>{lab}</td><td>–</td><td>–</td><td>–</td><td>–</td><td>–</td></tr>"
            continue
        prow += (f'<tr><td>{lab}</td><td class="{cls(p["total"])}"><b>{usd(p["total"], 0, True)}</b></td><td class="{cls(p["pct"])}">{pct(p["pct"], 2)}</td>'
                 f'<td class="{cls(p["sat"])}">{usd(p["sat"], 0, True)}</td><td class="{cls(p["hedge"])}">{usd(p["hedge"], 0, True)}</td><td class="{cls(p["sun"])}">{usd(p["sun"], 0, True)}</td></tr>')
    perf = f"""
<h2>Performance</h2>
<div class="panel tscroll"><table><thead><tr><th>Period</th><th>Total</th><th>% of account at start</th><th>Saturday options</th><th>3% hedge</th><th>Sunday options</th></tr></thead><tbody>{prow}</tbody></table>
<p class="note">Model book, same rules and prices as the full report, marked at the {dstr(marked)} 08:00 UTC settlement. Percentages are of the account at the start of each period (the book compounds). Not a live account.</p></div>"""
    Y = W[W.sat.str[:4] == yr]
    cum = dict(t=list(Y.sun), sat=list(np.round(Y.opt.cumsum(), 0)), hedge=list(np.round(Y.hnet.cumsum(), 0)), sun=list(np.round(Y.sunpnl.cumsum(), 0)),
               tot=list(np.round((Y.opt + Y.hnet + Y.sunpnl).cumsum(), 0)))
    js = CHART_JS + "const Y=" + json.dumps(cum, default=float) + ";" + """
const oc=base(kf,usd);oc.plugins.legend={display:true,position:'bottom',labels:{boxWidth:10}};
new Chart(document.getElementById('ytd'),{type:'line',data:{labels:Y.t,datasets:[{label:'Total',data:Y.tot,borderColor:'#0b0b0b',borderWidth:2.2,pointRadius:0},{label:'Saturday options',data:Y.sat,borderColor:A,borderWidth:1.4,pointRadius:0},{label:'3% hedge',data:Y.hedge,borderColor:C,borderWidth:1.4,pointRadius:0},{label:'Sunday options',data:Y.sun,borderColor:Bc,borderWidth:1.4,pointRadius:0}]},options:oc});
"""
    q0 = P["QTD"]["start"] if P["QTD"] else f"{yr}-01-01"
    Q = W[W.sat >= q0].iloc[::-1]
    trs = ""
    for x in Q.itertuples():
        if not pd.isna(x.sun_S0):
            trs += (f'<tr><td>{x.sun} 08:00</td><td>Sunday · buy</td><td class="l">Long {num(x.sun_eth)} × {num(x.sun_S0)} straddle</td><td>{num(x.sun_S0)}</td><td>{num(x.sun_ST)}</td>'
                    f'<td class="l">settled {pct(x.sun_move)} · paid {usd(x.sun_cost)}</td><td class="{cls(x.sunpnl)}">{usd(x.sunpnl, 0, True)}</td><td class="l">1× account, IV {x.sun_iv:.0f}%</td></tr>')
        if not pd.isna(x.trig):
            trs += (f'<tr><td>{x.sat} {hh(x.trig)}</td><td>Saturday · hedge</td><td class="l">{"Short" if x.heth < 0 else "Long"} {num(abs(x.heth))} ETH-PERP</td><td>{num(x.tprice)}</td><td>{num(x.path_sat[22])}</td>'
                    f'<td class="l">closed Sun 06:00</td><td class="{cls(x.hnet)}">{usd(x.hnet, 0, True)}</td><td class="l">ETH {pct((x.tprice/x.S0-1)*100)} from strike</td></tr>')
        trs += (f'<tr><td>{x.sat} 08:00</td><td>Saturday · sell</td><td class="l">Short {num(x.eth)} × {num(x.S0)} straddle</td><td>{num(x.S0)}</td><td>{num(x.ST)}</td>'
                f'<td class="l">settled {pct(x.move)} · premium {usd(x.prem)}</td><td class="{cls(x.opt)}">{usd(x.opt, 0, True)}</td><td class="l">{x.size:.2f}× account, IV {x.iv:.0f}%</td></tr>')
    trades = (f'<h2>Trades this quarter</h2><div class="panel tscroll"><table><thead><tr><th>Opened (UTC)</th><th>Leg</th><th class="l">Trade</th><th>ETH in</th><th>ETH out</th><th class="l">Result</th><th>P&amp;L</th><th class="l">Why / size</th></tr></thead><tbody>{trs}</tbody></table>'
              f'<p class="note">Every weekend since the start is in the <a href="{BASE}">full report</a>.</p></div>')
    nxt = f"""
<h2>What's next</h2>
<ul>
<li>{dstr(O['sat'], True)} 08:00 UTC: sell the {O['sat_exp']} at-the-money straddle, ×{O['size']:.2f} the account (about {num(O['contracts'], 0)} contracts at today's ETH, premium near {usd(O['net'] * O['contracts'])}).</li>
<li>Until {dstr(O['sun'], True)} 05:00 UTC, on each hourly close: ETH 3% from the strike opens the one-time perp hedge; any hedge closes at 06:00.</li>
<li>{dstr(O['sun'], True)} 08:00 UTC: the Saturday straddle settles; buy the {O['sun_exp']} straddle at 1× (about {num(O['sun_contracts'], 0)} contracts, cost near {usd(O['sun_cost'] * O['sun_contracts'])} if IV holds).</li>
<li>{dstr(O['sun'] + dt.timedelta(days=1), True)} 08:00 UTC: the Sunday straddle settles and this page is re-marked.</li>
</ul>"""
    body = (head(f"{NAME} — what is on now — ZembiHF", SUB) + '<body><div class="wrap">' + nav("status") + f"<h1>{NAME} — what is on now</h1><p class=\"lede\">{lede}</p>" + tiles_html
            + played + ind + perf + f'<div class="panel"><div class="chart"><canvas id="ytd" aria-label="Cumulative profit this year by leg"></canvas></div><p class="note">Cumulative profit in {yr}, after each weekend, by leg.</p></div>'
            + trades + nxt + f"<script>{js}</script>" + tail())
    signal = (("Weekend running" if O["in_weekend"] else "Flat") + f" · next: sell {O['sat_exp']} ATM straddle Sat 08:00 UTC ×{O['size']:.2f}"
              + (f" · DVOL {O['dvol']:.0f}" if O["dvol"] else "") + f" · hedge at {num(O['dn'], 0)}/{num(O['up'], 0)}" + f" · then buy {O['sun_exp']} Sun")
    return body, signal


def main():
    L = live()
    B = make_book()
    O = outlook(B, L)
    os.makedirs(os.path.join(OUT, "Strategies", "WeekendETH", "status"), exist_ok=True)
    open(os.path.join(OUT, "Strategies", "WeekendETH", "index.html"), "w").write(full_page(B))
    st, signal = status_page(B, O, L)
    open(os.path.join(OUT, "Strategies", "WeekendETH", "status", "index.html"), "w").write(st)
    S, P = B["data"]["stats"], B["periods"]
    card = dict(ytd=P["YTD"]["pct"], qtd=P["QTD"]["pct"], mtd=P["MTD"]["pct"] if P["MTD"] else 0.0, year=str(B["marked"].year),
                marked=str(B["marked"].date()), next=str(O["sat"]), signal=signal, per_year=S["cagr"], sharpe=S["sharpe"], maxdd=S["maxdd"],
                ret_dd=S["cagr"] / abs(S["maxdd"]), start=S["start"], end=str(B["marked"].date()), account=CAP)
    json.dump(card, open(os.path.join(OUT, "desk_card.json"), "w"), indent=1)
    json.dump(dict(status="awaiting", signal=dict(text=signal, as_of=str(B["marked"].date()))), open(os.path.join(OUT, "desk_entry.json"), "w"), indent=1)
    W = B["W"]
    book = dict(card=card, periods=P, edge=B["edge"], outlook={k: (str(v) if isinstance(v, (dt.date, dt.datetime)) else v) for k, v in O.items()},
                risk={k: v for k, v in B["risk"].items()}, last_weekend=W.iloc[-1].drop(["path_sat", "path_sun"]).to_dict())
    json.dump(book, open(os.path.join(OUT, "book.json"), "w"), indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (o.item() if hasattr(o, "item") else str(o)))
    print("built", OUT, "| YTD", pct(card["ytd"]), "QTD", pct(card["qtd"]), "MTD", pct(card["mtd"]), "| per year", pct(card["per_year"]), "| signal:", signal)


if __name__ == "__main__":
    main()
