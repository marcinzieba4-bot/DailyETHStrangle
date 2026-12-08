"""Publish WeekendETH Straddle to zembihf.xyz (S3 s3bucketmz/veerock-site/static + CloudFront).

  python3 site/build_site.py                  # refresh the book, rebuild both pages into results/site/
  python3 site/deploy_site.py --dry-run       # write patched site files to results/site_patched/, upload nothing
  python3 site/deploy_site.py                 # back up, upload, invalidate

Idempotent (a second run updates the numbers, nothing is duplicated):
  1. uploads Strategies/WeekendETH/index.html (full report) and .../status/index.html (what is on now)
  2. strategies/index.html: tab button + overview card in "Crypto Strategies" right after CandleCTA ETH,
     and _CONTENT["weekend-eth"] (iframe to the full report) right after the CandleCTA block
  3. index.html (Strategy Desk): a card right after CandleCTA ETH, in the server HTML and in the React payload;
     the "N systematic strategies" sentence follows the number of desk cards
  4. data/strategy_desk.json: the "weekend-eth" signal line (other entries untouched)
Live files are fetched right before patching (other projects edit the same pages).
Every overwritten file is first copied to veerock-site/backups/<UTC>-veerock-site-static-<path>.
index.txt (the client-side navigation payload) is not touched, same as the other strategy deploys.
Credentials: AWS_Key / AWS_Pass.
"""
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import boto3

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT_DIR, "results", "site")
PATCHED = os.path.join(ROOT_DIR, "results", "site_patched")
BUCKET, ROOT, DIST = "s3bucketmz", "veerock-site/static/", "E15IJW4438D21G"
ID, NAME, BASE = "weekend-eth", "WeekendETH Straddle", "/Strategies/WeekendETH/"
SUB = "Sell Saturday straddle · buy Sunday straddle · 3% hedge"
SRC, SRC_NAME, SRC_BASE = "candle-cta", "CandleCTA ETH", "/Strategies/CandleCTA/"       # we sit right after this one
FALLBACK = "impliedvol-premia"                                                          # Skew Momentum, if CandleCTA is gone
M = "−"
WORDS = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten"}


def pct(x, d=1):
    return ("+" if x >= 0 else M) + f"{abs(x):.{d}f}%"


def session():
    return boto3.session.Session(aws_access_key_id=os.environ["AWS_Key"], aws_secret_access_key=os.environ["AWS_Pass"])


def match_div(html, start):
    depth = 0
    for m in re.finditer(r'<div\b|</div>', html[start:]):
        depth += 1 if m.group(0) == '<div' else -1
        if depth == 0:
            return start + m.end()
    raise ValueError("unbalanced div")


def match_bracket(s, start):
    depth, in_str, i = 0, False, start
    while i < len(s):
        if s.startswith('\\"', i):
            in_str = not in_str
            i += 2
            continue
        if not in_str:
            if s[i] == '[':
                depth += 1
            elif s[i] == ']':
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise ValueError("unbalanced bracket")


# ---------------------------------------------------------------- strategies/index.html
def patch_strategies(html, c):
    before = html
    html = re.sub(r'<button class="strat-btn[^>]*data-strategy="%s"[^>]*>[^<]*</button>' % ID, "", html)
    k = html.find(f"loadStrategy('{ID}',document.querySelector")
    if k > 0:
        a = html.rfind('<div class="card-hover', 0, k)
        html = html[:a].rstrip() + html[match_div(html, a):]
    html = re.sub(r'\n// WeekendETH-begin.*?// WeekendETH-end', "", html, flags=re.S)

    # tab button: after CandleCTA ETH (else after Skew Momentum)
    btn = (re.search(r'<button class="strat-btn[^>]*data-strategy="%s"[^>]*>[^<]*</button>' % SRC, html)
           or re.search(r'<button class="strat-btn[^>]*data-strategy="%s"[^>]*>[^<]*</button>' % FALLBACK, html))
    assert btn, "CandleCTA / Skew Momentum tab button not found"
    src_id = re.search(r'data-strategy="([^"]+)"', btn.group(0)).group(1)
    label = re.search(r'>([^<]*)</button>', btn.group(0)).group(1)
    mine = btn.group(0).replace(f'data-strategy="{src_id}"', f'data-strategy="{ID}"').replace(f">{label}</button>", f">{NAME}</button>")
    mine = re.sub(r"(loadStrategy\(')%s(')" % re.escape(src_id), r"\g<1>%s\g<2>" % ID, mine)
    html = html[:btn.end()] + mine + html[btn.end():]

    # overview card: after the CandleCTA card in the Crypto grid
    k = html.find(f"loadStrategy('{SRC}',document.querySelector")
    if k < 0:
        k = html.find(f"loadStrategy('{FALLBACK}',document.querySelector")
    assert k > 0, "CandleCTA / Skew Momentum overview card not found"
    a = html.rfind('<div class="card-hover', 0, k)
    e = match_div(html, a)
    card = (f'\n    <div class="card-hover cursor-pointer rounded-2xl border border-vr-gold bg-gradient-to-b from-vr-gold/8 to-vr-card p-7 flex flex-col" '
            f'onclick="loadStrategy(\'{ID}\',document.querySelector(\'[data-strategy={ID}]\'))">\n'
            f'      <div class="font-serif text-2xl font-bold text-vr-text mb-1">{NAME}</div>\n'
            f'      <div class="text-vr-faint text-xs uppercase tracking-wide mb-4">{SUB}</div>\n'
            f'      <div class="grid grid-cols-2 gap-3 mb-5 flex-1">\n'
            f'        <div><div class="font-serif text-xl font-bold text-vr-gold">{pct(c["per_year"], 0)}</div><div class="text-vr-faint text-xs">Per Year (compounded)</div></div>\n'
            f'        <div><div class="font-serif text-xl font-bold text-vr-gold">{c["sharpe"]:.2f}</div><div class="text-vr-faint text-xs">Sharpe</div></div>\n'
            f'        <div><div class="font-serif text-xl font-bold text-vr-text">{c["ret_dd"]:.2f}</div><div class="text-vr-faint text-xs">Return / Max DD</div></div>\n'
            f'        <div><div class="font-serif text-xl font-bold text-vr-text">&#8722;{abs(c["maxdd"]):.0f}%</div><div class="text-vr-faint text-xs">Max DD (of peak equity)</div></div>\n'
            f'      </div>\n      <span class="text-vr-gold text-xs font-semibold">View Strategy &#8594;</span>\n    </div>')
    html = html[:e] + card + html[e:]

    # strategy content: after the CandleCTA block (else after the Skew Momentum alias)
    anchor = "// CandleCTA-end"
    i = html.find(anchor)
    if i < 0:
        anchor = '_CONTENT["skew-momentum"] = _CONTENT["impliedvol-premia"];'
        i = html.find(anchor)
    assert i > 0, "content anchor not found"
    j = i + len(anchor)
    content = (f'\n// WeekendETH-begin: {NAME} (crypto). Pages: {BASE} (+status/). Rendered by DailyETHStrangle site/build_site.py + site/deploy_site.py.\n'
               f'_CONTENT["{ID}"] = \'<div class="mb-10"><div class="flex items-center gap-2 mb-4"><span class="w-6 h-px bg-vr-gold"></span>'
               '<span class="text-vr-gold text-xs font-semibold tracking-widest uppercase">Crypto Strategy</span></div>'
               f'<h1 class="font-serif text-4xl md:text-5xl font-bold text-vr-text mb-4">{NAME}</h1>'
               '<p class="text-vr-muted text-lg max-w-2xl leading-relaxed">Every weekend on Deribit ETH daily options: sell the at-the-money straddle at Saturday 08:00 UTC '
               '(expires Sunday 08:00), hedge once with the perp if ETH moves 3% from the strike, then buy the Sunday straddle into the Monday open. '
               'Saturdays are priced for more movement than they deliver; Sundays are priced for less. '
               f'Backtest {c["start"][:4]}&ndash;{c["end"][:4]} on real Deribit option prices, compounding: {pct(c["per_year"], 0)} a year, Sharpe {c["sharpe"]:.2f}, '
               f'largest drawdown {M}{abs(c["maxdd"]):.0f}%. {c["year"]} so far {pct(c["ytd"])}. '
               f'<a href="{BASE}status/" class="text-vr-gold">What is on now &#8594;</a></p></div>'
               f'<iframe src="{BASE}index.html" title="{NAME} strategy page" style="width:100%;height:1400px;border:1px solid #e5e5ee;border-radius:12px;background:#ffffff" '
               'onload="try{var d=this.contentWindow.document;this.style.height=(d.documentElement.scrollHeight+32)+&#39;px&#39;}catch(e){}"></iframe>\';\n// WeekendETH-end')
    assert "'" not in content.split("= '", 1)[1].rsplit("';", 1)[0], "unescaped quote in _CONTENT"
    html = html[:j] + content + html[j:]
    assert html.count(f'data-strategy="{ID}"') == 1 and html.count(f'_CONTENT["{ID}"]') == 1 and html.count(f"loadStrategy('{ID}'") == 2
    return html, html != before


# ---------------------------------------------------------------- index.html (Strategy Desk)
def note_text(c):
    return f'MTD {pct(c["mtd"])} · QTD {pct(c["qtd"])} · marked {c["marked"]} · next sale {c["next"]} · '


def retarget(card, c, rsc):
    card = card.replace(SRC_BASE, BASE).replace(SRC, ID)
    note = note_text(c)
    tone = "text-vr-green" if c["ytd"] >= 0 else "text-vr-red"
    if rsc:
        card = re.sub(r'(\\"children\\":\\")' + re.escape(SRC_NAME) + r'(\\")', lambda m: m.group(1) + NAME + m.group(2), card, count=1)
        card = re.sub(r'(text-vr-faint text-xs uppercase tracking-wide mb-6\\",\\"children\\":\\")(.*?)(\\")', lambda m: m.group(1) + SUB + m.group(3), card, count=1)
        card = re.sub(r'(sd-sigtext-' + ID + r'\\",\\"children\\":\\")(.*?)(\\")', lambda m: m.group(1) + c["signal"] + m.group(3), card)
        card = re.sub(r'font-serif text-2xl font-bold text-vr-(green|red|text)(\\",\\"id\\":\\"sd-pfval-' + ID + r'\\",\\"data-sd\\":\\"1\\",\\"children\\":\\")(.*?)(\\")',
                      lambda m: "font-serif text-2xl font-bold " + tone + m.group(2) + pct(c["ytd"]) + m.group(4), card)
        card = re.sub(r'(sd-pfdelta-' + ID + r'\\",\\"children\\":\\")(.*?)(\\")', lambda m: m.group(1) + c["year"] + m.group(3), card)
        card = re.sub(r'(sd-pfnote-' + ID + r'\\",\\"children\\":\[\\")(.*?)(\\")', lambda m: m.group(1) + note + m.group(3), card)
    else:
        card = card.replace(f">{SRC_NAME}</a>", f">{NAME}</a>", 1)
        card = re.sub(r'(<div class="text-vr-faint text-xs uppercase tracking-wide mb-6">)(.*?)(</div>)', lambda m: m.group(1) + SUB + m.group(3), card, count=1)
        card = re.sub(r'(id="sd-sigtext-' + ID + r'">)(.*?)(</span>)', lambda m: m.group(1) + c["signal"] + m.group(3), card)
        card = re.sub(r'font-serif text-2xl font-bold text-vr-(green|red|text)(" id="sd-pfval-' + ID + r'" data-sd="1">)(.*?)(</span>)',
                      lambda m: "font-serif text-2xl font-bold " + tone + m.group(2) + pct(c["ytd"]) + m.group(4), card)
        card = re.sub(r'(id="sd-pfdelta-' + ID + r'">)(.*?)(</span>)', lambda m: m.group(1) + c["year"] + m.group(3), card)
        card = re.sub(r'(id="sd-pfnote-' + ID + r'">)(.*?)(<a )', lambda m: m.group(1) + note + m.group(3), card)
    for need in (NAME, SUB, c["signal"], pct(c["ytd"]), note, BASE + "status/", tone):
        assert need in card, f"card retarget failed: {need}"
    assert SRC not in card and SRC_NAME not in card and "CandleCTA" not in card
    return card


H_OPEN = '<div class="rounded-2xl border border-vr-border bg-vr-card p-7 flex flex-col">'
R_OPEN = '[\\"$\\",\\"div\\",null,{\\"className\\":\\"rounded-2xl border border-vr-border bg-vr-card p-7 flex flex-col\\"'


def patch_home(html, c):
    before = html
    k = html.find(f'id="sd-sigdot-{ID}"')                      # drop our earlier card (server HTML, then payload)
    if k > 0:
        a = html.rfind(H_OPEN, 0, k)
        html = html[:a] + html[match_div(html, a):]
        k = html.find(f'sd-sigdot-{ID}\\"')
        a = html.rfind(R_OPEN, 0, k)
        e = match_bracket(html, a)
        assert html[a - 1] == ","
        html = html[:a - 1] + html[e:]
    assert ID not in html
    k = html.find(f'id="sd-sigdot-{SRC}"')
    assert k > 0, "CandleCTA ETH desk card not found"
    a = html.rfind(H_OPEN, 0, k)
    e = match_div(html, a)
    html = html[:e] + retarget(html[a:e], c, False) + html[e:]
    k = html.find(f'sd-sigdot-{SRC}\\"')
    assert k > 0, "CandleCTA ETH card not found in the React payload"
    a = html.rfind(R_OPEN, 0, k)
    e = match_bracket(html, a)
    html = html[:e] + "," + retarget(html[a:e], c, True) + html[e:]
    n = len(set(re.findall(r'id="sd-sigdot-([^"]+)"', html)))
    pat = r'\b(' + "|".join(WORDS.values()) + r') systematic strategies'
    assert len(re.findall(pat, html)) == 2, "expected the 'N systematic strategies' sentence twice"
    html = re.sub(pat, f"{WORDS[n]} systematic strategies", html)
    assert html.count(f"sd-pfval-{ID}") == 2 and html.count(f"sd-sigtext-{ID}") == 2 and html.count(f"sd-pfval-{SRC}") == 2
    return html, html != before


def main():
    dry = "--dry-run" in sys.argv
    s3 = session().client("s3")
    get = lambda k: s3.get_object(Bucket=BUCKET, Key=ROOT + k)["Body"].read().decode("utf-8")  # noqa: E731
    c = json.load(open(os.path.join(SITE, "desk_card.json")))
    changes = {}
    for k in ("Strategies/WeekendETH/index.html", "Strategies/WeekendETH/status/index.html"):
        changes[k] = (open(os.path.join(SITE, k)).read(), "text/html")
    st, ch = patch_strategies(get("strategies/index.html"), c)
    if ch:
        changes["strategies/index.html"] = (st, "text/html")
    home, ch = patch_home(get("index.html"), c)
    if ch:
        changes["index.html"] = (home, "text/html")
    feed = json.loads(get("data/strategy_desk.json"))
    feed["strategies"][ID] = json.load(open(os.path.join(SITE, "desk_entry.json")))
    changes["data/strategy_desk.json"] = (json.dumps(feed, indent=1, ensure_ascii=False), "application/json")
    if dry:
        for k, (body, _) in changes.items():
            p = os.path.join(PATCHED, k)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(body)
        print("dry run: wrote", list(changes), "to", PATCHED)
        return
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for k, (body, ctype) in changes.items():
        try:
            s3.copy_object(Bucket=BUCKET, CopySource={"Bucket": BUCKET, "Key": ROOT + k}, Key=f"veerock-site/backups/{ts}-veerock-site-static-{k.replace('/', '-')}")
            print("backed up", k)
        except s3.exceptions.ClientError:
            print("new file", k)
        s3.put_object(Bucket=BUCKET, Key=ROOT + k, Body=body.encode("utf-8"), ContentType=ctype + ("; charset=utf-8" if ctype == "text/html" else ""),
                      CacheControl="public, max-age=60, must-revalidate")
        print("uploaded", k)
    paths = ["/", "/index.html", "/strategies/*", "/Strategies/WeekendETH/*", "/data/strategy_desk.json"]
    inv = session().client("cloudfront").create_invalidation(DistributionId=DIST, InvalidationBatch={
        "Paths": {"Quantity": len(paths), "Items": paths}, "CallerReference": f"weekendeth-{ts}-{time.time()}"})
    print("invalidation", inv["Invalidation"]["Id"], "| backups prefix", f"veerock-site/backups/{ts}-")


if __name__ == "__main__":
    main()
