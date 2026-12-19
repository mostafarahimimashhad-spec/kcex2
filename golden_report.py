"""Golden-signal evaluation on backtest trades.csv (needs golden_score column).

Golden = highest golden_score among trades entered at the same scan time
(tie -> highest symbol name, same as bot.py). Compared with all trades,
non-golden trades and a random one-per-scan pick.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

src = Path(sys.argv[1] if len(sys.argv) > 1 else "backtest_3m_results")
d = pd.read_csv(src / "trades.csv")
d = d[(d.in_window == True) & (d.end_kind != "OPEN_AT_END")].copy()
if "golden_score" not in d:
    raise SystemExit("trades.csv has no golden_score column (run the new backtest).")


def stat(x):
    r = x.r_bot
    if not len(r):
        return "| - | 0 | - | - | - | - |"
    pf = r[r > 0].sum() / abs(r[r < 0].sum()) if (r < 0).any() else float("inf")
    return f"{len(r)} | {100*(r>0).mean():.1f}% | {r.mean():+.3f} | {r.sum():+.1f} | {pf:.2f}"


g = d.sort_values(["entry_time", "golden_score", "symbol"], ascending=[True, False, False]).groupby("entry_time").head(1)
rest = d.drop(g.index)
out = ["# گزارش سیگنال طلایی", "", "| گروه | تعداد | برد | میانگین R | جمع R | PF |", "|---|---|---|---|---|---|"]
for name, x in (("همه", d), ("طلایی", g), ("غیرطلایی", rest)):
    out.append(f"| {name} | {stat(x)} |")
rng = np.random.default_rng(1)
rs = [d.groupby("entry_time").sample(1, random_state=int(rng.integers(1e9))).r_bot.mean() for _ in range(500)]
bs = np.array([g.r_bot.sample(len(g), replace=True, random_state=i).mean() for i in range(2000)])
out += ["", f"انتخاب تصادفی یک سیگنال در هر اسکن: میانگین {np.mean(rs):+.3f}R (بازه ۵–۹۵٪: {np.percentile(rs,5):+.3f} تا {np.percentile(rs,95):+.3f})",
        f"طلایی: میانگین {g.r_bot.mean():+.3f}R | بازه ۹۵٪: {np.percentile(bs,2.5):+.3f} تا {np.percentile(bs,97.5):+.3f} | احتمال سودده‌نبودن: {100*np.mean(bs<=0):.0f}%"]
out += ["", "## به تفکیک امتیاز (همه‌ی معاملات)", "", "| امتیاز | تعداد | میانگین R |", "|---|---|---|"]
for sc, x in d.groupby("golden_score"):
    out.append(f"| {sc} | {len(x)} | {x.r_bot.mean():+.3f} |")
out += ["", "## طلایی به تفکیک جهت", "", "| جهت | تعداد | برد | میانگین R | جمع R | PF |", "|---|---|---|---|---|---|"]
for k, x in g.groupby("direction"):
    out.append(f"| {k} | {stat(x)} |")
out += ["", "## طلایی به تفکیک ماه", "", "| ماه | تعداد | میانگین R | جمع R |", "|---|---|---|---|"]
for m, x in g.groupby(g.entry_time.str[:7]):
    out.append(f"| {m} | {len(x)} | {x.r_bot.mean():+.3f} | {x.r_bot.sum():+.1f} |")
text = "\n".join(out)
(src / "GOLDEN_REPORT_FA.md").write_text(text, encoding="utf-8")
print(text)
