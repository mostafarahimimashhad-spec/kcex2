#!/usr/bin/env python3
"""Research-only analysis for weighted-vote backtest artifacts.

No fees, funding, or slippage are applied. This script never edits bot code.
"""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

VOTE_COLS = [
    "EMA_12_26_D",
    "ADX_25_DI_D",
    "GOLDEN_DEATH_50_200_4H",
    "TRIPLE_EMA_10_20_50_4H",
]
EXIT_COLS = ["r_bot", "r_scale", "r_scale_be", "r_tp1", "r_tp2"]
EXIT_LABELS = {
    "r_bot": "خروج کامل مدل اصلی (TP3)",
    "r_scale": "خروج پله‌ای با SL ثابت",
    "r_scale_be": "خروج پله‌ای با انتقال SL به سر‌به‌سر",
    "r_tp1": "خروج کامل در TP1",
    "r_tp2": "خروج کامل در TP2",
}


def parse_votes(x):
    try:
        v = json.loads(x) if isinstance(x, str) else {}
        return {k: int(v.get(k, 0)) for k in VOTE_COLS}
    except Exception:
        return {k: 0 for k in VOTE_COLS}


def load_trades(root: Path) -> tuple[pd.DataFrame, str]:
    candidates = list(root.rglob("D_balanced/trades.csv"))
    if candidates:
        p = candidates[0]
        label = "D_balanced"
    else:
        candidates = list(root.rglob("baseline_equal/trades.csv"))
        if not candidates:
            raise FileNotFoundError("D_balanced/trades.csv یا baseline_equal/trades.csv پیدا نشد")
        p = candidates[0]
        label = "baseline_equal"
    df = pd.read_csv(p)
    if "votes" not in df or "r_bot" not in df:
        raise ValueError("ستون‌های votes و r_bot در trades.csv موجود نیست")
    parsed = df["votes"].apply(parse_votes)
    for k in VOTE_COLS:
        df[k] = parsed.apply(lambda z: z[k])
    df["entry_dt"] = pd.to_datetime(df["entry_time"], utc=True, errors="coerce")
    df["end_dt"] = pd.to_datetime(df.get("end_time"), utc=True, errors="coerce")
    df["direction_sign"] = df["direction"].map({"LONG": 1, "SHORT": -1}).fillna(0).astype(int)
    df["vote_agreement"] = sum((df[k] == df["direction_sign"]).astype(int) for k in VOTE_COLS)
    df["vote_conflict"] = sum((df[k] == -df["direction_sign"]).astype(int) for k in VOTE_COLS)
    df["votes_present"] = sum((df[k] != 0).astype(int) for k in VOTE_COLS)
    df["vote_pattern"] = df[VOTE_COLS].astype(str).agg("/".join, axis=1)
    df = df[df["entry_dt"].notna() & df["r_bot"].notna()].copy()
    return df.sort_values("entry_dt").reset_index(drop=True), label


def parse_cache_name(path: Path):
    # SYMBOL_USDT_Hour4_<start>_<end>.csv; symbol itself may contain underscores.
    m = re.match(r"(.+)_USDT_(Hour4|Day1)_\d+_\d+\.csv$", path.name)
    if not m:
        return None
    return m.group(1) + "_USDT", m.group(2)


def adx_series(d: pd.DataFrame, n=14):
    h, l, c = d.high, d.low, d.close
    up = h.diff()
    down = -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/n, adjust=False, min_periods=n).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/n, adjust=False, min_periods=n).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    return adx, atr


def enrich_features(trades: pd.DataFrame, root: Path) -> pd.DataFrame:
    cache_dir = next(iter([p for p in root.rglob("backtest_cache") if p.is_dir()]), None)
    if cache_dir is None:
        print("هشدار: backtest_cache پیدا نشد؛ تحلیل رژیم بازار انجام نمی‌شود.")
        return trades
    cache = {}
    for p in cache_dir.glob("*.csv"):
        parsed = parse_cache_name(p)
        if not parsed:
            continue
        sym, tf = parsed
        try:
            x = pd.read_csv(p)
            if not {"time","open","high","low","close","volume"}.issubset(x.columns):
                continue
            x["dt"] = pd.to_datetime(x["time"], unit="s", utc=True)
            x = x.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
            close = x.close
            x["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
            x["ema50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()
            x["ema20_slope5"] = x.ema20.pct_change(5) * 100
            x["adx14"], x["atr14"] = adx_series(x)
            x["atr_pct"] = x.atr14 / close.replace(0, np.nan) * 100
            x["vol_ratio20"] = x.volume / x.volume.rolling(20, min_periods=10).mean()
            x["trend"] = np.select(
                [(x.ema20 > x.ema50) & (x.ema20_slope5 > 0),
                 (x.ema20 < x.ema50) & (x.ema20_slope5 < 0)],
                [1, -1], default=0)
            cache[(sym, tf)] = x
        except Exception as e:
            print(f"هشدار: {p.name}: {e}")

    rows = []
    for r in trades.itertuples(index=False):
        sym = getattr(r, "symbol")
        t = getattr(r, "entry_dt")
        vals = {}
        for tf, prefix in [("Hour4", "h4"), ("Day1", "d1")]:
            x = cache.get((sym, tf))
            if x is None:
                vals.update({f"{prefix}_{k}": np.nan for k in ["trend","adx14","atr_pct","vol_ratio20"]})
                continue
            # Strictly earlier candle only: conservative anti-lookahead alignment.
            idx = x.dt.searchsorted(t, side="left") - 1
            if idx < 0:
                vals.update({f"{prefix}_{k}": np.nan for k in ["trend","adx14","atr_pct","vol_ratio20"]})
                continue
            z = x.iloc[idx]
            for k in ["trend","adx14","atr_pct","vol_ratio20"]:
                vals[f"{prefix}_{k}"] = z.get(k, np.nan)
        rows.append(vals)
    feat = pd.DataFrame(rows, index=trades.index)
    out = pd.concat([trades, feat], axis=1)
    for pfx in ["h4", "d1"]:
        out[f"{pfx}_trend_aligned"] = (out[f"{pfx}_trend"] == out.direction_sign) & (out[f"{pfx}_trend"] != 0)
        out[f"{pfx}_trend_opposed"] = (out[f"{pfx}_trend"] == -out.direction_sign) & (out[f"{pfx}_trend"] != 0)
        out[f"{pfx}_trend_flat"] = out[f"{pfx}_trend"] == 0
    out["both_tf_aligned"] = out.h4_trend_aligned & out.d1_trend_aligned
    out["either_tf_opposed"] = out.h4_trend_opposed | out.d1_trend_opposed
    out["h4_adx_strong"] = out.h4_adx14 >= 25
    out["h4_adx_weak"] = out.h4_adx14 < 18
    out["d1_adx_strong"] = out.d1_adx14 >= 25
    out["h4_volume_high"] = out.h4_vol_ratio20 >= 1.5
    out["h4_volume_mid"] = out.h4_vol_ratio20 >= 1.2
    return out


def metrics(d: pd.DataFrame, col="r_bot"):
    x = pd.to_numeric(d[col], errors="coerce").dropna()
    if len(x) == 0:
        return {"trades": 0, "win_pct": np.nan, "avg_R": np.nan, "sum_R": 0.0, "profit_factor": np.nan, "max_dd_R": np.nan}
    gains = x[x > 0].sum()
    losses = -x[x < 0].sum()
    eq = x.cumsum()
    dd = eq - eq.cummax().clip(lower=0)
    return {"trades": int(len(x)), "win_pct": float((x > 0).mean()*100), "avg_R": float(x.mean()),
            "sum_R": float(x.sum()), "profit_factor": float(gains/losses) if losses else float("inf"),
            "max_dd_R": float(-dd.min())}


def summarize_groups(df, by, filename, outdir, min_n=20):
    rows=[]
    for key, g in df.groupby(by, dropna=False):
        if len(g) < min_n: continue
        m=metrics(g)
        if isinstance(key, tuple): key=" | ".join(map(str,key))
        rows.append({"group":key,**m})
    pd.DataFrame(rows).sort_values("avg_R",ascending=False).to_csv(outdir/filename,index=False)


def filter_report(train, test, outdir):
    # Fixed, interpretable hypotheses; selected only on chronological training data.
    specs = {
      "votes_agree_3plus": lambda d: d.vote_agreement >= 3,
      "votes_agree_4": lambda d: d.vote_agreement == 4,
      "h4_trend_aligned": lambda d: d.h4_trend_aligned,
      "d1_trend_aligned": lambda d: d.d1_trend_aligned,
      "both_tf_aligned": lambda d: d.both_tf_aligned,
      "avoid_opposed_tf": lambda d: ~d.either_tf_opposed,
      "h4_adx_ge_25": lambda d: d.h4_adx_strong,
      "h4_adx_lt_18": lambda d: d.h4_adx_weak,
      "d1_adx_ge_25": lambda d: d.d1_adx_strong,
      "h4_volume_ge_1_2": lambda d: d.h4_volume_mid,
      "h4_volume_ge_1_5": lambda d: d.h4_volume_high,
      "breakout_only": lambda d: d.kind == "BREAKOUT",
      "pullback_only": lambda d: d.kind == "PULLBACK",
      "regular_only": lambda d: d.kind == "REGULAR",
    }
    rows=[]
    for name, fn in specs.items():
        for part, base in [("train",train),("test",test)]:
            try: g=base[fn(base)]
            except Exception: continue
            rows.append({"filter":name,"period":part,**metrics(g)})
    # A few predeclared two-factor filters.
    pairs = [
      ("aligned_and_adx25", lambda d: d.h4_trend_aligned & (d.h4_adx14 >= 25)),
      ("aligned_and_volume12", lambda d: d.h4_trend_aligned & (d.h4_vol_ratio20 >= 1.2)),
      ("no_opposed_and_adx25", lambda d: (~d.either_tf_opposed) & (d.h4_adx14 >= 25)),
      ("3votes_and_aligned", lambda d: (d.vote_agreement >= 3) & d.h4_trend_aligned),
      ("3votes_and_volume12", lambda d: (d.vote_agreement >= 3) & (d.h4_vol_ratio20 >= 1.2)),
    ]
    for name,fn in pairs:
        for part,base in [("train",train),("test",test)]:
            g=base[fn(base)]
            rows.append({"filter":name,"period":part,**metrics(g)})
    f=pd.DataFrame(rows)
    f.to_csv(outdir/"entry_filter_results_train_test.csv",index=False)
    tr=f[(f.period=="train")&(f.trades>=80)].sort_values(["avg_R","sum_R"],ascending=False)
    selected=tr.head(3)["filter"].tolist()
    lookup={name:fn for name,fn in list(specs.items())+pairs}
    sel=[]
    for name in selected:
        for part,base in [("train",train),("test",test)]:
            g=base[lookup[name](base)]
            sel.append({"selected_on_train":name,"period":part,**metrics(g)})
    pd.DataFrame(sel).to_csv(outdir/"top_filters_selected_on_train.csv",index=False)
    return selected


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default="input_data",help="پوشه استخراج‌شده artifact")
    ap.add_argument("--output",default="research_output")
    ap.add_argument("--train-fraction",type=float,default=.70)
    args=ap.parse_args()
    root=Path(args.input); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    df,variant=load_trades(root)
    df=enrich_features(df,root)
    # Strict chronological holdout; no random shuffling.
    cut=int(len(df)*args.train_fraction)
    train,test=df.iloc[:cut].copy(),df.iloc[cut:].copy()
    if len(train)<100 or len(test)<50: raise RuntimeError("برای تقسیم train/test داده کافی نیست")

    # 1) Each vote's conditional contribution among trades actually taken by this strategy.
    vote_rows=[]
    for v in VOTE_COLS:
        for state,mask in [("هم‌جهت با معامله",df[v]==df.direction_sign),("مخالف معامله",df[v]==-df.direction_sign),("خنثی/ناموجود",df[v]==0)]:
            g=df[mask]
            vote_rows.append({"vote":v,"condition":state,**metrics(g)})
    pd.DataFrame(vote_rows).to_csv(out/"individual_vote_contribution.csv",index=False)

    # 2) Vote patterns / agreement counts.
    summarize_groups(df,"vote_pattern","vote_combinations.csv",out,15)
    summarize_groups(df,"vote_agreement","vote_agreement_levels.csv",out,20)
    summarize_groups(df,"direction","long_short.csv",out,20)
    summarize_groups(df,"kind","signal_kind.csv",out,20)
    summarize_groups(df,"symbol","symbol_performance.csv",out,20)
    df["month"]=df.entry_dt.dt.strftime("%Y-%m")
    summarize_groups(df,"month","monthly_performance.csv",out,10)

    # 3) Regime and filter diagnostics.
    for col in ["h4_trend_aligned","h4_trend_opposed","h4_trend_flat","d1_trend_aligned","d1_trend_opposed","d1_trend_flat","both_tf_aligned","either_tf_opposed","h4_adx_strong","h4_adx_weak","d1_adx_strong","h4_volume_high","h4_volume_mid"]:
        if col in df:
            summarize_groups(df,col,f"regime_{col}.csv",out,15)
    selected=filter_report(train,test,out)

    # 4) Exit comparison, full period and chronological holdout.
    exit_rows=[]
    for col in EXIT_COLS:
        for part,base in [("all",df),("train",train),("test",test)]:
            exit_rows.append({"exit_model":EXIT_LABELS[col],"column":col,"period":part,**metrics(base,col)})
    pd.DataFrame(exit_rows).to_csv(out/"exit_model_comparison.csv",index=False)

    # Full detailed enriched table for reproducibility.
    df.to_csv(out/"trades_with_market_features.csv",index=False)
    # Report limitations and summary.
    base=metrics(df); trm=metrics(train); tem=metrics(test)
    lines=["# گزارش تحقیقاتی رأی‌ها و وضعیت بازار", "",
      f"- منبع معاملات: {variant}",f"- تعداد معاملات: {len(df)}",f"- تقسیم زمانی: {len(train)} آموزش / {len(test)} آزمون مستقل زمانی (آخرین {100*(1-args.train_fraction):.0f}٪)",
      "- کارمزد، فاندینگ و لغزش قیمت: **محاسبه نشده‌اند**.","- منطق ربات اصلی تغییر نکرده است.","",
      "## نتیجه کلی مدل خروج اصلی",f"- کل داده: {base['trades']} معامله، برد {base['win_pct']:.2f}٪، میانگین {base['avg_R']:.4f}R، مجموع {base['sum_R']:.2f}R، PF {base['profit_factor']:.3f}، افت {base['max_dd_R']:.2f}R.",
      f"- آموزش: میانگین {trm['avg_R']:.4f}R، مجموع {trm['sum_R']:.2f}R، PF {trm['profit_factor']:.3f}.",
      f"- آزمون مستقل زمانی: میانگین {tem['avg_R']:.4f}R، مجموع {tem['sum_R']:.2f}R، PF {tem['profit_factor']:.3f}.","",
      "## سه فیلتر برتر انتخاب‌شده فقط با داده آموزش",*(f"- {x}" for x in selected),"",
      "## فایل‌های خروجی مهم",
      "- `individual_vote_contribution.csv`: عملکرد معاملات وقتی هر رأی هم‌جهت/مخالف جهت معامله بوده است.",
      "- `vote_combinations.csv`: عملکرد الگوهای دقیق رأی‌ها.",
      "- `vote_agreement_levels.csv`: عملکرد بر اساس تعداد رأی‌های موافق.",
      "- `regime_*.csv`: عملکرد در وضعیت‌های مختلف روند، ADX و حجم.",
      "- `entry_filter_results_train_test.csv`: فیلترهای ورود روی آموزش و آزمون.",
      "- `top_filters_selected_on_train.csv`: فیلترهای برتر انتخاب‌شده روی آموزش و سپس ارزیابی‌شده روی آزمون.",
      "- `exit_model_comparison.csv`: مقایسه روش‌های خروج.",
      "- `trades_with_market_features.csv`: معاملات همراه ویژگی‌های بازار.","",
      "## محدودیت‌های مهم و تفسیر درست",
      "1. رأی‌ها فقط برای معاملات نهایی ثبت‌شده در فایل trades.csv موجودند؛ بنابراین سهم هر رأی در میان معاملات اجراشده سنجیده می‌شود، نه دقت مستقل آن رأی در تمام 49,159 اسکن. برای دقت مستقل واقعی باید در اجرای بعدی، رأی هر چهار استراتژی در هر اسکن (حتی وقتی معامله‌ای صادر نمی‌شود) ذخیره شود.",
      "2. ویژگی‌های بازار از آخرین کندل کاملاً قبل از زمان ورود محاسبه می‌شوند تا از نگاه به آینده جلوگیری شود؛ این هم‌ترازی محافظه‌کارانه است.",
      "3. این تحلیل از نتایج معاملات بک‌تست قبلی استفاده می‌کند و معاملات حذف‌شده/کاندیداهای ردشده را بازسازی نمی‌کند؛ فیلترها عملکرد مشروط روی معاملات موجود را نشان می‌دهند.",
      "4. تست مستقل زمانی، آخرین بخش تاریخ را کنار می‌گذارد و فیلترها فقط با بخش قدیمی‌تر انتخاب می‌شوند. با این حال این یک اعتبارسنجی اولیه است، نه تضمین سود آینده.",
      "5. کندل 4H و روزانه ممکن است برای بعضی نمادها ناقص یا با تاریخ شروع متفاوت باشند؛ ستون‌های خالی در CSVها باید بررسی شوند.",
      "6. هیچ هزینه‌ای کسر نشده است؛ نتایج قبل از هزینه‌اند.",
    ]
    (out/"REPORT_FA.md").write_text("\n".join(lines),encoding="utf-8")
    meta={"source_variant":variant,"trades":len(df),"train_trades":len(train),"test_trades":len(test),"train_fraction":args.train_fraction,
          "fees_included":False,"funding_included":False,"slippage_included":False,"selected_filters":selected,
          "overall":base,"train":trm,"test":tem,"vote_fields":VOTE_COLS}
    (out/"summary.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print((out/"REPORT_FA.md").read_text(encoding="utf-8"))

if __name__=="__main__": main()
