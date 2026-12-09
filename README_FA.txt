# فایل‌های تست بک‌تست کیفیت KCEX

این بسته یک **بازپخش زمانیِ معاملات ثبت‌شده** می‌سازد و سه حالت را مقایسه می‌کند:
1. Baseline: همه معاملات بسته‌شده
2. Quality only: فقط معاملات با `quality >= 66`
3. Quality + Adaptive: فیلتر کیفیت به‌علاوه انتخاب نماد با استفاده از معاملات بسته‌شده قبلی همان نماد

## اجرا در ریشه پروژه

فایل `backtest_quality.py` را در ریشه پروژه قرار دهید و پوشه `tests` را با فایل تست در ریشه پروژه ادغام کنید. سپس فایل `trades.csv` خروجی بک‌تست قبلی را در دسترس قرار دهید:

```bash
python backtest_quality.py --trades backtest-results/trades.csv --out backtest-output
```

اجرای تست‌های واحد:

```bash
python -m unittest discover -s tests -p "test_backtest_quality.py" -v
```

تنظیمات قابل تغییر:

```bash
python backtest_quality.py --trades trades.csv --quality-min 66 --adaptive-min-history 5 --adaptive-min-avg-r 0 --out backtest-output
```

خروجی‌ها:
- `quality_backtest_report.txt`
- `quality_backtest_report.json`
- `quality_backtest_decisions.csv`

## محدودیت مهم

این ابزار بک‌تست کامل استراتژی روی کندل خام نیست؛ چون فایل `trades.csv` فقط معاملات/سیگنال‌های قبلی را دارد و داده OHLCV تاریخی را شامل نمی‌شود. این ابزار فقط اثر فیلترهای کیفیت و انتخاب تطبیقی نماد را روی معاملات ثبت‌شده، به‌صورت walk-forward و بدون استفاده از نتیجه آینده، می‌سنجد. برای سنجش واقعی تغییر منطق ورود/خروج، باید داده کندل‌های تاریخی و موتور اجرای سفارش/TP/SL در اختیار باشد.
