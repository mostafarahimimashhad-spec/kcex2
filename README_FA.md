# ربات حمایت و مقاومت (MEXC Futures)

اجرا: ورک‌فلوی **Level Alerts** (هر ۱۵ دقیقه). سکرت‌ها: TELEGRAM_TOKEN و TELEGRAM_CHAT_ID
بک‌تست: ورک‌فلوی **SR Backtest** (دستی). نتیجه در لاگ و تلگرام می‌آید.

- `sr_engine.py` انتخاب ناحیه و سیگنال
- `level_alert.py` ربات
- `sr_backtest.py` مقایسه با روش قبلی و سطح تصادفی + نتیجه‌ی سیگنال‌ها

تنظیمات: SCAN_COINS=15 ، SIGNALS=1 (برای خاموش کردن سیگنال: 0) ، MIN_RR=1.5 ، FEE_ROUNDTRIP=0.0012

سیگنال‌ها آزمایشی‌اند و توصیه‌ی مالی نیستند.
