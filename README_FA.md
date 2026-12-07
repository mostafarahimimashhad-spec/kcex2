# ربات سیگنال KCEX بر پایه حمایت، مقاومت و روند

این پروژه از صفر ساخته شده و به کدهای ربات قبلی وابسته نیست. فقط هشدار تلگرام می‌فرستد و هیچ endpoint سفارش‌گذاری یا کلید API خصوصی ندارد.

## راه‌اندازی
1. تمام فایل‌ها را در ریشه مخزن قرار دهید.
2. پوشه `.github/workflows/main.yml` را حفظ کنید.
3. در GitHub > Settings > Secrets and variables > Actions دو Secret بسازید:
   - `TELEGRAM_TOKEN`
   - `TELEGRAM_CHAT_ID`
4. در Settings > Actions > General، گزینه **Read and write permissions** را برای GITHUB_TOKEN فعال کنید تا `state.json` ذخیره شود.
5. از Actions، workflow با نام `KCEX Market Structure Signals` را دستی اجرا کنید یا منتظر اجرای زمان‌بندی‌شده بمانید.

## استراتژی
- روند 4H و 1H؛ ساختار حمایت/مقاومت از پیوت‌های تأییدشده؛ ورود با کندل 15m.
- هر دو نوع برگشت (Reversal) و ادامه روند (Continuation).
- امتیاز کیفیت حداقل 75/100.
- حد ضرر پشت ناحیه ساختاری با بافر ATR؛ هدف حداقل 1.7R.
- فیلتر نقدشوندگی پیش‌فرض 5 میلیون USDT در 24 ساعت.
- پیگیری TP/SL با کندل‌های 5 دقیقه‌ای و نگهداری state در Git.

## نکته مهم درباره API
مستندات عمومی رسمی و کامل KCEX برای مسیرهای بدون احراز هویت در دسترس نبود. آداپتور با مسیرهای رایج عمومی futures و چند قالب پاسخ سازگار طراحی شده، اما قبل از اتکا باید اجرای آزمایشی را بررسی کنید. اگر endpoint یا نام interval در حساب/سرویس فعلی متفاوت باشد، لاگ `TICKER ERROR` یا `SYMBOL ERROR` نشان می‌دهد و باید فقط آداپتور `kcex_client.py` متناسب شود.

## متغیرهای قابل تنظیم
`MIN_TURNOVER_USDT` (پیش‌فرض 5,000,000)، `MIN_QUALITY_SCORE` (75)، `MAX_SYMBOLS` (80)، `MAX_SIGNALS_PER_SCAN` (4)، `COOLDOWN_MINUTES` (90).
