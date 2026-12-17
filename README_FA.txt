# ربات Four Strategy Crypto Signals

این نسخه یک ربات هشداردهنده برای قراردادهای آتی MEXC است. ربات هیچ سفارش خرید یا فروشی ثبت نمی‌کند.

## نصب در GitHub
1. همه فایل‌های ZIP را در ریشه مخزن `mostafarahimimashhad-spec/kcex2` جایگزین کنید.
2. در `Settings → Secrets and variables → Actions` دو Secret با نام‌های `TELEGRAM_TOKEN` و `TELEGRAM_CHAT_ID` بسازید.
3. به تب `Actions` بروید و Workflow با نام `Four Strategy Crypto Signals` را اجرا کنید.
4. اسکن خودکار هر چهار ساعت اجرا می‌شود؛ اجرای دستی هم فعال است.

## استراتژی‌ها
- EMA 12/26 روزانه
- ADX بالای 25 و DI روزانه
- Golden/Death Cross میانگین ساده 50/200 در 4 ساعته
- Triple EMA 10/20/50 در 4 ساعته

فرمول‌ها و شروط محاسباتی در این اصلاح تغییر نکرده‌اند. تغییر انجام‌شده مربوط به فعال‌سازی اجرای ربات، تشخیص وضعیت فعال در اولین اسکن، جلوگیری از هشدار تکراری، retry محدود API و گزارش خطاهاست.

## فایل‌های اصلی
- `bot.py`: اجرای اسکن و ارسال هشدارها
- `.github/workflows/signals.yml`: Workflow فعال
- `data/sent_signals.json`: حافظه سیگنال‌های ارسال‌شده و آخرین جهت هر استراتژی
- `tests/test_four_strategy_bot.py`: تست‌های نسخه فعال

کد فایل‌های قدیمی و بلااستفاده در ZIP نگه داشته شده، اما محتوای آن‌ها خالی است.
