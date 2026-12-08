"""Run the bot every 10 minutes on YOUR machine (non-US IP): PC, Android Termux, or a free VPS.

  export TELEGRAM_TOKEN=...   export TELEGRAM_CHAT_ID=...
  python scripts/run_local.py
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INTERVAL = int(os.getenv("LOOP_SECONDS", "600"))

import bot  # noqa: E402

while True:
    started = time.time()
    try:
        bot.main()
    except SystemExit as exc:
        print("run ended:", exc.code)
    except Exception:
        traceback.print_exc()
    time.sleep(max(30, INTERVAL - (time.time() - started)))
