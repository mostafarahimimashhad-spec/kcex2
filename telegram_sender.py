import json, urllib.parse, urllib.request
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

def send_message(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        raise RuntimeError("Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in GitHub Secrets.")
    url=f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data=urllib.parse.urlencode({"chat_id":TELEGRAM_CHAT_ID,"text":message,"parse_mode":"HTML","disable_web_page_preview":"true"}).encode()
    with urllib.request.urlopen(urllib.request.Request(url,data=data),timeout=30) as r:
        result=json.loads(r.read().decode())
    if not result.get("ok"): raise RuntimeError(str(result))
