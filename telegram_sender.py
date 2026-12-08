import requests
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, HTTP_TIMEOUT

def send_message(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("TELEGRAM CONFIG MISSING")
        return False
    try:
        response=requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id":TELEGRAM_CHAT_ID,"text":text,"parse_mode":"HTML","disable_web_page_preview":True},
            timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        data=response.json()
        if not data.get("ok"):
            print("TELEGRAM ERROR:",data)
            return False
        return True
    except Exception as exc:
        print("TELEGRAM ERROR:",exc)
        return False
