import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
load_dotenv()
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
client = TradingClient(API_KEY, SECRET_KEY, paper=True)
account = client.get_account()
print(f"模拟账户现金：{account.cash}")