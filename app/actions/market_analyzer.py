import warnings
warnings.filterwarnings("ignore")
import numpy as np
import yfinance as yf
from app.core.logging import logger

ASSET_MAP = {
    "apple": "AAPL",
    "অ্যাপেল": "AAPL",
    "অ্যাপল": "AAPL",
    "aapl": "AAPL",
    "google": "GOOGL",
    "গুগল": "GOOGL",
    "alphabet": "GOOGL",
    "googl": "GOOGL",
    "microsoft": "MSFT",
    "মাইক্রোসফট": "MSFT",
    "msft": "MSFT",
    "tesla": "TSLA",
    "টেসলা": "TSLA",
    "টেস্লা": "TSLA",
    "টেস্টটা": "TSLA",
    "tsla": "TSLA",
    "apple": "AAPL",
    "অ্যাপেল": "AAPL",
    "অ্যাপল": "AAPL",
    "আপেল": "AAPL",
    "আপেলে": "AAPL",
    "aapl": "AAPL",
    "amazon": "AMZN",
    "আমাজন": "AMZN",
    "amzn": "AMZN",
    "nvidia": "NVDA",
    "এনভিডিয়া": "NVDA",
    "এনভিডিয়া": "NVDA",
    "nvda": "NVDA",
    "meta": "META",
    "ফেসবুক": "META",
    "মেটা": "META",
    "bitcoin": "BTC-USD",
    "বিটকয়েন": "BTC-USD",
    "বিটকয়েন": "BTC-USD",
    "btc": "BTC-USD",
    "ethereum": "ETH-USD",
    "ইথেরিয়াম": "ETH-USD",
    "eth": "ETH-USD"
}

def analyze_market_investment(asset: str, investment_amount: float = 0.0, years: int = 1, **kwargs) -> str:
    """
    Fetches live financial market portfolio/stock data, evaluates past 1-year performance,
    and executes 10,000-scenario Monte Carlo simulations & trend mathematics for forecasting.
    """
    if investment_amount is None:
        investment_amount = 0.0
    if years is None:
        years = 1
    clean_key = asset.lower().strip().replace("স্টক", "").replace("শেয়ার", "").replace("stock", "").replace("share", "").strip()
    symbol = ASSET_MAP.get(clean_key, clean_key.upper())
    
    try:
        logger.info(f"[Market Analyzer] Fetching real-time market data for {symbol}...")
        ticker = yf.Ticker(symbol)
        
        # 1-year historical daily closes
        hist = ticker.history(period="1y")
        if hist.empty or len(hist) < 30:
            # Fallback to 6 months or search
            hist = ticker.history(period="6mo")
            
        if hist.empty:
            return f"মার্কেটে '{asset}' ({symbol}) এর লাইভ ডেটা পাওয়া যায়নি। অনুগ্রহ করে সঠিক স্টক সিম্বল (যেমন AAPL, TSLA, GOOGL) উল্লেখ করুন।"
            
        closes = hist['Close'].values
        dates = hist.index
        
        current_price = float(closes[-1])
        start_price = float(closes[0])
        high_52w = float(np.max(closes))
        low_52w = float(np.min(closes))
        
        # 1-Year Growth Percentage
        pct_change_1y = ((current_price - start_price) / start_price) * 100.0
        
        # Daily Returns & Volatility
        daily_returns = np.diff(closes) / closes[:-1]
        mean_daily_return = np.mean(daily_returns)
        daily_volatility = np.std(daily_returns)
        
        # Annualized expected return & volatility
        annual_drift = mean_daily_return * 252
        annual_volatility = daily_volatility * np.sqrt(252)
        
        # 10,000 Monte Carlo Simulations
        num_simulations = 10000
        forecast_days = int(years * 252)
        dt = 1.0 / 252.0
        
        # Geometric Brownian Motion paths
        random_shocks = np.random.normal(0, 1, (num_simulations, forecast_days))
        drift_factor = (annual_drift - 0.5 * (annual_volatility ** 2)) * dt
        vol_factor = annual_volatility * np.sqrt(dt)
        
        daily_multipliers = np.exp(drift_factor + vol_factor * random_shocks)
        end_prices = current_price * np.prod(daily_multipliers, axis=1)
        
        # Percentiles
        median_pred = float(np.median(end_prices))
        p10_bear = float(np.percentile(end_prices, 10))
        p90_bull = float(np.percentile(end_prices, 90))
        profit_prob = float(np.mean(end_prices > current_price) * 100.0)
        expected_gain_pct = ((median_pred - current_price) / current_price) * 100.0
        
        trend_status = "ক্রমাগত উর্ধ্বমুখী (Strong Uptrend)" if pct_change_1y > 15 else ("সামান্য বৃদ্ধি (Moderate Growth)" if pct_change_1y > 0 else "নিম্নমুখী বা সংশোধন (Downtrend/Correction)")
        
        result_str = f"=== LIVE MARKET DATA & PREDICTION: {symbol} ===\n"
        result_str += f"- বর্তমান মার্কেট দর (Current Price): ${current_price:.2f}\n"
        result_str += f"- গত ১ বছরের পারফরম্যান্স: {'+' if pct_change_1y >= 0 else ''}{pct_change_1y:.2f}% (শুরু ছিল ${start_price:.2f}, এখন ${current_price:.2f})\n"
        result_str += f"- ৫২ সপ্তাহের সর্বোচ্চ ও সর্বনিম্ন: Low ${low_52w:.2f} | High ${high_52w:.2f}\n"
        result_str += f"- সার্বিক ট্রেন্ড: {trend_status}\n"
        result_str += f"- অ্যানুয়ালাইজড ভোলাটিলিটি / রিস্ক মার্জিন: {annual_volatility * 100:.1f}%\n"
        result_str += f"\n[ম্যাথমেটিক্যাল প্রজেকশন ও ১০,০০০ সিমুলেশন ফলাফল ({years} বছর মেয়াদী)]:\n"
        result_str += f"- লাভ বা পজিটিভ রিটার্ন পাওয়ার সম্ভাবনা (Probability of Profit): {profit_prob:.1f}%\n"
        result_str += f"- এক্সপেক্টেড মিডিয়ান শেয়ার দর: ${median_pred:.2f} ({'+' if expected_gain_pct >= 0 else ''}{expected_gain_pct:.1f}%)\n"
        result_str += f"- বেয়ারিশ ড্রপ রেঞ্জ (১০% সম্ভাব্য খারাপ পরিস্থিতি): ${p10_bear:.2f}\n"
        result_str += f"- বুলিশ গ্রোথ রেঞ্জ (৯০% আশাবাদী পরিস্থিতি): ${p90_bull:.2f}\n"
        
        if investment_amount and investment_amount > 0:
            expected_total = investment_amount * (median_pred / current_price)
            bear_total = investment_amount * (p10_bear / current_price)
            bull_total = investment_amount * (p90_bull / current_price)
            result_str += f"\n[ইনভেস্টমেন্ট প্রজেকশন ({investment_amount:,.0f} টাকা/ডলার ইনভেস্ট করলে)]:\n"
            result_str += f"- সম্ভাব্য গড় পোর্টফোলিও ভ্যালু: {expected_total:,.0f}\n"
            result_str += f"- খারাপ মার্কেটে (Bear Case): {bear_total:,.0f}\n"
            result_str += f"- সেরা মার্কেটে (Bull Case): {bull_total:,.0f}\n"
            
        return result_str
        
    except Exception as e:
        logger.error(f"[Market Analyzer Error]: {e}")
        return f"মার্কেট ডেটা সংগ্রহ করতে সমস্যা হয়েছে: {e}। লাইভ ওয়েব সার্চ করে তথ্য নেওয়া হচ্ছে।"
