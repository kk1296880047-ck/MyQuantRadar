import os
# 强制忽略系统残留代理
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''
os.environ['all_proxy'] = ''
os.environ['ALL_PROXY'] = ''

import streamlit as st
import akshare as ak
import pandas as pd
import random
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import numpy as np
import time
import datetime

# ==========================================
# 页面基础设置
# ==========================================
st.set_page_config(page_title="V10.3 量化投研终端", layout="wide", page_icon="📈")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Songti SC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False 

# ==========================================
# 1. 底层数据中心 (强化反爬虫)
# ==========================================
@st.cache_data(ttl=300) 
def fetch_data(stock_code, start_date, end_date):
    error_msg = ""
    # 增加尝试次数，加大重试间隔
    for i in range(4):
        try:
            df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
            if df is None or df.empty: 
                raise ValueError("接口返回了空数据")
                
            df = df[['日期', '开盘', '收盘', '最高', '最低', '成交量']]
            df['日期'] = pd.to_datetime(df['日期'])
            df.set_index('日期', inplace=True)
            df.attrs['data_source'] = 'Real/真实市场数据'
            return df
        except Exception as e:
            error_msg = str(e)
            # 重试前强制休息 3 到 5 秒，防止被服务器彻底拉黑
            time.sleep(random.uniform(3.0, 5.0)) 
            
    raise RuntimeError(f"网络请求被东方财富拦截: {error_msg}")

def calculate_master_indicators(df):
    df['MA5'] = df['收盘'].rolling(window=5).mean()
    df['MA20'] = df['收盘'].rolling(window=20).mean()
    df['MA60'] = df['收盘'].rolling(window=60).mean() 
    df['Vol_MA5'] = df['成交量'].rolling(window=5).mean()
    
    df['BOLL_MID'] = df['收盘'].rolling(window=20).mean()
    df['BOLL_STD'] = df['收盘'].rolling(window=20).std()
    df['BOLL_UP'] = df['BOLL_MID'] + 2 * df['BOLL_STD']
    df['BOLL_LOW'] = df['BOLL_MID'] - 2 * df['BOLL_STD']
    
    low_list = df['最低'].rolling(window=9, min_periods=9).min()
    high_list = df['最高'].rolling(window=9, min_periods=9).max()
    rsv = (df['收盘'] - low_list) / (high_list - low_list) * 100
    df['K'] = rsv.ewm(com=2).mean()
    df['D'] = df['K'].ewm(com=2).mean()
    df['J'] = 3 * df['K'] - 2 * df['D']

    exp1 = df['收盘'].ewm(span=12, adjust=False).mean()
    exp2 = df['收盘'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = (df['MACD'] - df['Signal_Line']) * 2
    
    tr = pd.concat([df['最高'] - df['最低'], np.abs(df['最高'] - df['收盘'].shift(1)), np.abs(df['最低'] - df['收盘'].shift(1))], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(window=14).mean()
    
    price_range = (df['最高'] - df['最低']).replace(0, 0.001)
    df['主力流入'] = np.where(df['收盘'] > df['开盘'], 
                            df['成交量'] * ((df['收盘'] - df['开盘']) / price_range) * 0.6, 
                            -df['成交量'] * ((df['开盘'] - df['收盘']) / price_range) * 0.6)
    df['OBV'] = (np.sign(df['收盘'].diff()) * df['成交量']).fillna(0)
    df['机构流入'] = df['OBV'].rolling(window=3).mean() * 0.3
    df['散户流入'] = np.where(df['K'] > 75, df['成交量'] * 0.4, 
                            np.where(df['K'] < 25, -df['成交量'] * 0.4, 
                                     df['成交量'] * 0.1 * np.sign(df['收盘'].diff())))
    
    df['主力净资金'] = df['主力流入'].cumsum()
    df['机构净资金'] = df['机构流入'].cumsum()
    df['散户净资金'] = df['散户流入'].cumsum()
    return df

# ==========================================
# 2. 核心功能区: 单股透视
# ==========================================
def render_single_stock(stock_code):
    st.header(f"📊 个股深度监控面板: {stock_code}")
    end_date = datetime.datetime.now().strftime("%Y%m%d")
    start_date = (datetime.datetime.now() - datetime.timedelta(days=400)).strftime("%Y%m%d")
    
    with st.spinner("正在安全连接交易所数据中心，请稍候..."):
        try:
            df = fetch_data(stock_code, start_date, end_date)
        except RuntimeError as e:
            st.error(f"❌ 无法获取 [{stock_code}] 的行情数据！请检查代码是否正确，或等待 2 分钟后再试。")
            return 
            
        df = calculate_master_indicators(df)
        position, entry_price, highest_since_buy = 0, 0.0, 0.0
        positions, actions, reasons = np.zeros(len(df)), np.zeros(len(df)), [''] * len(df)
        
        for i in range(60, len(df)):
            c_price, c_atr = df['收盘'].iloc[i], df['ATR'].iloc[i]
            light_trend = (c_price > df['MA20'].iloc[i]) and (df['MA20'].iloc[i] > df['MA60'].iloc[i])
            light_fund = (df['主力净资金'].iloc[i] > df['主力净资金'].iloc[i-1]) or (df['机构净资金'].iloc[i] > df['机构净资金'].iloc[i-1])
            light_mom = df['MACD_Hist'].iloc[i] > df['MACD_Hist'].iloc[i-1]
            light_exp = (df['K'].iloc[i] > df['D'].iloc[i]) and (df['K'].iloc[i-1] <= df['D'].iloc[i-1])
            
            if position == 0:
                if light_trend and light_fund and light_mom and light_exp:
                    position, entry_price, highest_since_buy, actions[i] = 1, c_price, c_price, 1
            elif position == 1:
                if c_price > highest_since_buy: highest_since_buy = c_price
                fund_escape = (df['主力流入'].iloc[i] < 0) and (df['散户流入'].iloc[i] > 0)
                
                if c_price <= entry_price - (1.5 * c_atr):
                    position, actions[i], reasons[i] = 0, -1, '硬止损'
                elif highest_since_buy > entry_price + (1.5 * c_atr) and c_price <= highest_since_buy - (1.5 * c_atr):
                    position, actions[i], reasons[i] = 0, -1, '大逃顶'
                elif df['MA5'].iloc[i] < df['MA20'].iloc[i]:
                    position, actions[i], reasons[i] = 0, -1, '趋势坏'
                elif fund_escape and (df['MACD_Hist'].iloc[i] < df['MACD_Hist'].iloc[i-1]):
                    position, actions[i], reasons[i] = 0, -1, '主力出逃'
            positions[i] = position
            
        df['Position'], df['Action'], df['Sell_Reason'] = positions, actions, reasons
        df['Strategy_Return'] = df['Position'].shift(1) * df['收盘'].pct_change() - (np.abs(df['Action']) * 0.001)
        df['Cum_Return'] = (1 + df['收盘'].pct_change()).cumprod()
        df['Strategy_Cum_Return'] = (1 + df['Strategy_Return'].fillna(0)).cumprod()
        df['Rolling_Max'] = df['Strategy_Cum_Return'].cummax()

    last_row, prev_row = df.iloc[-1], df.iloc[-2]
    pct_change = (last_row['收盘'] / prev_row['收盘'] - 1) * 100
    st.subheader(f"⏱️ 实时盘面快照 ({df.index[-1].strftime('%Y-%m-%d')})")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("最新价格", f"¥ {last_row['收盘']:.2f}", f"{pct_change:+.2f}%")
    col2.metric("趋势状态 (MA20)", "向上" if last_row['MA20'] > prev_row['MA20'] else "向下")
    fund_diag = "主力吸筹" if last_row['主力流入'] > 0 else "主力流出"
    col3.metric("资金博弈状态", fund_diag, "安全" if fund_diag=="主力吸筹" else "危险", delta_color="normal" if fund_diag=="主力吸筹" else "inverse")
    action_str = "🔥 今日买入" if actions[-1] == 1 else ("⚠️ 今日卖出" if actions[-1] == -1 else ("✅ 持股待涨" if positions[-1] == 1 else "❌ 观望"))
    col4.metric("系统操作指令", action_str)
    st.markdown("---")

    fig, (ax1, ax2, ax3, ax4, ax5) = plt.subplots(5, 1, figsize=(16, 21), gridspec_kw={'height_ratios': [4.5, 1.8, 1.5, 1.5, 1.5]}, sharex=True)
    ax1.plot(df.index, df['收盘'], label='收盘价', color='black', alpha=0.8, linewidth=1.5)
    ax1.plot(df.index, df['MA20'], label='MA20', color='blue', linestyle='--') 
    ax1.plot(df.index, df['MA60'], label='MA60', color='purple', linewidth=2.5) 
    
    in_pos = False
    s_idx = None
    for i in range(len(df)):
        if df['Position'].iloc[i] == 1 and not in_pos:
            s_idx, in_pos = df.index[i], True
        elif df['Position'].iloc[i] == 0 and in_pos:
            ax1.axvspan(s_idx, df.index[i], color='red', alpha=0.15, label='持仓区' if s_idx == df.index[df['Position']==1][0] else "")
            in_pos = False
    if in_pos: ax1.axvspan(s_idx, df.index[-1], color='red', alpha=0.15)

    for idx, row in df[df['Action'] == 1].iterrows():
        ax1.scatter(idx, row['收盘'], marker='^', color='red', s=150, zorder=5)
        ax1.annotate('[买入]', xy=(idx, row['收盘']), xytext=(0, 15), textcoords='offset points', color='red', fontweight='bold', ha='center')

    for idx, row in df[df['Action'] == -1].iterrows():
        ax1.scatter(idx, row['收盘'], marker='v', color='green', s=150, zorder=5)
        ax1.annotate(row['Sell_Reason'], xy=(idx, row['收盘']), xytext=(0, -20), textcoords='offset points', color='green', fontweight='bold', ha='center')
        
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.4)
    ax2.plot(df.index, df['主力净资金'], color='red', linewidth=2.5, label='主力(超大单)')
    ax2.plot(df.index, df['机构净资金'], color='orange', linewidth=2, linestyle='--', label='机构(大单)')
    ax2.plot(df.index, df['散户净资金'], color='green', linewidth=1.5, alpha=0.8, label='跟风散户')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    colors = ['red' if val >= 0 else 'green' for val in df['MACD_Hist']]
    ax3.bar(df.index, df['MACD_Hist'], color=colors, alpha=0.5, label='MACD')
    ax3.plot(df.index, df['MACD'], color='blue', linewidth=1)
    ax3.plot(df.index, df['Signal_Line'], color='orange', linewidth=1)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    ax4.plot(df.index, df['K'], color='black', linewidth=1, label='K')
    ax4.plot(df.index, df['D'], color='orange', linewidth=1, label='D')
    ax4.plot(df.index, df['J'], color='purple', linewidth=1, label='J(起爆)')
    ax4.axhline(80, color='red', linestyle='--', alpha=0.5)
    ax4.axhline(20, color='green', linestyle='--', alpha=0.5)
    ax4.legend(loc='upper left')
    ax4.grid(True, alpha=0.3)
    ax5.plot(df.index, df['Cum_Return'], label='基准收益', color='gray', alpha=0.7)
    ax5.plot(df.index, df['Strategy_Cum_Return'], label='策略净值', color='red', linewidth=3)
    ax5.fill_between(df.index, df['Strategy_Cum_Return'], df['Rolling_Max'], color='red', alpha=0.1)
    ax5.legend(loc='upper left')
    ax5.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig) 
    plt.close(fig) 

# ==========================================
# 3. 核心功能区: 主线板块智能雷达 (全面扩充12大板块 + 仿人类呼吸机制)
# ==========================================
def render_sector_radar():
    st.header("📡 全市场主线智能雷达")
    
    # 扩充为 12 大核心主线板块
    sectors = {
        "AI人工智能/算力": ["002230", "000977", "300308", "002362", "603019", "300394", "601138", "300474"],
        "低空经济/飞行汽车": ["002023", "300975", "000099", "600862", "300855", "301111", "002878"],
        "半导体/芯片": ["600584", "688012", "603986", "688008", "300661", "002049", "603501"],
        "消费电子/苹果概念": ["002456", "300433", "002241", "002475", "300115", "002384"],
        "新能源车/固态电池": ["002594", "300750", "300014", "002466", "002460", "300274"],
        "大金融/券商": ["300059", "600030", "600036", "601318", "300033", "600958"],
        "核心高股息/中字头": ["600519", "601088", "600900", "601288", "601988", "600028", "601006"],
        "医疗医药/中药": ["600276", "603259", "300760", "300015", "600436", "000538", "600085"],
        "消费白酒/零售": ["600519", "000858", "000568", "600809", "002304", "600690"],
        "房地产/建筑": ["000002", "600048", "601155", "001979", "600325"],
        "传媒娱乐/游戏": ["300418", "300315", "002555", "002602", "300459"],
        "电力电网/绿电": ["600900", "600011", "601991", "000400", "600027"]
    }
    
    sector_name = st.selectbox("👉 选择当前市场主线板块", list(sectors.keys()))
    
    if st.button("🚀 开始雷达扫描 (为防止被封，扫描较慢请耐心等待)"):
        pool = sectors[sector_name]
        end_date = datetime.datetime.now().strftime("%Y%m%d")
        start_date = (datetime.datetime.now() - datetime.timedelta(days=100)).strftime("%Y%m%d")
        results = []
        fetch_fail_count = 0 
        
        progress_bar = st.progress(0)
        status_text = st.empty() # 用于显示当前正在扫描哪只股票
        
        for i, code in enumerate(pool):
            status_text.text(f"正在扫描: {code} ({i+1}/{len(pool)}) ... (加入防拦截冷却机制)")
            try:
                df = fetch_data(code, start_date, end_date)
            except RuntimeError:
                fetch_fail_count += 1
                progress_bar.progress((i + 1) / len(pool))
                # 即使失败也要休息，防止连续失败
                time.sleep(random.uniform(2.0, 3.5)) 
                continue
                
            df = calculate_master_indicators(df)
            last, prev = df.iloc[-1], df.iloc[-2]
            
            is_bullish = (last['MA5'] > last['MA20']) and (last['MA20'] > last['MA60']) and (last['收盘'] > last['MA5'])
            fund_ok = last['主力流入'] > 0 or last['机构流入'] > 0
            kdj_cross = (last['K'] > last['D']) and (prev['K'] <= prev['D'])
            
            status, action = "[观望] 震荡整理", "保持观望"
            if last['收盘'] < last['MA60']:
                status, action = "[危险] 跌破牛熊线", "空仓规避"
            elif (last['主力流入'] < 0) and (last['散户流入'] > 0):
                status, action = "[警告] 主力派发", "逢高减仓"
            elif is_bullish:
                if fund_ok and kdj_cross:
                    status, action = "[极佳] 资金入场+起爆", "🚨重点狙击建仓"
                elif fund_ok:
                    status, action = "[良好] 护盘蓄势", "可逢低上车"
            
            # 取消彻底过滤，无论好坏都展示在报表中
            results.append({
                "股票代码": code,
                "收盘价": round(last['收盘'], 2),
                "大趋势": "🟢弱势" if last['收盘'] < last['MA60'] else ("🔴多头散发" if is_bullish else "震荡"),
                "主力大单": "🔴流入" if last['主力流入'] > 0 else "🟢流出",
                "诊断状态": status,
                "操盘指令": action
            })
            
            progress_bar.progress((i + 1) / len(pool))
            
            # 🔥 最关键的一步：每查完一只股票，强行让程序睡觉 1.5 到 3 秒！
            # 这就相当于模拟人类看盘的速度，彻底解决被服务器踢下线的问题！
            if i < len(pool) - 1:
                time.sleep(random.uniform(1.5, 3.0))
            
        status_text.text("✅ 雷达扫描完毕！")
        
        if fetch_fail_count > 0:
            st.warning(f"⚠️ 提示：为了保护你的网络不被封禁，有 {fetch_fail_count} 只股票获取失败已被安全跳过。")
            
        if results:
            st.dataframe(pd.DataFrame(results), use_container_width=True)

# ==========================================
# 页面导航路由
# ==========================================
st.sidebar.title("🔥 量化投研终端")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("请选择功能模块:", ["📊 个股深度透视", "📡 主线板块雷达"])
st.sidebar.markdown("---")
st.sidebar.info("💡 提示：在此处输入代码并点击按钮执行")

if app_mode == "📊 个股深度透视":
    target_code = st.sidebar.text_input("输入股票代码 (如 000001)", "000001")
    if st.sidebar.button("分析该股"):
        render_single_stock(target_code)
else:
    render_sector_radar()