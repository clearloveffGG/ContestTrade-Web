"""
市场环境适配器 - 根据不同市场环境调整建议策略
"""

import asyncio
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
from loguru import logger

import akshare as ak


class MarketRegime(Enum):
    """市场状态"""
    BULL_MARKET = "牛市"      # 强势上涨
    BEAR_MARKET = "熊市"      # 强势下跌
    SIDEWAYS = "震荡"         # 横盘震荡
    VOLATILE_UP = "波动上涨"  # 波动向上
    VOLATILE_DOWN = "波动下跌" # 波动向下


class SectorTrend(Enum):
    """行业趋势"""
    HOT = "热门"
    NORMAL = "正常"
    COLD = "冷门"


@dataclass
class MarketEnvironment:
    """市场环境"""
    analysis_date: str
    
    # 大盘状态
    market_regime: MarketRegime
    market_volatility: float        # 市场波动率
    market_momentum: float          # 市场动量 (-1到1)
    market_volume_ratio: float      # 成交量比率
    
    # 风险偏好
    risk_appetite: float            # 风险偏好 (0-1)
    fear_greed_index: Optional[float] = None  # 恐惧贪婪指数
    
    # 流动性环境
    liquidity_condition: str        # 'tight', 'normal', 'loose'
    
    # 政策环境
    policy_tone: str               # 'supportive', 'neutral', 'restrictive'
    
    # 技术面环境
    technical_strength: float      # 技术面强度 (0-1)
    
    # 行业轮动
    hot_sectors: List[str]         # 热门行业
    cold_sectors: List[str]        # 冷门行业


@dataclass
class AdaptedSignal:
    """适配后的信号"""
    original_signal: Dict
    adapted_action: str
    adapted_probability: float
    confidence_adjustment: float   # 置信度调整系数
    market_factor: float          # 市场因子影响
    adaptation_reasons: List[str]  # 适配理由


class MarketAdapter:
    """市场环境适配器"""
    
    def __init__(self):
        self.cache = {}
        
        # 行业代码映射
        self.sector_mapping = {
            '银行': 'BK0475',
            '证券': 'BK0473', 
            '保险': 'BK0474',
            '房地产': 'BK0451',
            '医药': 'BK0456',
            '科技': 'BK0464',
            '新能源': 'BK0493',
            '消费': 'BK0448'
        }
    
    async def analyze_market_environment(self, analysis_date: str = None) -> MarketEnvironment:
        """分析市场环境"""
        if analysis_date is None:
            analysis_date = datetime.now().strftime("%Y-%m-%d")
        
        logger.info(f"分析市场环境: {analysis_date}")
        
        try:
            # 获取市场数据
            market_data = await self._get_market_data()
            
            # 分析市场状态
            market_regime = self._analyze_market_regime(market_data)
            market_volatility = self._calculate_volatility(market_data)
            market_momentum = self._calculate_momentum(market_data)
            market_volume_ratio = self._calculate_volume_ratio(market_data)
            
            # 分析风险偏好
            risk_appetite = self._analyze_risk_appetite(market_data)
            
            # 分析流动性
            liquidity_condition = self._analyze_liquidity()
            
            # 分析政策环境
            policy_tone = self._analyze_policy_tone()
            
            # 技术面强度
            technical_strength = self._analyze_technical_strength(market_data)
            
            # 行业轮动
            hot_sectors, cold_sectors = await self._analyze_sector_rotation()
            
            return MarketEnvironment(
                analysis_date=analysis_date,
                market_regime=market_regime,
                market_volatility=market_volatility,
                market_momentum=market_momentum,
                market_volume_ratio=market_volume_ratio,
                risk_appetite=risk_appetite,
                liquidity_condition=liquidity_condition,
                policy_tone=policy_tone,
                technical_strength=technical_strength,
                hot_sectors=hot_sectors,
                cold_sectors=cold_sectors
            )
            
        except Exception as e:
            logger.error(f"市场环境分析失败: {e}")
            # 返回默认环境
            return MarketEnvironment(
                analysis_date=analysis_date,
                market_regime=MarketRegime.SIDEWAYS,
                market_volatility=0.02,
                market_momentum=0.0,
                market_volume_ratio=1.0,
                risk_appetite=0.5,
                liquidity_condition='normal',
                policy_tone='neutral',
                technical_strength=0.5,
                hot_sectors=[],
                cold_sectors=[]
            )
    
    async def _get_market_data(self) -> pd.DataFrame:
        """获取市场数据"""
        try:
            # 获取上证指数数据
            data = ak.stock_zh_index_daily_em(symbol="sh000001")
            
            if data.empty:
                raise ValueError("无法获取市场数据")
            
            # 只取最近60天的数据
            data = data.tail(60)
            data = data.sort_values('date')
            
            return data
            
        except Exception as e:
            logger.error(f"获取市场数据失败: {e}")
            raise
    
    def _analyze_market_regime(self, market_data: pd.DataFrame) -> MarketRegime:
        """分析市场状态"""
        if len(market_data) < 20:
            return MarketRegime.SIDEWAYS
        
        # 计算不同期间的收益率
        close_prices = market_data['close']
        
        return_5d = (close_prices.iloc[-1] / close_prices.iloc[-6] - 1) if len(close_prices) > 5 else 0
        return_20d = (close_prices.iloc[-1] / close_prices.iloc[-21] - 1) if len(close_prices) > 20 else 0
        
        # 计算波动率
        volatility = close_prices.pct_change().tail(20).std()
        
        # 判断市场状态
        if return_20d > 0.1 and return_5d > 0.02:  # 20日涨幅>10%且5日涨幅>2%
            return MarketRegime.BULL_MARKET
        elif return_20d < -0.1 and return_5d < -0.02:  # 20日跌幅>10%且5日跌幅>2%
            return MarketRegime.BEAR_MARKET
        elif volatility > 0.025:  # 日波动率>2.5%
            if return_5d > 0:
                return MarketRegime.VOLATILE_UP
            else:
                return MarketRegime.VOLATILE_DOWN
        else:
            return MarketRegime.SIDEWAYS
    
    def _calculate_volatility(self, market_data: pd.DataFrame) -> float:
        """计算市场波动率"""
        if len(market_data) < 10:
            return 0.02
        
        close_prices = market_data['close']
        daily_returns = close_prices.pct_change().dropna()
        
        return float(daily_returns.tail(20).std()) if len(daily_returns) > 0 else 0.02
    
    def _calculate_momentum(self, market_data: pd.DataFrame) -> float:
        """计算市场动量"""
        if len(market_data) < 10:
            return 0.0
        
        close_prices = market_data['close']
        
        # 使用不同时间周期的收益率计算动量
        momentum_scores = []
        
        for days in [5, 10, 20]:
            if len(close_prices) > days:
                return_pct = (close_prices.iloc[-1] / close_prices.iloc[-days-1] - 1)
                # 标准化到-1到1范围
                normalized_return = np.tanh(return_pct * 10)
                momentum_scores.append(normalized_return)
        
        return float(np.mean(momentum_scores)) if momentum_scores else 0.0
    
    def _calculate_volume_ratio(self, market_data: pd.DataFrame) -> float:
        """计算成交量比率"""
        if len(market_data) < 10:
            return 1.0
        
        volumes = market_data['volume']
        
        # 最近5日平均成交量 / 前20日平均成交量
        recent_avg = volumes.tail(5).mean()
        historical_avg = volumes.tail(25).head(20).mean()
        
        if historical_avg > 0:
            return float(recent_avg / historical_avg)
        else:
            return 1.0
    
    def _analyze_risk_appetite(self, market_data: pd.DataFrame) -> float:
        """分析风险偏好"""
        # 简化实现：基于市场表现和波动率
        if len(market_data) < 10:
            return 0.5
        
        close_prices = market_data['close']
        recent_return = (close_prices.iloc[-1] / close_prices.iloc[-11] - 1) if len(close_prices) > 10 else 0
        volatility = close_prices.pct_change().tail(10).std()
        
        # 上涨且波动率适中表示风险偏好较高
        risk_appetite = 0.5
        
        if recent_return > 0.05:  # 10日涨幅>5%
            risk_appetite += 0.3
        elif recent_return < -0.05:  # 10日跌幅>5%
            risk_appetite -= 0.3
        
        if volatility > 0.03:  # 高波动率降低风险偏好
            risk_appetite -= 0.1
        
        return max(0.0, min(1.0, risk_appetite))
    
    def _analyze_liquidity(self) -> str:
        """分析流动性环境"""
        # 简化实现：返回正常流动性
        # 实际实现可以考虑货币政策、利率等因素
        return 'normal'
    
    def _analyze_policy_tone(self) -> str:
        """分析政策环境"""
        # 简化实现：返回中性政策
        # 实际实现可以通过新闻分析、政策解读等方式
        return 'neutral'
    
    def _analyze_technical_strength(self, market_data: pd.DataFrame) -> float:
        """分析技术面强度"""
        if len(market_data) < 20:
            return 0.5
        
        close_prices = market_data['close']
        
        # 计算多项技术指标
        technical_scores = []
        
        # 1. 均线排列
        ma5 = close_prices.rolling(5).mean()
        ma10 = close_prices.rolling(10).mean()
        ma20 = close_prices.rolling(20).mean()
        
        current_price = close_prices.iloc[-1]
        current_ma5 = ma5.iloc[-1]
        current_ma10 = ma10.iloc[-1]
        current_ma20 = ma20.iloc[-1]
        
        if current_price > current_ma5 > current_ma10 > current_ma20:
            technical_scores.append(0.9)  # 多头排列
        elif current_price < current_ma5 < current_ma10 < current_ma20:
            technical_scores.append(0.1)  # 空头排列
        else:
            technical_scores.append(0.5)  # 震荡
        
        # 2. 价格相对位置
        price_20d_high = close_prices.tail(20).max()
        price_20d_low = close_prices.tail(20).min()
        
        if price_20d_high > price_20d_low:
            price_position = (current_price - price_20d_low) / (price_20d_high - price_20d_low)
            technical_scores.append(price_position)
        
        return float(np.mean(technical_scores)) if technical_scores else 0.5
    
    async def _analyze_sector_rotation(self) -> Tuple[List[str], List[str]]:
        """分析行业轮动"""
        try:
            hot_sectors = []
            cold_sectors = []
            
            # 获取主要行业指数表现
            for sector_name, sector_code in self.sector_mapping.items():
                try:
                    # 简化实现：基于行业名称判断
                    # 实际实现需要获取真实的行业指数数据
                    if sector_name in ['科技', '新能源', '医药']:
                        hot_sectors.append(sector_name)
                    elif sector_name in ['房地产', '银行']:
                        cold_sectors.append(sector_name)
                        
                except Exception as e:
                    logger.warning(f"分析行业 {sector_name} 失败: {e}")
                    continue
            
            return hot_sectors, cold_sectors
            
        except Exception as e:
            logger.error(f"行业轮动分析失败: {e}")
            return [], []
    
    async def adapt_signals(self, signals: List[Dict], market_env: MarketEnvironment = None) -> List[AdaptedSignal]:
        """适配信号到当前市场环境"""
        if market_env is None:
            market_env = await self.analyze_market_environment()
        
        logger.info(f"适配{len(signals)}个信号到市场环境: {market_env.market_regime.value}")
        
        adapted_signals = []
        
        for signal in signals:
            adapted = await self._adapt_single_signal(signal, market_env)
            adapted_signals.append(adapted)
        
        return adapted_signals
    
    async def _adapt_single_signal(self, signal: Dict, market_env: MarketEnvironment) -> AdaptedSignal:
        """适配单个信号"""
        original_action = signal.get('action', '').lower()
        original_probability = self._extract_probability(signal.get('probability', '50%'))
        symbol_name = signal.get('symbol_name', '')
        
        adaptation_reasons = []
        confidence_adjustment = 1.0
        market_factor = 1.0
        
        # 根据市场状态调整
        if market_env.market_regime == MarketRegime.BULL_MARKET:
            if original_action in ['buy', 'long', '买入', '做多']:
                confidence_adjustment *= 1.2  # 牛市中买入信号加强
                adaptation_reasons.append("牛市环境，买入信号增强")
            else:
                confidence_adjustment *= 0.8  # 牛市中卖出信号减弱
                adaptation_reasons.append("牛市环境，卖出信号减弱")
                
        elif market_env.market_regime == MarketRegime.BEAR_MARKET:
            if original_action in ['sell', 'short', '卖出', '做空']:
                confidence_adjustment *= 1.2  # 熊市中卖出信号加强
                adaptation_reasons.append("熊市环境，卖出信号增强")
            else:
                confidence_adjustment *= 0.7  # 熊市中买入信号大幅减弱
                adaptation_reasons.append("熊市环境，买入信号减弱")
                
        elif market_env.market_regime in [MarketRegime.VOLATILE_UP, MarketRegime.VOLATILE_DOWN]:
            confidence_adjustment *= 0.9  # 波动环境下所有信号略微减弱
            adaptation_reasons.append("高波动环境，信号强度降低")
        
        # 根据风险偏好调整
        if market_env.risk_appetite < 0.3:  # 低风险偏好
            if original_action in ['buy', 'long', '买入', '做多']:
                confidence_adjustment *= 0.8
                adaptation_reasons.append("市场风险偏好较低，买入信号减弱")
        elif market_env.risk_appetite > 0.7:  # 高风险偏好
            if original_action in ['buy', 'long', '买入', '做多']:
                confidence_adjustment *= 1.1
                adaptation_reasons.append("市场风险偏好较高，买入信号增强")
        
        # 根据行业热度调整
        sector_adjustment = self._get_sector_adjustment(symbol_name, market_env)
        confidence_adjustment *= sector_adjustment
        if sector_adjustment > 1.0:
            adaptation_reasons.append("所属行业较为热门")
        elif sector_adjustment < 1.0:
            adaptation_reasons.append("所属行业相对冷门")
        
        # 根据技术面强度调整
        if market_env.technical_strength > 0.7:
            if original_action in ['buy', 'long', '买入', '做多']:
                confidence_adjustment *= 1.1
                adaptation_reasons.append("技术面较强，买入信号增强")
        elif market_env.technical_strength < 0.3:
            if original_action in ['buy', 'long', '买入', '做多']:
                confidence_adjustment *= 0.9
                adaptation_reasons.append("技术面较弱，买入信号减弱")
        
        # 计算市场因子影响
        market_factor = (
            market_env.market_momentum * 0.3 +
            market_env.risk_appetite * 0.3 +
            market_env.technical_strength * 0.2 +
            (1.0 if market_env.market_volatility < 0.03 else 0.8) * 0.2
        )
        
        # 应用调整
        adapted_probability = original_probability * confidence_adjustment
        adapted_probability = max(10.0, min(95.0, adapted_probability))  # 限制在10%-95%范围
        
        # 极端情况下可能改变操作方向
        adapted_action = original_action
        if confidence_adjustment < 0.5:
            if original_action in ['buy', 'long', '买入', '做多']:
                adapted_action = 'hold'  # 改为持有
                adaptation_reasons.append("市场环境不利，建议改为持有")
            elif original_action in ['sell', 'short', '卖出', '做空']:
                adapted_action = 'hold'  # 改为持有
                adaptation_reasons.append("市场环境不利，建议改为持有")
        
        return AdaptedSignal(
            original_signal=signal,
            adapted_action=adapted_action,
            adapted_probability=adapted_probability,
            confidence_adjustment=confidence_adjustment,
            market_factor=market_factor,
            adaptation_reasons=adaptation_reasons
        )
    
    def _extract_probability(self, probability_str: str) -> float:
        """提取概率数值"""
        import re
        match = re.search(r'(\d+)', probability_str)
        return float(match.group(1)) if match else 50.0
    
    def _get_sector_adjustment(self, symbol_name: str, market_env: MarketEnvironment) -> float:
        """获取行业调整系数"""
        # 简化的行业识别
        sector_keywords = {
            '银行': ['银行', '工商银行', '建设银行', '农业银行'],
            '科技': ['科技', '腾讯', '阿里', '百度', '软件'],
            '医药': ['医药', '药业', '生物', '健康'],
            '新能源': ['新能源', '电池', '光伏', '风电'],
            '房地产': ['房地产', '万科', '恒大', '地产']
        }
        
        identified_sector = None
        for sector, keywords in sector_keywords.items():
            if any(keyword in symbol_name for keyword in keywords):
                identified_sector = sector
                break
        
        if identified_sector:
            if identified_sector in market_env.hot_sectors:
                return 1.2  # 热门行业加分
            elif identified_sector in market_env.cold_sectors:
                return 0.8  # 冷门行业减分
        
        return 1.0  # 默认不调整
    
    def get_market_summary(self, market_env: MarketEnvironment) -> str:
        """获取市场环境摘要"""
        summary = f"""
市场环境分析 ({market_env.analysis_date}):

📊 市场状态: {market_env.market_regime.value}
📈 市场动量: {market_env.market_momentum:.2f} (-1弱势 ~ +1强势)
📊 波动率: {market_env.market_volatility:.2%}
💹 风险偏好: {market_env.risk_appetite:.2f} (0保守 ~ 1激进)
🔧 技术强度: {market_env.technical_strength:.2f}

🔥 热门行业: {', '.join(market_env.hot_sectors) if market_env.hot_sectors else '无'}
❄️冷门行业: {', '.join(market_env.cold_sectors) if market_env.cold_sectors else '无'}

📝 流动性: {market_env.liquidity_condition}
🏛️ 政策基调: {market_env.policy_tone}
        """.strip()
        
        return summary


# 使用示例
if __name__ == "__main__":
    async def main():
        adapter = MarketAdapter()
        
        # 分析市场环境
        market_env = await adapter.analyze_market_environment()
        print("=== 市场环境分析 ===")
        print(adapter.get_market_summary(market_env))
        
        # 测试信号适配
        test_signals = [
            {
                'signal_id': 'test_1',
                'symbol_name': '平安银行',
                'action': 'buy',
                'probability': '75%'
            },
            {
                'signal_id': 'test_2', 
                'symbol_name': '腾讯科技',
                'action': 'sell',
                'probability': '60%'
            }
        ]
        
        adapted_signals = await adapter.adapt_signals(test_signals, market_env)
        
        print("\n=== 信号适配结果 ===")
        for adapted in adapted_signals:
            print(f"\n信号: {adapted.original_signal['symbol_name']}")
            print(f"原始操作: {adapted.original_signal['action']} ({adapted.original_signal['probability']})")
            print(f"适配操作: {adapted.adapted_action} ({adapted.adapted_probability:.1f}%)")
            print(f"置信度调整: {adapted.confidence_adjustment:.2f}")
            print(f"适配理由: {adapted.adaptation_reasons}")
    
    asyncio.run(main())