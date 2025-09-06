"""
量化分析器 - 集成量化指标验证信号质量
"""

import asyncio
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from loguru import logger

# from utils.akshare_utils import get_stock_price_data, get_stock_info  # 暂时禁用
import akshare as ak


@dataclass
class QuantitativeSignals:
    """量化信号集合"""
    symbol_code: str
    symbol_name: str
    analysis_date: str
    
    # 技术指标
    rsi: Optional[float] = None
    macd_signal: Optional[str] = None  # 'bullish', 'bearish', 'neutral'
    ma_trend: Optional[str] = None     # 'uptrend', 'downtrend', 'sideways'
    volume_surge: Optional[bool] = None
    
    # 资金流向
    main_net_inflow: Optional[float] = None
    main_net_inflow_rate: Optional[float] = None
    
    # 基本面指标
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    market_cap: Optional[float] = None
    
    # 相对强度
    relative_strength: Optional[float] = None  # 相对于行业/大盘
    
    # 综合评分
    technical_score: Optional[float] = None    # 0-1, 技术面评分
    fundamental_score: Optional[float] = None  # 0-1, 基本面评分
    momentum_score: Optional[float] = None     # 0-1, 动量评分
    overall_score: Optional[float] = None      # 0-1, 综合评分


class QuantitativeAnalyzer:
    """量化分析器"""
    
    def __init__(self):
        self.cache = {}  # 简单缓存机制
        
    async def analyze_stock_signals(self, symbol_code: str, analysis_date: str = None) -> QuantitativeSignals:
        """分析股票的量化信号"""
        if analysis_date is None:
            analysis_date = datetime.now().strftime("%Y-%m-%d")
        
        logger.info(f"开始量化分析: {symbol_code}")
        
        try:
            # 获取基础数据
            price_data = await self._get_price_data(symbol_code, days=60)
            if price_data is None or len(price_data) < 30:
                logger.warning(f"价格数据不足: {symbol_code}")
                return QuantitativeSignals(symbol_code=symbol_code, symbol_name="", analysis_date=analysis_date)
            
            # 获取股票信息
            symbol_name = await self._get_symbol_name(symbol_code)
            
            # 创建基础信号对象
            signals = QuantitativeSignals(
                symbol_code=symbol_code,
                symbol_name=symbol_name,
                analysis_date=analysis_date
            )
            
            # 计算各类指标
            await self._calculate_technical_indicators(signals, price_data)
            await self._calculate_fund_flow(signals, symbol_code)
            await self._calculate_fundamental_metrics(signals, symbol_code)
            await self._calculate_relative_strength(signals, symbol_code, price_data)
            
            # 计算综合评分
            self._calculate_composite_scores(signals)
            
            return signals
            
        except Exception as e:
            logger.error(f"量化分析失败 {symbol_code}: {e}")
            return QuantitativeSignals(symbol_code=symbol_code, symbol_name="", analysis_date=analysis_date)
    
    async def _get_price_data(self, symbol_code: str, days: int = 60) -> Optional[pd.DataFrame]:
        """获取价格数据"""
        try:
            cache_key = f"price_{symbol_code}_{days}"
            if cache_key in self.cache:
                return self.cache[cache_key]
            
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            data = await get_stock_price_data(
                symbol_code, 
                start_date=start_date.strftime("%Y%m%d"),
                days=days
            )
            
            if data is not None and len(data) > 0:
                # 确保数据按日期排序
                data = data.sort_index()
                self.cache[cache_key] = data
                return data
                
        except Exception as e:
            logger.error(f"获取价格数据失败 {symbol_code}: {e}")
        
        return None
    
    async def _get_symbol_name(self, symbol_code: str) -> str:
        """获取股票名称"""
        try:
            cache_key = f"name_{symbol_code}"
            if cache_key in self.cache:
                return self.cache[cache_key]
            
            # 从akshare获取股票信息
            info = ak.stock_individual_info_em(symbol=symbol_code)
            if not info.empty:
                name = info[info['item'] == '股票简称']['value'].iloc[0]
                self.cache[cache_key] = name
                return name
                
        except Exception as e:
            logger.warning(f"获取股票名称失败 {symbol_code}: {e}")
        
        return ""
    
    async def _calculate_technical_indicators(self, signals: QuantitativeSignals, price_data: pd.DataFrame):
        """计算技术指标"""
        try:
            if len(price_data) < 20:
                return
                
            # 计算RSI
            signals.rsi = self._calculate_rsi(price_data['close'], period=14)
            
            # 计算MACD信号
            signals.macd_signal = self._calculate_macd_signal(price_data['close'])
            
            # 计算均线趋势
            signals.ma_trend = self._calculate_ma_trend(price_data['close'])
            
            # 计算成交量异动
            signals.volume_surge = self._calculate_volume_surge(price_data['volume'])
            
        except Exception as e:
            logger.error(f"技术指标计算失败: {e}")
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> Optional[float]:
        """计算RSI指标"""
        try:
            if len(prices) < period + 1:
                return None
                
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else None
            
        except Exception as e:
            logger.error(f"RSI计算失败: {e}")
            return None
    
    def _calculate_macd_signal(self, prices: pd.Series) -> Optional[str]:
        """计算MACD信号"""
        try:
            if len(prices) < 26:
                return None
                
            # 计算EMA
            ema12 = prices.ewm(span=12).mean()
            ema26 = prices.ewm(span=26).mean()
            
            # MACD线
            macd = ema12 - ema26
            signal = macd.ewm(span=9).mean()
            histogram = macd - signal
            
            # 判断信号
            current_hist = histogram.iloc[-1]
            prev_hist = histogram.iloc[-2] if len(histogram) > 1 else 0
            
            if current_hist > 0 and prev_hist <= 0:
                return 'bullish'
            elif current_hist < 0 and prev_hist >= 0:
                return 'bearish'
            else:
                return 'neutral'
                
        except Exception as e:
            logger.error(f"MACD计算失败: {e}")
            return None
    
    def _calculate_ma_trend(self, prices: pd.Series) -> Optional[str]:
        """计算均线趋势"""
        try:
            if len(prices) < 20:
                return None
                
            ma5 = prices.rolling(5).mean()
            ma10 = prices.rolling(10).mean()
            ma20 = prices.rolling(20).mean()
            
            current_price = prices.iloc[-1]
            current_ma5 = ma5.iloc[-1]
            current_ma10 = ma10.iloc[-1]
            current_ma20 = ma20.iloc[-1]
            
            # 多头排列
            if current_price > current_ma5 > current_ma10 > current_ma20:
                return 'uptrend'
            # 空头排列
            elif current_price < current_ma5 < current_ma10 < current_ma20:
                return 'downtrend'
            else:
                return 'sideways'
                
        except Exception as e:
            logger.error(f"均线趋势计算失败: {e}")
            return None
    
    def _calculate_volume_surge(self, volumes: pd.Series) -> Optional[bool]:
        """计算成交量异动"""
        try:
            if len(volumes) < 20:
                return None
                
            # 近5日平均成交量 vs 前20日平均成交量
            recent_avg = volumes.iloc[-5:].mean()
            historical_avg = volumes.iloc[-25:-5].mean()
            
            # 成交量放大1.5倍以上认为是异动
            return recent_avg > historical_avg * 1.5
            
        except Exception as e:
            logger.error(f"成交量异动计算失败: {e}")
            return None
    
    async def _calculate_fund_flow(self, signals: QuantitativeSignals, symbol_code: str):
        """计算资金流向"""
        try:
            # 获取资金流数据
            fund_flow_data = ak.stock_fund_flow_individual(symbol=symbol_code)
            
            if not fund_flow_data.empty:
                # 获取最新的主力净流入
                latest_data = fund_flow_data.iloc[-1]
                signals.main_net_inflow = float(latest_data.get('主力净流入-净额', 0))
                signals.main_net_inflow_rate = float(latest_data.get('主力净流入-净占比', 0))
                
        except Exception as e:
            logger.warning(f"资金流向数据获取失败 {symbol_code}: {e}")
    
    async def _calculate_fundamental_metrics(self, signals: QuantitativeSignals, symbol_code: str):
        """计算基本面指标"""
        try:
            # 获取基本信息
            info = ak.stock_individual_info_em(symbol=symbol_code)
            
            if not info.empty:
                info_dict = dict(zip(info['item'], info['value']))
                
                # 提取关键指标
                signals.pe_ratio = self._safe_float(info_dict.get('市盈率-动态'))
                signals.pb_ratio = self._safe_float(info_dict.get('市净率'))
                
                # 计算市值（亿元）
                total_shares = self._safe_float(info_dict.get('总股本'))
                current_price = self._safe_float(info_dict.get('股价'))
                if total_shares and current_price:
                    signals.market_cap = total_shares * current_price / 100000000  # 转换为亿元
                
        except Exception as e:
            logger.warning(f"基本面数据获取失败 {symbol_code}: {e}")
    
    def _safe_float(self, value) -> Optional[float]:
        """安全转换为float"""
        if value is None or value == '-' or value == '':
            return None
        try:
            return float(str(value).replace(',', ''))
        except:
            return None
    
    async def _calculate_relative_strength(self, signals: QuantitativeSignals, symbol_code: str, price_data: pd.DataFrame):
        """计算相对强度"""
        try:
            if len(price_data) < 20:
                return
                
            # 获取大盘数据作为基准
            market_data = await self._get_price_data("000001")  # 上证指数
            
            if market_data is None or len(market_data) < 20:
                return
            
            # 计算20日涨跌幅
            stock_return = (price_data['close'].iloc[-1] / price_data['close'].iloc[-20] - 1)
            market_return = (market_data['close'].iloc[-1] / market_data['close'].iloc[-20] - 1)
            
            # 相对强度 = 个股收益 - 市场收益
            signals.relative_strength = stock_return - market_return
            
        except Exception as e:
            logger.warning(f"相对强度计算失败: {e}")
    
    def _calculate_composite_scores(self, signals: QuantitativeSignals):
        """计算综合评分"""
        try:
            # 技术面评分 (0-1)
            technical_components = []
            
            # RSI评分 (30-70为正常，超买超卖给负分)
            if signals.rsi is not None:
                if 30 <= signals.rsi <= 70:
                    rsi_score = 0.7
                elif signals.rsi < 30:  # 超卖，可能反弹
                    rsi_score = 0.8
                elif signals.rsi > 70:  # 超买，可能回调
                    rsi_score = 0.3
                technical_components.append(rsi_score)
            
            # MACD评分
            if signals.macd_signal == 'bullish':
                technical_components.append(0.8)
            elif signals.macd_signal == 'bearish':
                technical_components.append(0.2)
            else:
                technical_components.append(0.5)
            
            # 均线趋势评分
            if signals.ma_trend == 'uptrend':
                technical_components.append(0.9)
            elif signals.ma_trend == 'downtrend':
                technical_components.append(0.1)
            else:
                technical_components.append(0.5)
            
            # 成交量评分
            if signals.volume_surge:
                technical_components.append(0.8)
            else:
                technical_components.append(0.4)
            
            signals.technical_score = sum(technical_components) / len(technical_components) if technical_components else 0.5
            
            # 基本面评分
            fundamental_components = []
            
            # PE评分 (15-25为合理)
            if signals.pe_ratio is not None and signals.pe_ratio > 0:
                if 15 <= signals.pe_ratio <= 25:
                    pe_score = 0.8
                elif signals.pe_ratio < 15:
                    pe_score = 0.9  # 低估
                elif signals.pe_ratio > 50:
                    pe_score = 0.2  # 高估
                else:
                    pe_score = 0.6
                fundamental_components.append(pe_score)
            
            # PB评分 (1-3为合理)
            if signals.pb_ratio is not None and signals.pb_ratio > 0:
                if 1 <= signals.pb_ratio <= 3:
                    pb_score = 0.8
                elif signals.pb_ratio < 1:
                    pb_score = 0.9  # 低估
                else:
                    pb_score = 0.4
                fundamental_components.append(pb_score)
            
            signals.fundamental_score = sum(fundamental_components) / len(fundamental_components) if fundamental_components else 0.5
            
            # 动量评分
            momentum_components = []
            
            # 资金流向评分
            if signals.main_net_inflow_rate is not None:
                if signals.main_net_inflow_rate > 5:
                    momentum_components.append(0.9)
                elif signals.main_net_inflow_rate > 0:
                    momentum_components.append(0.7)
                elif signals.main_net_inflow_rate > -5:
                    momentum_components.append(0.4)
                else:
                    momentum_components.append(0.2)
            
            # 相对强度评分
            if signals.relative_strength is not None:
                if signals.relative_strength > 0.05:  # 跑赢大盘5%
                    momentum_components.append(0.9)
                elif signals.relative_strength > 0:
                    momentum_components.append(0.7)
                elif signals.relative_strength > -0.05:
                    momentum_components.append(0.4)
                else:
                    momentum_components.append(0.2)
            
            signals.momentum_score = sum(momentum_components) / len(momentum_components) if momentum_components else 0.5
            
            # 综合评分 (技术40%, 基本面30%, 动量30%)
            signals.overall_score = (
                signals.technical_score * 0.4 +
                signals.fundamental_score * 0.3 +
                signals.momentum_score * 0.3
            )
            
        except Exception as e:
            logger.error(f"综合评分计算失败: {e}")
    
    def evaluate_signal_quality(self, signals: QuantitativeSignals, action: str) -> float:
        """评估信号质量 (0-1)"""
        if signals.overall_score is None:
            return 0.5
        
        base_score = signals.overall_score
        
        # 根据操作类型调整评分
        if action.lower() in ['buy', 'long', '买入', '做多']:
            # 买入信号：技术面和动量更重要
            adjusted_score = (
                signals.technical_score * 0.4 +
                signals.momentum_score * 0.4 +
                signals.fundamental_score * 0.2
            )
        elif action.lower() in ['sell', 'short', '卖出', '做空']:
            # 卖出信号：基本面估值更重要
            adjusted_score = 1.0 - (
                signals.technical_score * 0.3 +
                signals.momentum_score * 0.3 +
                signals.fundamental_score * 0.4
            )
        else:
            adjusted_score = base_score
        
        return max(0.0, min(1.0, adjusted_score))
    
    def get_signal_explanation(self, signals: QuantitativeSignals) -> List[str]:
        """获取信号解释"""
        explanations = []
        
        # 技术指标解释
        if signals.rsi is not None:
            if signals.rsi < 30:
                explanations.append(f"RSI({signals.rsi:.1f})显示超卖，可能反弹")
            elif signals.rsi > 70:
                explanations.append(f"RSI({signals.rsi:.1f})显示超买，注意回调风险")
        
        if signals.macd_signal == 'bullish':
            explanations.append("MACD金叉，技术面转强")
        elif signals.macd_signal == 'bearish':
            explanations.append("MACD死叉，技术面转弱")
        
        if signals.ma_trend == 'uptrend':
            explanations.append("均线多头排列，趋势向好")
        elif signals.ma_trend == 'downtrend':
            explanations.append("均线空头排列，趋势偏弱")
        
        # 资金流向解释
        if signals.main_net_inflow_rate is not None:
            if signals.main_net_inflow_rate > 5:
                explanations.append(f"主力大幅净流入({signals.main_net_inflow_rate:.1f}%)")
            elif signals.main_net_inflow_rate < -5:
                explanations.append(f"主力大幅净流出({signals.main_net_inflow_rate:.1f}%)")
        
        # 估值解释
        if signals.pe_ratio is not None and signals.pe_ratio > 0:
            if signals.pe_ratio < 15:
                explanations.append(f"PE({signals.pe_ratio:.1f})较低，可能被低估")
            elif signals.pe_ratio > 50:
                explanations.append(f"PE({signals.pe_ratio:.1f})较高，估值偏贵")
        
        # 相对表现解释
        if signals.relative_strength is not None:
            if signals.relative_strength > 0.05:
                explanations.append(f"相对大盘强势({signals.relative_strength:.1%})")
            elif signals.relative_strength < -0.05:
                explanations.append(f"相对大盘弱势({signals.relative_strength:.1%})")
        
        return explanations


# 使用示例
if __name__ == "__main__":
    async def main():
        analyzer = QuantitativeAnalyzer()
        
        # 分析某只股票
        signals = await analyzer.analyze_stock_signals("000001")
        print(f"股票: {signals.symbol_name} ({signals.symbol_code})")
        print(f"技术评分: {signals.technical_score:.2f}")
        print(f"基本面评分: {signals.fundamental_score:.2f}")
        print(f"动量评分: {signals.momentum_score:.2f}")
        print(f"综合评分: {signals.overall_score:.2f}")
        
        # 评估买入信号质量
        quality_score = analyzer.evaluate_signal_quality(signals, "buy")
        print(f"买入信号质量评分: {quality_score:.2f}")
        
        # 获取解释
        explanations = analyzer.get_signal_explanation(signals)
        print("信号解释:")
        for exp in explanations:
            print(f"  - {exp}")
    
    asyncio.run(main())