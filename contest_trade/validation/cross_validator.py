"""
数据源交叉验证器 - 通过多数据源验证提高信号可靠性
"""

import asyncio
import json
from typing import Dict, List, Optional, Set, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from loguru import logger

import akshare as ak
from utils.akshare_utils import get_stock_info


@dataclass
class DataSourceResult:
    """数据源结果"""
    source_name: str
    symbol_code: str
    data_type: str  # 'price', 'news', 'financial', 'flow'
    value: Optional[float] = None
    text: Optional[str] = None
    timestamp: Optional[str] = None
    reliability: float = 0.5  # 数据源可靠性 0-1
    

@dataclass
class CrossValidationResult:
    """交叉验证结果"""
    signal_id: str
    symbol_code: str
    validation_items: List[str]
    
    # 验证通过的项目数
    passed_validations: int
    total_validations: int
    
    # 数据源一致性
    source_consensus: float  # 0-1, 数据源一致性
    
    # 验证详情
    validation_details: Dict[str, Dict]
    
    # 最终评分
    cross_validation_score: float  # 0-1
    
    # 不一致性警告
    inconsistency_warnings: List[str]


class CrossValidator:
    """数据源交叉验证器"""
    
    def __init__(self):
        self.data_sources = {
            'akshare': {'reliability': 0.8, 'types': ['price', 'financial', 'flow']},
            'tushare': {'reliability': 0.9, 'types': ['price', 'financial']},
            'sina': {'reliability': 0.6, 'types': ['news', 'price']},
            'eastmoney': {'reliability': 0.7, 'types': ['price', 'financial', 'flow']},
        }
        
    async def cross_validate_signals(self, signals: List[Dict]) -> List[CrossValidationResult]:
        """交叉验证信号列表"""
        logger.info(f"开始交叉验证{len(signals)}个信号")
        
        results = []
        for signal in signals:
            try:
                result = await self._cross_validate_single_signal(signal)
                results.append(result)
                
                logger.info(f"信号 {signal.get('symbol_name', 'N/A')}: "
                          f"验证通过 {result.passed_validations}/{result.total_validations}, "
                          f"评分 {result.cross_validation_score:.2f}")
                
            except Exception as e:
                logger.error(f"交叉验证失败 {signal.get('signal_id', 'unknown')}: {e}")
                
                # 错误时创建默认结果
                results.append(CrossValidationResult(
                    signal_id=signal.get('signal_id', 'unknown'),
                    symbol_code=signal.get('symbol_code', ''),
                    validation_items=[],
                    passed_validations=0,
                    total_validations=0,
                    source_consensus=0.5,
                    validation_details={},
                    cross_validation_score=0.5,
                    inconsistency_warnings=[f"验证过程出错: {str(e)}"]
                ))
        
        return results
    
    async def _cross_validate_single_signal(self, signal: Dict) -> CrossValidationResult:
        """交叉验证单个信号"""
        signal_id = signal.get('signal_id', 'unknown')
        symbol_code = signal.get('symbol_code', '')
        symbol_name = signal.get('symbol_name', '')
        action = signal.get('action', '')
        evidence_list = signal.get('evidence_list', [])
        
        validation_details = {}
        inconsistency_warnings = []
        
        # 验证项目列表
        validation_items = [
            'price_trend_consistency',
            'volume_confirmation', 
            'financial_data_support',
            'news_source_verification',
            'technical_indicator_alignment'
        ]
        
        passed_validations = 0
        
        # 1. 价格趋势一致性验证
        price_validation = await self._validate_price_trend(symbol_code, action)
        validation_details['price_trend_consistency'] = price_validation
        if price_validation['passed']:
            passed_validations += 1
        else:
            inconsistency_warnings.extend(price_validation.get('warnings', []))
        
        # 2. 成交量确认验证
        volume_validation = await self._validate_volume_confirmation(symbol_code, action)
        validation_details['volume_confirmation'] = volume_validation
        if volume_validation['passed']:
            passed_validations += 1
        else:
            inconsistency_warnings.extend(volume_validation.get('warnings', []))
        
        # 3. 财务数据支撑验证
        financial_validation = await self._validate_financial_support(symbol_code, action)
        validation_details['financial_data_support'] = financial_validation
        if financial_validation['passed']:
            passed_validations += 1
        else:
            inconsistency_warnings.extend(financial_validation.get('warnings', []))
        
        # 4. 新闻源验证
        news_validation = await self._validate_news_sources(evidence_list)
        validation_details['news_source_verification'] = news_validation
        if news_validation['passed']:
            passed_validations += 1
        else:
            inconsistency_warnings.extend(news_validation.get('warnings', []))
        
        # 5. 技术指标对齐验证
        technical_validation = await self._validate_technical_alignment(symbol_code, action)
        validation_details['technical_indicator_alignment'] = technical_validation
        if technical_validation['passed']:
            passed_validations += 1
        else:
            inconsistency_warnings.extend(technical_validation.get('warnings', []))
        
        # 计算数据源一致性
        source_consensus = self._calculate_source_consensus(validation_details)
        
        # 计算交叉验证评分
        cross_validation_score = self._calculate_cross_validation_score(
            passed_validations, len(validation_items), source_consensus
        )
        
        return CrossValidationResult(
            signal_id=signal_id,
            symbol_code=symbol_code,
            validation_items=validation_items,
            passed_validations=passed_validations,
            total_validations=len(validation_items),
            source_consensus=source_consensus,
            validation_details=validation_details,
            cross_validation_score=cross_validation_score,
            inconsistency_warnings=inconsistency_warnings
        )
    
    async def _validate_price_trend(self, symbol_code: str, action: str) -> Dict:
        """验证价格趋势一致性"""
        try:
            if not symbol_code:
                return {'passed': False, 'reason': '股票代码为空', 'sources': [], 'warnings': []}
            
            # 从多个数据源获取价格数据
            price_sources = {}
            warnings = []
            
            # 数据源1: akshare
            try:
                ak_data = ak.stock_zh_a_hist(symbol=symbol_code, period="daily", adjust="qfq")
                if not ak_data.empty:
                    recent_data = ak_data.tail(5)
                    trend = 'up' if recent_data['收盘'].iloc[-1] > recent_data['收盘'].iloc[0] else 'down'
                    price_sources['akshare'] = {
                        'trend': trend,
                        'change_pct': (recent_data['收盘'].iloc[-1] / recent_data['收盘'].iloc[0] - 1),
                        'reliability': 0.8
                    }
            except Exception as e:
                warnings.append(f"akshare价格数据获取失败: {str(e)}")
            
            # 数据源2: 东方财富 (通过akshare接口)
            try:
                em_data = ak.stock_zh_a_hist_em(symbol=symbol_code, period="daily", adjust="qfq")
                if not em_data.empty:
                    recent_data = em_data.tail(5)
                    trend = 'up' if recent_data['收盘'].iloc[-1] > recent_data['收盘'].iloc[0] else 'down'
                    price_sources['eastmoney'] = {
                        'trend': trend,
                        'change_pct': (recent_data['收盘'].iloc[-1] / recent_data['收盘'].iloc[0] - 1),
                        'reliability': 0.7
                    }
            except Exception as e:
                warnings.append(f"东方财富价格数据获取失败: {str(e)}")
            
            # 验证一致性
            if len(price_sources) < 2:
                return {
                    'passed': False,
                    'reason': '可用价格数据源不足',
                    'sources': price_sources,
                    'warnings': warnings
                }
            
            # 检查趋势一致性
            trends = [source['trend'] for source in price_sources.values()]
            trend_consistency = len(set(trends)) == 1  # 所有数据源趋势一致
            
            # 检查操作方向与趋势一致性
            expected_trend = 'up' if action.lower() in ['buy', 'long', '买入', '做多'] else 'down'
            action_consistency = all(trend == expected_trend for trend in trends)
            
            passed = trend_consistency and (action_consistency or len(price_sources) < 2)
            
            if not trend_consistency:
                warnings.append("不同数据源的价格趋势不一致")
            
            if not action_consistency:
                warnings.append("操作方向与价格趋势不符")
            
            return {
                'passed': passed,
                'trend_consistency': trend_consistency,
                'action_consistency': action_consistency,
                'sources': price_sources,
                'warnings': warnings
            }
            
        except Exception as e:
            logger.error(f"价格趋势验证失败 {symbol_code}: {e}")
            return {
                'passed': False,
                'reason': f'验证过程出错: {str(e)}',
                'sources': {},
                'warnings': [f'验证过程出错: {str(e)}']
            }
    
    async def _validate_volume_confirmation(self, symbol_code: str, action: str) -> Dict:
        """验证成交量确认"""
        try:
            if not symbol_code:
                return {'passed': False, 'reason': '股票代码为空', 'warnings': []}
            
            volume_sources = {}
            warnings = []
            
            # 获取成交量数据
            try:
                data = ak.stock_zh_a_hist(symbol=symbol_code, period="daily")
                if not data.empty:
                    recent_volume = data['成交量'].tail(5).mean()
                    historical_volume = data['成交量'].tail(20).head(15).mean()
                    
                    volume_ratio = recent_volume / historical_volume if historical_volume > 0 else 1.0
                    volume_surge = volume_ratio > 1.3  # 成交量放大30%以上
                    
                    volume_sources['akshare'] = {
                        'volume_ratio': volume_ratio,
                        'volume_surge': volume_surge,
                        'reliability': 0.8
                    }
            except Exception as e:
                warnings.append(f"成交量数据获取失败: {str(e)}")
            
            # 验证成交量与操作的匹配度
            if not volume_sources:
                return {
                    'passed': False,
                    'reason': '无法获取成交量数据',
                    'sources': {},
                    'warnings': warnings
                }
            
            # 买入信号通常需要成交量放大确认
            volume_confirmation = False
            if action.lower() in ['buy', 'long', '买入', '做多']:
                volume_confirmation = any(source['volume_surge'] for source in volume_sources.values())
                if not volume_confirmation:
                    warnings.append("买入信号缺乏成交量放大确认")
            else:
                volume_confirmation = True  # 卖出信号对成交量要求较低
            
            return {
                'passed': volume_confirmation,
                'volume_confirmation': volume_confirmation,
                'sources': volume_sources,
                'warnings': warnings
            }
            
        except Exception as e:
            logger.error(f"成交量验证失败 {symbol_code}: {e}")
            return {
                'passed': False,
                'reason': f'验证过程出错: {str(e)}',
                'warnings': [f'验证过程出错: {str(e)}']
            }
    
    async def _validate_financial_support(self, symbol_code: str, action: str) -> Dict:
        """验证财务数据支撑"""
        try:
            if not symbol_code:
                return {'passed': False, 'reason': '股票代码为空', 'warnings': []}
            
            financial_sources = {}
            warnings = []
            
            # 获取基本财务数据
            try:
                info = ak.stock_individual_info_em(symbol=symbol_code)
                if not info.empty:
                    info_dict = dict(zip(info['item'], info['value']))
                    
                    pe_ratio = self._safe_float(info_dict.get('市盈率-动态'))
                    pb_ratio = self._safe_float(info_dict.get('市净率'))
                    roe = self._safe_float(info_dict.get('净资产收益率'))
                    
                    financial_sources['eastmoney'] = {
                        'pe_ratio': pe_ratio,
                        'pb_ratio': pb_ratio,
                        'roe': roe,
                        'reliability': 0.7
                    }
            except Exception as e:
                warnings.append(f"财务数据获取失败: {str(e)}")
            
            # 验证财务指标合理性
            financial_support = True
            
            if financial_sources:
                source = financial_sources['eastmoney']
                
                # 基本合理性检查
                if source['pe_ratio'] and source['pe_ratio'] < 0:
                    financial_support = False
                    warnings.append("市盈率为负值，公司可能亏损")
                
                if source['pe_ratio'] and source['pe_ratio'] > 100:
                    if action.lower() in ['buy', 'long', '买入', '做多']:
                        warnings.append("市盈率过高(>100)，估值偏贵")
                
                if source['pb_ratio'] and source['pb_ratio'] < 0.5:
                    if action.lower() in ['sell', 'short', '卖出', '做空']:
                        warnings.append("市净率较低(<0.5)，可能被低估")
            else:
                financial_support = False
                warnings.append("无法获取财务数据")
            
            return {
                'passed': financial_support,
                'financial_support': financial_support,
                'sources': financial_sources,
                'warnings': warnings
            }
            
        except Exception as e:
            logger.error(f"财务数据验证失败 {symbol_code}: {e}")
            return {
                'passed': False,
                'reason': f'验证过程出错: {str(e)}',
                'warnings': [f'验证过程出错: {str(e)}']
            }
    
    def _safe_float(self, value) -> Optional[float]:
        """安全转换为float"""
        if value is None or value == '-' or value == '':
            return None
        try:
            return float(str(value).replace(',', ''))
        except:
            return None
    
    async def _validate_news_sources(self, evidence_list: List[Dict]) -> Dict:
        """验证新闻源"""
        try:
            if not evidence_list:
                return {
                    'passed': False,
                    'reason': '无新闻证据',
                    'sources': {},
                    'warnings': ['缺少新闻证据支持']
                }
            
            news_sources = {}
            warnings = []
            
            # 统计不同来源的新闻
            source_counts = {}
            reliable_sources = 0
            
            for evidence in evidence_list:
                source = evidence.get('from_source', 'unknown').lower()
                description = evidence.get('description', '')
                
                source_counts[source] = source_counts.get(source, 0) + 1
                
                # 评估来源可靠性
                reliability = 0.3  # 默认较低可靠性
                if 'official' in source or '公告' in description:
                    reliability = 0.9
                    reliable_sources += 1
                elif 'sina' in source:
                    reliability = 0.6
                elif any(keyword in description for keyword in ['传闻', '据说']):
                    reliability = 0.2
                
                news_sources[f"{source}_{len(news_sources)}"] = {
                    'source': source,
                    'description': description[:100],  # 截取前100字符
                    'reliability': reliability
                }
            
            # 验证新闻源质量
            avg_reliability = sum(source['reliability'] for source in news_sources.values()) / len(news_sources)
            source_diversity = len(source_counts) >= 2  # 至少2个不同来源
            
            news_quality_passed = avg_reliability >= 0.4 and (source_diversity or reliable_sources > 0)
            
            if avg_reliability < 0.4:
                warnings.append("新闻源整体可靠性较低")
            
            if not source_diversity and reliable_sources == 0:
                warnings.append("新闻源单一且可靠性不足")
            
            return {
                'passed': news_quality_passed,
                'avg_reliability': avg_reliability,
                'source_diversity': source_diversity,
                'reliable_sources': reliable_sources,
                'sources': news_sources,
                'warnings': warnings
            }
            
        except Exception as e:
            logger.error(f"新闻源验证失败: {e}")
            return {
                'passed': False,
                'reason': f'验证过程出错: {str(e)}',
                'warnings': [f'验证过程出错: {str(e)}']
            }
    
    async def _validate_technical_alignment(self, symbol_code: str, action: str) -> Dict:
        """验证技术指标对齐"""
        try:
            if not symbol_code:
                return {'passed': False, 'reason': '股票代码为空', 'warnings': []}
            
            technical_sources = {}
            warnings = []
            
            # 获取价格数据计算技术指标
            try:
                data = ak.stock_zh_a_hist(symbol=symbol_code, period="daily", adjust="qfq")
                if not data.empty and len(data) >= 20:
                    close_prices = data['收盘']
                    
                    # 计算RSI
                    rsi = self._calculate_rsi(close_prices, 14)
                    
                    # 计算MACD
                    macd_signal = self._calculate_macd_signal(close_prices)
                    
                    # 计算均线趋势
                    ma_trend = self._calculate_ma_trend(close_prices)
                    
                    technical_sources['computed'] = {
                        'rsi': rsi,
                        'macd_signal': macd_signal,
                        'ma_trend': ma_trend,
                        'reliability': 0.8
                    }
            except Exception as e:
                warnings.append(f"技术指标计算失败: {str(e)}")
            
            # 验证技术指标与操作的一致性
            technical_alignment = True
            
            if technical_sources:
                source = technical_sources['computed']
                
                if action.lower() in ['buy', 'long', '买入', '做多']:
                    # 买入信号的技术指标检查
                    if source['rsi'] and source['rsi'] > 70:
                        technical_alignment = False
                        warnings.append("RSI超买(>70)，技术面存在回调风险")
                    
                    if source['macd_signal'] == 'bearish':
                        warnings.append("MACD显示弱势信号")
                    
                    if source['ma_trend'] == 'downtrend':
                        technical_alignment = False
                        warnings.append("均线呈空头排列，与买入信号相冲突")
                
                elif action.lower() in ['sell', 'short', '卖出', '做空']:
                    # 卖出信号的技术指标检查
                    if source['rsi'] and source['rsi'] < 30:
                        warnings.append("RSI超卖(<30)，可能存在反弹机会")
                    
                    if source['ma_trend'] == 'uptrend':
                        technical_alignment = False
                        warnings.append("均线呈多头排列，与卖出信号相冲突")
            else:
                technical_alignment = False
                warnings.append("无法获取技术指标数据")
            
            return {
                'passed': technical_alignment,
                'technical_alignment': technical_alignment,
                'sources': technical_sources,
                'warnings': warnings
            }
            
        except Exception as e:
            logger.error(f"技术指标验证失败 {symbol_code}: {e}")
            return {
                'passed': False,
                'reason': f'验证过程出错: {str(e)}',
                'warnings': [f'验证过程出错: {str(e)}']
            }
    
    def _calculate_rsi(self, prices, period=14) -> Optional[float]:
        """计算RSI"""
        try:
            if len(prices) < period + 1:
                return None
            
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            return float(rsi.iloc[-1]) if not rsi.isna().iloc[-1] else None
        except:
            return None
    
    def _calculate_macd_signal(self, prices) -> Optional[str]:
        """计算MACD信号"""
        try:
            if len(prices) < 26:
                return None
            
            ema12 = prices.ewm(span=12).mean()
            ema26 = prices.ewm(span=26).mean()
            
            macd = ema12 - ema26
            signal = macd.ewm(span=9).mean()
            histogram = macd - signal
            
            current_hist = histogram.iloc[-1]
            prev_hist = histogram.iloc[-2] if len(histogram) > 1 else 0
            
            if current_hist > 0 and prev_hist <= 0:
                return 'bullish'
            elif current_hist < 0 and prev_hist >= 0:
                return 'bearish'
            else:
                return 'neutral'
        except:
            return None
    
    def _calculate_ma_trend(self, prices) -> Optional[str]:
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
            
            if current_price > current_ma5 > current_ma10 > current_ma20:
                return 'uptrend'
            elif current_price < current_ma5 < current_ma10 < current_ma20:
                return 'downtrend'
            else:
                return 'sideways'
        except:
            return None
    
    def _calculate_source_consensus(self, validation_details: Dict) -> float:
        """计算数据源一致性"""
        try:
            source_agreements = []
            
            for validation_name, validation_result in validation_details.items():
                if 'sources' in validation_result and validation_result['sources']:
                    sources = validation_result['sources']
                    
                    if len(sources) >= 2:
                        # 简化的一致性计算：如果有多个数据源且结果相近，认为一致性高
                        source_agreements.append(0.8)  # 假设大部分情况下数据源是一致的
                    else:
                        source_agreements.append(0.5)  # 单一数据源，中等一致性
                else:
                    source_agreements.append(0.3)  # 无数据源，低一致性
            
            return sum(source_agreements) / len(source_agreements) if source_agreements else 0.5
            
        except Exception as e:
            logger.error(f"计算数据源一致性失败: {e}")
            return 0.5
    
    def _calculate_cross_validation_score(self, passed: int, total: int, consensus: float) -> float:
        """计算交叉验证评分"""
        if total == 0:
            return 0.5
        
        # 基础通过率
        pass_rate = passed / total
        
        # 综合评分 (通过率70% + 一致性30%)
        score = pass_rate * 0.7 + consensus * 0.3
        
        return max(0.0, min(1.0, score))
    
    def get_validation_summary(self, results: List[CrossValidationResult]) -> Dict:
        """获取验证摘要"""
        if not results:
            return {"total": 0, "message": "无验证结果"}
        
        total = len(results)
        high_confidence = sum(1 for r in results if r.cross_validation_score >= 0.7)
        medium_confidence = sum(1 for r in results if 0.4 <= r.cross_validation_score < 0.7)
        low_confidence = sum(1 for r in results if r.cross_validation_score < 0.4)
        
        avg_score = sum(r.cross_validation_score for r in results) / total
        avg_consensus = sum(r.source_consensus for r in results) / total
        
        # 统计常见警告
        all_warnings = []
        for result in results:
            all_warnings.extend(result.inconsistency_warnings)
        
        warning_counts = {}
        for warning in all_warnings:
            warning_counts[warning] = warning_counts.get(warning, 0) + 1
        
        return {
            "total_signals": total,
            "high_confidence": high_confidence,
            "medium_confidence": medium_confidence, 
            "low_confidence": low_confidence,
            "avg_validation_score": avg_score,
            "avg_source_consensus": avg_consensus,
            "top_warnings": sorted(warning_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        }


# 使用示例
if __name__ == "__main__":
    async def main():
        validator = CrossValidator()
        
        # 测试信号
        test_signals = [
            {
                'signal_id': 'test_1',
                'symbol_code': '000001',
                'symbol_name': '平安银行',
                'action': 'buy',
                'evidence_list': [
                    {'description': '银行股迎来政策利好', 'from_source': 'sina'}
                ]
            }
        ]
        
        # 交叉验证
        results = await validator.cross_validate_signals(test_signals)
        
        # 显示结果
        for result in results:
            print(f"\n=== 信号交叉验证结果 ===")
            print(f"信号ID: {result.signal_id}")
            print(f"股票: {result.symbol_code}")
            print(f"验证通过: {result.passed_validations}/{result.total_validations}")
            print(f"数据源一致性: {result.source_consensus:.2f}")
            print(f"交叉验证评分: {result.cross_validation_score:.2f}")
            
            if result.inconsistency_warnings:
                print("不一致性警告:")
                for warning in result.inconsistency_warnings:
                    print(f"  - {warning}")
        
        # 显示摘要
        summary = validator.get_validation_summary(results)
        print(f"\n=== 验证摘要 ===")
        print(f"总信号数: {summary['total_signals']}")
        print(f"高置信度: {summary['high_confidence']}")
        print(f"中置信度: {summary['medium_confidence']}")
        print(f"低置信度: {summary['low_confidence']}")
        print(f"平均验证评分: {summary['avg_validation_score']:.2f}")
    
    asyncio.run(main())