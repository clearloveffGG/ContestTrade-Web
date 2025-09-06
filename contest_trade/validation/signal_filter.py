"""
信号过滤器 - 过滤假阳性信号，提高建议准确性
"""

import re
import asyncio
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from loguru import logger

from validation.historical_validator import HistoricalValidator
from validation.quantitative_analyzer import QuantitativeAnalyzer, QuantitativeSignals
from utils.date_utils import is_trading_day
import akshare as ak


@dataclass
class FilterResult:
    """过滤结果"""
    signal_id: str
    is_valid: bool
    confidence_score: float  # 0-1, 置信度评分
    filter_reasons: List[str]
    quality_indicators: Dict[str, float]
    
    def to_dict(self):
        return asdict(self)


@dataclass
class FilterConfig:
    """过滤配置"""
    min_confidence_threshold: float = 0.6
    enable_historical_filter: bool = True
    enable_quantitative_filter: bool = True
    enable_news_reliability_filter: bool = True
    enable_market_environment_filter: bool = True
    enable_similarity_filter: bool = True
    
    # 历史表现阈值
    min_agent_reliability: float = 0.4
    
    # 量化指标阈值
    min_technical_score: float = 0.3
    min_overall_score: float = 0.4
    
    # 市场环境阈值
    market_volatility_threshold: float = 0.05  # 5%日波动率阈值


class SignalFilter:
    """信号过滤器"""
    
    def __init__(self, workspace_dir: str, config: FilterConfig = None):
        self.workspace_dir = workspace_dir
        self.config = config or FilterConfig()
        
        self.historical_validator = HistoricalValidator(workspace_dir)
        self.quantitative_analyzer = QuantitativeAnalyzer()
        
        # 新闻源可信度评级
        self.news_source_reliability = {
            'sina': 0.7,
            'thx': 0.6,
            'official': 0.9,  # 官方公告
            'unknown': 0.3
        }
        
    async def filter_signals(self, signals: List[Dict]) -> List[FilterResult]:
        """批量过滤信号"""
        logger.info(f"开始过滤{len(signals)}个信号")
        
        filter_results = []
        
        for signal in signals:
            try:
                result = await self._filter_single_signal(signal)
                filter_results.append(result)
                
                log_level = "INFO" if result.is_valid else "WARNING"
                logger.log(log_level, 
                          f"信号 {signal.get('symbol_name', 'N/A')}: "
                          f"{'通过' if result.is_valid else '过滤'} "
                          f"(置信度: {result.confidence_score:.2f})")
                
            except Exception as e:
                logger.error(f"过滤信号失败 {signal.get('signal_id', 'unknown')}: {e}")
                # 发生错误时采用保守策略，给予中等置信度
                filter_results.append(FilterResult(
                    signal_id=signal.get('signal_id', 'unknown'),
                    is_valid=True,
                    confidence_score=0.5,
                    filter_reasons=[f"过滤器错误: {str(e)}"],
                    quality_indicators={}
                ))
        
        valid_count = sum(1 for r in filter_results if r.is_valid)
        logger.info(f"过滤完成: {valid_count}/{len(signals)} 个信号通过")
        
        return filter_results
    
    async def _filter_single_signal(self, signal: Dict) -> FilterResult:
        """过滤单个信号"""
        signal_id = signal.get('signal_id', 'unknown')
        symbol_code = signal.get('symbol_code', '')
        symbol_name = signal.get('symbol_name', '')
        action = signal.get('action', '')
        agent_name = signal.get('agent_name', '')
        evidence_list = signal.get('evidence_list', [])
        
        filter_reasons = []
        quality_indicators = {}
        
        # 1. 历史表现过滤
        historical_score = 0.5
        if self.config.enable_historical_filter and agent_name:
            historical_score = self.historical_validator.get_agent_reliability_score(agent_name)
            quality_indicators['historical_reliability'] = historical_score
            
            if historical_score < self.config.min_agent_reliability:
                filter_reasons.append(f"Agent历史表现不佳 (评分: {historical_score:.2f})")
        
        # 2. 量化指标过滤
        quantitative_score = 0.5
        if self.config.enable_quantitative_filter and symbol_code:
            try:
                quant_signals = await self.quantitative_analyzer.analyze_stock_signals(symbol_code)
                quantitative_score = self.quantitative_analyzer.evaluate_signal_quality(quant_signals, action)
                
                quality_indicators['technical_score'] = quant_signals.technical_score or 0.5
                quality_indicators['fundamental_score'] = quant_signals.fundamental_score or 0.5
                quality_indicators['momentum_score'] = quant_signals.momentum_score or 0.5
                quality_indicators['quantitative_score'] = quantitative_score
                
                # 检查量化指标阈值
                if quant_signals.technical_score and quant_signals.technical_score < self.config.min_technical_score:
                    filter_reasons.append(f"技术面评分过低 ({quant_signals.technical_score:.2f})")
                
                if quant_signals.overall_score and quant_signals.overall_score < self.config.min_overall_score:
                    filter_reasons.append(f"综合评分过低 ({quant_signals.overall_score:.2f})")
                    
            except Exception as e:
                logger.warning(f"量化分析失败 {symbol_code}: {e}")
                filter_reasons.append("量化分析数据不可用")
        
        # 3. 新闻可信度过滤
        news_reliability_score = 0.5
        if self.config.enable_news_reliability_filter:
            news_reliability_score = self._evaluate_news_reliability(evidence_list)
            quality_indicators['news_reliability'] = news_reliability_score
            
            if news_reliability_score < 0.4:
                filter_reasons.append(f"新闻来源可信度不足 (评分: {news_reliability_score:.2f})")
        
        # 4. 市场环境过滤
        market_env_score = 0.5
        if self.config.enable_market_environment_filter:
            market_env_score = await self._evaluate_market_environment(action)
            quality_indicators['market_environment'] = market_env_score
            
            if market_env_score < 0.3:
                filter_reasons.append(f"市场环境不利 (评分: {market_env_score:.2f})")
        
        # 5. 信号相似度过滤（避免重复推荐）
        similarity_score = 1.0
        if self.config.enable_similarity_filter:
            similarity_score = await self._check_signal_similarity(signal)
            quality_indicators['uniqueness'] = similarity_score
            
            if similarity_score < 0.5:
                filter_reasons.append(f"与近期信号重复度过高 (相似度: {1-similarity_score:.2f})")
        
        # 6. 基本有效性检查
        basic_validity_score = self._check_basic_validity(signal)
        quality_indicators['basic_validity'] = basic_validity_score
        
        if basic_validity_score < 0.8:
            filter_reasons.append("信号基本信息不完整或不合理")
        
        # 计算综合置信度 (加权平均)
        confidence_score = (
            historical_score * 0.25 +
            quantitative_score * 0.30 +
            news_reliability_score * 0.15 +
            market_env_score * 0.15 +
            similarity_score * 0.10 +
            basic_validity_score * 0.05
        )
        
        # 判断是否通过过滤
        is_valid = (
            confidence_score >= self.config.min_confidence_threshold and
            len(filter_reasons) == 0
        )
        
        return FilterResult(
            signal_id=signal_id,
            is_valid=is_valid,
            confidence_score=confidence_score,
            filter_reasons=filter_reasons,
            quality_indicators=quality_indicators
        )
    
    def _evaluate_news_reliability(self, evidence_list: List[Dict]) -> float:
        """评估新闻来源可信度"""
        if not evidence_list:
            return 0.3
        
        total_weight = 0
        weighted_score = 0
        
        for evidence in evidence_list:
            source = evidence.get('from_source', 'unknown').lower()
            description = evidence.get('description', '').lower()
            
            # 根据来源评分
            base_score = 0.3
            for key, score in self.news_source_reliability.items():
                if key in source:
                    base_score = score
                    break
            
            # 根据内容特征调整评分
            if any(keyword in description for keyword in ['公告', '财报', '业绩', '重大合同']):
                base_score += 0.2  # 官方信息加分
            
            if any(keyword in description for keyword in ['传闻', '据说', '市场传言']):
                base_score -= 0.3  # 传闻信息减分
            
            if any(keyword in description for keyword in ['涨停', '暴涨', '翻倍']):
                base_score -= 0.1  # 过度夸张减分
            
            base_score = max(0.0, min(1.0, base_score))
            
            weight = 1.0
            total_weight += weight
            weighted_score += base_score * weight
        
        return weighted_score / total_weight if total_weight > 0 else 0.3
    
    async def _evaluate_market_environment(self, action: str) -> float:
        """评估市场环境"""
        try:
            # 获取市场指数数据
            market_data = ak.stock_zh_index_daily_em(symbol="sh000001")  # 上证指数
            
            if market_data.empty or len(market_data) < 5:
                return 0.5  # 数据不足，给中性评分
            
            # 计算最近5天的市场表现
            recent_data = market_data.tail(5)
            market_return = (recent_data['close'].iloc[-1] / recent_data['close'].iloc[0] - 1)
            market_volatility = recent_data['close'].pct_change().std()
            
            # 基础环境评分
            env_score = 0.5
            
            # 根据市场趋势调整
            if action.lower() in ['buy', 'long', '买入', '做多']:
                # 买入信号在上涨市场中更有效
                if market_return > 0.02:  # 5日涨幅超过2%
                    env_score += 0.3
                elif market_return < -0.03:  # 5日跌幅超过3%
                    env_score -= 0.2
            elif action.lower() in ['sell', 'short', '卖出', '做空']:
                # 卖出信号在下跌市场中更有效
                if market_return < -0.02:
                    env_score += 0.3
                elif market_return > 0.03:
                    env_score -= 0.2
            
            # 根据波动率调整
            if market_volatility > self.config.market_volatility_threshold:
                env_score -= 0.1  # 高波动环境下减分
            
            return max(0.0, min(1.0, env_score))
            
        except Exception as e:
            logger.warning(f"市场环境评估失败: {e}")
            return 0.5
    
    async def _check_signal_similarity(self, signal: Dict) -> float:
        """检查信号相似度"""
        try:
            # 简化实现：检查同一股票的近期推荐
            symbol_code = signal.get('symbol_code', '')
            if not symbol_code:
                return 1.0
            
            # 这里可以实现更复杂的相似度检查逻辑
            # 目前返回固定值，实际实现时可以查询历史推荐记录
            return 0.8
            
        except Exception as e:
            logger.warning(f"相似度检查失败: {e}")
            return 0.8
    
    def _check_basic_validity(self, signal: Dict) -> float:
        """检查信号基本有效性"""
        score = 1.0
        
        # 检查必要字段
        required_fields = ['symbol_code', 'symbol_name', 'action']
        for field in required_fields:
            if not signal.get(field):
                score -= 0.3
        
        # 检查股票代码格式
        symbol_code = signal.get('symbol_code', '')
        if symbol_code and not re.match(r'^\d{6}$', symbol_code):
            score -= 0.2
        
        # 检查操作类型
        action = signal.get('action', '').lower()
        valid_actions = ['buy', 'sell', 'long', 'short', '买入', '卖出', '做多', '做空']
        if action not in valid_actions:
            score -= 0.2
        
        # 检查概率格式
        probability = signal.get('probability', '')
        if probability and not re.search(r'\d+%', probability):
            score -= 0.1
        
        return max(0.0, score)
    
    def get_filter_summary(self, filter_results: List[FilterResult]) -> Dict:
        """获取过滤摘要"""
        if not filter_results:
            return {"total": 0, "valid": 0, "filtered": 0}
        
        total = len(filter_results)
        valid = sum(1 for r in filter_results if r.is_valid)
        filtered = total - valid
        
        avg_confidence = sum(r.confidence_score for r in filter_results) / total
        
        # 统计过滤原因
        reason_counts = {}
        for result in filter_results:
            for reason in result.filter_reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        
        # 质量指标统计
        quality_stats = {}
        for indicator in ['historical_reliability', 'quantitative_score', 'news_reliability', 'market_environment']:
            values = [r.quality_indicators.get(indicator) for r in filter_results if r.quality_indicators.get(indicator) is not None]
            if values:
                quality_stats[indicator] = {
                    'avg': sum(values) / len(values),
                    'min': min(values),
                    'max': max(values)
                }
        
        return {
            "total": total,
            "valid": valid,
            "filtered": filtered,
            "pass_rate": valid / total if total > 0 else 0,
            "avg_confidence": avg_confidence,
            "top_filter_reasons": sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            "quality_indicators": quality_stats
        }


# 使用示例
if __name__ == "__main__":
    async def main():
        # 创建测试信号
        test_signals = [
            {
                'signal_id': 'test_1',
                'agent_name': 'agent_0',
                'symbol_code': '000001',
                'symbol_name': '平安银行',
                'action': 'buy',
                'probability': '75%',
                'evidence_list': [
                    {'description': '公司发布利好公告', 'from_source': 'official', 'time': '2024-01-01'}
                ]
            },
            {
                'signal_id': 'test_2',
                'agent_name': 'agent_1',
                'symbol_code': '000002',
                'symbol_name': '万科A',
                'action': 'sell',
                'probability': '60%',
                'evidence_list': [
                    {'description': '据说公司可能有问题', 'from_source': 'unknown', 'time': '2024-01-01'}
                ]
            }
        ]
        
        # 创建过滤器并过滤信号
        filter_config = FilterConfig(min_confidence_threshold=0.6)
        signal_filter = SignalFilter("agents_workspace", filter_config)
        
        results = await signal_filter.filter_signals(test_signals)
        
        # 打印结果
        for result in results:
            print(f"\n信号 {result.signal_id}:")
            print(f"  通过: {result.is_valid}")
            print(f"  置信度: {result.confidence_score:.2f}")
            if result.filter_reasons:
                print(f"  过滤原因: {result.filter_reasons}")
            print(f"  质量指标: {result.quality_indicators}")
        
        # 打印摘要
        summary = signal_filter.get_filter_summary(results)
        print(f"\n过滤摘要:")
        print(f"  总信号数: {summary['total']}")
        print(f"  通过数: {summary['valid']}")
        print(f"  过滤数: {summary['filtered']}")
        print(f"  通过率: {summary['pass_rate']:.1%}")
    
    asyncio.run(main())