"""
增强验证系统 - 集成所有验证组件，提供统一的信号验证接口
"""

import asyncio
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from loguru import logger

from validation.historical_validator import HistoricalValidator
from validation.quantitative_analyzer import QuantitativeAnalyzer
from validation.signal_filter import SignalFilter, FilterConfig
from validation.market_adapter import MarketAdapter
from validation.cross_validator import CrossValidator


@dataclass
class EnhancedValidationResult:
    """增强验证结果"""
    signal_id: str
    symbol_code: str
    symbol_name: str
    original_action: str
    original_probability: float
    
    # 各组件评分
    historical_reliability: float    # 历史可靠性评分
    quantitative_score: float       # 量化评分
    filter_confidence: float        # 过滤器置信度
    market_adaptation_factor: float  # 市场适配因子
    cross_validation_score: float   # 交叉验证评分
    
    # 最终结果
    final_action: str               # 最终建议操作
    final_probability: float        # 最终概率
    final_confidence: float         # 最终置信度 (0-1)
    
    # 详细信息
    validation_details: Dict        # 详细验证信息
    improvement_suggestions: List[str]  # 改进建议
    risk_warnings: List[str]        # 风险警告
    
    # 是否通过验证
    is_validated: bool


class EnhancedValidator:
    """增强验证系统"""
    
    def __init__(self, workspace_dir: str, auto_update_historical: bool = True):
        self.workspace_dir = workspace_dir
        
        # 初始化各个组件
        self.historical_validator = HistoricalValidator(workspace_dir)
        self.quantitative_analyzer = QuantitativeAnalyzer()
        self.signal_filter = SignalFilter(workspace_dir, FilterConfig(min_confidence_threshold=0.5))
        self.market_adapter = MarketAdapter()
        self.cross_validator = CrossValidator()
        
        self.auto_update_historical = auto_update_historical
        
    async def validate_signals(self, signals: List[Dict], trigger_time: str = None) -> List[EnhancedValidationResult]:
        """验证信号列表"""
        if trigger_time is None:
            trigger_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        logger.info(f"开始增强验证 {len(signals)} 个信号")
        
        # 自动更新历史数据
        if self.auto_update_historical:
            try:
                await self.historical_validator.validate_historical_signals(days_back=7)
            except Exception as e:
                logger.warning(f"历史数据更新失败: {e}")
        
        # 分析当前市场环境
        market_env = await self.market_adapter.analyze_market_environment()
        logger.info(f"当前市场状态: {market_env.market_regime.value}")
        
        results = []
        
        for signal in signals:
            try:
                result = await self._validate_single_signal(signal, market_env, trigger_time)
                results.append(result)
                
                log_level = "INFO" if result.is_validated else "WARNING"
                logger.log(log_level, 
                          f"验证完成 {result.symbol_name}: "
                          f"最终置信度 {result.final_confidence:.2f}, "
                          f"操作 {result.original_action} -> {result.final_action}")
                
            except Exception as e:
                logger.error(f"信号验证失败 {signal.get('signal_id', 'unknown')}: {e}")
                
                # 创建错误结果
                results.append(EnhancedValidationResult(
                    signal_id=signal.get('signal_id', 'unknown'),
                    symbol_code=signal.get('symbol_code', ''),
                    symbol_name=signal.get('symbol_name', ''),
                    original_action=signal.get('action', ''),
                    original_probability=self._extract_probability(signal.get('probability', '50%')),
                    
                    historical_reliability=0.5,
                    quantitative_score=0.5,
                    filter_confidence=0.5,
                    market_adaptation_factor=0.5,
                    cross_validation_score=0.5,
                    
                    final_action=signal.get('action', ''),
                    final_probability=50.0,
                    final_confidence=0.3,
                    
                    validation_details={'error': str(e)},
                    improvement_suggestions=[],
                    risk_warnings=[f"验证过程出错: {str(e)}"],
                    
                    is_validated=False
                ))
        
        logger.info(f"验证完成: {len([r for r in results if r.is_validated])}/{len(results)} 个信号通过")
        
        return results
    
    async def _validate_single_signal(self, signal: Dict, market_env, trigger_time: str) -> EnhancedValidationResult:
        """验证单个信号"""
        signal_id = signal.get('signal_id', 'unknown')
        symbol_code = signal.get('symbol_code', '')
        symbol_name = signal.get('symbol_name', '')
        action = signal.get('action', '')
        agent_name = signal.get('agent_name', '')
        
        original_probability = self._extract_probability(signal.get('probability', '50%'))
        
        validation_details = {}
        improvement_suggestions = []
        risk_warnings = []
        
        # 1. 历史可靠性评估
        historical_reliability = 0.5
        if agent_name:
            historical_reliability = self.historical_validator.get_agent_reliability_score(agent_name)
            validation_details['historical'] = {
                'agent_name': agent_name,
                'reliability_score': historical_reliability
            }
            
            if historical_reliability < 0.4:
                risk_warnings.append(f"Agent {agent_name} 历史表现不佳 (评分: {historical_reliability:.2f})")
                improvement_suggestions.append("考虑降低该Agent的权重或寻找表现更好的策略")
        
        # 2. 量化分析
        quantitative_score = 0.5
        if symbol_code:
            try:
                quant_signals = await self.quantitative_analyzer.analyze_stock_signals(symbol_code)
                quantitative_score = self.quantitative_analyzer.evaluate_signal_quality(quant_signals, action)
                
                validation_details['quantitative'] = {
                    'technical_score': quant_signals.technical_score,
                    'fundamental_score': quant_signals.fundamental_score,
                    'momentum_score': quant_signals.momentum_score,
                    'overall_score': quant_signals.overall_score,
                    'quality_score': quantitative_score
                }
                
                # 量化分析建议
                explanations = self.quantitative_analyzer.get_signal_explanation(quant_signals)
                if explanations:
                    validation_details['quantitative']['explanations'] = explanations
                
                if quantitative_score < 0.4:
                    risk_warnings.append("量化指标显示信号质量较低")
                    improvement_suggestions.append("等待更好的技术面或基本面确认信号")
                    
            except Exception as e:
                logger.warning(f"量化分析失败 {symbol_code}: {e}")
                risk_warnings.append("量化分析数据不可用")
        
        # 3. 信号过滤
        filter_confidence = 0.5
        try:
            filter_results = await self.signal_filter.filter_signals([signal])
            if filter_results:
                filter_result = filter_results[0]
                filter_confidence = filter_result.confidence_score
                validation_details['filter'] = {
                    'is_valid': filter_result.is_valid,
                    'confidence': filter_confidence,
                    'quality_indicators': filter_result.quality_indicators,
                    'filter_reasons': filter_result.filter_reasons
                }
                
                if not filter_result.is_valid:
                    risk_warnings.extend(filter_result.filter_reasons)
                    improvement_suggestions.append("信号不符合质量要求，建议重新评估")
                    
        except Exception as e:
            logger.warning(f"信号过滤失败: {e}")
            risk_warnings.append("信号过滤过程出错")
        
        # 4. 市场环境适配
        market_adaptation_factor = 1.0
        try:
            adapted_signals = await self.market_adapter.adapt_signals([signal], market_env)
            if adapted_signals:
                adapted = adapted_signals[0]
                market_adaptation_factor = adapted.confidence_adjustment
                
                validation_details['market_adaptation'] = {
                    'original_action': action,
                    'adapted_action': adapted.adapted_action,
                    'original_probability': original_probability,
                    'adapted_probability': adapted.adapted_probability,
                    'confidence_adjustment': adapted.confidence_adjustment,
                    'market_factor': adapted.market_factor,
                    'adaptation_reasons': adapted.adaptation_reasons
                }
                
                if market_adaptation_factor < 0.8:
                    risk_warnings.append("当前市场环境对该信号不利")
                    improvement_suggestions.extend(adapted.adaptation_reasons)
                    
        except Exception as e:
            logger.warning(f"市场适配失败: {e}")
            risk_warnings.append("市场环境分析不可用")
        
        # 5. 交叉验证
        cross_validation_score = 0.5
        try:
            cross_validation_results = await self.cross_validator.cross_validate_signals([signal])
            if cross_validation_results:
                cv_result = cross_validation_results[0]
                cross_validation_score = cv_result.cross_validation_score
                
                validation_details['cross_validation'] = {
                    'passed_validations': cv_result.passed_validations,
                    'total_validations': cv_result.total_validations,
                    'source_consensus': cv_result.source_consensus,
                    'validation_score': cross_validation_score,
                    'inconsistency_warnings': cv_result.inconsistency_warnings
                }
                
                if cross_validation_score < 0.5:
                    risk_warnings.append("数据源验证通过率较低")
                    risk_warnings.extend(cv_result.inconsistency_warnings)
                    improvement_suggestions.append("等待更多数据源确认")
                    
        except Exception as e:
            logger.warning(f"交叉验证失败: {e}")
            risk_warnings.append("交叉验证过程出错")
        
        # 计算最终结果
        final_action, final_probability, final_confidence = self._calculate_final_result(
            action, original_probability, historical_reliability, quantitative_score,
            filter_confidence, market_adaptation_factor, cross_validation_score
        )
        
        # 判断是否通过验证
        is_validated = (
            final_confidence >= 0.6 and
            len([w for w in risk_warnings if "失败" in w or "出错" in w]) == 0
        )
        
        # 添加综合建议
        if final_confidence < 0.5:
            improvement_suggestions.append("建议等待更强的确认信号")
        elif final_confidence > 0.8:
            improvement_suggestions.append("信号质量较高，可考虑适当提高仓位")
        
        return EnhancedValidationResult(
            signal_id=signal_id,
            symbol_code=symbol_code,
            symbol_name=symbol_name,
            original_action=action,
            original_probability=original_probability,
            
            historical_reliability=historical_reliability,
            quantitative_score=quantitative_score,
            filter_confidence=filter_confidence,
            market_adaptation_factor=market_adaptation_factor,
            cross_validation_score=cross_validation_score,
            
            final_action=final_action,
            final_probability=final_probability,
            final_confidence=final_confidence,
            
            validation_details=validation_details,
            improvement_suggestions=improvement_suggestions,
            risk_warnings=risk_warnings,
            
            is_validated=is_validated
        )
    
    def _extract_probability(self, probability_str: str) -> float:
        """提取概率数值"""
        import re
        match = re.search(r'(\d+)', str(probability_str))
        return float(match.group(1)) if match else 50.0
    
    def _calculate_final_result(self, original_action: str, original_probability: float,
                              historical_reliability: float, quantitative_score: float,
                              filter_confidence: float, market_adaptation_factor: float,
                              cross_validation_score: float) -> tuple:
        """计算最终结果"""
        
        # 加权计算最终置信度
        weights = {
            'historical': 0.20,
            'quantitative': 0.25,
            'filter': 0.20,
            'market': 0.20,
            'cross_validation': 0.15
        }
        
        final_confidence = (
            historical_reliability * weights['historical'] +
            quantitative_score * weights['quantitative'] +
            filter_confidence * weights['filter'] +
            market_adaptation_factor * weights['market'] +
            cross_validation_score * weights['cross_validation']
        )
        
        # 调整概率
        final_probability = original_probability * final_confidence
        final_probability = max(10.0, min(95.0, final_probability))
        
        # 决定最终操作
        final_action = original_action
        
        # 如果置信度太低，改为持有
        if final_confidence < 0.4:
            final_action = 'hold'
        
        # 如果市场适配因子太低，也改为持有
        if market_adaptation_factor < 0.6:
            final_action = 'hold'
        
        return final_action, final_probability, final_confidence
    
    def get_validation_summary(self, results: List[EnhancedValidationResult]) -> Dict:
        """获取验证摘要"""
        if not results:
            return {"total": 0, "message": "无验证结果"}
        
        total = len(results)
        validated = sum(1 for r in results if r.is_validated)
        
        # 置信度分布
        high_confidence = sum(1 for r in results if r.final_confidence >= 0.7)
        medium_confidence = sum(1 for r in results if 0.5 <= r.final_confidence < 0.7)
        low_confidence = sum(1 for r in results if r.final_confidence < 0.5)
        
        # 操作分布
        buy_signals = sum(1 for r in results if r.final_action.lower() in ['buy', 'long', '买入', '做多'])
        sell_signals = sum(1 for r in results if r.final_action.lower() in ['sell', 'short', '卖出', '做空'])
        hold_signals = sum(1 for r in results if r.final_action.lower() == 'hold')
        
        # 平均评分
        avg_scores = {
            'historical': sum(r.historical_reliability for r in results) / total,
            'quantitative': sum(r.quantitative_score for r in results) / total,
            'filter': sum(r.filter_confidence for r in results) / total,
            'market': sum(r.market_adaptation_factor for r in results) / total,
            'cross_validation': sum(r.cross_validation_score for r in results) / total,
            'final_confidence': sum(r.final_confidence for r in results) / total
        }
        
        # 常见风险警告
        all_warnings = []
        for result in results:
            all_warnings.extend(result.risk_warnings)
        
        warning_counts = {}
        for warning in all_warnings:
            warning_counts[warning] = warning_counts.get(warning, 0) + 1
        
        return {
            "总体统计": {
                "总信号数": total,
                "通过验证": validated,
                "验证通过率": f"{validated/total:.1%}" if total > 0 else "0%"
            },
            "置信度分布": {
                "高置信度(≥0.7)": high_confidence,
                "中置信度(0.5-0.7)": medium_confidence,
                "低置信度(<0.5)": low_confidence
            },
            "操作分布": {
                "买入信号": buy_signals,
                "卖出信号": sell_signals,
                "持有建议": hold_signals
            },
            "平均评分": {k: f"{v:.2f}" for k, v in avg_scores.items()},
            "主要风险警告": sorted(warning_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        }
    
    def export_validation_results(self, results: List[EnhancedValidationResult], 
                                 filename: str = None) -> str:
        """导出验证结果"""
        if filename is None:
            filename = f"validation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            "export_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_signals": len(results),
            "validated_signals": sum(1 for r in results if r.is_validated),
            "results": [asdict(result) for result in results],
            "summary": self.get_validation_summary(results)
        }
        
        import json
        from pathlib import Path
        
        export_path = Path(self.workspace_dir) / "validation" / filename
        export_path.parent.mkdir(exist_ok=True)
        
        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"验证结果已导出到: {export_path}")
        return str(export_path)


# 使用示例
if __name__ == "__main__":
    async def main():
        # 创建增强验证器
        validator = EnhancedValidator("agents_workspace")
        
        # 测试信号
        test_signals = [
            {
                'signal_id': 'test_1',
                'agent_name': 'agent_0',
                'symbol_code': '000001',
                'symbol_name': '平安银行',
                'action': 'buy',
                'probability': '75%',
                'evidence_list': [
                    {'description': '银行板块获政策支持', 'from_source': 'official'}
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
                    {'description': '房地产调控政策收紧', 'from_source': 'sina'}
                ]
            }
        ]
        
        # 执行验证
        results = await validator.validate_signals(test_signals)
        
        # 显示结果
        print("=== 增强验证结果 ===")
        for result in results:
            print(f"\n股票: {result.symbol_name} ({result.symbol_code})")
            print(f"原始操作: {result.original_action} ({result.original_probability:.1f}%)")
            print(f"最终操作: {result.final_action} ({result.final_probability:.1f}%)")
            print(f"最终置信度: {result.final_confidence:.2f}")
            print(f"验证通过: {'是' if result.is_validated else '否'}")
            
            print("各项评分:")
            print(f"  历史可靠性: {result.historical_reliability:.2f}")
            print(f"  量化评分: {result.quantitative_score:.2f}")
            print(f"  过滤置信度: {result.filter_confidence:.2f}")
            print(f"  市场适配: {result.market_adaptation_factor:.2f}")
            print(f"  交叉验证: {result.cross_validation_score:.2f}")
            
            if result.risk_warnings:
                print("风险警告:")
                for warning in result.risk_warnings:
                    print(f"  ⚠️ {warning}")
            
            if result.improvement_suggestions:
                print("改进建议:")
                for suggestion in result.improvement_suggestions:
                    print(f"  💡 {suggestion}")
        
        # 显示摘要
        summary = validator.get_validation_summary(results)
        print(f"\n=== 验证摘要 ===")
        for category, data in summary.items():
            print(f"{category}:")
            if isinstance(data, dict):
                for key, value in data.items():
                    print(f"  {key}: {value}")
            print()
        
        # 导出结果
        export_file = validator.export_validation_results(results)
        print(f"结果已导出到: {export_file}")
    
    asyncio.run(main())