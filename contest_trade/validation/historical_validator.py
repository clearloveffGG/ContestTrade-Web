"""
历史验证器 - 跟踪建议准确性并提供反馈学习
"""

import json
import asyncio
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, asdict
import pandas as pd
from loguru import logger

# from utils.akshare_utils import get_stock_price_data  # 暂时禁用
from utils.date_utils import get_trading_days


@dataclass
class SignalValidation:
    """单个信号验证结果"""
    signal_id: str
    agent_name: str
    symbol_code: str
    symbol_name: str
    action: str
    prediction_time: str
    probability: str
    
    # 验证结果
    validation_date: str
    days_tracked: int
    actual_return_1d: Optional[float] = None
    actual_return_3d: Optional[float] = None
    actual_return_5d: Optional[float] = None
    actual_return_10d: Optional[float] = None
    
    # 准确性评分
    accuracy_1d: Optional[float] = None
    accuracy_3d: Optional[float] = None
    accuracy_5d: Optional[float] = None
    accuracy_10d: Optional[float] = None
    
    # 市场环境
    market_return_1d: Optional[float] = None
    market_return_3d: Optional[float] = None
    market_return_5d: Optional[float] = None
    market_return_10d: Optional[float] = None
    
    # 相对表现
    relative_performance_1d: Optional[float] = None
    relative_performance_3d: Optional[float] = None
    relative_performance_5d: Optional[float] = None
    relative_performance_10d: Optional[float] = None


@dataclass
class AgentPerformance:
    """Agent表现统计"""
    agent_name: str
    total_signals: int
    successful_signals_1d: int
    successful_signals_3d: int
    successful_signals_5d: int
    successful_signals_10d: int
    
    accuracy_rate_1d: float
    accuracy_rate_3d: float
    accuracy_rate_5d: float
    accuracy_rate_10d: float
    
    avg_return_1d: float
    avg_return_3d: float
    avg_return_5d: float
    avg_return_10d: float
    
    avg_relative_performance_1d: float
    avg_relative_performance_3d: float
    avg_relative_performance_5d: float
    avg_relative_performance_10d: float


class HistoricalValidator:
    """历史验证器"""
    
    def __init__(self, workspace_dir: str):
        self.workspace_dir = Path(workspace_dir)
        self.validation_dir = self.workspace_dir / "validation"
        self.validation_dir.mkdir(exist_ok=True)
        
        self.signals_file = self.validation_dir / "historical_signals.json"
        self.performance_file = self.validation_dir / "agent_performance.json"
        
    def extract_signals_from_reports(self, trigger_time: str) -> List[Dict]:
        """从报告中提取信号"""
        signals = []
        reports_dir = self.workspace_dir / "reports"
        
        if not reports_dir.exists():
            return signals
            
        # 转换时间格式
        timestamp = trigger_time.replace(' ', '_').replace(':', '-')
        
        for agent_dir in reports_dir.iterdir():
            if agent_dir.is_dir():
                report_file = agent_dir / f"{timestamp}.json"
                if report_file.exists():
                    try:
                        with open(report_file, 'r', encoding='utf-8') as f:
                            report_data = json.load(f)
                            
                        final_result = report_data.get('final_result', '')
                        agent_name = agent_dir.name
                        
                        # 解析多个信号
                        parsed_signals = self._parse_signals_from_result(
                            final_result, agent_name, trigger_time
                        )
                        signals.extend(parsed_signals)
                        
                    except Exception as e:
                        logger.error(f"Error parsing report {report_file}: {e}")
                        
        return signals
    
    def _parse_signals_from_result(self, final_result: str, agent_name: str, trigger_time: str) -> List[Dict]:
        """从结果中解析信号"""
        import re
        signals = []
        
        try:
            # 查找所有signal块
            signal_blocks = re.findall(r'<signal>(.*?)</signal>', final_result, flags=re.DOTALL)
            
            for i, signal_block in enumerate(signal_blocks):
                try:
                    # 提取信号信息
                    has_opportunity = re.search(r"<has_opportunity>(.*?)</has_opportunity>", signal_block, flags=re.DOTALL)
                    action = re.search(r"<action>(.*?)</action>", signal_block, flags=re.DOTALL)
                    symbol_code = re.search(r"<symbol_code>(.*?)</symbol_code>", signal_block, flags=re.DOTALL)
                    symbol_name = re.search(r"<symbol_name>(.*?)</symbol_name>", signal_block, flags=re.DOTALL)
                    probability = re.search(r"<probability>(.*?)</probability>", signal_block, flags=re.DOTALL)
                    
                    if has_opportunity and has_opportunity.group(1).strip().lower() == 'yes':
                        signal = {
                            'signal_id': f"{agent_name}_{trigger_time}_{i}",
                            'agent_name': agent_name,
                            'symbol_code': symbol_code.group(1).strip() if symbol_code else '',
                            'symbol_name': symbol_name.group(1).strip() if symbol_name else '',
                            'action': action.group(1).strip() if action else '',
                            'prediction_time': trigger_time,
                            'probability': probability.group(1).strip() if probability else '',
                        }
                        signals.append(signal)
                        
                except Exception as e:
                    logger.error(f"Error parsing individual signal: {e}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error parsing signals from result: {e}")
            
        return signals
    
    async def validate_historical_signals(self, days_back: int = 30) -> None:
        """验证历史信号"""
        logger.info(f"开始验证过去{days_back}天的信号")
        
        # 加载已有验证数据
        existing_validations = self._load_existing_validations()
        
        # 获取需要验证的时间范围
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        # 遍历所有报告目录
        reports_dir = self.workspace_dir / "reports"
        if not reports_dir.exists():
            logger.warning("Reports directory not found")
            return
            
        new_validations = []
        
        for agent_dir in reports_dir.iterdir():
            if agent_dir.is_dir():
                for report_file in agent_dir.glob("*.json"):
                    try:
                        # 解析时间戳
                        timestamp_str = report_file.stem
                        timestamp_str = timestamp_str.replace('_', ' ').replace('-', ':')
                        prediction_time = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
                        
                        if start_date <= prediction_time <= end_date:
                            # 提取并验证信号
                            signals = self.extract_signals_from_reports(timestamp_str)
                            
                            for signal in signals:
                                signal_id = signal['signal_id']
                                
                                # 跳过已验证的信号
                                if signal_id in existing_validations:
                                    continue
                                
                                # 验证信号
                                validation = await self._validate_single_signal(signal)
                                if validation:
                                    new_validations.append(validation)
                                    
                    except Exception as e:
                        logger.error(f"Error processing report file {report_file}: {e}")
                        continue
        
        # 保存新的验证结果
        if new_validations:
            self._save_validations(existing_validations + new_validations)
            logger.info(f"完成{len(new_validations)}个新信号的验证")
        else:
            logger.info("没有新的信号需要验证")
    
    async def _validate_single_signal(self, signal: Dict) -> Optional[SignalValidation]:
        """验证单个信号"""
        try:
            symbol_code = signal['symbol_code']
            prediction_time = signal['prediction_time']
            action = signal['action']
            
            if not symbol_code or not prediction_time:
                return None
                
            # 获取预测日期后的交易数据
            prediction_date = datetime.strptime(prediction_time, "%Y-%m-%d %H:%M:%S")
            
            # 获取股票价格数据
            try:
                price_data = await get_stock_price_data(symbol_code, 
                                                      start_date=prediction_date.strftime("%Y%m%d"),
                                                      days=15)
                if not price_data or len(price_data) < 2:
                    return None
                    
            except Exception as e:
                logger.warning(f"Failed to get price data for {symbol_code}: {e}")
                return None
            
            # 获取基准指数数据（上证指数）
            try:
                market_data = await get_stock_price_data("000001", 
                                                       start_date=prediction_date.strftime("%Y%m%d"),
                                                       days=15)
            except Exception as e:
                logger.warning(f"Failed to get market data: {e}")
                market_data = None
            
            # 计算收益率
            base_price = price_data.iloc[0]['close']  # 预测日收盘价
            
            returns = {}
            market_returns = {}
            accuracies = {}
            relative_performances = {}
            
            for days in [1, 3, 5, 10]:
                if len(price_data) > days:
                    future_price = price_data.iloc[days]['close']
                    return_pct = (future_price - base_price) / base_price
                    returns[f'{days}d'] = return_pct
                    
                    # 计算市场收益率
                    if market_data is not None and len(market_data) > days:
                        market_base = market_data.iloc[0]['close']
                        market_future = market_data.iloc[days]['close']
                        market_return = (market_future - market_base) / market_base
                        market_returns[f'{days}d'] = market_return
                        
                        # 计算相对表现
                        relative_performances[f'{days}d'] = return_pct - market_return
                    
                    # 计算准确性（基于action方向）
                    if action.lower() in ['buy', 'long', '买入', '做多']:
                        accuracies[f'{days}d'] = 1.0 if return_pct > 0 else 0.0
                    elif action.lower() in ['sell', 'short', '卖出', '做空']:
                        accuracies[f'{days}d'] = 1.0 if return_pct < 0 else 0.0
                    else:
                        accuracies[f'{days}d'] = None
            
            # 创建验证结果
            validation = SignalValidation(
                signal_id=signal['signal_id'],
                agent_name=signal['agent_name'],
                symbol_code=symbol_code,
                symbol_name=signal['symbol_name'],
                action=action,
                prediction_time=prediction_time,
                probability=signal['probability'],
                
                validation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                days_tracked=min(10, len(price_data) - 1),
                
                actual_return_1d=returns.get('1d'),
                actual_return_3d=returns.get('3d'),
                actual_return_5d=returns.get('5d'),
                actual_return_10d=returns.get('10d'),
                
                accuracy_1d=accuracies.get('1d'),
                accuracy_3d=accuracies.get('3d'),
                accuracy_5d=accuracies.get('5d'),
                accuracy_10d=accuracies.get('10d'),
                
                market_return_1d=market_returns.get('1d'),
                market_return_3d=market_returns.get('3d'),
                market_return_5d=market_returns.get('5d'),
                market_return_10d=market_returns.get('10d'),
                
                relative_performance_1d=relative_performances.get('1d'),
                relative_performance_3d=relative_performances.get('3d'),
                relative_performance_5d=relative_performances.get('5d'),
                relative_performance_10d=relative_performances.get('10d'),
            )
            
            return validation
            
        except Exception as e:
            logger.error(f"Error validating signal {signal.get('signal_id', 'unknown')}: {e}")
            return None
    
    def _load_existing_validations(self) -> List[SignalValidation]:
        """加载已有验证数据"""
        if not self.signals_file.exists():
            return []
            
        try:
            with open(self.signals_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [SignalValidation(**item) for item in data]
        except Exception as e:
            logger.error(f"Error loading existing validations: {e}")
            return []
    
    def _save_validations(self, validations: List[SignalValidation]) -> None:
        """保存验证结果"""
        try:
            data = [asdict(validation) for validation in validations]
            with open(self.signals_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving validations: {e}")
    
    def calculate_agent_performance(self) -> Dict[str, AgentPerformance]:
        """计算各Agent的表现"""
        validations = self._load_existing_validations()
        
        if not validations:
            return {}
        
        # 按agent分组
        agent_validations = {}
        for validation in validations:
            agent_name = validation.agent_name
            if agent_name not in agent_validations:
                agent_validations[agent_name] = []
            agent_validations[agent_name].append(validation)
        
        # 计算每个agent的表现
        agent_performances = {}
        for agent_name, agent_vals in agent_validations.items():
            performance = self._calculate_single_agent_performance(agent_name, agent_vals)
            agent_performances[agent_name] = performance
        
        # 保存表现数据
        self._save_agent_performance(agent_performances)
        
        return agent_performances
    
    def _calculate_single_agent_performance(self, agent_name: str, validations: List[SignalValidation]) -> AgentPerformance:
        """计算单个Agent的表现"""
        total_signals = len(validations)
        
        # 统计成功信号数量
        successful_counts = {'1d': 0, '3d': 0, '5d': 0, '10d': 0}
        total_returns = {'1d': [], '3d': [], '5d': [], '10d': []}
        relative_performances = {'1d': [], '3d': [], '5d': [], '10d': []}
        
        for validation in validations:
            for days in ['1d', '3d', '5d', '10d']:
                accuracy = getattr(validation, f'accuracy_{days}')
                return_val = getattr(validation, f'actual_return_{days}')
                relative_perf = getattr(validation, f'relative_performance_{days}')
                
                if accuracy is not None and accuracy == 1.0:
                    successful_counts[days] += 1
                
                if return_val is not None:
                    total_returns[days].append(return_val)
                
                if relative_perf is not None:
                    relative_performances[days].append(relative_perf)
        
        # 计算准确率和平均收益
        accuracy_rates = {}
        avg_returns = {}
        avg_relative_perf = {}
        
        for days in ['1d', '3d', '5d', '10d']:
            accuracy_rates[days] = successful_counts[days] / total_signals if total_signals > 0 else 0.0
            avg_returns[days] = sum(total_returns[days]) / len(total_returns[days]) if total_returns[days] else 0.0
            avg_relative_perf[days] = sum(relative_performances[days]) / len(relative_performances[days]) if relative_performances[days] else 0.0
        
        return AgentPerformance(
            agent_name=agent_name,
            total_signals=total_signals,
            successful_signals_1d=successful_counts['1d'],
            successful_signals_3d=successful_counts['3d'],
            successful_signals_5d=successful_counts['5d'],
            successful_signals_10d=successful_counts['10d'],
            
            accuracy_rate_1d=accuracy_rates['1d'],
            accuracy_rate_3d=accuracy_rates['3d'],
            accuracy_rate_5d=accuracy_rates['5d'],
            accuracy_rate_10d=accuracy_rates['10d'],
            
            avg_return_1d=avg_returns['1d'],
            avg_return_3d=avg_returns['3d'],
            avg_return_5d=avg_returns['5d'],
            avg_return_10d=avg_returns['10d'],
            
            avg_relative_performance_1d=avg_relative_perf['1d'],
            avg_relative_performance_3d=avg_relative_perf['3d'],
            avg_relative_performance_5d=avg_relative_perf['5d'],
            avg_relative_performance_10d=avg_relative_perf['10d'],
        )
    
    def _save_agent_performance(self, performances: Dict[str, AgentPerformance]) -> None:
        """保存Agent表现数据"""
        try:
            data = {name: asdict(perf) for name, perf in performances.items()}
            with open(self.performance_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving agent performance: {e}")
    
    def get_agent_reliability_score(self, agent_name: str) -> float:
        """获取Agent的可靠性评分 (0-1)"""
        performances = self.calculate_agent_performance()
        
        if agent_name not in performances:
            return 0.5  # 默认中等可靠性
        
        perf = performances[agent_name]
        
        # 综合考虑准确率和相对表现，重点关注5日表现
        accuracy_score = perf.accuracy_rate_5d
        relative_score = min(1.0, max(0.0, perf.avg_relative_performance_5d + 0.5))  # 转换为0-1范围
        
        # 加权平均
        reliability_score = 0.7 * accuracy_score + 0.3 * relative_score
        
        return max(0.1, min(1.0, reliability_score))  # 确保在0.1-1.0范围内
    
    def get_performance_summary(self) -> Dict:
        """获取表现摘要"""
        performances = self.calculate_agent_performance()
        
        if not performances:
            return {"total_agents": 0, "message": "暂无历史验证数据"}
        
        # 计算总体统计
        total_agents = len(performances)
        total_signals = sum(perf.total_signals for perf in performances.values())
        
        overall_accuracy_5d = sum(perf.accuracy_rate_5d * perf.total_signals for perf in performances.values()) / total_signals if total_signals > 0 else 0
        overall_return_5d = sum(perf.avg_return_5d * perf.total_signals for perf in performances.values()) / total_signals if total_signals > 0 else 0
        
        # 找出最佳Agent
        best_agent = max(performances.values(), key=lambda p: p.accuracy_rate_5d) if performances else None
        
        return {
            "total_agents": total_agents,
            "total_signals": total_signals,
            "overall_accuracy_5d": overall_accuracy_5d,
            "overall_return_5d": overall_return_5d,
            "best_agent": best_agent.agent_name if best_agent else None,
            "best_agent_accuracy": best_agent.accuracy_rate_5d if best_agent else 0,
            "performances": {name: asdict(perf) for name, perf in performances.items()}
        }


# 使用示例
if __name__ == "__main__":
    async def main():
        validator = HistoricalValidator("agents_workspace")
        
        # 验证过去30天的信号
        await validator.validate_historical_signals(days_back=30)
        
        # 计算表现
        performances = validator.calculate_agent_performance()
        
        # 打印摘要
        summary = validator.get_performance_summary()
        print("=== 历史表现摘要 ===")
        print(f"总Agent数: {summary['total_agents']}")
        print(f"总信号数: {summary['total_signals']}")
        print(f"整体5日准确率: {summary['overall_accuracy_5d']:.2%}")
        print(f"整体5日平均收益: {summary['overall_return_5d']:.2%}")
        if summary['best_agent']:
            print(f"最佳Agent: {summary['best_agent']} (准确率: {summary['best_agent_accuracy']:.2%})")
    
    asyncio.run(main())