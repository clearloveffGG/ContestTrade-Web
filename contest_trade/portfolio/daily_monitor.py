"""
每日持仓监控模块
监控用户选择的持仓股票，生成每日分析报告和卖出建议
"""
import json
from pathlib import Path
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .portfolio_manager import PortfolioManager, Position
from ..tools.price_info_akshare import price_info
from ..tools.stock_summary_akshare import stock_summary
from ..models.llm_model import GLOBAL_LLM
import asyncio
import pandas as pd
import re
import json


@dataclass
class PositionAnalysis:
    """持仓分析结果"""
    position_id: str
    symbol: str
    symbol_name: str
    
    # 价格信息
    current_price: float
    buy_price: float
    price_change: float
    price_change_pct: float
    
    # 盈亏信息
    unrealized_pnl: float
    return_rate: float
    
    # 分析评分 (-10 到 +10)
    technical_score: float
    fundamental_score: float
    news_sentiment_score: float
    overall_score: float
    
    # 详细分析
    analysis_summary: str
    risk_factors: List[str]
    positive_factors: List[str]
    
    # 数据来源
    price_data: Dict
    news_data: Dict
    analysis_date: str
    
    @property
    def is_profitable(self) -> bool:
        return self.return_rate > 0
    
    @property
    def risk_level(self) -> str:
        if self.overall_score <= -7:
            return "高风险"
        elif self.overall_score <= -3:
            return "中风险"
        elif self.overall_score <= 3:
            return "低风险"
        else:
            return "良好"


@dataclass
class SellSignal:
    """卖出信号"""
    position_id: str
    symbol: str
    symbol_name: str
    signal_type: str  # "stop_loss", "take_profit", "risk_control", "opportunity_cost"
    urgency: str      # "immediate", "urgent", "normal", "watch"
    confidence: float # 0-100
    
    reasons: List[str]
    target_action: str  # "sell_all", "sell_partial", "reduce_position"
    suggested_portion: float  # 0.0-1.0
    
    current_price: float
    target_price: Optional[float]
    stop_loss_price: Optional[float]
    
    generated_at: str


class DailyMonitor:
    """每日持仓监控器"""
    
    def __init__(self, workspace_dir: str):
        self.workspace_dir = Path(workspace_dir)
        self.portfolio_manager = PortfolioManager(str(workspace_dir))
        
        # 创建分析结果目录
        self.analysis_dir = self.workspace_dir / "daily_analysis"
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        
        # 配置参数
        self.stop_loss_threshold = -0.15    # -15% 止损
        self.take_profit_threshold = 0.20   # +20% 止盈
        self.trailing_stop_pct = 0.05       # 5% 移动止损
    
    def run_daily_analysis(self) -> Tuple[List[PositionAnalysis], List[SellSignal]]:
        """
        运行每日分析
        
        Returns:
            Tuple[List[PositionAnalysis], List[SellSignal]]: 分析结果和卖出信号
        """
        print(f"\n🔍 开始每日持仓分析 - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("=" * 60)
        
        # 获取活跃持仓
        active_positions = self.portfolio_manager.get_active_positions()
        
        if not active_positions:
            print("❌ 没有活跃持仓需要分析")
            return [], []
        
        print(f"📊 发现 {len(active_positions)} 只持仓股票，开始分析...")
        
        # 分析每个持仓
        analyses = []
        all_sell_signals = []
        
        for position in active_positions:
            print(f"\n📈 分析 {position.symbol_name} ({position.symbol})...")
            
            try:
                # 执行分析
                analysis = self._analyze_position(position)
                analyses.append(analysis)
                
                # 生成卖出信号
                sell_signals = self._generate_sell_signals(analysis)
                all_sell_signals.extend(sell_signals)
                
                # 显示分析结果
                self._display_analysis_summary(analysis, sell_signals)
                
            except Exception as e:
                print(f"❌ 分析 {position.symbol} 时出错: {e}")
                continue
        
        # 保存分析结果
        self._save_daily_analysis(analyses, all_sell_signals)
        
        # 显示总体摘要
        self._display_portfolio_summary(analyses, all_sell_signals)
        
        return analyses, all_sell_signals
    
    def _analyze_position(self, position: Position) -> PositionAnalysis:
        """分析单个持仓"""
        
        # 1. 获取当前价格
        try:
            print(f"   📈 获取 {position.symbol} 价格数据...")
            price_result = asyncio.run(price_info.ainvoke({
                "market": "CN-Stock",
                "symbol": position.symbol,
                "trigger_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }))
            
            current_price = position.buy_price  # 默认使用买入价
            price_data = {}
            
            if isinstance(price_result, dict) and "result" in price_result:
                # 解析markdown格式的价格数据，提取最新收盘价
                markdown_data = price_result["result"]
                price_data = {"source": "akshare", "raw_data": markdown_data}
                
                # 尝试从markdown数据中提取最新收盘价
                try:
                    # 查找表格中的最后一行数据，通常包含最新价格
                    lines = markdown_data.split('\n')
                    data_lines = [line for line in lines if '|' in line and not line.startswith('|---')]
                    if len(data_lines) > 2:  # 跳过表头
                        last_data_line = data_lines[-1]
                        # 解析最后一行的收盘价（通常是第4列）
                        columns = [col.strip() for col in last_data_line.split('|') if col.strip()]
                        if len(columns) >= 4:
                            try:
                                current_price = float(columns[3])  # 收盘价通常在第4列
                                print(f"   ✅ 解析到最新价格: ¥{current_price:.2f}")
                            except (ValueError, IndexError):
                                print(f"   ⚠️ 价格解析失败，使用买入价")
                except Exception as parse_error:
                    print(f"   ⚠️ 价格数据解析错误: {parse_error}")
                    
            elif isinstance(price_result, dict) and "error" in price_result:
                print(f"   ❌ 价格数据获取错误: {price_result['error']}")
            else:
                print(f"   ⚠️ 未知的价格数据格式")
                
        except Exception as e:
            print(f"   ❌ 获取价格失败，使用买入价: {e}")
            current_price = position.buy_price
            price_data = {}
        
        # 计算价格变化
        price_change = current_price - position.buy_price
        price_change_pct = (price_change / position.buy_price) * 100
        
        # 计算盈亏
        unrealized_pnl = price_change * position.quantity
        return_rate = price_change_pct
        
        # 2. 获取股票技术分析和新闻数据
        try:
            print(f"   📊 获取 {position.symbol} 技术分析...")
            news_result = asyncio.run(stock_summary.ainvoke({
                "market": "CN-Stock",
                "symbol": position.symbol,
                "trigger_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }))
            
            if isinstance(news_result, str):
                news_data = {
                    "source": "akshare_technical_analysis",
                    "analysis": news_result,
                    "status": "success"
                }
                print(f"   ✅ 技术分析获取成功")
            else:
                news_data = {
                    "source": "akshare_technical_analysis", 
                    "analysis": "技术分析数据格式异常",
                    "status": "error"
                }
                print(f"   ⚠️ 技术分析数据格式异常")
                
        except Exception as e:
            print(f"   ❌ 技术分析获取失败: {e}")
            news_data = {
                "source": "akshare_technical_analysis",
                "analysis": f"技术分析获取失败: {e}",
                "status": "failed"
            }
        
        # 3. 智能分析评分
        technical_score, fundamental_score, news_sentiment_score, analysis_summary, risk_factors, positive_factors = self._perform_intelligent_analysis(
            position, current_price, price_data, news_data
        )
        
        # 计算综合评分
        overall_score = (technical_score + fundamental_score + news_sentiment_score) / 3
        
        return PositionAnalysis(
            position_id=position.position_id,
            symbol=position.symbol,
            symbol_name=position.symbol_name,
            current_price=current_price,
            buy_price=position.buy_price,
            price_change=price_change,
            price_change_pct=price_change_pct,
            unrealized_pnl=unrealized_pnl,
            return_rate=return_rate,
            technical_score=technical_score,
            fundamental_score=fundamental_score,
            news_sentiment_score=news_sentiment_score,
            overall_score=overall_score,
            analysis_summary=analysis_summary,
            risk_factors=risk_factors,
            positive_factors=positive_factors,
            price_data=price_data,
            news_data=news_data,
            analysis_date=date.today().isoformat()
        )
    
    def _perform_intelligent_analysis(self, position: Position, current_price: float, 
                                    price_data: Dict, news_data: Dict) -> Tuple[float, float, float, str, List[str], List[str]]:
        """使用LLM进行智能分析"""
        
        # 构建分析提示
        analysis_prompt = f"""
请分析股票 {position.symbol_name} ({position.symbol}) 的当前投资状况：

## 基本信息
- 买入日期: {position.buy_date}
- 买入价格: ¥{position.buy_price:.2f}
- 当前价格: ¥{current_price:.2f}
- 持仓数量: {position.quantity} 股
- 当前盈亏: {((current_price - position.buy_price) / position.buy_price * 100):+.2f}%

## 原始买入理由
{position.buy_reason}

## 最新市场数据

### 价格数据
{self._format_price_data_for_analysis(price_data)}

### 技术分析报告
{self._format_news_data_for_analysis(news_data)}

## 分析要求
请从以下三个维度给出评分（-10到+10分）：

1. **技术面评分** (-10到+10)：
   - 价格趋势、技术指标
   - 成交量变化
   - 支撑阻力位

2. **基本面评分** (-10到+10)：
   - 公司基本面是否发生变化
   - 行业环境变化
   - 财务状况

3. **消息面评分** (-10到+10)：
   - 最新新闻影响
   - 市场情绪
   - 政策影响

请输出以下JSON格式：
{{
    "technical_score": -5.5,
    "fundamental_score": 2.0,
    "news_sentiment_score": -1.0,
    "analysis_summary": "技术面偏弱，基本面稳定，消息面偏负面...",
    "risk_factors": ["风险因素1", "风险因素2"],
    "positive_factors": ["积极因素1", "积极因素2"]
}}
"""
        
        try:
            # 调用LLM分析
            response = GLOBAL_LLM.invoke(analysis_prompt)
            result_text = response.content if hasattr(response, 'content') else str(response)
            
            # 解析JSON结果
            import re
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return (
                    float(result.get('technical_score', 0)),
                    float(result.get('fundamental_score', 0)),
                    float(result.get('news_sentiment_score', 0)),
                    result.get('analysis_summary', ''),
                    result.get('risk_factors', []),
                    result.get('positive_factors', [])
                )
        except Exception as e:
            print(f"⚠️ LLM分析失败: {e}")
        
        # 回退到简单分析
        return self._simple_analysis(position, current_price)
    
    def _simple_analysis(self, position: Position, current_price: float) -> Tuple[float, float, float, str, List[str], List[str]]:
        """简单分析（回退方案）"""
        return_rate = (current_price - position.buy_price) / position.buy_price
        
        # 基于收益率的简单评分
        if return_rate > 0.10:
            technical_score = 5.0
        elif return_rate > 0.05:
            technical_score = 2.0
        elif return_rate > -0.05:
            technical_score = 0.0
        elif return_rate > -0.10:
            technical_score = -3.0
        else:
            technical_score = -6.0
        
        fundamental_score = 0.0  # 无法获取基本面信息
        news_sentiment_score = 0.0  # 无法获取新闻信息
        
        analysis_summary = f"当前收益率 {return_rate*100:+.2f}%，持续观察中"
        risk_factors = ["缺乏详细分析数据"] if return_rate < -0.05 else []
        positive_factors = ["持仓盈利中"] if return_rate > 0.05 else []
        
        return technical_score, fundamental_score, news_sentiment_score, analysis_summary, risk_factors, positive_factors
    
    def _format_price_data_for_analysis(self, price_data: Dict) -> str:
        """格式化价格数据用于LLM分析"""
        if not price_data:
            return "价格数据不可用"
        
        if "raw_data" in price_data:
            # 提取markdown表格的关键信息
            raw_data = price_data["raw_data"]
            lines = raw_data.split('\n')
            
            # 找到数据行（包含 | 但不是分隔符行）
            data_lines = [line for line in lines if '|' in line and not line.startswith('|---')]
            
            if len(data_lines) >= 2:
                # 获取最近几天的数据
                recent_data = data_lines[-5:] if len(data_lines) > 5 else data_lines[1:]
                formatted_data = "最近交易日价格数据：\n"
                for line in recent_data:
                    formatted_data += line + "\n"
                return formatted_data
        
        return f"价格数据来源：{price_data.get('source', '未知')}"
    
    def _format_news_data_for_analysis(self, news_data: Dict) -> str:
        """格式化新闻数据用于LLM分析"""
        if not news_data:
            return "技术分析数据不可用"
        
        if news_data.get("status") == "success" and "analysis" in news_data:
            # 截取分析报告的关键部分（避免过长）
            analysis = news_data["analysis"]
            if len(analysis) > 1000:
                analysis = analysis[:1000] + "...(报告已截断)"
            return analysis
        
        return f"技术分析状态：{news_data.get('status', '未知')}"
    
    def _generate_sell_signals(self, analysis: PositionAnalysis) -> List[SellSignal]:
        """基于分析结果生成卖出信号"""
        signals = []
        
        # 1. 止损信号
        if analysis.return_rate <= self.stop_loss_threshold * 100:
            signals.append(SellSignal(
                position_id=analysis.position_id,
                symbol=analysis.symbol,
                symbol_name=analysis.symbol_name,
                signal_type="stop_loss",
                urgency="immediate" if analysis.return_rate <= -20 else "urgent",
                confidence=90.0,
                reasons=[f"亏损已达 {analysis.return_rate:.1f}%，触发止损"],
                target_action="sell_all",
                suggested_portion=1.0,
                current_price=analysis.current_price,
                target_price=None,
                stop_loss_price=analysis.buy_price * (1 + self.stop_loss_threshold),
                generated_at=datetime.now().isoformat()
            ))
        
        # 2. 止盈信号
        elif analysis.return_rate >= self.take_profit_threshold * 100:
            signals.append(SellSignal(
                position_id=analysis.position_id,
                symbol=analysis.symbol,
                symbol_name=analysis.symbol_name,
                signal_type="take_profit",
                urgency="normal",
                confidence=80.0,
                reasons=[f"盈利已达 {analysis.return_rate:.1f}%，建议止盈"],
                target_action="sell_partial",
                suggested_portion=0.5,  # 先卖一半
                current_price=analysis.current_price,
                target_price=analysis.current_price * 1.05,  # 预期再涨5%
                stop_loss_price=None,
                generated_at=datetime.now().isoformat()
            ))
        
        # 3. 风险控制信号
        if analysis.overall_score <= -6:
            signals.append(SellSignal(
                position_id=analysis.position_id,
                symbol=analysis.symbol,
                symbol_name=analysis.symbol_name,
                signal_type="risk_control",
                urgency="urgent" if analysis.overall_score <= -8 else "normal",
                confidence=75.0,
                reasons=[f"综合评分过低 ({analysis.overall_score:.1f}分)"] + analysis.risk_factors[:2],
                target_action="sell_partial",
                suggested_portion=0.6,
                current_price=analysis.current_price,
                target_price=None,
                stop_loss_price=None,
                generated_at=datetime.now().isoformat()
            ))
        
        # 4. 观察信号（不是卖出，而是提醒关注）
        elif -6 < analysis.overall_score <= -3:
            signals.append(SellSignal(
                position_id=analysis.position_id,
                symbol=analysis.symbol,
                symbol_name=analysis.symbol_name,
                signal_type="watch",
                urgency="watch",
                confidence=60.0,
                reasons=[f"综合评分偏低 ({analysis.overall_score:.1f}分)，需密切关注"],
                target_action="watch",
                suggested_portion=0.0,
                current_price=analysis.current_price,
                target_price=None,
                stop_loss_price=None,
                generated_at=datetime.now().isoformat()
            ))
        
        return signals
    
    def _display_analysis_summary(self, analysis: PositionAnalysis, sell_signals: List[SellSignal]):
        """显示分析摘要"""
        print(f"   当前价格: ¥{analysis.current_price:.2f} ({analysis.price_change_pct:+.2f}%)")
        print(f"   未实现盈亏: ¥{analysis.unrealized_pnl:+.2f} ({analysis.return_rate:+.2f}%)")
        print(f"   综合评分: {analysis.overall_score:.1f}/10 ({analysis.risk_level})")
        
        if analysis.analysis_summary:
            print(f"   分析摘要: {analysis.analysis_summary[:50]}...")
        
        if sell_signals:
            print(f"   ⚠️  生成 {len(sell_signals)} 个信号:")
            for signal in sell_signals:
                urgency_icon = {"immediate": "🔴", "urgent": "🟡", "normal": "🟢", "watch": "👁️"}.get(signal.urgency, "❓")
                print(f"      {urgency_icon} {signal.signal_type}: {signal.reasons[0]}")
        else:
            print(f"   ✅ 暂无卖出信号")
    
    def _display_portfolio_summary(self, analyses: List[PositionAnalysis], sell_signals: List[SellSignal]):
        """显示投资组合总体摘要"""
        print(f"\n📊 投资组合分析摘要")
        print("=" * 60)
        
        total_positions = len(analyses)
        profitable_positions = len([a for a in analyses if a.is_profitable])
        total_unrealized_pnl = sum(a.unrealized_pnl for a in analyses)
        avg_return_rate = sum(a.return_rate for a in analyses) / total_positions if total_positions > 0 else 0
        
        print(f"总持仓数量: {total_positions}")
        print(f"盈利持仓: {profitable_positions}/{total_positions}")
        print(f"总未实现盈亏: ¥{total_unrealized_pnl:+,.2f}")
        print(f"平均收益率: {avg_return_rate:+.2f}%")
        
        # 信号统计
        urgent_signals = [s for s in sell_signals if s.urgency in ["immediate", "urgent"]]
        if urgent_signals:
            print(f"\n🚨 紧急信号 ({len(urgent_signals)} 个):")
            for signal in urgent_signals:
                print(f"   - {signal.symbol_name}: {signal.signal_type} ({signal.urgency})")
        
        normal_signals = [s for s in sell_signals if s.urgency == "normal"]
        if normal_signals:
            print(f"\n⚠️  一般信号 ({len(normal_signals)} 个):")
            for signal in normal_signals:
                print(f"   - {signal.symbol_name}: {signal.signal_type}")
        
        watch_signals = [s for s in sell_signals if s.urgency == "watch"]
        if watch_signals:
            print(f"\n👁️  观察信号 ({len(watch_signals)} 个):")
            for signal in watch_signals:
                print(f"   - {signal.symbol_name}: 需密切关注")
    
    def _save_daily_analysis(self, analyses: List[PositionAnalysis], sell_signals: List[SellSignal]):
        """保存每日分析结果"""
        today = date.today().isoformat()
        
        # 保存分析结果
        analysis_file = self.analysis_dir / f"analysis_{today}.json"
        analysis_data = {
            "date": today,
            "total_positions": len(analyses),
            "analyses": [self._analysis_to_dict(a) for a in analyses],
            "sell_signals": [self._signal_to_dict(s) for s in sell_signals],
            "summary": {
                "total_unrealized_pnl": sum(a.unrealized_pnl for a in analyses),
                "avg_return_rate": sum(a.return_rate for a in analyses) / len(analyses) if analyses else 0,
                "urgent_signals_count": len([s for s in sell_signals if s.urgency in ["immediate", "urgent"]])
            }
        }
        
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 分析结果已保存: {analysis_file.name}")
    
    def _analysis_to_dict(self, analysis: PositionAnalysis) -> Dict:
        """分析结果转字典"""
        return {
            "position_id": analysis.position_id,
            "symbol": analysis.symbol,
            "symbol_name": analysis.symbol_name,
            "current_price": analysis.current_price,
            "buy_price": analysis.buy_price,
            "return_rate": analysis.return_rate,
            "unrealized_pnl": analysis.unrealized_pnl,
            "technical_score": analysis.technical_score,
            "fundamental_score": analysis.fundamental_score,
            "news_sentiment_score": analysis.news_sentiment_score,
            "overall_score": analysis.overall_score,
            "analysis_summary": analysis.analysis_summary,
            "risk_factors": analysis.risk_factors,
            "positive_factors": analysis.positive_factors,
            "analysis_date": analysis.analysis_date
        }
    
    def _signal_to_dict(self, signal: SellSignal) -> Dict:
        """信号转字典"""
        return {
            "position_id": signal.position_id,
            "symbol": signal.symbol,
            "symbol_name": signal.symbol_name,
            "signal_type": signal.signal_type,
            "urgency": signal.urgency,
            "confidence": signal.confidence,
            "reasons": signal.reasons,
            "target_action": signal.target_action,
            "suggested_portion": signal.suggested_portion,
            "current_price": signal.current_price,
            "target_price": signal.target_price,
            "stop_loss_price": signal.stop_loss_price,
            "generated_at": signal.generated_at
        }
    
    def get_historical_analysis(self, days: int = 7) -> List[Dict]:
        """获取历史分析记录"""
        historical_data = []
        
        for analysis_file in sorted(self.analysis_dir.glob("analysis_*.json"), reverse=True):
            if len(historical_data) >= days:
                break
                
            try:
                with open(analysis_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    historical_data.append(data)
            except Exception as e:
                print(f"⚠️ 读取历史数据失败 {analysis_file}: {e}")
        
        return historical_data


if __name__ == "__main__":
    # 测试代码
    monitor = DailyMonitor("./test_workspace")
    
    # 运行每日分析
    analyses, signals = monitor.run_daily_analysis()
    
    print(f"\n测试完成: {len(analyses)} 个分析结果, {len(signals)} 个信号")