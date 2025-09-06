"""
智能投资顾问 - 整合买入分析和卖出监控的智能决策系统
"""

import asyncio
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from contest_trade.main import SimpleTradeCompany
from contest_trade.portfolio.portfolio_manager import PortfolioManager, Position
from contest_trade.portfolio.daily_monitor import DailyMonitor, PositionAnalysis, SellSignal


class SmartInvestmentAdvisor:
    """智能投资顾问"""
    
    def __init__(self, workspace_dir: str):
        self.workspace_dir = workspace_dir
        self.console = Console()
        
        self.portfolio_manager = PortfolioManager(workspace_dir)
        self.daily_monitor = DailyMonitor(workspace_dir)
        self.trade_company = SimpleTradeCompany()
        
    async def run_comprehensive_analysis(self, trigger_time: str = None) -> Dict:
        """运行综合投资分析"""
        if trigger_time is None:
            trigger_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        self.console.print("[bold blue]🎯 智能投资顾问启动[/bold blue]")
        self.console.print("=" * 60)
        
        # 1. 持仓风险评估
        portfolio_analysis = await self._analyze_existing_portfolio()
        
        # 2. 市场机会发现
        market_opportunities = await self._discover_market_opportunities(trigger_time)
        
        # 3. 智能投资建议
        recommendations = self._generate_smart_recommendations(portfolio_analysis, market_opportunities)
        
        # 4. 展示综合分析结果
        self._display_comprehensive_report(portfolio_analysis, market_opportunities, recommendations)
        
        return {
            "portfolio_analysis": portfolio_analysis,
            "market_opportunities": market_opportunities,
            "recommendations": recommendations,
            "timestamp": trigger_time
        }
    
    async def _analyze_existing_portfolio(self) -> Dict:
        """分析现有投资组合"""
        active_positions = self.portfolio_manager.get_active_positions()
        
        if not active_positions:
            return {
                "status": "empty",
                "positions_count": 0,
                "total_value": 0,
                "analyses": [],
                "sell_signals": [],
                "risk_level": "无风险"
            }
        
        self.console.print(f"[green]📊 分析现有 {len(active_positions)} 个持仓...[/green]")
        
        # 运行持仓分析
        analyses, sell_signals = self.daily_monitor.run_daily_analysis()
        
        # 计算投资组合指标
        total_cost = sum(pos.total_cost for pos in active_positions)
        total_unrealized_pnl = sum(analysis.unrealized_pnl for analysis in analyses)
        avg_return_rate = sum(analysis.return_rate for analysis in analyses) / len(analyses) if analyses else 0
        
        # 评估整体风险水平
        risk_level = self._assess_portfolio_risk(analyses, sell_signals)
        
        # 识别需要关注的持仓
        urgent_positions = [s for s in sell_signals if s.urgency in ["immediate", "urgent"]]
        watch_positions = [s for s in sell_signals if s.urgency == "watch"]
        
        return {
            "status": "active",
            "positions_count": len(active_positions),
            "total_cost": total_cost,
            "total_unrealized_pnl": total_unrealized_pnl,
            "avg_return_rate": avg_return_rate,
            "analyses": analyses,
            "sell_signals": sell_signals,
            "urgent_positions": urgent_positions,
            "watch_positions": watch_positions,
            "risk_level": risk_level
        }
    
    async def _discover_market_opportunities(self, trigger_time: str) -> Dict:
        """发现市场投资机会"""
        self.console.print("[blue]🔍 扫描市场投资机会...[/blue]")
        
        # 运行买入分析系统
        result_state = await self.trade_company.run_company(trigger_time)
        
        step_results = result_state.get('step_results', {})
        enhanced_contest = step_results.get('enhanced_contest', {})
        best_signals = enhanced_contest.get('best_signals', [])
        
        # 过滤和评级机会
        high_confidence_opportunities = [s for s in best_signals if s.get('final_confidence', 0) >= 0.75]
        medium_confidence_opportunities = [s for s in best_signals if 0.6 <= s.get('final_confidence', 0) < 0.75]
        
        return {
            "total_opportunities": len(best_signals),
            "high_confidence": high_confidence_opportunities,
            "medium_confidence": medium_confidence_opportunities,
            "all_signals": best_signals,
            "market_validation": enhanced_contest
        }
    
    def _assess_portfolio_risk(self, analyses: List[PositionAnalysis], sell_signals: List[SellSignal]) -> str:
        """评估投资组合风险水平"""
        if not analyses:
            return "无风险"
        
        # 计算风险指标
        urgent_signals_count = len([s for s in sell_signals if s.urgency in ["immediate", "urgent"]])
        avg_score = sum(analysis.overall_score for analysis in analyses) / len(analyses)
        loss_positions = len([a for a in analyses if a.return_rate < -10])
        
        # 风险评级逻辑
        if urgent_signals_count >= 2 or avg_score <= -5 or loss_positions >= 3:
            return "高风险"
        elif urgent_signals_count >= 1 or avg_score <= -2 or loss_positions >= 2:
            return "中风险"
        elif avg_score >= 3 and urgent_signals_count == 0:
            return "良好"
        else:
            return "低风险"
    
    def _generate_smart_recommendations(self, portfolio_analysis: Dict, market_opportunities: Dict) -> Dict:
        """生成智能投资建议"""
        recommendations = {
            "priority_actions": [],
            "portfolio_adjustments": [],
            "new_investments": [],
            "risk_management": [],
            "overall_strategy": ""
        }
        
        # 1. 紧急行动建议
        if portfolio_analysis.get("urgent_positions"):
            for signal in portfolio_analysis["urgent_positions"]:
                recommendations["priority_actions"].append({
                    "action": "立即处理卖出信号",
                    "target": signal.symbol_name,
                    "reason": signal.reasons[0],
                    "urgency": signal.urgency
                })
        
        # 2. 投资组合调整建议
        if portfolio_analysis["status"] == "active":
            avg_return = portfolio_analysis["avg_return_rate"]
            if avg_return < -10:
                recommendations["portfolio_adjustments"].append({
                    "action": "考虑止损减仓",
                    "reason": f"平均亏损 {avg_return:.1f}%，建议控制风险"
                })
            elif avg_return > 15:
                recommendations["portfolio_adjustments"].append({
                    "action": "考虑部分止盈",
                    "reason": f"平均盈利 {avg_return:.1f}%，建议锁定部分利润"
                })
        
        # 3. 新投资机会建议
        high_conf_opps = market_opportunities.get("high_confidence", [])
        medium_conf_opps = market_opportunities.get("medium_confidence", [])
        
        if high_conf_opps:
            for opp in high_conf_opps[:2]:  # 最多推荐2个高置信度机会
                recommendations["new_investments"].append({
                    "action": "重点关注",
                    "target": opp.get('symbol_name', 'N/A'),
                    "confidence": opp.get('final_confidence', 0),
                    "reason": "高置信度买入机会"
                })
        
        if medium_conf_opps and len(high_conf_opps) < 2:
            remaining_slots = 2 - len(high_conf_opps)
            for opp in medium_conf_opps[:remaining_slots]:
                recommendations["new_investments"].append({
                    "action": "适度关注",
                    "target": opp.get('symbol_name', 'N/A'),
                    "confidence": opp.get('final_confidence', 0),
                    "reason": "中等置信度买入机会"
                })
        
        # 4. 风险管理建议
        risk_level = portfolio_analysis.get("risk_level", "低风险")
        if risk_level == "高风险":
            recommendations["risk_management"].append("建议优先处理持仓风险，暂缓新投资")
        elif risk_level == "中风险":
            recommendations["risk_management"].append("建议谨慎投资，控制新增仓位规模")
        else:
            recommendations["risk_management"].append("风险可控，可适度增加投资")
        
        # 5. 整体策略建议
        if portfolio_analysis["status"] == "empty":
            if high_conf_opps:
                recommendations["overall_strategy"] = "建议从高置信度机会开始建仓，分批投资"
            else:
                recommendations["overall_strategy"] = "当前无明显投资机会，建议保持观望"
        else:
            urgent_count = len(portfolio_analysis.get("urgent_positions", []))
            if urgent_count > 0:
                recommendations["overall_strategy"] = f"优先处理 {urgent_count} 个紧急信号，再考虑新投资"
            elif len(high_conf_opps) > 0:
                recommendations["overall_strategy"] = "可以适度增加新的优质投资标的"
            else:
                recommendations["overall_strategy"] = "继续持有现有仓位，等待更好机会"
        
        return recommendations
    
    def _display_comprehensive_report(self, portfolio_analysis: Dict, market_opportunities: Dict, recommendations: Dict):
        """显示综合分析报告"""
        
        # 1. 投资组合状态
        self.console.print("\n[bold green]📊 投资组合状态[/bold green]")
        if portfolio_analysis["status"] == "empty":
            self.console.print("[yellow]当前无持仓[/yellow]")
        else:
            table = Table()
            table.add_column("指标", style="cyan")
            table.add_column("数值", style="white")
            
            table.add_row("持仓数量", f"{portfolio_analysis['positions_count']} 只")
            table.add_row("平均收益率", f"{portfolio_analysis['avg_return_rate']:+.2f}%")
            table.add_row("未实现盈亏", f"¥{portfolio_analysis['total_unrealized_pnl']:+,.2f}")
            table.add_row("风险水平", portfolio_analysis['risk_level'])
            table.add_row("紧急信号", f"{len(portfolio_analysis.get('urgent_positions', []))} 个")
            
            self.console.print(table)
        
        # 2. 市场机会
        self.console.print("\n[bold blue]🔍 市场机会[/bold blue]")
        if market_opportunities["total_opportunities"] == 0:
            self.console.print("[yellow]当前无明显投资机会[/yellow]")
        else:
            opp_table = Table()
            opp_table.add_column("股票名称", style="green")
            opp_table.add_column("操作建议", style="blue")
            opp_table.add_column("置信度", style="yellow")
            opp_table.add_column("级别", style="white")
            
            for opp in market_opportunities["high_confidence"]:
                opp_table.add_row(
                    opp.get('symbol_name', 'N/A'),
                    opp.get('final_action', 'N/A'),
                    f"{opp.get('final_confidence', 0):.2f}",
                    "⭐ 高置信度"
                )
            
            for opp in market_opportunities["medium_confidence"]:
                opp_table.add_row(
                    opp.get('symbol_name', 'N/A'),
                    opp.get('final_action', 'N/A'),
                    f"{opp.get('final_confidence', 0):.2f}",
                    "⚡ 中等置信度"
                )
            
            self.console.print(opp_table)
        
        # 3. 智能建议
        self.console.print("\n[bold yellow]💡 智能投资建议[/bold yellow]")
        
        if recommendations["priority_actions"]:
            self.console.print("[bold red]🚨 优先处理[/bold red]")
            for action in recommendations["priority_actions"]:
                self.console.print(f"   • {action['target']}: {action['reason']}")
        
        if recommendations["new_investments"]:
            self.console.print("\n[bold green]📈 投资机会[/bold green]")
            for inv in recommendations["new_investments"]:
                conf_color = "green" if inv['confidence'] > 0.75 else "yellow"
                self.console.print(f"   • [{conf_color}]{inv['target']}[/{conf_color}]: {inv['reason']} (置信度: {inv['confidence']:.2f})")
        
        if recommendations["portfolio_adjustments"]:
            self.console.print("\n[bold blue]⚖️ 组合调整[/bold blue]")
            for adj in recommendations["portfolio_adjustments"]:
                self.console.print(f"   • {adj['action']}: {adj['reason']}")
        
        if recommendations["risk_management"]:
            self.console.print("\n[bold magenta]🛡️ 风险管理[/bold magenta]")
            for risk in recommendations["risk_management"]:
                self.console.print(f"   • {risk}")
        
        # 4. 整体策略
        strategy_panel = Panel(
            recommendations["overall_strategy"],
            title="🎯 整体投资策略",
            border_style="yellow"
        )
        self.console.print("\n")
        self.console.print(strategy_panel)
        
        # 5. 操作提示
        self.console.print("\n[bold cyan]📋 后续操作提示[/bold cyan]")
        self.console.print("• [dim]查看详细持仓：[/dim] python -m cli.main portfolio")
        self.console.print("• [dim]监控卖出信号：[/dim] python -m cli.main monitor")  
        self.console.print("• [dim]查看详细报告：[/dim] agents_workspace/results/")


# 使用示例
if __name__ == "__main__":
    async def main():
        advisor = SmartInvestmentAdvisor("./test_workspace")
        result = await advisor.run_comprehensive_analysis()
        print("Analysis completed!")
    
    asyncio.run(main())