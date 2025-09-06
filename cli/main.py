"""
ContestTrade: 基于内部竞赛机制的Multi-Agent交易系统
"""
import asyncio
import sys
import json
import re
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime
from collections import deque

import typer
from rich.console import Console
import sys
from rich.panel import Panel
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
from rich.align import Align
from rich import box

from cli.utils import get_trigger_time, validate_required_services
from cli.static.report_template import display_final_report_interactive
from contest_trade.config.config import cfg, PROJECT_ROOT
sys.path.append(str(PROJECT_ROOT))
from contest_trade.main import SimpleTradeCompany
from contest_trade.utils.tushare_utils import get_trade_date
from contest_trade.models.llm_model import GLOBAL_LLM
from contest_trade.portfolio.portfolio_manager import PortfolioManager, interactive_stock_selection
from contest_trade.portfolio.daily_monitor import DailyMonitor

console = Console()

app = typer.Typer(
    name="contesttrade",
    help="ContestTrade: 基于内部竞赛机制的Multi-Agent交易系统",
    add_completion=True,
)

def _get_agent_config():
    """从配置文件动态获取代理配置"""
    agent_status = {}
    
    # 从配置文件获取数据代理
    data_agents_config = cfg.data_agents_config
    for agent_config in data_agents_config:
        agent_name = agent_config.get('agent_name', '')
        if agent_name:
            agent_status[agent_name] = "pending"
    
    # 从belief_list.json获取研究代理数量
    belief_list_path = PROJECT_ROOT / "config" / "belief_list.json"

    with open(belief_list_path, 'r', encoding='utf-8') as f:
        belief_list = json.load(f)
    # 根据belief数量创建研究代理
    for i in range(len(belief_list)):
        agent_status[f"agent_{i}"] = "pending"
    
    return agent_status
class ContestTradeDisplay:
    """ContestTrade显示管理器"""
    
    def __init__(self):
        self.messages = deque(maxlen=200)  # 增加消息队列容量
        self.agent_status = _get_agent_config()
        self.current_task = "初始化系统..."
        self.progress_info = ""
        self.final_state = None
        self.analysis_completed = False
        self.step_counts = {"data": 0, "research": 0, "contest": 0, "finalize": 0}
        self._last_update_hash = None  # 用于检测内容是否真正发生变化
        self._last_console_size = None  # 用于检测控制台大小变化
        
        # 智能投资顾问相关
        self.portfolio_info = None
        self.investment_recommendations = None
        self.urgent_signals = []
        self.advisor_active = False
        self.workspace_dir = str(PROJECT_ROOT / "agents_workspace")
        
        # 日志监控相关
        self.logs_dir = Path(PROJECT_ROOT) / "agents_workspace" / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
    def create_log_file(self, trigger_time: str):
        """创建本次运行的日志文件"""
        timestamp = trigger_time.replace(":", "-").replace(" ", "_")
        self.log_file = self.logs_dir / f"run_{timestamp}.log"
        with open(self.log_file, "w", encoding="utf-8") as f:
            f.write(f"ContestTrade Run Log - {trigger_time}\n")
            f.write("=" * 50 + "\n")
        
    def check_agent_status_from_events_and_files(self, trigger_time: str):
        """基于事件和文件系统更新agent状态"""
        # 格式化时间戳用于文件匹配
        timestamp_str = trigger_time.replace("-", "-").replace(":", "-").replace(" ", "_")
        
        # 检查factors目录（Data Analysis Agent结果）
        factors_dir = Path(PROJECT_ROOT) / "agents_workspace" / "factors"
        if factors_dir.exists():
            for agent_name in self.agent_status:
                if not agent_name.startswith("agent_"):  # Data agents
                    agent_dir = factors_dir / agent_name
                    if agent_dir.exists():
                        # 查找对应时间戳的文件
                        pattern = f"{timestamp_str}*.json"
                        files = list(agent_dir.glob(pattern))
                        if files and self.agent_status[agent_name] != "completed":
                            self.update_agent_status(agent_name, "completed")
                            self.add_message("Data Analysis Agent", f"✅ {agent_name} 完成数据分析")
        
        # 检查reports目录（Research Agent结果）
        reports_dir = Path(PROJECT_ROOT) / "agents_workspace" / "reports"
        if reports_dir.exists():
            for agent_name in self.agent_status:
                if agent_name.startswith("agent_"):  # Research agents
                    agent_dir = reports_dir / agent_name
                    if agent_dir.exists():
                        # 查找对应时间戳的文件
                        pattern = f"{timestamp_str}*.json"
                        files = list(agent_dir.glob(pattern))
                        if files and self.agent_status[agent_name] != "completed":
                            self.update_agent_status(agent_name, "completed")
                            self.add_message("Research Agent", f"✅ {agent_name} 完成研究分析")
    
    def start_data_agents(self):
        """开始所有Data Analysis Agent"""
        for agent_name in self.agent_status:
            if not agent_name.startswith("agent_"):  # Data agents
                self.update_agent_status(agent_name, "running")
        self.add_message("系统", "🚀 开始运行所有Data Analysis Agent")
    
    def start_research_agents(self):
        """开始所有Research Agent"""
        for agent_name in self.agent_status:
            if agent_name.startswith("agent_"):  # Research agents
                self.update_agent_status(agent_name, "running")
        self.add_message("系统", "🚀 开始运行所有Research Agent")
        
    def add_message(self, message_type: str, content: str):
        """添加消息"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        new_message = f"[{timestamp}] {message_type}: {content}"
        self.messages.append(new_message)
        
    def should_update_display(self) -> bool:
        """检查是否需要更新显示（内容是否发生变化）"""
        current_hash = hash(str(self.messages) + self.current_task + self.progress_info + str(self.agent_status))
        if current_hash != self._last_update_hash:
            self._last_update_hash = current_hash
            return True
        return False
    
    def console_size_changed(self) -> bool:
        """检查控制台大小是否发生变化"""
        current_size = console.size
        if current_size != self._last_console_size:
            self._last_console_size = current_size
            return True
        return False
        
    def update_agent_status(self, agent_name: str, status: str):
        """更新Agent状态"""
        if agent_name not in self.agent_status:
            self.agent_status[agent_name] = "pending"
            
        self.agent_status[agent_name] = status
        
    def set_current_task(self, task: str):
        """设置当前任务"""
        self.current_task = task
        
    def set_progress_info(self, info: str):
        """设置进度信息"""
        self.progress_info = info
        
    def set_analysis_completed(self, completed: bool = True):
        """设置分析完成状态"""
        self.analysis_completed = completed

    def enable_advisor_mode(self):
        """启用智能投资顾问模式"""
        self.advisor_active = True
        self.add_message("智能顾问", "🧠 启用智能投资顾问模式")
        
    def update_portfolio_info(self, portfolio_info: Dict):
        """更新投资组合信息"""
        self.portfolio_info = portfolio_info
        if portfolio_info and portfolio_info.get("status") == "active":
            position_count = portfolio_info.get("positions_count", 0)
            risk_level = portfolio_info.get("risk_level", "未知")
            urgent_count = len(portfolio_info.get("urgent_positions", []))
            
            self.add_message("持仓监控", f"📊 发现 {position_count} 个持仓，风险等级: {risk_level}")
            if urgent_count > 0:
                self.urgent_signals = portfolio_info.get("urgent_positions", [])
                self.add_message("⚠️ 风险警告", f"发现 {urgent_count} 个紧急卖出信号！")
        else:
            self.add_message("持仓监控", "📈 当前无持仓")

    def update_investment_recommendations(self, recommendations: Dict):
        """更新投资建议"""
        self.investment_recommendations = recommendations
        
        # 统计建议数量
        priority_count = len(recommendations.get("priority_actions", []))
        investment_count = len(recommendations.get("new_investments", []))
        adjustment_count = len(recommendations.get("portfolio_adjustments", []))
        
        if priority_count > 0:
            self.add_message("🚨 优先建议", f"发现 {priority_count} 个优先处理事项")
        if investment_count > 0:
            self.add_message("💡 投资机会", f"发现 {investment_count} 个投资机会")
        if adjustment_count > 0:
            self.add_message("⚖️ 组合调整", f"建议 {adjustment_count} 项组合调整")
        
    def create_layout(self, trigger_time: str) -> Layout:
        """创建自适应布局"""
        layout = Layout()
        
        # 获取终端大小
        console_size = console.size
        
        # 根据终端高度调整header大小
        header_size = min(10, max(9, console_size.height // 6))
        
        layout.split_column(
            Layout(name="header", size=header_size),
            Layout(name="main_content")
        )
        
        # 智能顾问模式：扩展布局为三列
        if self.advisor_active and console_size.width > 160:
            # 宽屏智能顾问模式：左侧状态 | 中间内容 | 右侧投资建议
            layout["main_content"].split_row(
                Layout(name="left_panel", ratio=3),
                Layout(name="center_panel", ratio=5), 
                Layout(name="right_panel", ratio=4)
            )
            
            layout["left_panel"].split_column(
                Layout(name="status", ratio=3),
                Layout(name="progress", ratio=2)
            )
            layout["center_panel"].split_column(
                Layout(name="content", ratio=3),
                Layout(name="footer", ratio=2)
            )
            layout["right_panel"].split_column(
                Layout(name="portfolio", ratio=2),
                Layout(name="recommendations", ratio=3)
            )
        else:
            # 标准模式：左右两列
            if console_size.width < 120:
                left_ratio, right_ratio = 2, 3  # 窄屏时调整比例
            else:
                left_ratio, right_ratio = 4, 7  # 宽屏时的比例
                
            layout["main_content"].split_row(
                Layout(name="left_panel", ratio=left_ratio),
                Layout(name="right_panel", ratio=right_ratio)
            )
            layout["left_panel"].split_column(
                Layout(name="status", ratio=3),
                Layout(name="progress", ratio=2)
            )
            layout["right_panel"].split_column(
                Layout(name="content", ratio=3),
                Layout(name="footer", ratio=2)
            )
        
        return layout
        
    def update_display(self, layout: Layout, trigger_time: str):
        """更新显示"""
        welcome_text = Path(__file__).parent / "static" / "welcome.txt"
        if welcome_text.exists():
            with open(welcome_text, "r", encoding="utf-8") as f:
                welcome = f.read()
        else:
            welcome = "ContestTrade: 基于内部竞赛机制的Multi-Agent交易系统"
        
        header_panel = Panel(
            Align.center(welcome),
            title="🎯 ContestTrade - 基于内部竞赛机制的Multi-Agent交易系统",
            border_style="blue",
            padding=(0, 1),
            expand=True  # 自适应宽度
        )
        layout["header"].update(header_panel)
        
        # 更新Agent状态面板
        status_text = Text()
        
        # Data Analysis Agent状态
        data_agents = {k: v for k, v in self.agent_status.items() if not k.startswith("agent_")}
        if data_agents:
            status_text.append("📊 Data Analysis Agent\n", style="bold cyan")
            for agent_name, status in data_agents.items():
                status_icon = {
                    "pending": "⏳等待中...",
                    "running": "🔄分析中...", 
                    "completed": "✅分析完成"
                }.get(status, "❓")
                
                agent_display = agent_name[:20].ljust(20)
                status_text.append(f"{agent_display} {status_icon}\n")
        
        # Research Agent状态
        research_agents = {k: v for k, v in self.agent_status.items() if k.startswith("agent_")}
        if research_agents:
            status_text.append("\n🔍 Research Agent\n", style="bold green")
            for agent_name, status in research_agents.items():
                status_icon = {
                    "pending": "⏳等待中...",
                    "running": "🔄分析中...", 
                    "completed": "✅分析完成"
                }.get(status, "❓")
                
                agent_display = agent_name[:20].ljust(20)
                status_text.append(f"{agent_display} {status_icon}\n")
        
        status_panel = Panel(
            status_text,
            title="🤖 Agent状态",
            border_style="yellow",
            padding=(0, 1),
            expand=True  # 自适应宽度
        )
        layout["status"].update(status_panel)
        
        # 更新进度面板
        progress_text = Text()
        progress_text.append(f"📅 触发时间: {trigger_time}\n", style="cyan")
        progress_text.append(f"🎯 当前任务: {self.current_task}\n", style="yellow")
        if self.progress_info:
            progress_text.append(f"📈 进度: {self.progress_info}\n", style="green")
        
        # 显示步骤计数
        progress_text.append(f"\n📊 步骤统计:\n", style="bold blue")
        progress_text.append(f"  Data Analysis Agent事件: {self.step_counts['data']}\n")
        progress_text.append(f"  Research Agent事件: {self.step_counts['research']}\n")
        # progress_text.append(f"  竞赛事件: {self.step_counts['contest']}\n")
        # progress_text.append(f"  完成事件: {self.step_counts['finalize']}\n")
        
        progress_panel = Panel(
            progress_text,
            title="📊 进度信息",
            border_style="blue",
            padding=(0, 1),
            expand=True  # 自适应宽度
        )
        layout["progress"].update(progress_panel)
        
        # 更新主内容区域
        content_text = Text()
        content_text.append("🔄 实时事件日志\n", style="bold blue")
        
        if self.messages:
            for msg in list(self.messages)[-8:]:
                content_text.append(f"{msg}\n")
        else:
            content_text.append("  ⏳ 等待事件...\n")
        
        content_panel = Panel(
            content_text,
            title="📄 事件流",
            border_style="blue",
            padding=(1, 2),
            expand=True  # 自适应宽度
        )
        layout["content"].update(content_panel)
        
        # 更新底部
        if self.analysis_completed and self.final_state:
            footer_text = self._create_result_summary()
            footer_title = "🏆 结果摘要"
        else:
            footer_text = Text()
            footer_text.append("🔄 分析进行中...预计等待10分钟...", style="bold yellow")
            if self.analysis_completed:
                footer_text.append("\n✅ 分析完成！请按回车键(↵)退出运行界面...", style="bold green")
            footer_title = "📊 状态信息"
        
        footer_panel = Panel(
            footer_text,
            title=footer_title,
            border_style="green",
            padding=(0, 1),
            expand=True  # 自适应宽度
        )
        layout["footer"].update(footer_panel)
        
        # 智能投资顾问面板（仅在advisor模式下显示）
        if self.advisor_active:
            try:
                # 检查是否存在portfolio和recommendations面板
                layout["portfolio"]
                layout["recommendations"]
                self._update_portfolio_panel(layout)
                self._update_recommendations_panel(layout)
            except KeyError:
                # 如果没有advisor面板，说明终端太窄，在footer中显示简化信息
                pass
    
    def _create_result_summary(self) -> Text:
        """创建结果摘要"""
        summary_text = Text()
        
        if self.final_state:
            # 从step_results中获取统计信息
            step_results = self.final_state.get('step_results', {})
            data_team_results = step_results.get('data_team', {})
            research_team_results = step_results.get('research_team', {})
            
            data_factors_count = data_team_results.get('factors_count', 0)
            research_signals_count = research_team_results.get('signals_count', 0)
            
            summary_text.append(f"📊 数据源: {data_factors_count} | ", style="green")
            summary_text.append(f"🔍 研究信号: {research_signals_count} | ", style="blue")
            
            # 获取所有信号并筛选有机会的信号
            best_signals = step_results.get('contest', {}).get('best_signals', [])
            
            # 筛选 has_opportunity 为 yes 的信号
            valid_signals = []
            for signal in best_signals:
                has_opportunity = signal.get('has_opportunity', 'no')
                if has_opportunity == 'yes':
                    valid_signals.append(signal)
            
            if valid_signals:
                summary_text.append(f"🎯 有效信号: {len(valid_signals)}", style="bold red")
                
                for i, signal in enumerate(valid_signals):
                    symbol_name = signal.get('symbol_name', 'N/A')
                    action = signal.get('action', 'N/A')
                    agent_id = signal.get('agent_id', 'N/A')
                    
                    summary_text.append(f"\n  {i+1}. Research Agent{agent_id}：", style="yellow")
                    summary_text.append(f"{symbol_name}({action}) ", style="cyan")
                    
            else:
                summary_text.append("🎯 有效信号: 0", style="bold red")     
                summary_text.append(" 无有效信号")

            summary_text.append("\n💡分析完成，按回车退出运行界面...")
        else:
            summary_text.append("❌ 分析失败", style="red")
        
        return summary_text
    
    def _update_portfolio_panel(self, layout: Layout):
        """更新投资组合面板"""
        portfolio_text = Text()
        
        if self.portfolio_info and self.portfolio_info.get("status") == "active":
            # 显示持仓概览
            portfolio_text.append("📊 投资组合概览\n", style="bold cyan")
            portfolio_text.append(f"持仓数量: {self.portfolio_info.get('positions_count', 0)}\n")
            portfolio_text.append(f"风险等级: {self.portfolio_info.get('risk_level', '未知')}\n")
            
            avg_return = self.portfolio_info.get('avg_return_rate', 0)
            return_color = "green" if avg_return >= 0 else "red"
            portfolio_text.append(f"平均收益: {avg_return:+.2f}%\n", style=return_color)
            
            # 紧急信号警告
            urgent_count = len(self.portfolio_info.get('urgent_positions', []))
            if urgent_count > 0:
                portfolio_text.append(f"\n🚨 紧急信号: {urgent_count} 个\n", style="bold red")
                for signal in self.urgent_signals[:3]:  # 只显示前3个
                    portfolio_text.append(f"⚠️  {signal.symbol_name}: {signal.reasons[0][:30]}...\n", style="red")
            
            watch_count = len(self.portfolio_info.get('watch_positions', []))
            if watch_count > 0:
                portfolio_text.append(f"👀 关注信号: {watch_count} 个\n", style="yellow")
        else:
            portfolio_text.append("📈 当前无持仓\n", style="dim")
            portfolio_text.append("建议开始寻找投资机会", style="blue")
        
        portfolio_panel = Panel(
            portfolio_text,
            title="💼 投资组合监控",
            border_style="cyan",
            padding=(0, 1),
            expand=True
        )
        layout["portfolio"].update(portfolio_panel)
    
    def _update_recommendations_panel(self, layout: Layout):
        """更新投资建议面板"""
        rec_text = Text()
        
        if self.investment_recommendations:
            rec = self.investment_recommendations
            
            # 优先行动
            priority_actions = rec.get("priority_actions", [])
            if priority_actions:
                rec_text.append("🚨 优先处理\n", style="bold red")
                for action in priority_actions[:2]:  # 只显示前2个
                    rec_text.append(f"• {action.get('target', 'N/A')}: {action.get('reason', 'N/A')[:40]}...\n", style="red")
                rec_text.append("\n")
            
            # 投资机会
            new_investments = rec.get("new_investments", [])
            if new_investments:
                rec_text.append("💡 投资机会\n", style="bold green")
                for inv in new_investments[:3]:  # 只显示前3个
                    confidence = inv.get('confidence', 0)
                    color = "green" if confidence > 0.75 else "yellow"
                    rec_text.append(f"• {inv.get('target', 'N/A')} ({confidence:.2f})\n", style=color)
                    rec_text.append(f"  {inv.get('reason', 'N/A')[:45]}...\n", style="dim")
                rec_text.append("\n")
            
            # 整体策略
            overall_strategy = rec.get("overall_strategy", "")
            if overall_strategy:
                rec_text.append("🎯 整体策略\n", style="bold yellow")
                rec_text.append(f"{overall_strategy[:80]}...\n", style="yellow")
        else:
            rec_text.append("🧠 智能分析中...\n", style="dim")
            rec_text.append("正在生成投资建议", style="blue")
        
        recommendations_panel = Panel(
            rec_text,
            title="💡 智能投资建议",
            border_style="yellow", 
            padding=(0, 1),
            expand=True
        )
        layout["recommendations"].update(recommendations_panel)


def run_smart_investment_advisor_interactive(trigger_time: str):
    """运行智能投资顾问交互界面"""
    try:
        # 创建显示管理器并启用顾问模式
        display = ContestTradeDisplay()
        display.enable_advisor_mode()
        
        # 创建初始布局
        layout = display.create_layout(trigger_time)
        
        # 使用Live界面运行
        with Live(layout, refresh_per_second=4, screen=True, auto_refresh=True, console=console) as live:
            # 初始显示
            display.update_display(layout, trigger_time)
            display.add_message("系统", f"🧠 智能投资顾问启动: {trigger_time}")
            display.set_current_task("正在启动智能投资顾问...")
            display.update_display(layout, trigger_time)
            
            # Step 1: 分析现有持仓
            try:
                from .smart_advisor import SmartInvestmentAdvisor
                advisor = SmartInvestmentAdvisor(display.workspace_dir)
                display.add_message("顾问", "✅ 智能投资顾问已初始化")
                display.update_display(layout, trigger_time)
                
                # 运行综合分析
                display.set_current_task("🔍 分析现有投资组合...")
                display.update_display(layout, trigger_time)
                
                result = asyncio.run(advisor.run_comprehensive_analysis(trigger_time))
                
                if result:
                    # 更新显示的投资组合信息
                    portfolio_analysis = result.get("portfolio_analysis", {})
                    market_opportunities = result.get("market_opportunities", {})
                    recommendations = result.get("recommendations", {})
                    
                    display.update_portfolio_info(portfolio_analysis)
                    display.update_investment_recommendations(recommendations)
                    
                    display.set_current_task("✅ 智能分析完成")
                    display.set_analysis_completed(True)
                    display.final_state = result
                    display.update_display(layout, trigger_time)
                    
                    # 等待用户查看结果
                    console.print("\n[green]✅ 智能投资分析完成！[/green]")
                    console.print("[dim]按任意键退出智能投资界面...[/dim]")
                    input()
                else:
                    display.add_message("错误", "❌ 智能分析失败")
                    display.set_current_task("分析失败")
                    display.update_display(layout, trigger_time)
                    
            except Exception as e:
                display.add_message("错误", f"❌ 智能投资顾问启动失败: {str(e)}")
                display.update_display(layout, trigger_time)
                console.print(f"\n[red]智能投资顾问启动失败: {e}[/red]")
                console.print("[dim]按任意键退出...[/dim]")
                input()
                return None, display
                
    except Exception as e:
        console.print(f"[red]智能投资顾问运行失败: {e}[/red]")
        return None, None
    
    return result, display

def run_contest_analysis_interactive(trigger_time: str):
    """在交互界面中运行竞赛分析 + 智能投资顾问"""
    try:
        # 创建显示管理器并启用智能顾问
        display = ContestTradeDisplay()
        display.enable_advisor_mode()
        
        # 创建初始布局
        layout = display.create_layout(trigger_time)
        
        # 使用Live界面运行 - 提高刷新频率以更好响应窗口大小变化
        with Live(layout, refresh_per_second=4, screen=True, auto_refresh=True, console=console) as live:
            # 初始显示
            display.update_display(layout, trigger_time)
            
            # 添加初始消息
            display.add_message("系统", f"开始分析时间: {trigger_time}")
            display.set_current_task("初始化ContestTrade系统...")
            display.set_progress_info("系统启动中...")
            display.update_display(layout, trigger_time)
            
            # 检查模块导入
            try:
                if SimpleTradeCompany is None:
                    raise ImportError("SimpleTradeCompany模块导入失败")
                    
                display.add_message("系统", "✅ 成功导入SimpleTradeCompany模块")
                display.update_display(layout, trigger_time)
                
                # 创建公司实例
                company = SimpleTradeCompany()
                display.add_message("系统", "✅ 成功创建SimpleTradeCompany实例")
                display.update_display(layout, trigger_time)
                
            except Exception as e:
                display.add_message("错误", f"❌ 模块导入失败: {str(e)}")
                display.update_display(layout, trigger_time)
                return None, display
            
            # 运行工作流并捕获输出
            final_state = asyncio.run(run_with_events_capture(company, trigger_time, display, layout, live))
            
            # 运行结束后
            if final_state:
                display.add_message("完成", "✅ 分析完成！")
                display.set_current_task("分析完成，生成报告...")
                display.set_analysis_completed(True)
                display.final_state = final_state
                display.update_display(layout, trigger_time)
                
                # 自动生成MD报告
                try:
                    results_dir = Path(PROJECT_ROOT) / "agents_workspace" / "results"
                    from .static.report_template import generate_final_report, generate_data_report
                    
                    # 生成研究报告
                    markdown_content, report_path = generate_final_report(final_state, results_dir)
                    display.add_message("报告", f"✅ 研究报告已生成: {report_path.name}")
                    
                    # 生成数据报告
                    factors_data = load_factors_data(trigger_time)
                    if factors_data and factors_data.get('agents'):
                        data_markdown_content, data_report_path = generate_data_report(factors_data, results_dir)
                        display.add_message("报告", f"✅ 数据报告已生成: {data_report_path.name}")
                    else:
                        display.add_message("报告", f"⚠️ 未找到数据源，跳过数据报告生成")
                    
                    display.update_display(layout, trigger_time)
                except Exception as e:
                    display.add_message("报告", f"⚠️ MD报告生成失败: {str(e)}")
                    display.update_display(layout, trigger_time)
                
                # 启动智能投资顾问分析
                try:
                    display.add_message("智能顾问", "🧠 启动智能投资分析...")
                    display.set_current_task("🧠 智能投资顾问分析中...")
                    display.update_display(layout, trigger_time)
                    
                    from .smart_advisor import SmartInvestmentAdvisor
                    advisor = SmartInvestmentAdvisor(display.workspace_dir)
                    
                    # 运行智能投资分析
                    advisor_result = asyncio.run(advisor.run_comprehensive_analysis(trigger_time))
                    
                    if advisor_result:
                        # 更新显示的投资组合和建议信息
                        portfolio_analysis = advisor_result.get("portfolio_analysis", {})
                        recommendations = advisor_result.get("recommendations", {})
                        
                        display.update_portfolio_info(portfolio_analysis)
                        display.update_investment_recommendations(recommendations)
                        
                        display.add_message("智能顾问", "✅ 智能投资分析完成！")
                        display.set_current_task("✅ 完整分析完成（包含智能投资建议）")
                        display.update_display(layout, trigger_time)
                    else:
                        display.add_message("智能顾问", "⚠️ 智能投资分析失败")
                        display.update_display(layout, trigger_time)
                        
                except Exception as e:
                    display.add_message("智能顾问", f"⚠️ 智能投资顾问启动失败: {str(e)}")
                    display.update_display(layout, trigger_time)
                
                # 等待用户手动退出
                console.print("\n[green]✅ 完整分析完成！[/green]")
                console.print("[dim]按任意键退出运行界面...[/dim]")
                input()
                
            else:
                display.add_message("错误", "❌ 分析失败")
                display.set_current_task("分析失败")
                display.update_display(layout, trigger_time)
                console.print("\n[red]❌ 分析失败！[/red]")
                console.print("[dim]按任意键退出运行界面...[/dim]")
                input()
                return None, display
                
    except Exception as e:
        console.print(f"[red]运行失败: {e}[/red]")
        return None, None
    
    # Live界面结束后，处理用户输入
    if final_state:
        return ask_user_for_next_action(final_state)
    
    return final_state, display


async def run_with_events_capture(company, trigger_time: str, display: ContestTradeDisplay, layout, live):
    """运行公司工作流并捕获事件流"""
    try:
        display.add_message("开始", "🚀 开始运行工作流...")
        display.set_current_task("🔄 启动工作流...")
        display.create_log_file(trigger_time)
        display.update_display(layout, trigger_time)
        
        # 启动定期检查文件状态的任务
        async def periodic_status_check():
            while not display.analysis_completed:
                display.check_agent_status_from_events_and_files(trigger_time)
                
                # 检查控制台大小是否变化，如果变化则重新创建布局
                if display.console_size_changed():
                    new_layout = display.create_layout(trigger_time)
                    # 将新布局的内容复制到当前布局中
                    layout.update(new_layout)
                    display.update_display(layout, trigger_time)
                else:
                    display.update_display(layout, trigger_time)
                    
                await asyncio.sleep(1)  # 每1秒检查一次，提高响应性
        
        # 启动状态检查任务
        status_check_task = asyncio.create_task(periodic_status_check())
        
        # 运行公司工作流并处理事件
        final_state = None
        async for event in company.run_company_with_events(trigger_time):
            event_name = event.get("name", "")
            event_type = event.get("event", "")
            event_data = event.get("data", {})
            
            # 记录重要事件到日志
            if event_type in ["on_chain_start", "on_chain_end"]:
                log_msg = f"[{datetime.now().strftime('%H:%M:%S')}] {event_type}: {event_name}\n"
                with open(display.log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg)
                # # 同时显示到界面事件流
                # display.add_message("事件", f"{event_type}: {event_name}")
            
            # 记录自定义事件到日志和界面
            if event_type == "on_custom":
                custom_event_name = event_name
                custom_data = event_data
                log_msg = f"[{datetime.now().strftime('%H:%M:%S')}] CUSTOM: {custom_event_name} - {custom_data}\n"
                with open(display.log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg)
                # 显示到界面
                display.add_message("自定义事件", f"{custom_event_name}")
            
            # 处理stdout输出（记录到日志和界面）
            if event_type == "on_stdout":
                stdout_content = event_data.get("chunk", "")
                if stdout_content.strip():
                    log_msg = f"[{datetime.now().strftime('%H:%M:%S')}] STDOUT: {stdout_content.strip()}\n"
                    with open(display.log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg)
                    # 显示所有stdout到界面
                    display.add_message("输出", stdout_content.strip())
            
            # 处理关键阶段事件
            if event_type == "on_chain_start":
                stage_config = {
                    "run_data_agents": {
                        "action": display.start_data_agents,
                        "task": "🔄 Data Analysis Agent 数据收集阶段",
                        "progress": "数据收集阶段 1/4"
                    },
                    "run_research_agents": {
                        "action": display.start_research_agents,
                        "task": "🔄 Research Agent 研究分析阶段", 
                        "progress": "研究分析阶段 2/4"
                    },
                    "run_contest": {
                        "action": lambda: None,
                        "task": "🔄 竞赛评选阶段",
                        "progress": "竞赛评选阶段 3/4"
                    },
                    "finalize": {
                        "action": lambda: None,
                        "task": "🔄 结果生成阶段",
                        "progress": "结果生成阶段 4/4"
                    }
                }
                
                if event_name in stage_config:
                    config = stage_config[event_name]
                    config["action"]()
                    display.set_current_task(config["task"])
                    display.set_progress_info(config["progress"])
            
            # 处理完成事件
            elif event_type == "on_chain_end":
                completion_config = {
                    "run_data_agents": {
                        "task": "✅ Data Analysis Agent 完成",
                        "message": "✅ 所有Data Analysis Agent完成"
                    },
                    "run_research_agents": {
                        "task": "✅ Research Agent 完成", 
                        "message": "✅ 所有Research Agent完成"
                    },
                    "run_contest": {
                        "task": "✅ 竞赛评选完成",
                        "message": None
                    },
                    "finalize": {
                        "task": "✅ 结果生成完成",
                        "message": None,
                        "special": True
                    }
                }
                
                if event_name in completion_config:
                    config = completion_config[event_name]
                    display.set_current_task(config["task"])
                    if config.get("message"):
                        display.add_message("系统", config["message"])
                    
                    if config.get("special"):  # finalize阶段的特殊处理
                        final_state = event_data.get("output", {})
                        if 'trigger_time' not in final_state:
                            final_state['trigger_time'] = trigger_time
                        display.set_analysis_completed(True)
            
            # 处理具体的节点事件（用于步骤统计）
            if event_type == "on_chain_start":
                step_mapping = {
                    "data": ["init_factor", "recompute_factor", "submit_result", "preprocess", "batch_process", "final_summary"],
                    "research": ["init_signal", "recompute_signal", "init_data", "plan", "tool_selection", "call_tool", "write_result"],
                    "contest": ["run_contest", "run_judger_critic"],
                    "finalize": ["finalize"]
                }
                
                for step_type, keywords in step_mapping.items():
                    if any(keyword in event_name.lower() for keyword in keywords):
                        display.step_counts[step_type] += 1
                        break
            
            # 更新显示 - 由于启用了自动刷新，不需要手动refresh
            display.update_display(layout, trigger_time)
        
        # 停止状态检查任务并设置最终状态
        if 'status_check_task' in locals():
            status_check_task.cancel()
            try:
                await status_check_task
            except asyncio.CancelledError:
                pass
        
        # 设置所有Agent为完成状态
        for agent_name in display.agent_status:
            display.update_agent_status(agent_name, "completed")
        
        # 确保final_state包含trigger_time
        if final_state is not None and 'trigger_time' not in final_state:
            final_state['trigger_time'] = trigger_time
        
        return final_state
        
    except Exception as e:
        # 停止状态检查任务
        if 'status_check_task' in locals():
            status_check_task.cancel()
            try:
                await status_check_task
            except asyncio.CancelledError:
                pass
        
        display.add_message("错误", f"❌ 运行失败: {str(e)}")
        console.print(f"[red]详细错误: {e}[/red]")
        return None


def ask_user_for_next_action(final_state):
    """询问用户下一步操作"""
    console.print("\n[green]✅ 分析完成！[/green]")
    console.print("[dim]输入 'rr' 查看研究报告 | 'dr' 查看数据报告 | 'select' 选股建仓 | 'n' 运行新分析 | 'q' 退出[/dim]")
    
    while True:
        try:
            user_input = input("请选择操作 (rr/dr/select/n/q): ").strip().lower()
            if user_input == 'rr':
                display_detailed_report(final_state)
                console.print("[dim]输入 'rr' 查看研究报告 | 'dr' 查看数据报告 | 'select' 选股建仓 | 'n' 运行新分析 | 'q' 退出[/dim]")
            elif user_input == 'dr':
                display_data_report(final_state)
                console.print("[dim]输入 'rr' 查看研究报告 | 'dr' 查看数据报告 | 'select' 选股建仓 | 'n' 运行新分析 | 'q' 退出[/dim]")
            elif user_input == 'select':
                handle_stock_selection(final_state)
                console.print("[dim]输入 'rr' 查看研究报告 | 'dr' 查看数据报告 | 'select' 选股建仓 | 'n' 运行新分析 | 'q' 退出[/dim]")
            elif user_input == 'n':
                return final_state, "new_analysis"
            elif user_input == 'q':
                return final_state, "quit"
            else:
                console.print("[yellow]无效输入，请输入 'rr', 'dr', 'select', 'n' 或 'q'[/yellow]")
        except KeyboardInterrupt:
            console.print("\n[yellow]用户中断，退出...[/yellow]")
            return final_state, "quit"

def handle_stock_selection(final_state: Dict):
    """处理股票选择"""
    if not final_state:
        console.print("[red]无分析结果可用于选股[/red]")
        return
    
    try:
        # 获取有效的买入信号
        step_results = final_state.get('step_results', {})
        best_signals = step_results.get('contest', {}).get('best_signals', [])
        
        # 过滤出有投资机会的信号
        buy_signals = [s for s in best_signals if s.get('has_opportunity', 'no') == 'yes' and s.get('action', '').lower() == 'buy']
        
        if not buy_signals:
            console.print("[yellow]没有发现推荐买入的股票[/yellow]")
            return
        
        console.print(f"\n[bold blue]发现 {len(buy_signals)} 个买入建议[/bold blue]")
        
        # 启动交互式选股
        workspace_dir = str(PROJECT_ROOT / "agents_workspace")
        selected_position_ids = interactive_stock_selection(buy_signals, workspace_dir)
        
        if selected_position_ids:
            console.print(f"\n[green]✅ 成功建仓 {len(selected_position_ids)} 只股票！[/green]")
            console.print("[dim]提示：使用 'python -m cli.main monitor' 命令进行每日监控[/dim]")
        else:
            console.print("[yellow]未选择任何股票[/yellow]")
            
    except Exception as e:
        console.print(f"[red]选股过程中出现错误: {e}[/red]")

def display_data_report(final_state: Dict):
    """显示数据分析报告"""
    if not final_state:
        console.print("[red]无结果可显示[/red]")
        return
    
    try:
        from .static.report_template import DataReportGenerator
        
        # 从final_state获取trigger_time，然后读取factors数据
        trigger_time = final_state.get('trigger_time', 'N/A')
        
        # 读取factors文件夹中的数据
        factors_data = load_factors_data(trigger_time)
        
        if not factors_data or not factors_data.get('agents'):
            console.print("[yellow]未找到数据分析结果[/yellow]")
            return
        
        generator = DataReportGenerator(factors_data)
        
        # 生成报告内容
        total_agents = len(factors_data.get('agents', {}))
        
        markdown_content = f"""# ContestTrade 数据分析报告

## 📊 数据摘要

**分析时间**: {trigger_time}  
**分析状态**: ✅ 完成  
**数据代理数量**: {total_agents}  

---

## 🔍 数据源分析详情

"""
        
        # 遍历每个代理的数据
        for agent_name, agent_data in factors_data.get('agents', {}).items():
            markdown_content += f"### 📈 {agent_name.replace('_', ' ').title()}\n\n"
            
            # 只获取context_string字段
            context_string = agent_data.get('context_string', '')
            
            if context_string:
                # 清洗掉 [Batch X] 标记
                cleaned_context = re.sub(r'\[Batch \d+\]', '', context_string).strip()
                markdown_content += f"{cleaned_context}\n\n"
            else:
                markdown_content += "**暂无分析内容**\n\n"
            
            markdown_content += "---\n\n"
        
        generator.display_terminal_interactive_report(markdown_content)
        
    except Exception as e:
        console.print(f"[red]数据报告显示失败: {e}[/red]")
        console.print("[yellow]正在显示简化版数据报告...[/yellow]")
        
        # 显示简化版数据报告
        try:
            factors_data = load_factors_data(final_state.get('trigger_time', 'N/A'))
            if factors_data and factors_data.get('agents'):
                console.print(f"\n[bold]数据分析摘要:[/bold]")
                console.print(f"数据代理数量: {len(factors_data.get('agents', {}))}")
                
                for agent_name in factors_data.get('agents', {}):
                    console.print(f"- {agent_name}")
            else:
                console.print("[yellow]未找到数据分析结果[/yellow]")
        except Exception as inner_e:
            console.print(f"[red]简化版数据报告也显示失败: {inner_e}[/red]")


def load_factors_data(trigger_time: str) -> Dict:
    """加载factors文件夹中的数据"""
    factors_data = {
        'trigger_time': trigger_time,
        'agents': {}
    }
    
    # 格式化时间戳用于文件匹配
    if trigger_time and trigger_time != 'N/A':
        timestamp_str = trigger_time.replace("-", "-").replace(":", "-").replace(" ", "_")
    else:
        return factors_data
    
    # 读取factors目录
    factors_dir = Path(PROJECT_ROOT) / "agents_workspace" / "factors"
    if not factors_dir.exists():
        return factors_data
    
    try:
        for agent_dir in factors_dir.iterdir():
            if agent_dir.is_dir():
                agent_name = agent_dir.name
                
                # 查找对应时间戳的JSON文件
                pattern = f"{timestamp_str}*.json"
                files = list(agent_dir.glob(pattern))
                
                if files:
                    # 读取第一个匹配的文件
                    with open(files[0], 'r', encoding='utf-8') as f:
                        agent_data = json.load(f)
                        factors_data['agents'][agent_name] = agent_data
    except Exception as e:
        console.print(f"[yellow]加载factors数据时出错: {e}[/yellow]")
    
    return factors_data


def display_detailed_report(final_state: Dict):
    """显示详细的可滚动终端报告（使用Rich交互式显示）"""
    if not final_state:
        console.print("[red]无结果可显示[/red]")
        return
    
    try:
        from .static.report_template import FinalReportGenerator
        generator = FinalReportGenerator(final_state)
        step_results = final_state.get('step_results', {})
        data_team_results = step_results.get('data_team', {})
        research_team_results = step_results.get('research_team', {})
        contest_results = step_results.get('contest', {})
        
        trigger_time = final_state.get('trigger_time', 'N/A')
        data_factors_count = data_team_results.get('factors_count', 0)
        research_signals_count = research_team_results.get('signals_count', 0)
        best_signals = contest_results.get('best_signals', [])
        
        valid_signals = [s for s in best_signals if s.get('has_opportunity', 'no') == 'yes']
        invalid_signals = [s for s in best_signals if s.get('has_opportunity', 'no') != 'yes']
        
        signal_rate = f"{len(valid_signals)/len(best_signals)*100:.1f}% ({len(valid_signals)}/{len(best_signals)})" if len(best_signals) > 0 else "0% (0/0)"
        
        markdown_content = f"""# ContestTrade 详细分析报告

## 📊 执行摘要

**分析时间**: {trigger_time}  
**数据源数量**: {data_factors_count}  
**研究信号数量**: {research_signals_count}  
**有效投资信号**: {len(valid_signals)}  
**信号有效率**: {signal_rate}

---

## 🎯 投资信号详情
"""
        
        if valid_signals:
            markdown_content += f"\n### ✅ 推荐投资信号 ({len(valid_signals)}个)\n\n"
            
            for i, signal in enumerate(valid_signals, 1):
                symbol_name = signal.get('symbol_name', 'N/A')
                symbol_code = signal.get('symbol_code', 'N/A')
                action = signal.get('action', 'N/A')
                probability = signal.get('probability', 'N/A')
                agent_id = signal.get('agent_id', 'N/A')
                
                markdown_content += f"#### {i}. {symbol_name} ({symbol_code})\n\n"
                markdown_content += f"- **投资动作**: {action}\n"
                markdown_content += f"- **分析来源**: Research Agent {agent_id}\n\n"
                
                evidence_list = signal.get('evidence_list', [])
                if evidence_list:
                    markdown_content += f"**📋 支撑证据 ({len(evidence_list)}项):**\n\n"
                    for j, evidence in enumerate(evidence_list, 1):
                        desc = evidence.get('description', 'N/A')
                        source = evidence.get('from_source', 'N/A')
                        time = evidence.get('time', 'N/A')
                        markdown_content += f"{j}. **{desc}**\n"
                        markdown_content += f"   - 时间: {time}\n"
                        markdown_content += f"   - 来源: {source}\n\n"
                
                # 风险提示
                limitations = signal.get('limitations', [])
                if limitations:
                    markdown_content += f"**⚠️ 潜在风险:**\n\n"
                    for limitation in limitations:
                        markdown_content += f"- {limitation}\n"
                    markdown_content += "\n"
                
                markdown_content += "---\n"
        else:
            markdown_content += "\n### ❌ 暂无推荐投资信号\n\n"
            markdown_content += "本次分析未发现具有明确投资机会的信号。\n\n"
        
        # 无效信号统计
        if invalid_signals:
            markdown_content += f"### ⚠️ 排除信号 ({len(invalid_signals)}个)\n"
            markdown_content += "以下信号经分析后认为不具备投资机会：\n\n"
            
            for i, signal in enumerate(invalid_signals, 1):
                agent_id = signal.get('agent_id', 'N/A')
                markdown_content += f"{i}. Research Agent {agent_id} - 无明确投资机会\n"
            
            markdown_content += "\n"
        generator.display_terminal_interactive_report(markdown_content)
        
    except Exception as e:
        console.print(f"[red]交互式报告显示失败: {e}[/red]")
        console.print("[yellow]正在显示简化版报告...[/yellow]")
        
        # 显示简化版报告
        step_results = final_state.get('step_results', {})
        best_signals = step_results.get('contest', {}).get('best_signals', [])
        valid_signals = [s for s in best_signals if s.get('has_opportunity', 'no') == 'yes']
        
        console.print(f"\n[bold]分析摘要:[/bold]")
        console.print(f"总信号: {len(best_signals)}, 有效信号: {len(valid_signals)}")
        
        for i, signal in enumerate(valid_signals, 1):
            console.print(f"{i}. {signal.get('symbol_name', 'N/A')} - {signal.get('action', 'N/A')}")

@app.command()
def run(
    trigger_time: Optional[str] = typer.Option(None, "--time", "-t", help="触发时间 (YYYY-MM-DD HH:MM:SS)"),
):
    """运行ContestTrade分析"""

    # 获取触发时间
    if not trigger_time:
        trigger_time = get_trigger_time()
    
    # 验证触发时间
    if not trigger_time:
        console.print("[red]未提供触发时间[/red]")
        raise typer.Exit(1)
    
    try:
        datetime.strptime(trigger_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        console.print("[red]触发时间格式错误，请使用 YYYY-MM-DD HH:MM:SS 格式[/red]")
        raise typer.Exit(1)
    
    # 验证必需的服务连接（自动根据tushare_key决定验证策略）
    if not validate_required_services():
        console.print("[red]系统验证失败，无法启动分析[/red]")
        raise typer.Exit(1)
    
    # 主循环
    while True:
        try:
            result = run_contest_analysis_interactive(trigger_time)
        except Exception as e:
            console.print(f"[red]运行分析时发生错误: {e}[/red]")
            break
        
        if result is None or (isinstance(result, tuple) and result[0] is None):
            console.print("[red]❌ 分析失败[/red]")
            break
            
        if isinstance(result, tuple):
            final_state, action = result
            if action == "new_analysis":
                trigger_time = get_trigger_time()
                if not validate_required_services():
                    console.print("[red]系统验证失败，无法启动分析[/red]")
                    break
                continue
            elif action == "quit":
                break
        else:
            final_state = result
            display = None

        break
    
    console.print("[green]感谢使用ContestTrade![/green]")

@app.command()
def config():
    """显示当前配置"""
    try:
        if cfg is None:
            console.print("[red]配置模块导入失败[/red]")
            raise typer.Exit(1)
            
        console.print("[bold blue]ContestTrade 配置信息[/bold blue]")
        console.print("="*50)
        
        console.print(f"\n[bold]LLM配置:[/bold]")
        console.print(f"  模型: {cfg.llm.get('model_name', 'N/A')}")
        console.print(f"  基础URL: {cfg.llm.get('base_url', 'N/A')}")
        
        # Data Analysis Agent配置
        console.print(f"\n[bold]Data Analysis Agent配置:[/bold]")
        for i, agent_config in enumerate(cfg.data_agents_config, 1):
            console.print(f"  {i}. {agent_config.get('agent_name', 'N/A')}")
            console.print(f"     数据源: {', '.join(agent_config.get('data_source_list', []))}")
        
        # Research Agent配置
        console.print(f"\n[bold]Research Agent配置:[/bold]")
        console.print(f"  最大反应步骤: {cfg.research_agent_config.get('max_react_step', 'N/A')}")
        console.print(f"  输出语言: {cfg.research_agent_config.get('output_language', 'N/A')}")
        console.print(f"  工具数量: {len(cfg.research_agent_config.get('tools', []))}")
        
    except Exception as e:
        console.print(f"[red]配置加载失败: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def invest():
    """智能投资系统：综合买入分析 + 持仓监控 + 智能建议"""
    console.print("[bold blue]🎯 ContestTrade 智能投资系统[/bold blue]")
    console.print("=" * 60)
    
    try:
        workspace_dir = str(PROJECT_ROOT / "agents_workspace")
        
        # 获取触发时间
        trigger_time = get_trigger_time()
        console.print(f"[dim]分析时间: {trigger_time}[/dim]")
        
        # 验证服务
        if not validate_required_services():
            console.print("[red]❌ 服务验证失败[/red]")
            raise typer.Exit(1)
        
        # 启动智能投资顾问
        from .smart_advisor import SmartInvestmentAdvisor
        advisor = SmartInvestmentAdvisor(workspace_dir)
        
        console.print("\n[bold green]🚀 启动智能投资分析...[/bold green]")
        
        # 运行综合投资分析
        result = asyncio.run(advisor.run_comprehensive_analysis(trigger_time))
        
        if result:
            console.print("\n[bold green]✅ 智能分析完成！[/bold green]")
            
            # 询问是否进行选股
            portfolio_analysis = result.get("portfolio_analysis", {})
            market_opportunities = result.get("market_opportunities", {})
            recommendations = result.get("recommendations", {})
            
            # 检查是否有高置信度机会
            high_conf_opportunities = market_opportunities.get("high_confidence", [])
            
            if high_conf_opportunities:
                if typer.confirm(f"\n发现 {len(high_conf_opportunities)} 个高置信度投资机会，是否选股建仓？"):
                    # 准备买入信号格式
                    buy_signals = []
                    for opp in high_conf_opportunities[:5]:  # 最多显示5个
                        buy_signals.append({
                            'symbol_code': opp.get('symbol_code', 'N/A'),
                            'symbol_name': opp.get('symbol_name', 'N/A'),
                            'action': opp.get('final_action', 'buy'),
                            'probability': int(opp.get('final_confidence', 0.5) * 100),
                            'evidence_list': [{
                                'description': f"综合评分: {opp.get('final_confidence', 0.5):.2f}，智能推荐",
                                'from_source': 'SmartAdvisor',
                                'time': trigger_time
                            }]
                        })
                    
                    # 启动选股界面
                    selected_position_ids = interactive_stock_selection(buy_signals, workspace_dir)
                    
                    if selected_position_ids:
                        console.print(f"\n[green]✅ 成功建仓 {len(selected_position_ids)} 只股票！[/green]")
                        console.print("[dim]💡 提示：使用 'python -m cli.main monitor' 命令进行每日监控[/dim]")
            
            console.print(f"\n[dim]💾 详细报告已保存到: agents_workspace/results/[/dim]")
            console.print(f"[dim]📊 使用 'python -m cli.main portfolio' 管理持仓[/dim]")
            console.print(f"[dim]🔍 使用 'python -m cli.main monitor' 监控持仓[/dim]")
        else:
            console.print("\n[yellow]📊 智能分析未完成，请稍后重试[/yellow]")
        
    except Exception as e:
        console.print(f"[red]智能投资系统运行错误: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def monitor():
    """每日持仓监控"""
    console.print("[bold blue]🔍 ContestTrade 每日持仓监控[/bold blue]")
    console.print("=" * 50)
    
    try:
        workspace_dir = str(PROJECT_ROOT / "agents_workspace")
        
        # 检查是否有持仓
        portfolio_manager = PortfolioManager(workspace_dir)
        active_positions = portfolio_manager.get_active_positions()
        
        if not active_positions:
            console.print("[yellow]没有发现活跃持仓，请先运行分析并选股建仓[/yellow]")
            console.print("[dim]提示：运行 'python -m cli.main run' 进行股票分析和选股[/dim]")
            raise typer.Exit(0)
        
        console.print(f"[green]发现 {len(active_positions)} 个活跃持仓[/green]")
        
        # 创建监控器并运行每日分析
        monitor = DailyMonitor(workspace_dir)
        analyses, sell_signals = monitor.run_daily_analysis()
        
        # 处理紧急信号
        urgent_signals = [s for s in sell_signals if s.urgency in ["immediate", "urgent"]]
        if urgent_signals:
            console.print(f"\n[bold red]🚨 发现 {len(urgent_signals)} 个紧急信号！[/bold red]")
            for signal in urgent_signals:
                urgency_color = "red" if signal.urgency == "immediate" else "yellow"
                console.print(f"[{urgency_color}]- {signal.symbol_name}: {signal.reasons[0]}[/{urgency_color}]")
        
        # 显示总结
        console.print(f"\n[bold green]✅ 监控完成[/bold green]")
        console.print(f"生成 {len(analyses)} 个分析结果，{len(sell_signals)} 个信号")
        
        # 询问是否查看详细报告
        if sell_signals and input("\n是否查看详细卖出建议？(y/n): ").strip().lower() == 'y':
            display_sell_signals(sell_signals)
        
    except Exception as e:
        console.print(f"[red]监控过程中出现错误: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def portfolio():
    """查看投资组合状态"""
    console.print("[bold blue]📊 ContestTrade 投资组合[/bold blue]")
    console.print("=" * 50)
    
    try:
        workspace_dir = str(PROJECT_ROOT / "agents_workspace")
        portfolio_manager = PortfolioManager(workspace_dir)
        
        # 获取投资组合摘要
        summary = portfolio_manager.get_portfolio_summary()
        
        if summary.total_positions == 0:
            console.print("[yellow]当前没有持仓[/yellow]")
            console.print("[dim]提示：运行 'python -m cli.main run' 进行股票分析和选股[/dim]")
            return
        
        console.print(f"[bold]持仓总览[/bold]")
        console.print(f"持仓数量: {summary.total_positions}")
        console.print(f"总成本: ¥{summary.total_cost:,.2f}")
        console.print(f"当前市值: ¥{summary.current_value:,.2f}")
        console.print(f"总收益: ¥{summary.total_return:+,.2f}")
        console.print(f"收益率: {summary.return_rate:+.2f}%")
        
        console.print(f"\n[bold]持仓明细[/bold]")
        for i, position in enumerate(summary.positions, 1):
            console.print(f"{i:2d}. {position.symbol_name} ({position.symbol})")
            console.print(f"    数量: {position.quantity:,}股 @ ¥{position.buy_price:.2f}")
            console.print(f"    买入日期: {position.buy_date}")
            console.print(f"    总成本: ¥{position.total_cost:,.2f}")
        
        console.print(f"\n最后更新: {summary.last_updated}")
        
    except Exception as e:
        console.print(f"[red]查看投资组合时出现错误: {e}[/red]")
        raise typer.Exit(1)

def display_sell_signals(sell_signals):
    """显示卖出信号详情"""
    console.print("\n[bold blue]📋 卖出建议详情[/bold blue]")
    console.print("=" * 60)
    
    for signal in sell_signals:
        urgency_color = {
            "immediate": "red",
            "urgent": "yellow", 
            "normal": "green",
            "watch": "blue"
        }.get(signal.urgency, "white")
        
        console.print(f"\n[bold]{signal.symbol_name} ({signal.symbol})[/bold]")
        console.print(f"信号类型: [{urgency_color}]{signal.signal_type}[/{urgency_color}]")
        console.print(f"紧急程度: [{urgency_color}]{signal.urgency}[/{urgency_color}]")
        console.print(f"置信度: {signal.confidence:.0f}%")
        console.print(f"建议动作: {signal.target_action}")
        
        if signal.suggested_portion > 0:
            console.print(f"建议卖出比例: {signal.suggested_portion * 100:.0f}%")
        
        console.print("主要原因:")
        for reason in signal.reasons:
            console.print(f"  - {reason}")
        
        if signal.target_price:
            console.print(f"目标价格: ¥{signal.target_price:.2f}")
        if signal.stop_loss_price:
            console.print(f"止损价格: ¥{signal.stop_loss_price:.2f}")


@app.command()
def version():
    """显示版本信息"""
    console.print("[bold blue]ContestTrade[/bold blue]")
    console.print("基于内部竞赛机制的Multi-Agent交易系统")
    console.print("Multi-Agent Trading System Based on Internal Contest Mechanism")
    console.print(f"版本: 2.0 - 智能投资顾问版")
    console.print(f"\n[bold]集成功能:[/bold]")
    console.print("• 🧠 智能投资顾问（已集成到 run 命令）")
    console.print("• 📊 实时投资组合监控")
    console.print("• 💡 智能投资建议")
    console.print("• 🎨 三列豪华界面")
    console.print("• 🔄 统一投资系统 (invest)")
    console.print("• 💼 持仓组合管理 (portfolio)")
    console.print("• 🔍 每日监控系统 (monitor)")

if __name__ == "__main__":
    app()