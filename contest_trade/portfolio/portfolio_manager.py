"""
投资组合管理器
管理用户手动选择的持仓股票
"""
import json
import uuid
from pathlib import Path
from datetime import datetime, date
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

@dataclass
class Position:
    """持仓信息"""
    position_id: str
    symbol: str
    symbol_name: str
    buy_price: float
    quantity: int
    buy_date: str
    buy_reason: str  # 原始买入建议的理由
    original_signal: Dict  # 原始买入信号的完整信息
    status: str = "active"  # active, sold, partial_sold
    
    @property
    def total_cost(self) -> float:
        return self.buy_price * self.quantity
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Position':
        return cls(**data)


@dataclass
class PortfolioSummary:
    """投资组合摘要"""
    total_positions: int
    total_cost: float
    current_value: float
    total_return: float
    return_rate: float
    positions: List[Position]
    last_updated: str


class PortfolioManager:
    """投资组合管理器"""
    
    def __init__(self, workspace_dir: str):
        self.workspace_dir = Path(workspace_dir)
        self.portfolio_dir = self.workspace_dir / "portfolio"
        self.portfolio_dir.mkdir(parents=True, exist_ok=True)
        
        self.positions_file = self.portfolio_dir / "positions.json"
        self.history_file = self.portfolio_dir / "trade_history.json"
    
    def add_position(self, symbol: str, symbol_name: str, buy_price: float, 
                    quantity: int, buy_reason: str, original_signal: Dict) -> str:
        """
        添加新持仓
        
        Args:
            symbol: 股票代码
            symbol_name: 股票名称  
            buy_price: 买入价格
            quantity: 买入数量
            buy_reason: 买入理由
            original_signal: 原始买入信号
            
        Returns:
            str: 持仓ID
        """
        position_id = str(uuid.uuid4())[:8]
        
        position = Position(
            position_id=position_id,
            symbol=symbol,
            symbol_name=symbol_name,
            buy_price=buy_price,
            quantity=quantity,
            buy_date=date.today().isoformat(),
            buy_reason=buy_reason,
            original_signal=original_signal,
            status="active"
        )
        
        # 保存持仓
        positions = self._load_positions()
        positions[position_id] = position.to_dict()
        self._save_positions(positions)
        
        # 记录交易历史
        self._record_trade_history("BUY", position)
        
        print(f"✅ 已添加持仓: {symbol_name} ({symbol}), 数量: {quantity}, 价格: ¥{buy_price}")
        return position_id
    
    def get_active_positions(self) -> List[Position]:
        """获取所有活跃持仓"""
        positions_data = self._load_positions()
        active_positions = []
        
        for pos_data in positions_data.values():
            if pos_data.get('status') == 'active':
                active_positions.append(Position.from_dict(pos_data))
        
        return active_positions
    
    def get_position(self, position_id: str) -> Optional[Position]:
        """根据ID获取特定持仓"""
        positions_data = self._load_positions()
        pos_data = positions_data.get(position_id)
        
        if pos_data:
            return Position.from_dict(pos_data)
        return None
    
    def update_position_status(self, position_id: str, new_status: str):
        """更新持仓状态"""
        positions = self._load_positions()
        if position_id in positions:
            positions[position_id]['status'] = new_status
            self._save_positions(positions)
    
    def sell_position(self, position_id: str, sell_price: float, 
                     sell_quantity: int, sell_reason: str) -> bool:
        """
        卖出持仓（支持部分卖出）
        
        Args:
            position_id: 持仓ID
            sell_price: 卖出价格
            sell_quantity: 卖出数量
            sell_reason: 卖出理由
            
        Returns:
            bool: 是否成功
        """
        position = self.get_position(position_id)
        if not position:
            return False
        
        if sell_quantity > position.quantity:
            print(f"❌ 卖出数量({sell_quantity})超过持仓数量({position.quantity})")
            return False
        
        # 更新持仓
        positions = self._load_positions()
        if sell_quantity == position.quantity:
            # 全部卖出
            positions[position_id]['status'] = 'sold'
        else:
            # 部分卖出
            positions[position_id]['quantity'] -= sell_quantity
            positions[position_id]['status'] = 'partial_sold'
        
        self._save_positions(positions)
        
        # 记录交易历史
        self._record_sell_history(position, sell_price, sell_quantity, sell_reason)
        
        profit_loss = (sell_price - position.buy_price) * sell_quantity
        return_rate = (profit_loss / (position.buy_price * sell_quantity)) * 100
        
        print(f"✅ 已卖出: {position.symbol_name} ({position.symbol})")
        print(f"   卖出数量: {sell_quantity}, 价格: ¥{sell_price}")
        print(f"   盈亏: ¥{profit_loss:.2f} ({return_rate:+.2f}%)")
        
        return True
    
    def get_portfolio_summary(self, current_prices: Dict[str, float] = None) -> PortfolioSummary:
        """
        获取投资组合摘要
        
        Args:
            current_prices: 当前股票价格字典 {symbol: price}
            
        Returns:
            PortfolioSummary: 组合摘要
        """
        active_positions = self.get_active_positions()
        
        if not active_positions:
            return PortfolioSummary(
                total_positions=0,
                total_cost=0.0,
                current_value=0.0,
                total_return=0.0,
                return_rate=0.0,
                positions=[],
                last_updated=datetime.now().isoformat()
            )
        
        total_cost = sum(pos.total_cost for pos in active_positions)
        
        # 计算当前市值
        if current_prices:
            current_value = 0.0
            for pos in active_positions:
                current_price = current_prices.get(pos.symbol, pos.buy_price)
                current_value += current_price * pos.quantity
        else:
            current_value = total_cost  # 无当前价格时使用成本价
        
        total_return = current_value - total_cost
        return_rate = (total_return / total_cost * 100) if total_cost > 0 else 0.0
        
        return PortfolioSummary(
            total_positions=len(active_positions),
            total_cost=total_cost,
            current_value=current_value,
            total_return=total_return,
            return_rate=return_rate,
            positions=active_positions,
            last_updated=datetime.now().isoformat()
        )
    
    def _load_positions(self) -> Dict:
        """加载持仓数据"""
        if not self.positions_file.exists():
            return {}
        
        try:
            with open(self.positions_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ 加载持仓数据失败: {e}")
            return {}
    
    def _save_positions(self, positions: Dict):
        """保存持仓数据"""
        try:
            with open(self.positions_file, 'w', encoding='utf-8') as f:
                json.dump(positions, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"❌ 保存持仓数据失败: {e}")
    
    def _record_trade_history(self, action: str, position: Position):
        """记录交易历史"""
        history = self._load_trade_history()
        
        record = {
            "trade_id": str(uuid.uuid4())[:8],
            "position_id": position.position_id,
            "action": action,
            "symbol": position.symbol,
            "symbol_name": position.symbol_name,
            "price": position.buy_price,
            "quantity": position.quantity,
            "date": datetime.now().isoformat(),
            "reason": position.buy_reason
        }
        
        history.append(record)
        self._save_trade_history(history)
    
    def _record_sell_history(self, position: Position, sell_price: float, 
                           sell_quantity: int, sell_reason: str):
        """记录卖出历史"""
        history = self._load_trade_history()
        
        profit_loss = (sell_price - position.buy_price) * sell_quantity
        return_rate = (profit_loss / (position.buy_price * sell_quantity)) * 100
        
        record = {
            "trade_id": str(uuid.uuid4())[:8],
            "position_id": position.position_id,
            "action": "SELL",
            "symbol": position.symbol,
            "symbol_name": position.symbol_name,
            "buy_price": position.buy_price,
            "sell_price": sell_price,
            "quantity": sell_quantity,
            "profit_loss": profit_loss,
            "return_rate": return_rate,
            "date": datetime.now().isoformat(),
            "reason": sell_reason
        }
        
        history.append(record)
        self._save_trade_history(history)
    
    def _load_trade_history(self) -> List[Dict]:
        """加载交易历史"""
        if not self.history_file.exists():
            return []
        
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ 加载交易历史失败: {e}")
            return []
    
    def _save_trade_history(self, history: List[Dict]):
        """保存交易历史"""
        try:
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"❌ 保存交易历史失败: {e}")


def interactive_stock_selection(buy_signals: List[Dict], workspace_dir: str) -> List[str]:
    """
    交互式选股界面
    从买入建议中选择2只股票
    
    Args:
        buy_signals: 买入信号列表
        workspace_dir: 工作目录
        
    Returns:
        List[str]: 选中的持仓ID列表
    """
    if not buy_signals:
        print("❌ 没有可选择的股票")
        return []
    
    print("\n🎯 系统推荐的投资机会:")
    print("=" * 60)
    
    # 显示所有推荐
    for i, signal in enumerate(buy_signals, 1):
        symbol_name = signal.get('symbol_name', 'N/A')
        symbol_code = signal.get('symbol_code', 'N/A') 
        action = signal.get('action', 'N/A')
        probability = signal.get('probability', 'N/A')
        
        print(f"{i:2d}. {symbol_name} ({symbol_code})")
        print(f"    推荐动作: {action} | 概率: {probability}%")
        
        # 显示主要理由
        evidence_list = signal.get('evidence_list', [])
        if evidence_list and len(evidence_list) > 0:
            main_reason = evidence_list[0].get('description', '暂无详细理由')[:60]
            print(f"    主要理由: {main_reason}...")
        
        print()
    
    print(f"请从上述 {len(buy_signals)} 个推荐中选择 2 只股票:")
    print("输入格式: 1,3 (选择第1和第3只) 或 1 3 (空格分隔)")
    
    portfolio_manager = PortfolioManager(workspace_dir)
    selected_position_ids = []
    
    while len(selected_position_ids) < 2:
        try:
            user_input = input(f"\n请选择第{len(selected_position_ids)+1}只股票 (输入序号): ").strip()
            
            if not user_input:
                continue
                
            # 解析输入
            if ',' in user_input:
                indices = [int(x.strip()) for x in user_input.split(',')]
            else:
                indices = [int(x.strip()) for x in user_input.split()]
            
            for idx in indices:
                if 1 <= idx <= len(buy_signals) and len(selected_position_ids) < 2:
                    signal = buy_signals[idx - 1]
                    
                    symbol = signal.get('symbol_code', '')
                    symbol_name = signal.get('symbol_name', '')
                    
                    # 获取用户输入的买入信息
                    print(f"\n选择了: {symbol_name} ({symbol})")
                    
                    try:
                        buy_price = float(input("请输入实际买入价格 (元): "))
                        quantity = int(input("请输入买入数量 (股): "))
                        
                        # 生成买入理由
                        evidence_list = signal.get('evidence_list', [])
                        buy_reason = f"基于ContestTrade推荐，概率: {signal.get('probability', 'N/A')}%"
                        if evidence_list:
                            buy_reason += f", 主要理由: {evidence_list[0].get('description', '暂无')[:50]}"
                        
                        # 添加到持仓
                        position_id = portfolio_manager.add_position(
                            symbol=symbol,
                            symbol_name=symbol_name,
                            buy_price=buy_price,
                            quantity=quantity,
                            buy_reason=buy_reason,
                            original_signal=signal
                        )
                        
                        selected_position_ids.append(position_id)
                        
                    except ValueError:
                        print("❌ 输入格式错误，请输入有效的数字")
                        continue
                        
                elif idx < 1 or idx > len(buy_signals):
                    print(f"❌ 序号 {idx} 超出范围，请输入 1-{len(buy_signals)}")
                
                if len(selected_position_ids) >= 2:
                    break
                    
        except ValueError:
            print("❌ 输入格式错误，请输入有效的序号")
        except KeyboardInterrupt:
            print("\n\n⚠️  用户取消选择")
            return []
    
    print(f"\n✅ 成功添加 {len(selected_position_ids)} 只股票到持仓")
    
    # 显示持仓摘要
    summary = portfolio_manager.get_portfolio_summary()
    print(f"\n📊 当前持仓摘要:")
    print(f"   总持仓: {summary.total_positions} 只")
    print(f"   总成本: ¥{summary.total_cost:,.2f}")
    
    for pos in summary.positions:
        print(f"   - {pos.symbol_name}: {pos.quantity}股 @ ¥{pos.buy_price}")
    
    return selected_position_ids


if __name__ == "__main__":
    # 测试代码
    pm = PortfolioManager("./test_workspace")
    
    # 模拟买入信号
    test_signal = {
        "symbol_code": "000001.SZ",
        "symbol_name": "平安银行",
        "action": "buy",
        "probability": 75,
        "evidence_list": [{"description": "基本面良好，估值合理"}]
    }
    
    # 添加持仓
    pos_id = pm.add_position(
        symbol="000001.SZ",
        symbol_name="平安银行", 
        buy_price=10.50,
        quantity=1000,
        buy_reason="ContestTrade推荐",
        original_signal=test_signal
    )
    
    # 查看摘要
    summary = pm.get_portfolio_summary()
    print(f"持仓摘要: {summary.total_positions} 只，总成本 ¥{summary.total_cost}")