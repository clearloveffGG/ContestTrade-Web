---
name: trading-dashboard
status: backlog
created: 2025-09-06T05:30:09Z
progress: 0%
prd: .claude/prds/trading-dashboard.md
github: [Will be updated when synced to GitHub]
---

# Epic: Trading Dashboard

## Overview

将现有的ContestTrade CLI应用改造为基于FastAPI + Vue.js的Web应用，保留多智能体竞争机制的核心逻辑，通过现代Web技术提供实时监控、智能投资信号生成和投资组合管理功能。重点是复用现有的智能体架构，最小化代码变更，通过Web界面和数据持久化提升用户体验。

## Architecture Decisions

**核心技术选型**：
- **后端**: FastAPI - 异步支持，与现有Python代码无缝集成，自动API文档
- **前端**: Vue.js - 渐进式框架，组件化开发，易于集成WebSocket
- **数据库**: SQLite (开发) / PostgreSQL (生产) - 渐进式升级，支持事务和复杂查询
- **实时通信**: WebSocket - 实现智能体状态和投资信号的实时推送
- **部署**: Docker - 容器化部署，环境一致性保证

**设计模式选择**：
- **适配器模式**: 将现有CLI逻辑适配为Web API，最小化代码重构
- **观察者模式**: 智能体状态变化通过WebSocket实时通知前端
- **仓储模式**: 抽象数据访问层，支持SQLite到PostgreSQL的平滑迁移

## Technical Approach

### Backend Services

**核心API服务 (FastAPI)**:
- `/api/agents` - 智能体状态管理和监控
- `/api/signals` - 投资信号CRUD和筛选
- `/api/portfolio` - 投资组合管理
- `/api/analysis` - 触发智能体分析流程
- `/ws/updates` - WebSocket实时数据推送

**数据模型设计**:
```sql
-- 智能体运行记录
agents_runs (id, agent_type, status, start_time, end_time, config)

-- 投资信号
investment_signals (id, stock_code, signal_type, confidence, reasoning, created_at, agent_run_id)

-- 投资组合
portfolios (id, stock_code, quantity, buy_price, buy_date, status, notes)

-- 历史价格快照
price_snapshots (id, stock_code, price, timestamp, portfolio_id)
```

**业务逻辑组件**:
- `AgentOrchestrator` - 复用现有的智能体编排逻辑
- `SignalProcessor` - 信号处理和存储
- `PortfolioManager` - 投资组合计算和管理
- `DataSourceManager` - 新闻源和数据源集成

### Frontend Components

**主要页面组件**:
- `DashboardView` - 实时监控主界面，三栏布局
- `SignalsView` - 投资信号列表和详情
- `PortfolioView` - 投资组合管理
- `HistoryView` - 历史数据和回测分析

**核心UI组件**:
- `AgentStatusPanel` - 智能体运行状态显示
- `SignalCard` - 投资信号卡片组件
- `StockChart` - 股票价格走势图
- `PortfolioSummary` - 投资组合总览

**状态管理**:
- Pinia - Vue3状态管理，管理全局状态
- 实时数据通过WebSocket更新状态
- 本地存储用于用户界面偏好设置

### Infrastructure

**容器化部署**:
- 多阶段Docker构建：开发环境 + 生产环境
- Docker Compose - 本地开发环境一键启动
- 环境变量配置：数据库连接、API密钥、智能体配置

**数据持久化**:
- SQLite - 开发和小规模部署
- PostgreSQL - 生产环境，支持并发和复杂查询
- 数据迁移脚本 - 平滑的数据库升级路径

## Implementation Strategy

**开发阶段**:

1. **Phase 1: 核心后端 (2周)**
   - 数据模型设计和迁移脚本
   - FastAPI基础框架和核心API
   - 现有智能体逻辑的Web适配

2. **Phase 2: 实时通信 (1周)**
   - WebSocket集成和消息协议设计
   - 智能体状态实时推送机制

3. **Phase 3: 前端界面 (2周)**
   - Vue.js项目搭建和核心组件开发
   - 实时监控界面和投资信号展示

4. **Phase 4: 投资组合管理 (1周)**
   - 投资组合CRUD功能
   - 卖出建议和风险分析

**风险缓解**:
- 现有逻辑保持独立，通过适配器接入，避免破坏稳定功能
- 数据库设计支持版本迁移，避免数据丢失
- WebSocket连接异常时的降级策略（轮询机制）

**测试策略**:
- 单元测试：核心业务逻辑和数据处理
- 集成测试：API接口和数据库交互
- E2E测试：关键用户流程的自动化测试

## Task Breakdown Preview

高级任务分类，总共8个主要任务：

- [ ] **Backend Core**: FastAPI项目搭建、数据模型设计、核心API开发
- [ ] **Agent Integration**: 现有智能体逻辑的Web适配和编排服务
- [ ] **Database Setup**: SQLite/PostgreSQL配置、迁移脚本、数据访问层
- [ ] **WebSocket Service**: 实时通信服务、消息协议、连接管理
- [ ] **Frontend Core**: Vue.js项目搭建、核心组件开发、路由配置
- [ ] **Real-time UI**: 实时监控界面、智能体状态显示、信号推送
- [ ] **Portfolio Management**: 投资组合界面、CRUD功能、卖出建议
- [ ] **Deployment**: Docker配置、环境变量管理、部署文档

## Dependencies

**外部服务依赖**:
- AkShare API - A股数据获取，现有依赖保持不变
- OpenAI兼容API - 智能体推理服务 (DeepSeek/智谱AI)
- 扩展新闻源 - 东方财富、金融界等新闻API

**内部依赖**:
- 现有ContestTrade核心逻辑 - 智能体实现和数据处理
- LangGraph工作流 - 智能体编排和状态管理
- Rich终端输出 - 需要适配为结构化数据输出

**开发环境依赖**:
- Docker和Docker Compose
- Node.js 16+ 和 npm/yarn
- Python 3.10+ 和现有依赖包

## Success Criteria (Technical)

**性能基准**:
- API响应时间 < 200ms (90th percentile)
- WebSocket消息延迟 < 500ms
- 页面首次加载时间 < 3秒
- 智能体分析完成时间保持在10分钟内

**质量门控**:
- 代码覆盖率 > 80% (核心业务逻辑)
- 零安全漏洞 (OWASP扫描)
- 移动端响应式设计兼容性
- 跨浏览器兼容性 (Chrome, Firefox, Safari)

**验收标准**:
- 100%保留现有CLI功能特性
- 实时监控界面正确显示智能体状态
- 投资组合计算精度99.9%
- 历史数据完整性验证通过

## Estimated Effort

**整体时间线**: 6-8周 (MVP版本)

**资源需求**:
- 1名全栈开发者
- 服务器资源：4核8GB内存足够
- 开发环境：Docker环境 + 现代IDE

**关键路径项目**:
1. 智能体逻辑Web适配 (关键，影响所有后续开发)
2. 实时通信机制 (关键，用户体验核心)
3. 数据模型设计 (关键，影响功能扩展性)

**里程碑**:
- Week 2: 核心API和数据模型完成
- Week 4: 前端基础界面和实时通信完成
- Week 6: 投资组合管理功能完成
- Week 8: Docker部署和文档完成

## Tasks Created
- [ ] 001.md - Backend Core Setup (parallel: true, 16-20h)
- [ ] 002.md - Database Setup (parallel: false, depends_on: [001], 12-16h)
- [ ] 003.md - Agent Integration (parallel: false, depends_on: [001], 20-24h)
- [ ] 004.md - WebSocket Service (parallel: false, depends_on: [003], 14-18h)
- [ ] 005.md - Frontend Core (parallel: true, 18-22h)
- [ ] 006.md - Real-time UI (parallel: false, depends_on: [004, 005], 20-26h)
- [ ] 007.md - Portfolio Management (parallel: false, depends_on: [002, 006], 28-35h)
- [ ] 008.md - Deployment (parallel: false, depends_on: [001, 002, 003, 004, 005], 18-24h)

Total tasks: 8
Parallel tasks: 2 (001, 005)
Sequential tasks: 6
Estimated total effort: 146-185 hours (18-23 工作日)