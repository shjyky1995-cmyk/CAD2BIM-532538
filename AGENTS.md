# CAD2BIM 项目入口（Agent 与开发者协作规范）

处理天池 532538 的建模、评测、提交或赛制问题，优先按需读 [本地赛题规则与提交清单](docs/CAD2BIM_天池赛题规则与提交清单.md)，日常开发无需重复浏览官网。具体题目再读该数据集下的 `<题号>/instruction.md`。样题和初赛的同号题属于不同工程。

遇到官方更新、规则歧义、需要核实最新信息或用户要求查原文时，查文末对应的官方来源，核实变更后同步更新规则文件与核对日期。区分官方要求、当题特例和本地评测假设。

## 仓库结构速查

- `启动工作台.bat`：Windows 双击一键启动 3D 验收与调试工作台（调用 `scripts/start_workbench.ps1`，监听 `http://127.0.0.1:8765/`）。
- `CAD2BIM_Start/cad2bim/`：核心生产建模、几何 QA、模型无关 LLM 适配与本地 3D 评测代码（当前主线 `v0.7.1`）。
- `CAD2BIM_Start/workbench/`：离线 3D 可视化工作台（HTTP 服务 + Three.js 前端 + 楼梯对照脚本）。
- `CAD2BIM_Start/preflight.py`：初赛 `submission.zip` 官方格式与可解析三维 `Body` 预检工具。
- `CAD2BIM_Start/v03/`、`CAD2BIM_Start/explore/`、`CAD2BIM_Start/legacy/v01/`：历史版本与早期原型，保留兼容路径，非必要不改。
- `docs/`：赛题规则、架构交接、独立核验及实验报告（核心交接见 [docs/CAD2BIM_项目框架与交接.md](docs/CAD2BIM_项目框架与交接.md)）。
- `scripts/`：工作台启动、一键全量单测（`run_tests.ps1`）与 DeepSeek 环境变量配置脚本。
- **本地忽略目录（禁止入库）**：`AI4E-2026-sample-cad2bim/`、`AI4E-2026-preliminary-cad2bim/`、`downloads/`、`CAD2BIM_Start/local/`。

## 核心红线与架构约束

1. **确定性几何优先 + 模型无关**：核心精度与复现率必须由通用 CAD 几何规则保证，不依赖单一特定大模型；在线 LLM 适配层需保持 OpenAI 兼容可切换（默认离线）。
2. **严格反作弊**：严禁按题号硬编码坐标/答案，严禁在识图、建模或 LLM 请求中读取 `reference.ifc`（`reference.ifc` 仅限独立评测器与工作台只读参考叠加使用）。
3. **禁止提交敏感与大数据文件**：严禁将原始赛题图纸、参考 IFC、运行产物 `local/`、压缩包或任何 API Key 提交到 Git。

## 开发与提交前必检

改动代码后，请先在仓库根目录运行一键离线回归测试（共 92 项用例）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

多人或多 Agent 并行开发时，请从 `main` 切出独立分支（如 `feat/<topic>` 或 `fix/<topic>`）工作，保持单次提交职责单一，避免直接覆盖基线产物目录（如 `CAD2BIM_Start/local/v05_final`）。
