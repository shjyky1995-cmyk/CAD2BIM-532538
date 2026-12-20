# CAD2BIM 项目框架与交接

2026-12-20　｜　v0.5　｜　天池 532538　｜　[本地赛题规则与提交清单](CAD2BIM_天池赛题规则与提交清单.md)

## 1　总体架构与定位

项目根目录为 `G:\bim大赛`，主生产代码位于 `CAD2BIM_Start/cad2bim/`。系统面向天池 532538「CAD2BIM」自动三维建筑建模评测，端到端读取各题 `instruction.md`、`input/architecture.dxf`、`input/structure.dxf`，全自动生成满足 `IFC4` 规范、带明确毫米 SI 长度单位与封闭三维 `Body` 实体的八大类整楼 BIM 模型（梁、板/基础/屋面、柱、墙、门、窗与幕墙、楼梯、栏杆）。

**核心技术路线：确定性几何引擎 + 确定性几何 QA + 模型无关两阶段大模型适配层**

- **确定性 CAD 几何引擎（核心精度底座）**：毫米级轴网配准、多视图语义切分、楼层标高图与门窗表解析、八大类建筑/结构三维实体提取、预导出精确重体去重和 `IFC4` 写出全部由确定性算法完成，核心精度与可复现性不依赖任何在线大模型。
- **确定性几何 QA（`qa_checks.py`）**：对每题输出 `diagnostics.json`，逐视图核算独立长轴线残差与 `>50 mm` 告警、未分类/未使用视图及原因、逐层构件来源与梁顶标高/柱竖向区间分布、精确重复实体抑制数、缺失类/高区漏归检查以及 DXF 外参层与未处理图元统计。
- **模型无关两阶段大模型接口（`llm_review.py`）**：默认完全离线，当前默认对接 DeepSeek，支持通过命令行参数或 `CAD2BIM_LLM_*` 环境变量零改动切换至复赛内网指定国产 OpenAI 兼容大模型（内置 `deepseek`、`qwen/dashscope`、`zhipu/glm`、`moonshot`、`openai_compat` 预设）。
  - **阶段一（可选建模前歧义视图语义消歧）**：仅在开启 `--live-llm` 且存在含有效图元的 `unknown` 视图或未解析符号标高时触发；只发送脱敏的图层特征、图名目录线索与楼层标高表，要求严格 JSON 输出，并通过确定性证据与几何验证门禁（所引证据须原文命中图纸文字、标高须落入楼层图误差内、禁止将 `S-AZ`/`GBZ` 剪力墙暗柱误判为独立框架柱，且永不修改坐标与尺寸）。
  - **阶段二（可选建模后几何 QA 复核）**：基于 `qa_checks.py` 生成的真实确定性几何检查事实（轴线残差、逐层覆盖缺口、未使用视图、重体抑制、DXF 审计）进行异常解释与优先级排序，严格校对 Fact ID 防幻觉，自动脱敏密钥并按请求哈希缓存。
- **严格反作弊隔离**：主建模、QA 与 LLM 模块严格只读 `instruction.md`、`input/architecture.dxf`、`input/structure.dxf`，绝不读取或引用 `reference.ifc`（由 AST 静态单测强制守护），无任何题号分支或答案硬编码；`evaluator.py` 仅作独立评测使用。

## 2　模块职责与数据流

```mermaid
flowchart TD
    A["instruction.md + architecture.dxf + structure.dxf"] --> B["scanner.py: DXF 全图元扫描与外参层规范化"]
    B --> C["views.py: 主轴网定位、多视图切分、长轴线精配准与图名解析"]
    C --> D["elevations.py: 多层标高图、完成面差值与门窗表解析"]
    D --> E["llm_review.py 阶段一: 可选歧义视图消歧 (默认离线, 证据门禁)"]
    E --> G1["extract_structure.py: 柱与梁优先提取 (16G101 简写/原位优先/共线传递)"]
    G1 --> F["extract_architecture.py: 墙/洞口(窗顶平梁底对齐)/门/窗幕/多跑楼梯/栏杆"]
    F --> G2["extract_structure.py: 分板格板厚/h=0 开洞/楼屋面板/条基独基桩基"]
    G1 --> H["qa_checks.py: 保守精确重体去重"]
    F --> H
    G2 --> H
    H --> I["ifc_writer.py: IFC4 封闭三维 Body 实体导出 + Schema 校验"]
    I --> J["qa_checks.py: 确定性几何 QA 报告 diagnostics.json"]
    J --> K["llm_review.py 阶段二: 可选几何 QA 复核 (默认离线)"]
    I --> L["evaluator.py: 独立 8 类 3D 空间点集 F1 评测 (仅样题)"]
```

| 路径（相对 `CAD2BIM_Start`） | 职责 |
|---|---|
| `cad2bim/instruction_parser.py` | 解析题面原点轴线、正方向轴对、轴距及地上/地下基准换算 |
| `cad2bim/scanner.py` | 扫描 LINE/LWPOLYLINE（含圆弧凸度）/ARC/CIRCLE/TEXT/MTEXT/DIM/HATCH/SOLID/LEADER/INSERT（`scan_v3` 缓存，纳入标注/填充/引线层），规范化外参层名并统计未处理图元 |
| `cad2bim/views.py` | 旋转不变主轴网定位、多区长轴线重叠上限（≤12 m）与 ±650 mm 伸缩缝错位轴号吸附、独立长轴线原点精修与锁定残差核算、跨度一致重编号轴网对齐、正小数标高与 `标高Hm` 图名解析、防火分区/楼电梯/锚栓隔离 |
| `cad2bim/elevations.py` | 建筑/结构/立剖面联合标高图（主屋面与局部高出机房/小屋面分离）、完成面高差、基础顶/底标高角色判别、门窗表解析（区分显式窗台与默认值，过滤配电箱表）与 1:50 局部重叠视图去重 |
| `cad2bim/geometry_utils.py` | 视图裁剪旋转变换、平行线段配对、真实 IoU 多边形去重（保护嵌套独基与底板） |
| `cad2bim/extract_architecture.py` | 带开洞墙体、跨专业梁底窗顶对齐（`窗顶平梁底` 防梁窗冲突且不误生低窗台护栏）、单/双/推拉门窗与独立幕墙、双跑/三跑楼梯（跨层模板传播保留目标层有效剖切梯段）及平台梁、低窗台/外挑/靠墙扶手/休息平台窗栏杆与首层室外单线坡道边过滤 |
| `cad2bim/extract_structure.py` | 独立柱与多区标高区间解析（防高区柱漏归低层）、16G101 梁平法解析（简写复标回查、多行堆叠 `(±x.xxx)` 1 对 1 绑定、原位标注优先、共线连续梁传递与集中标注优先回退）、分板格 `h=NNN` 变厚与上层 `h=0` 板洞扣除（排除钢筋 `@200` 干扰）、空心板/屋面板/地下室筏板/圆形桩基提取 |
| `cad2bim/qa_checks.py` | 预导出保守精确重体去重与全量确定性几何诊断报告（`diagnostics.json`，兼容扫描器 `lines`/`polylines` 结构以真实统计图层与图元数） |
| `cad2bim/ifc_writer.py` | 写出合规 `IFC4`（毫米 SI 单位、封闭 `Body` 几何、楼梯聚合子件与门窗尺寸属性） |
| `cad2bim/llm_review.py` | 模型无关 OpenAI 兼容两阶段 LLM 适配器（默认离线、密钥脱敏、哈希缓存、严格 Schema 与证据门禁） |
| `cad2bim/pipeline.py`、`run.py` | 端到端单题/全集编排、完整性校验（缺题/失败不伪报全集均分）及一键 `submission.zip` 打包 |
| `cad2bim/evaluator.py` | 独立 8 类 0.05 m 容差三维点集 F1 评测器（v7 缓存：线程确定性、IFC 继承分类、无 `FillsVoids` 宿主墙中面回退、局部方向封闭 Gabriel 栏杆 0.20 m 补缝） |
| `cad2bim/test_cad2bim.py`、`v03/test_v03.py` | 离线单元与回归测试套件（含反作弊 AST 审计与评测器探针测试） |
| `preflight.py` | 提交包官方格式与可解析三维 `Body` 预检工具 |

## 3　验证基线与对照结果

保留 `CAD2BIM_Start/local/v04/` 与 `CAD2BIM_Start/local/audit_1220/` 作为历史基线，本轮最终产出位于 `CAD2BIM_Start/local/v05_final/`。为保证严格同口径对比，将 v04 历史基线 IFC（`local/v04/sample`）与 v05 最终版 IFC（`local/v05_final/sample`）统一置于同一固定版 v05 评测器（`pts_v7`）下独立评测（同时说明：在 7 个非栏杆类别上 `pts_v6` 与 `pts_v7` 误差 `≤0.0004`，本轮新增提分主要来自梁、窗、板、墙几何精度提升而非评测器差异）：

### 公开样题 001–005（0.05 m 容差，55 mm 采样间距，统一 `pts_v7` 口径）

| 模型版本 | 历史 v04 评测器 (`pts_v6`) | 统一 v05 评测器 (`pts_v7`) | 相对 v04 净提升（同口径 `pts_v7`） |
|---|---:|---:|---:|
| v04 基线 (`local/v04/sample`) | **73.17 / 100** | **73.86 / 100** (`eval_v05_on_v04_baseline.json`) | — |
| v05 最终版 (`local/v05_final/sample`) | —（旧版二进制已由 v7 替换；7 非栏杆类不变） | **81.48 / 100** (`eval_3d_report.json`) | **+7.62** |

| 样题 | v04 (`pts_v7`) | v05 (`pts_v7`) | 梁 | 板基屋 | 柱 | 墙 | 门 | 窗幕 | 梯 | 栏 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 71.40 | **79.12** | .871 | .818 | .978 | .841 | .948 | .727 | .754 | .394 |
| 002 | 77.64 | **83.22** | .894 | .777 | .913 | .914 | .982 | .913 | .658 | .607 |
| 003 | 79.33 | **84.96** | .864 | .656 | .967 | .891 | .934 | .968 | .906 | .609 |
| 004 | 71.03 | **82.53** | .877 | .777 | .901 | .906 | .948 | .895 | .542 | .758 |
| 005 | 69.93 | **77.59** | .809 | .766 | .948 | .881 | .985 | .885 | .433 | .500 |
| **平均** | **73.86** | **81.48** | **.863** | **.759** | **.942** | **.887** | **.959** | **.878** | **.659** | **.573** |

### 初赛 001–010 核验摘要（无参考真值，不估算榜分）

- 10/10 生成有效 `IFC4`，`ifcopenshell.validate` 零 Schema 报错，`preflight.py` 通过 `CAD2BIM_Start/local/v05_final/preliminary/submission.zip` 全量校验（共 **45,217 个可读三维 Body**），八大类全部非零。
- 全部 10 题**有效结构视图与主楼建筑平面视图轴线残差 `>50 mm` 数为 0**（仅 `007` 已去重的 3 张 `1:50` 局部放大图及未使用的 `unknown`/`arch_stair_detail` 详图带告警）。
- 重点审计项均已修复：
  - **005 轴网与楼梯**：全部 15 张有效建筑视图与 24 张有效结构视图独立轴线最大残差 **0.00 mm**（消除原 `(+155, -239) mm` 错位）；地下室至六层连续恢复 66 个楼梯子件与 83 段栏杆；防火分区图已隔离。
  - **003 标高与梁柱**：二层完成面标高恢复 3600 mm，梁由 106 恢复至 586（覆盖 `-0.05` 至 `17.95 m` 全层），柱 124 根清晰归层。
  - **007 正标高梁图**：梁由 95 恢复至 497（覆盖 `-1.50` 至屋面各层），板/基 107，柱 212。
  - **008 坐标对齐、标准层与非门窗表**：修复 Y 向 400 mm 共识偏移（建筑与结构主视图轴线残差降至 **0.00 mm**）；`标高Hm` 解析出 6/9/12/15 m 标准层梁板，梁由 146 增至 403；配电箱表已拒收（`dw_schedule_count=0`）；`楼电梯` 局部视图已隔离；`S-AZ`/`GBZ` 剪力墙暗柱未被误导为独立柱。
  - **009 / 010 柱段归层**：009 高区墙柱图恢复（柱 363→418，最大残差 `0.001 mm`）；010 地下一层与五~八层柱段精确归层，消除高区柱向低层泄漏。
  - **精确重体去重**：对 10 份最终 IFC 按世界坐标顶点多重集（保留至 `0.001 mm`）独立复验，精确重复 Body 实体由 v04 的 **370 个** 降至 **0 个**（所有抑制明细均记入 `diagnostics.json`）。

## 4　复跑命令与大模型配置

依赖清单见 `CAD2BIM_Start/requirements.txt`（已补齐 `shapely==2.1.2`）。在项目根目录 `G:\bim大赛` 执行：

```powershell
# 一键运行全部离线单元测试（共 67 项：cad2bim 40 + workbench 8 + stair_review 10 + v03 9）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1

# 启动本地 3D 验收与调试工作台（或直接双击根目录 启动工作台.bat）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_workbench.ps1

# 公开样题重建 + 独立 8 类 3D 评测（默认完全离线）
python CAD2BIM_Start/cad2bim/run.py --dataset sample --out-root CAD2BIM_Start/local/v05_final --eval

# 初赛 10 题重建 + 打包提交包 + 官方预检
python CAD2BIM_Start/cad2bim/run.py --dataset preliminary --out-root CAD2BIM_Start/local/v05_final --zip
python CAD2BIM_Start/preflight.py CAD2BIM_Start/local/v05_final/preliminary/submission.zip
```

### 模型无关大模型切换方式（复赛内网适配）

默认完全离线（即使本机已配置 API Key 也不会自动发起请求）。如需开启两阶段 LLM 能力，显式传入 `--live-llm`：

```powershell
# 1. 使用默认 DeepSeek（读取 DEEPSEEK_API_KEY）
python CAD2BIM_Start/cad2bim/run.py --dataset sample --case 001 --live-llm

# 2. 切换国产预设（如通义千问 / 智谱 GLM / Moonshot）
python CAD2BIM_Start/cad2bim/run.py --dataset sample --case 001 --live-llm --llm-provider qwen

# 3. 切换复赛内网任意 OpenAI 兼容端点（零代码修改）
$env:CAD2BIM_LLM_PROVIDER = "openai_compat"
$env:CAD2BIM_LLM_BASE_URL = "http://<内网网关>/v1/chat/completions"
$env:CAD2BIM_LLM_MODEL = "<指定模型名>"
$env:CAD2BIM_LLM_API_KEY_ENV = "FINALS_LLM_API_KEY"
python CAD2BIM_Start/cad2bim/run.py --dataset preliminary --live-llm
```

## 5　已知边界与后续关注点

- **在线 LLM 联调**：本轮已对两阶段接口的离线模式、模拟传输、缓存命中、幻觉证据拒收、`S-AZ` 暗柱保护与密钥脱敏完成单元测试，未对外部真实付费 API 发起在线调用。
- **样题薄弱项余量**：样题 `005` 楼梯 CAD 平面图二至四层实际绘出 11 踏（12 步×150 mm = 1800 mm）而参考模型沿用 13 踏口径，且 `S10` 梁图图纸明注 `标高20.400` 而参考模型顶部梁偏高，系统遵循忠实于 CAD 原则未做硬编码补偿；样题 `001` 窗幕（.727）与栏杆（.394）核心差值来自参考模型将阳台玻璃栏板归为 `IfcCurtainWall` 而赛题规则归为 `IfcRailing`；样题 `002` 五层 5.35 m 超高层三折双跑楼梯与样题 `003` 首层/屋面面层厚度口径差异仍有通用规则演进空间。
- **初赛未标注图幅与剪力墙体系**：如初赛 `008` 的 `S01`/`S02` 视口下方缺少主图名（仅目录表列出）、`S03/S07/S10/S13` 仅有少量框架柱且主体为剪力墙结构，离线模式下由 `diagnostics.json` 明确记录为未分类视图与稀疏柱提示，供阶段一在线 LLM 消歧或规则扩展继续跟进。
- **本地评测器口径**：`evaluator.py` 已修复线程确定性、`*StandardCase` 继承、宿主墙中面回退和局部方向 0.20 m 栏杆补缝，但本地评测仅代表对公开规则的工程近似，最终成绩以天池官方评测环境为准。

## 6　v0.6 与 v0.7.1 实施情况

**当前最新交接入口**　[v0.7.1 变更与核验记录](CAD2BIM_v07_变更与核验.md)（样题纯离线均分 **83.56 / 100**、全仓 **92 项**离线测试全绿、初赛 `v071_final/preliminary/submission.zip` 已过预检与逐字节校验）及 [v0.6 修订复审与变更记录](CAD2BIM_v06_修订复审与变更记录.md)（样题离线均分 82.92）。上文为 v0.5 历史记录。以下保留原计划作为对照。

- **问题排查底稿（GPT）**：[CAD2BIM_v05_三维问题与修复方案_Gemini复核稿.md](CAD2BIM_v05_三维问题与修复方案_Gemini复核稿.md)（系统梳理 P01–P22 三维空间与规则问题）。
- **独立复核与大模型协同方案（Gemini，已复审）**：[CAD2BIM_v06_独立复核与大模型协同修复方案_供GPT审阅.md](CAD2BIM_v06_独立复核与大模型协同修复方案_供GPT审阅.md)。核心演进方向：
  1. **确定性底座先止血提分**：修复 P08 基础梁误成板、P05 轴气泡单环拦截、P04 6/6 柱 5× 放大框、P15 无窗号默认窗高 `1800 mm` 污染与数据流对齐、P17 短栏杆阈值冲突、P20 楼梯原生 `dimensions` + 旋转修正并解除 `live_llm` 门控默认离线启用。
  2. **大模型升级为“L1–L4 四触点模型无关协同架构”**：修复 `llm_review.py`/`pipeline.py` 6 处短板（补齐 `arch_roof`/`arch_interior`/`struct_shear_wall` 枚举、喂入视口内文字与轴网残差、Stage 1 移至 `storey_graph` 构建前、缓存哈希纳入端点、新增 `decision_log.json`），将 LLM 精准用于 **L1 总说明策略结构化（P16/P14/P07–P09）**、**L2 无标题视图与疑似套图消歧（P09/P10/P12）**、**L3 多候选冲突仲裁（P20/P02/P10/P04）**、**L4 拓扑 QA 闭环复核与有界可逆动作（P21/P22）**；坚持“零几何编造、原文引用+确定性硬门禁、离线零退化、三组对照（G0/G1/G2）验净增益”。
