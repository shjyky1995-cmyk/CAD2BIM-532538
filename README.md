# CAD2BIM（天池 532538：基于 CAD 图纸的 BIM 重建）

第二届国际工程智能大赛 · 工程智能图模 CAD+ 赛道参赛代码仓库。核心架构为 **确定性 CAD 几何引擎 + 确定性几何 QA + 模型无关的条款、视图、楼梯与 QA 复核 + 本地离线 3D 验收工作台**。

当前版本 **v0.7.1**。参见 [v0.6 变更记录](docs/CAD2BIM_v06_修订复审与变更记录.md) 与 [v0.7.1 变更与核验](docs/CAD2BIM_v07_变更与核验.md)。离线模式默认核验楼梯尺寸，可选 `--envelope-trial` 启用 v0.7.1 栏杆、板厚、基础与屋面确定性复核；在线大模型模式需显式开启。

## 一键打开 3D 工作台

最简单的方式：**在文件资源管理器中直接双击根目录的 [`启动工作台.bat`](启动工作台.bat)**。

- 如果工作台尚未运行：自动拉起本地服务并打开浏览器 `http://127.0.0.1:8765/`（请保持弹出的终端窗口开启，按 `Ctrl+C` 或关闭窗口停止服务）。
- 如果工作台已在运行：直接复用已有服务并在浏览器打开工作台页面。
- 自定义端口或挂载外部目录（PowerShell）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_workbench.ps1 -Port 8766 -ResultsRoot 'D:\你的实验目录'
```

详细操作说明见 [CAD2BIM_Start/workbench/README.md](CAD2BIM_Start/workbench/README.md)。

## 目录结构

```text
.
├── 启动工作台.bat                  # 一键双击启动 3D 验收工作台
├── README.md                       # 本文件：项目入口与快速上手
├── AGENTS.md                       # AI Agent 与协作者统一工作规范
├── .gitignore / .gitattributes     # Git 忽略规则（隔离赛题数据、产物与密钥）与换行符规范
├── docs/                           # 赛题规则、项目交接、独立核验与实验报告
│   ├── CAD2BIM_天池赛题规则与提交清单.md
│   ├── CAD2BIM_项目框架与交接.md
│   ├── CAD2BIM_v04_独立复核与修复清单.md
│   ├── CAD2BIM_v05_独立核验.md
│   └── CAD2BIM_Flash1214_楼梯复核与实测.md
├── scripts/                        # 启动、测试与环境辅助脚本
│   ├── start_workbench.ps1         # 工作台 PowerShell 启动脚本
│   ├── run_tests.ps1               # 一键运行全部 92 项离线单元测试
│   ├── 配置DeepSeek.ps1            # 将 DEEPSEEK_API_KEY 写入 Windows 用户环境变量
│   └── 检查DeepSeek.ps1            # 检查环境变量是否已配置（不回显密钥）
└── CAD2BIM_Start/                  # 核心代码与工具（目录名保留以兼容所有相对路径）
    ├── cad2bim/                    # 核心生产建模、QA、LLM 适配与本地 3D 评测引擎
    ├── workbench/                  # 离线 3D 可视化验收与调试工作台（含内置 Three.js r170）
    ├── preflight.py                # 初赛 submission.zip 官方格式与三维 Body 预检脚本
    ├── requirements.txt            # Python 依赖（Python 3.13 已验证）
    ├── v03/                        # 历史 v0.3 基线与测试
    ├── explore/                    # 历史 CAD 探索工具
    └── legacy/v01/                 # Day-1 早期原型脚本归档
```

以下本地目录与大文件已由 `.gitignore` 自动隔离，**不入 Git 仓库**：
- `AI4E-2026-sample-cad2bim/`、`AI4E-2026-preliminary-cad2bim/`：官方解压后的赛题数据（需放在仓库根目录，供建模程序与工作台读取）。
- `downloads/`：原始下载压缩包归档。
- `CAD2BIM_Start/local/`：本地建模结果、缓存、评测报告与提交包（如 `v05_final/preliminary/submission.zip`）。

## 常用命令（PowerShell 5.1）

### 1. 安装依赖

```powershell
python -m pip install -r CAD2BIM_Start/requirements.txt
```

### 2. 运行全部离线测试（92 项）

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

### 3. 命令行批量建模与本地 3D 评测

```powershell
# 公开样题 001-005 离线建模（v0.7.1）+ 本地 3D 评测
python -X utf8 CAD2BIM_Start/cad2bim/run.py --dataset sample --out-root CAD2BIM_Start/local/exp_sample --envelope-trial --eval

# 初赛 001-010 离线建模（v0.7.1）+ 打包 submission.zip
python -X utf8 CAD2BIM_Start/cad2bim/run.py --dataset preliminary --out-root CAD2BIM_Start/local/exp_prelim --envelope-trial --zip

# 官方提交包预检
python -X utf8 CAD2BIM_Start/preflight.py CAD2BIM_Start/local/exp_prelim/preliminary/submission.zip
```

### 4. 配置大模型密钥（可选，仅在线复核时需要）

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\配置DeepSeek.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\检查DeepSeek.ps1
```

密钥仅保存在当前 Windows 用户环境变量中，绝不写入仓库文件。

## Git 协作约定

1. `main` 分支保持随时可运行、92 项离线测试全绿。
2. 新功能或修复请另建分支开发（例如 `git checkout -b fix/stair-dimensions`），自测通过后再合并回 `main`。
3. 严禁 `git add -f` 强行提交 `AI4E-2026-*`、`downloads/`、`CAD2BIM_Start/local/`、`.ifc`、`.dxf`、`.zip` 或任何密钥文件。
