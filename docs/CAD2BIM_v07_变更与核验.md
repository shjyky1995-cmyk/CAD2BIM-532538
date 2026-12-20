# CAD2BIM v0.7.1 变更与核验记录

2026-12-20 · 基线为 `de69b34`（v0.6）。本版本在 v0.6 基础上增加可选确定性几何与外围构件复核模块（`--envelope-trial`）及楼梯剖面视觉复核实验入口（`--stair-experiment`），默认离线运行，不改变无开关时的基线行为。

## 一、核心代码增量

| 文件 | 变更内容 |
|---|---|
| `CAD2BIM_Start/cad2bim/envelope.py` | 新增确定性图纸复核模块：`hip_roof`（双脊/多坡屋面与随坡斜梁）、`footings`（独基集中标注引线与多柱联基）、`select_foundations`（排除同坐标重合异楼基础图）、`verify_base`（抗水板/基础顶标高对齐与显式筏板恢复）、`general_depth`（常规板厚/叠合板厚说明优先于局部杂项）、`isolate`（隔离主轴网外既有建筑/雨棚详图）、`perimeter`/`stepped_roof`（女儿墙顶标高与高低跨屋面）、`elevator_cap`（电梯井屋面板与井壁）、`towers`（机房层刚体偏移交叉验证）、`balcony_guards`/`ramp_guards`（阳台回折栏杆与室外坡道扶手） |
| `CAD2BIM_Start/cad2bim/stair_vision.py` | 新增可选楼梯剖面局部渲染与多跑/到层平台核验实验模块（`--stair-experiment off\|rules\|text\|vision\|replay`，默认 `off`） |
| `CAD2BIM_Start/cad2bim/ifc_writer.py` | 新增 `_pitched_rep` 支持坡屋面板与随坡斜梁的局部正交坐标系斜向拉伸（`IfcExtrudedAreaSolid`） |
| `CAD2BIM_Start/cad2bim/extract_structure.py`、`pipeline.py`、`run.py` | 接入 `--envelope-trial` 与 `--stair-experiment` 命令行参数并落盘 `qa_report["experiments"]` |
| `CAD2BIM_Start/workbench/server.py`、`static/app.js`、`static/index.html`、`test_workbench.py` | 工作台新增 `v0.7.1 · 栏杆、板、基础与屋面复核` 勾选框、默认优先定位 `v071_final` 成果目录、诊断页与导出清单展示 `v0.7` 复核记录 |
| `CAD2BIM_Start/cad2bim/test_v07.py`、`scripts/run_tests.ps1` | 新增 10 项 v0.7/v0.7.1 离线回归测试（全仓回归测试增至 **92 项**） |
| `CAD2BIM_Start/requirements.txt` | 新增 `Pillow==13.0.0`（用于楼梯局部剖面渲染） |

## 二、公开样题 001–005 离线评测对照（统一 v7 评测器，0.05 m 容差）

所有分数均来自独立三维点集 F1 评测器，0 Schema 错误、0 几何三角化报错。

| 样题 | v0.5 离线 (`v05_final`) | v0.6 离线 (`v06_final`) | **v0.7.1 纯离线 (`v071_final`)** | 较 v0.6 | 较 v0.5 | v0.7 组合含 `004` 视觉回放 (`v07_release`) |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 79.1245 | 79.1245 | **78.5392** | -0.5853 | -0.5853 | 78.5340 |
| 002 | 83.2225 | 83.5432 | **84.3709** | +0.8277 | +1.1484 | 84.2950 |
| 003 | 84.9588 | 84.9588 | **85.2033** | +0.2445 | +0.2445 | 85.2033 |
| 004 | 82.5269 | 82.5269 | **83.6244** | +1.0975 | +1.0975 | 86.0072 |
| 005 | 77.5906 | 84.4439 | **86.0607** | +1.6168 | +8.4701 | 85.9935 |
| **五题均分** | **81.4847** | **82.9195** | **83.5597** | **+0.6402** | **+2.0750** | **84.0066** |

- **样题 001 说明**：`hip_roof` + `general_depth` 使梁 F1 由 `0.871 → 0.891`、板/屋面 F1 由 `0.818 → 0.871`（单看该两项净涨 `+0.91` 分至 `80.04`）；栏杆 F1 由 `0.394 → 0.273` 是因 `balcony_guards` 按建筑图纸与 `1.20 m` 说明补建了 4 段阳台栏杆，而样题 001 参考模型将阳台玻璃栏板归为 `IfcCurtainWall` 所致。在初赛 10 题中 `balcony_guards` 均未误触发。
- **样题 002 / 005 坡道扶手增益**：`v0.7.1` 新增 `ramp_guards` 在 002 与 005 上分别按 `1:15`/`1:12` 坡度、下箭与室外标高补建坡道扶手，使 `002`（`84.30 → 84.37`）与 `005`（`85.99 → 86.06`）在 `v0.7` 基础上继续稳步提分。

## 三、初赛 001–010 打包与核验摘要（`local/v071_final/preliminary/submission.zip`）

- **提交包位置**：`CAD2BIM_Start/local/v071_final/preliminary/submission.zip`（`7,869,289` 字节，约 `7.50 MB`，SHA256：`9930d236727029193cec2a260e2e70fa985ea70c7003be04761bc7f5998d3b2f`）。
- **合规与质量全检**：
  - 压缩包根目录扁平存放 `001.ifc`–`010.ifc` 共 10 个文件，ZIP 完整性检查无损坏，10 份文件与各自目录 `.ifc` 逐字节一致。
  - 10/10 为有效 `IFC4`（`MILLI` 毫米单位），`ifcopenshell.validate` Schema 报错均为 `0`，总计 **45,180 个可读三维 Body**，`0` 个退化拉伸深度，全部 10 题八大类均非零。
  - `preflight.py` 预检通过（见 [preflight.log](../CAD2BIM_Start/local/v071_final/preflight.log)），完整校对摘要见 [upload_check.json](../CAD2BIM_Start/local/v071_final/upload_check.json)。
- **相对 v0.6 的四项初赛确定性改进（其余 6 题几何保持一致）**：
  - **初赛 005**：`verify_base` 按抗水板与基础顶标高说明将基础顶由 `-5900 mm` 校正至 `-5450 mm`（同步调整 69 个基础实体与 52 根底柱，`unverified_column_bases = 0`）。
  - **初赛 006**：`select_foundations` 排除同轴框重合异楼基础图 `S09`；`footings` 按 `DJj01–17` 引线恢复 22 处独基实厚（`600–950 mm`）；`general_depth` 修正屋面板厚 `110 → 120 mm`（`separated_groups = 0`、`unverified_column_bases = 0`）。
  - **初赛 009**：`verify_base` 按 `S07` 显式筏板底 `-1.900 m` / 厚 `500 mm` 找回 `582.32 m²` 筏板基础（净扣重体 `571.07 m²`），底柱未核验数由 **60 降至 8**。
  - **初赛 010**：`general_depth` 按叠合板说明修正 F2–RF 常规板厚 `180/150 → 130 mm`（保留局部显式 `150/160 mm` 板格）。

## 四、复跑与测试命令

```powershell
# 全仓 92 项离线回归测试
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1

# 公开样题 v0.7.1 离线建模 + 3D 评测
python -X utf8 CAD2BIM_Start/cad2bim/run.py --dataset sample --out-root CAD2BIM_Start/local/check_v071 --envelope-trial --eval

# 初赛 10 题 v0.7.1 离线建模 + 打包 + 预检
python -X utf8 CAD2BIM_Start/cad2bim/run.py --dataset preliminary --out-root CAD2BIM_Start/local/check_v071 --envelope-trial --zip
python -X utf8 CAD2BIM_Start/preflight.py CAD2BIM_Start/local/check_v071/preliminary/submission.zip
```
