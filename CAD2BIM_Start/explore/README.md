# CAD2BIM 个人探索 0.2

保留原启动程序及旧实验结果。在两个已解压的 AI4E-2026 数据目录的同级放置 CAD2BIM_Start，代码位于其下的 explore。使用 Python 3.13，路径由脚本位置确定。原始输入只读，输出位于 CAD2BIM_Start/local/explore，按 sample、preliminary 和三位编号分开。重复运行更新本版同名输出。正式提交前请另建流程。

在项目根目录 PowerShell 中执行以下命令。当前机器已具备依赖，无需重新安装。

```powershell
python -m pip install -r CAD2BIM_Start/explore/requirements.txt
python CAD2BIM_Start/explore/run.py --jobs 3 --qa
```

仅研究候选时省去 --qa。已有缓存时可以追加 --cache，程序将核对 30 张原图的 SHA-256。当前流程专为本批 30 张输入做完整性检查。程序按证据匹配，不使用题号选择楼层、图层或坐标。对照页按样题编号显示诊断文字。未定位输入会让批处理停在定位环节，可单独检查 view.json。新批次须另设输出目录并调整完整性检查。

## 文件定位

| 程序 | 同题目录下的主要输出 |
|---|---|
| scan.py | architecture.json、structure.json 及压缩几何缓存。L、P、C、O、T 表示线、开放多段线、闭合多段线、圆、文字 |
| locate.py | view.json 含候选排序、原点、顺时针旋转次数、配对证据和两向轴距偏差 |
| evidence.py | lines.json、semantics.json 含裁剪到视图的线段、层类型和文本标高候选 |
| semantic.py | ai_request.json 及可选模型复核结果。默认不调用任何服务 |
| build.py | preview.json 及公开样题 preview.ifc，使用建筑图 |
| align.py、fuse.py | structure_options.json、fused.json、样题 fused.ifc。采用 0 至 2500 mm 等高试验棱柱 |
| evaluate.py、checks.py、report.py | 三截面误差、回归检查和离线对照页。独立评测才读样题参考 IFC |

## 可选模型

每题的 ai_request.json 仅给出受限证据。配置本机能够接收 POST /v1/chat/completions 并返回 choices[0].message.content JSON 文本的模型服务后，可显式运行下列命令，端口和模型名替换为实际配置。该接口连接 127.0.0.1，不跟随重定向，不包含密钥。使用前核实本地后端不会转发数据，遵守赛题数据使用限制。

```powershell
python CAD2BIM_Start/explore/semantic.py --port 端口号 --model 模型名
```

默认批处理只生成请求文件。本次会话选出的两个响应保存在本机对应题目的 ai_review_response.json，可用 python CAD2BIM_Start/explore/semantic.py --replay 复核。独立模型输出写到 ai_local_response.json 和 ai_local_checks.json。该步骤只把混合图层送回程序匹配，不改变正式结果。相同轮廓在多个标高重复时必须再定位视图。

打包版只含源码、模板、依赖和个人研究报告，不含比赛图纸、参考数据、响应记录或模型。已将原始数据及带截面的对照页面留在项目本地。
