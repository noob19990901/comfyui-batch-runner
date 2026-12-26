# ComfyUI Batch Runner

本机 ComfyUI 批量生成、故障恢复与人工选稿工具。用同一工作流比较不同参数，按批次追溯每张 PNG 的输入、执行状态和审核决定。

## 离线演示

在仓库根目录运行。需要 Python 3.10 或更新版本。运行时只用标准库，本机模拟服务使用临时回环端口。

```bat
set "PYTHONPATH=src"
python -B -X utf8 -m comfyui_batch_runner demo
python -B -X utf8 -m unittest discover -s tests -v
```

以上环境变量写法适用于 cmd。PowerShell 对应写法为 `$env:PYTHONPATH = 'src'`，Bash 为 `export PYTHONPATH=src`。

演示先提交六项，其中两项注入执行失败。续跑只重提这两项，总计八次提交。每项最终都有一张附嵌工作流元数据的模拟色块 PNG。命令输出批次 ID、数据库和导出路径。默认写入 `demo-output/`，可用 `--output` 指定目录。直接打开导出的 `review.html` 就能离线看图和对照参数，旁边还有 `report.md` 和 `report.json`。

## 接入真实 ComfyUI

使用已启动的本机 ComfyUI 和从界面导出的 **API 格式**工作流，确保所需模型和节点可用。公开示例使用基础节点，检查点文件名示例可按本机模型修改。示例矩阵将三组种子与两组 CFG 组合成六项，按 CFG 分组对比。批次文件也支持简易 YAML。可用 `--case` 重复传入单项 JSON 参数对象，例如把 `7.seed` 设置为指定种子。

```text
python -B -X utf8 -m comfyui_batch_runner run examples/public_workflow.json --batch examples/public_batch.json --server http://127.0.0.1:8188
python -B -X utf8 -m comfyui_batch_runner status
python -B -X utf8 -m comfyui_batch_runner status --run-id RUN_ID
python -B -X utf8 -m comfyui_batch_runner resume RUN_ID
python -B -X utf8 -m comfyui_batch_runner resume RUN_ID --retry-missing
python -B -X utf8 -m comfyui_batch_runner resume RUN_ID --retry-unknown
python -B -X utf8 -m comfyui_batch_runner inspect-png PATH_TO_PNG
python -B -X utf8 -m comfyui_batch_runner serve RUN_ID
python -B -X utf8 -m comfyui_batch_runner export-review RUN_ID --output batch-output/review
```

把 `RUN_ID` 换成 `run` 输出的批次 ID。执行命令只要仍有未成功项就会给出非零退出码和批次摘要。默认数据库是 `batch-output/batch.sqlite3`，各批次命令可用同一个 `--db` 路径指定其他数据库。对演示批次做人工审核时，用 `serve RUN_ID --db demo-output/batch.sqlite3`，然后打开终端显示的本机地址。可保存保留、淘汰、待定、问题标签和备注，再导出报告。

`status` 按创建时间从新到旧列出库内批次，显示批次 ID、服务地址、工作流哈希、批次指纹和总项数。`status --run-id RUN_ID` 和 `status RUN_ID` 都输出指定批次的详情。

### 上传参考图

在 `LoadImage.image` 或 `LoadImageMask.image` 中用 `@file:` 指定图片，例如 `"10.image": "@file:public_reference.png"`。上传前会检查 PNG、JPEG 或 WEBP 文件头。`--batch` 中的相对路径以配置文件所在目录为基准，`--case` 中的相对路径以运行命令的目录为基准。使用绝对路径或目录外图片时，给 `run` 加上 `--allow-external-inputs`。示例需要本机可用的检查点，可按实际文件名修改工作流。

```text
python -B -X utf8 -m comfyui_batch_runner run examples/public_img2img_workflow.json --batch examples/public_img2img_batch.json --server http://127.0.0.1:8188
```

Runner 以内容 SHA-256 命名参考图，单次批次执行内复用同内容、同上传子目录的上传结果，使用服务端返回的文件名和子目录填入工作流。SQLite 逐项、逐次记录完整输入血缘。报告和审核页用安全标签显示本地路径，Markdown 还逐次列出各次尝试的远端名。审核页下载的是保留像素的脱敏 PNG，带原始元数据的 PNG 可从本机产物目录取得。同一路径的文件字节变更后，再次 `run` 会创建新批次。上传失败可用 `resume` 重试，旧批次提交未完成项前会重新核对原始 SHA-256，文件被替换时须恢复原字节才能续跑该项。

### 二维对照与统计

在批次配置中用 `"grid_axes": ["7.seed", "7.cfg"]` 指定行和列。省略时，至少有两个变化参数的批次会采用前两个变化参数。在线审核页和离线 `review.html` 都显示二维网格，每个单元格可列出多项，包含可用的缩略图、运行状态和人工决定。点击项目可跳到分组详情，在线页可在那里填写人工审核。

报告按批次和参数组统计已记录的尝试耗时，包含失败和重试，汇总最小值、平均值、最大值和累计值。`report.md` 还列出每项的批量参数、输入血缘和尝试历史。显存数据来自 `/system_stats`，在批次和尝试前后以及较长的轮询期间采样。摘要按设备显示总量、最近可用、最低可用和采样峰值占用（总量减去可用量）。仅合并类型、已知编号和名称都一致的设备采样，身份不明的记录逐条展示。采样可能错过瞬时峰值，缺少数据时显示为未知。可用 `--min-vram-mib` 设置提交前的空闲显存阈值。

## 数据流与取舍

API 工作流 + 参数矩阵 → 展开有效工作流并做 HTTP 健康检查 → 写入 SQLite（WAL）→ HTTP 提交、轮询与下载 → 按批次、序号和尝试次数保存 PNG 及 SHA-256 → 离线对比页、人工审核和报告。参数快照包含有效输入、种子、采样参数、模型及可识别的 LoRA。旧图缺失的元数据会标记为缺失。

- **同批幂等。** 同一数据库中，批次指纹由原始 API 工作流和去重后的有效项目指纹决定。有参考图时，项目指纹还包含输入路径、目标节点及字段、输入 SHA-256。参数排列次序及重复配置不影响指纹。重复 `run` 默认复用最早的同指纹批次，继续处理待提交项或查询运行中的任务，普通失败项交给 `resume`。需要重新生成整批时，在原 `run` 命令末尾加 `--force-new`。
- **续跑与重试。** `resume` 会核验成品哈希，重试普通失败项并处理待提交项。仍在执行的项使用已保存的 `prompt_id` 查询原任务。`--retry-missing` 也可重做缺失、被修改或元数据冲突的成品。对缺失或被修改的成品，把原始字节恢复到原路径后，续跑校验通过即可恢复成功状态，无需提交。提交或取回结果不明的项应先人工核实，确认需要重提后使用 `--retry-unknown`。
- **执行留痕。** SQLite 的 `item_attempts` 按项记录每次执行的序号、`prompt_id`、状态、错误和节点错误、起止时间、耗时及成品信息。重试成功后仍可追溯首次故障。详情和导出报告可查看尝试历史、首个记录到的错误与累计执行耗时。
- **采样器与提示词解析。** `SamplerCustomAdvanced` 沿连接读取种子、引导器、采样器、调度器及其可识别的输入。参数快照和 PNG 检查支持多节点提示词拼接，并按采样路径识别直接关联的模型和 LoRA。无法从元数据确认的字段标为缺失。
- **异常成品与人工审核。** PNG 元数据与提交工作流或参数冲突时，原图作为证据保存，项目标为 `artifact_mismatch`。参考图核验使用 PNG 内嵌的 `prompt`，对照提交时的节点、字段和远端文件名。参考图证据缺失时保留 PNG，元数据标为 `missing`，项目以 `reference_unverified` 结算为失败。ComfyUI 返回部分节点错误时，项目可标为 `partial_error`，已经取回的有效 PNG 和节点错误供排查。上述项目均不可标为保留，画面质量仍由人工判断。

## 验证范围

- **已实机验证（本机 ComfyUI 0.38.2，RTX 4070 Laptop 8 GB）**。
  - 文生图基线：使用 `animayume_v15Base` 完成 4 张 1024×1024 文生图，`resume` 重复提交 0 次，`inspect-png` 还原了多节点拼接提示词；实机发现 `AnimaTEModel_` 经 `ConditioningConcat` 拼接会引发场景提示词漂移，改为单 `CLIPTextEncode` 后准确出图。
  - 图生图批处理（`examples/anima_img2img_workflow.json`）：2×2 参数矩阵（2 张参考图 × 2 档 CFG）经 `/upload/image` 内容寻址去重仅上传 2 次（4 项全成功，约 147.7 秒），`resume` 额外提交 0 次；删除第 2 项成品后执行 `resume --retry-missing` 仅重跑第 2 项（36.5 秒，4 项累计执行次数 `1 / 2 / 1 / 1`，最终 4 张 PNG 哈希与库内记录全部一致）；修改参考图字节后重跑自动生成新批次与新 SHA-256 血缘。`/system_stats` 采样峰值显存占用 5887.4 MiB（系统显存峰值 6886 MiB），退出后显存释放。
- **已模拟 HTTP 验证**。29 项自动化测试全部通过，覆盖 `/upload/image` 参考图上传去重和血缘、目录/节点/文件头与错配图校验、输入变更另建批次、上传失败与删图续跑、二维对比网格和脱敏审核导出、显存采样（含设备编号区分）与耗时摘要、HTTP 503 读体超时结算，以及已有的批处理、断点续跑、PNG 元数据和导出。独立离线 `demo` 共提交 8 次，首轮成功 4 项，续跑重提 2 项，最终成功 6 项。
- **待验**。使用同一工作流和小批参数对比手工与工具流程的完整效率计时（记录准备、提交、查看、选稿和导出的人工步骤数、操作时间与总耗时），以及真实批次中完成人工选稿留用率统计。
