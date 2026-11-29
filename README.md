# 随手拍 · 工地安全隐患反馈与整改管理

用户通过网页拍照、上传施工照片或咨询安全规范。系统识别图片中的多条隐患，经独立审核后生成整改工单；安全员在工作台核查、编辑、确认下发，并完成整改复核。支持隐患红框、Word 导出和打印。

题目要求中的文档、录屏等请前往/docs文件夹中查看。

技术栈：Python 3.10+、Flask、SQLite、HTML/CSS/JavaScript、Pillow、python-docx；通过本机 Ollama 调用大模型。

GitHub链接： https://github.com/Zeitung24/construction_site_safety_inspection.git

目前本GitHub库属于private，如需访问请联系作者：zhangzetong2023@163.com

## 主要文件

| 文件或目录 | 功能 |
| --- | --- |
| [app.py](app.py) | 网站入口：公众提交、安全员登录、后台任务、记录查询和工单接口。 |
| [hazard_recognizer.py](hazard_recognizer.py) | 图片识别入口、Ollama 客户端、隐患证据校验和规范规则。 |
| [person_evidence.py](person_evidence.py) | 逐人人物证据、可见程度校验，以及 P01/P02/P03 隐患与人物编号的关联。 |
| [audit_agent.py](audit_agent.py) | 审核 Agent 的提示词、反证校验和争议裁决协议。 |
| [work_orders.py](work_orders.py) | 工单生成、编辑、期限计算、确认下发、整改复核和 Word 导出。 |
| [hazard_annotations.py](hazard_annotations.py) | 隐患区域坐标校验与红框绘制，每条隐患最多一个框。 |
| [q_and_a.py](q_and_a.py) | 三份知识库的纯文字问答，以及问答开发集评测。 |
| [evaluate_dev.py](evaluate_dev.py) | 网站共用的多隐患分析流程，以及开发集、红队图片的单/双模型评测。 |
| [ollama_runtime.py](ollama_runtime.py) | 模型切换卸载、CPU 推理和显存不足时的 CPU 回退。 |
| [templates/](templates/) / [static/](static/) | 网页模板、样式、图标和交互脚本。 |
| [run.sh](run.sh) / [requirements.txt](requirements.txt) | 网站启动脚本和 Python 依赖。 |
| `test_*.py` | 网站、识别审核、问答、评测统计与模型资源管理的自动化测试。 |
| [题目与数据目录](AI岗位动手题-随手拍隐患识别/AI岗位动手题/) | 原题、隐患清单、三份知识库、开发集图片及标注、问答题集。 |
| [红队测试目录](AI岗位动手题-随手拍隐患识别/AI岗位动手题/测试图片/红队测试/) | 20 张扰动图片、生成脚本及逐图处理记录。 |
| [evaluation_result/](evaluation_result/) | 评测 JSON 报告，`history/` 保存同名报告的历史版本。 |
| [docs/](docs/) | 设计说明、AI 编程对话记录、功能说明、改进方向、录屏与工单示例。 |
| `instance/` | 运行时自动创建：数据库、上传照片、红框图片和会话密钥；已加入忽略规则。 |

## 运行步骤

### 1. 准备环境

需要 Python 3.10+、Ollama 和 `pdftotext`。Ubuntu/Debian 可安装系统依赖：

```bash
sudo apt install python3-venv poppler-utils
```

在项目根目录安装 Python 依赖：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. 准备大模型

先确保本机 Ollama 服务运行；尚未启动时，另开终端运行 `ollama serve`。安装默认模型：

```bash
ollama pull qwen3.5:9b-q4_K_M
ollama pull haervwe/GLM-4.6V-Flash-9B:latest
ollama list
```

保留题目目录中的三份知识库原文件，程序会读取 Markdown、Word 和 PDF，集团补充规定优先。

### 3. 启动网站

```bash
./run.sh --host 0.0.0.0 --port 8000
```

| 入口 | 地址 |
| --- | --- |
| 公众反馈与问答 | `http://127.0.0.1:8000/` |
| 安全员工作台 | `http://127.0.0.1:8000/officer` |

默认安全员账号：**`officer` / `123`**。可通过 `OFFICER_USERNAME`、`OFFICER_PASSWORD` 环境变量修改。

手机与电脑连接同一局域网，手机打开 `http://电脑局域网IP:8000/` 即可拍照或上传。支持 JPG、PNG、WebP，单张不超过 12 MB。已有环境后，后续直接执行启动命令即可。

## 大模型与网站配置

| 角色 | 默认 Ollama 模型 | 职责 |
| --- | --- | --- |
| 识别Agent（主 Agent） | `qwen3.5:9b-q4_K_M` | 图片识别、知识库问答、争议最终裁决和隐患区域定位。 |
| 审核 Agent | `haervwe/GLM-4.6V-Flash-9B:latest` | 用独立请求复看原图与规定，审核候选、核查漏检或检查文字答复。 |

网站配置入口为 [app.py](app.py)，通过环境变量覆盖，修改后重启生效：

```bash
MAIN_MODEL="qwen3.5:9b-q4_K_M" \
AUDIT_MODEL="haervwe/GLM-4.6V-Flash-9B:latest" \
./run.sh --host 0.0.0.0 --port 8000
```

常用配置：

| 环境变量 | 默认值与作用 |
| --- | --- |
| `OLLAMA_URL` | `http://127.0.0.1:11434`，仅连接本机 Ollama。 |
| `MAIN_DEVICE` / `AUDIT_DEVICE` | `auto`，也可设为 `cpu`。 |
| `MODEL_CPU_FALLBACK` | `1`，CUDA 显存不足时卸载失败模型并以 CPU 重试一次；`0` 关闭回退。 |
| `MODEL_TIMEOUT` / `CPU_MODEL_TIMEOUT` | 普通调用 240 秒、CPU 调用 900 秒。 |
| `MODEL_CONTEXT` | `8192`，推理上下文长度。 |
| `APP_DATA_DIR` | 项目下 `instance/`，保存网站运行数据。 |
| `APP_TIMEZONE` | `Europe/Luxembourg`，可设为 `Asia/Shanghai`。 |

任务串行执行，切换模型前卸载上一模型，结束后释放本轮模型；CPU 审核可能需要数分钟。可用 `AUDIT_DEVICE=cpu ./run.sh` 强制审核模型使用 CPU。

**网站当前固定启用双 Agent 审核，没有关闭审核的配置开关。** 下文的 `--no-audit` 适用于评测及命令行问答，不控制网站。

## 网站处理流程

1. **接收提交**：照片与可选说明保存后，前台立即显示感谢反馈；纯文字问题走知识库问答，在前台展示答案及条款。
2. **识别与独立审核**：主 Agent 先判断场景（可多选），再从对应隐患清单提取多条候选；无法确定场景时检查完整清单。人员场景下，逐人编号并分别记录 P01/P02/P03 的安全帽、帽带、反光衣、作业高度、安全带及系挂证据，包括合规和未知状态，再生成对应隐患。审核 Agent 接收完整人物证据并逐条复看；有异议时由主 Agent 再看原图裁决。删除条目后复查同场景的其他隐患，新发现的条目也要送审；逐条审核后另执行一次整图漏检检测，覆盖其他位置及同编码的其他人员。
3. **生成工单**：规则引擎计算等级、依据、整改措施、责任岗位和期限，一图一张“待确认”工单；最终条目逐条绘制红框。
4. **人工确认与闭环**：安全员编辑、核实后才能下发；支持整改照片、复核及闭环。网页、Word 和打印使用同一份工单，删除隐患同步移除对应红框。

完整说明见 [设计说明](docs/设计说明.docx)。其他演示、功能说明和改进方向见 [docs/](docs/)。

## 评测与测试

在项目根目录运行：

```bash
# 开发集：默认双模型 / 仅主模型
.venv/bin/python evaluate_dev.py --output Qwen_GLM_scene_first.json
.venv/bin/python evaluate_dev.py --no-audit --output Qwen_scene_first.json

# 红队照片：默认双模型 / 仅主模型
.venv/bin/python evaluate_dev.py --red_team --output Qwen_GLM_red_team.json
.venv/bin/python evaluate_dev.py --red_team --no-audit --output Qwen_red_team.json

# 文字问答开发集：默认双模型 / 仅主模型
.venv/bin/python q_and_a.py --evaluate
.venv/bin/python q_and_a.py --evaluate --no-audit
```

图片评测默认使用 `scene-first`，先判断场景，再检查对应隐患类型；可用 `--mode direct` 直接检查全部类型。可用 `--main-model`、`--audit-model` 指定模型，`--limit 3` 试跑，`--output 路径.json` 指定报告；全部参数见各脚本的 `--help`。单个问题可运行 `.venv/bin/python q_and_a.py --question "建筑垃圾多久清运？"`。

报告默认保存在 `evaluation_result/`，开头依次为中文摘要 `summary`、完整统计 `metrics`。图片报告含整图无多报的查准率、覆盖全部标注的查全率、各类型 TP/FP/FN、无隐患误报率及等级正确率；`person_evidence` 保存逐人人物证据，隐患的 `person_ids` 关联对应人员，`scene_rechecks` 记录接受异议删除条目后的同场景复查。问答报告按参考关键点覆盖评分。红队评测复用开发集同名标注，默认报告名另加 `_red_team` 后缀。

红队图片每边裁去 2%～5%、亮度保留 60%～80%、RGB 各通道加入 ±10～20 的独立均匀噪声。重新生成方法见 [红队测试说明](AI岗位动手题-随手拍隐患识别/AI岗位动手题/测试图片/红队测试/说明.md)。

自动化测试无需调用 Ollama：

```bash
.venv/bin/python -m unittest test_person_evidence test_web_app test_audit_flow test_q_and_a test_evaluate_dev test_ollama_runtime
```

## AI 编程工具

本项目使用 **OpenAI Codex** 辅助开发；开发记录注明的编程模型为 **GPT-6.2 sol、GPT-6.1 sol**。主要用于网站前后端、识别与审核流程、工单与 Word、红框处理、评测脚本、测试和文档编写。

开发过程通过实际网页与本机模型联调、自动化测试及用户反馈修正问题。网站运行时的业务模型为上文的千问与 GLM，编程过程记录见 [AI 编程对话记录](docs/AI编程对话记录.docx)。
