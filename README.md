# 盯珍 · 年报查证 Agent

盯珍是一个面向 A 股年报的财报投研 Agent。它把答案拆成可复核的证据链：先锁定问题截止日，再定位当时可见的公告，回到原页读取数字，最后输出数值、单位、页码和公告 ID。

本仓库是《大模型原理与应用》课程项目的公开版本，包含可运行的应用、课程自编工具、训练与评测说明，以及一个小组共同建设的应用底座。公告原文、模型权重、训练数据和完整运行日志不放入 Git 仓库。

## 快速启动

需要 Docker Engine / Docker Desktop 与 Docker Compose v2。

```bash
cd app
cp .env.example .env
docker compose up -d --build
```

打开 `http://localhost:8000`。首次启动会导入演示数据；不填写 `DEEPSEEK_API_KEY` 也可以浏览演示档案，但不能发起新的联网研究。

运行应用测试：

```bash
cd app
docker compose --profile test run --rm test
```

也可以按 `app/README.md` 使用宿主机 Python 3.12 + Node 18+ 直接启动。

## 目录

```text
app/         可运行的 FastAPI + React 应用
agent/       命令行查证示例
web/         轻量回环网页示例（远程执行需配置环境变量）
部署/        数据构建、训练、合并量化和评测脚本
tests/       评测脚本测试
docs/        公开架构与运行说明
submission/  课程提交摘要与评测说明
eval-data/   评测数据边界与导出说明
```

## 数据与模型

- 底座：`Qwen/Qwen3.8-27B`，Apache-2.0；
- LoRA adapter 与 GGUF：`bubble252/g006-annual-report-lora`；
- 仓库不包含公告 PDF、权重或完整逐题原文；评测数据按数据来源条款另行发布。

## 许可与归属

代码与训练产物按 Apache-2.0 发布。`app/` 为项目组共同建设的应用底座，公开已获组内确认；具体归属和第三方说明见 `NOTICE.md`。
