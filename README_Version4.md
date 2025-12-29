# 专家评阅意见错误检测 — 可 Fork 的项目模板

本仓库是一个可直接 fork 的示例工程，用于对「专家评阅意见」文本做三类检测（错别字、逻辑矛盾、完整性缺失），并提供 API、批量评估与绘图工具，适合科研量化实验与工程化部署。

主要功能
- typos（错别字）检测 — pycorrector
- logic（逻辑矛盾）检测 — 基于 NLI（XLM-RoBERTa XNLI）
- completeness（完整性）检测 — sentence-transformers 语义相似度与 checklist 匹配
- FastAPI 后端（/analyze 接口）
- 批量评估脚本（API / direct 两种模式）
- 绘图 & bootstrap CI 脚本（PR 曲线、F1 置信区间）
- 示例测试数据

目录结构（关键）
- main.py — 核心检测/模型加载代码（可导入）
- fastApi.py — FastAPI 服务入口（/analyze）
- test_runner.py — 批量运行并保存预测结果（调用 main.py）
- fast_eval.py — 用于量化评估（summary/precision/recall/f1）
- generate_figures.py — 绘制 PR 曲线 & bootstrap F1 CI
- data/test_data/ — 示例测试数据与输出目录
- requirements.txt — 依赖
- README.md — 本文档

如何使用（快速开始）
1. Fork 本仓库到你的账号并 clone 到本地：
   - git clone <your-fork-url>
2. 创建并激活虚拟环境，安装依赖：
   - python -m venv .venv
   - source .venv/bin/activate
   - pip install -r requirements.txt
3. 启动后端（开发模式）：
   - uvicorn fastApi:app --host 127.0.0.1 --port 8000 --reload
   - 打开 Swagger UI： http://127.0.0.1:8000/docs
4. 用批量脚本评估（示例）：
   - python test_runner.py --data_dir ./data/test_data --out_dir ./data/test_data/output
   - 结果保存在 data/test_data/output 下（results.jsonl / summary.csv）。
5. 生成图与置信区间：
   - python generate_figures.py --model_name ModelB --details ./data/test_data/output/details.csv --dataset ./data/test_data/testset_example.jsonl --outdir ./figs --n_bootstrap 500

注意事项
- 模型（NLI / sentence-transformers）会在首次运行时下载并占用磁盘，请确保网络与磁盘空间充足（尤其是在使用大型模型时）。
- 若资源有限，可在 `main.py` 中把 `NLI_MODEL` 或 `SENTENCE_MODEL` 修改为更小的替代模型。
- 若需把项目部署到服务器或 Docker，请根据实际资源调整模型与并发策略。

许可证
- 本仓库示例以 MIT 许可证为默认（如需其他许可证，请修改 LICENSE 文件）。

贡献
- 欢迎 fork、提交 issues 和 PR。