# 梦境训练：世界模型增强 VLA 的研究框架

本项目通过世界模型生成合成交互数据，针对 VLA（视觉-语言-动作）模型的薄弱情境进行定向增强，最终服务于 Dyna-style RL：真实数据训练策略，世界模型作为“梦境模拟器”生成失败、纠正和指令跟随想象数据，再经过规则、视觉语言模型和保真度评估过滤后用于微调 VLA。

## 模块职责

- `world_model/`：世界模型抽象接口、动作条件世界模型接口、环境抽象，以及面向灵巧操作的物体中心 NeRF/3DGS 世界模型草案。
- `vla_policy/`：VLA 策略和高层规划器抽象基类，便于后续接入真实策略、LLM planner 或机器人控制器。
- `dream_data_generation/`：梦境数据生成主流程，包括定向失败-纠正增强、指令跟随想象、GPT-4V 风格评价和质量过滤。
- `evaluation/`：生成数据保真度指标，包括视觉相似度、逆动力学物理合理性、闭环动作重放和 PDF 报告。
- `configs/`：YAML 配置，集中暴露失败检测、轨迹长度、过滤阈值、训练超参数和输出路径。
- `scripts/`：完整训练实验编排脚本，展示真实数据预训练、梦境生成、过滤、报告、混合微调和前后评估。
- `notebooks/`：预留给可视化分析、调试和论文图表探索。

## 快速开始

安装最小依赖：

```bash
pip install numpy pyyaml matplotlib pytest
```

运行完整 mock 流程：

```bash
python scripts/train_vla_with_dream.py --config configs/dream_config.yaml
```

也可以按步骤运行：

```bash
python dream_data_generation/targeted_augmentation.py --config configs/dream_config.yaml
python dream_data_generation/instruction_imagination.py --config configs/dream_config.yaml
python dream_data_generation/dream_evaluator.py --config configs/dream_config.yaml
python evaluation/run_fidelity_report.py --config configs/dream_config.yaml
python scripts/train_vla_with_dream.py --config configs/dream_config.yaml --stage finetune_eval
```

Linux/macOS 或 Git Bash 可运行：

```bash
bash scripts/train_vla_with_dream.sh configs/dream_config.yaml
```

## 输出文件

默认输出位于 `outputs/`：

- `targeted_dreams.jsonl`：失败风险状态出发的失败轨迹与纠正轨迹。
- `instruction_dreams.jsonl`：动作条件世界模型生成的 `(instruction, video_frames, actions)` 三元组。
- `filtered_dreams.jsonl`：通过动作平滑、物体连续性和 GPT-4V 风格评价的高质量梦境数据。
- `fidelity_report.pdf`：视觉逼真度、逆动力学误差和保真度分类分布。
- `training_metrics.json`：微调前后整体成功率和长尾成功率的示例指标。

## 替换真实模型

需要接入真实模型时，优先实现这些接口：

- `vla_policy.base.AbstractVLA.predict_action(obs, instruction)`
- `vla_policy.base.AbstractPlanner.plan_actions(obs, instruction, horizon)`
- `world_model.base.AbstractWorldModel.step(obs, action)`
- `world_model.base.ActionConditionedWorldModel.predict_sequence(obs, actions)`
- `world_model.base.AbstractEnv.reset(obs)` 和 `step(action)`

当前 `MockVLA`、`MockWorldModel`、`MockActionConditionedWorldModel` 和 `GPT4VEvaluator(simulate=True)` 都是可运行占位实现，用于验证研究流程。

## SCI 路线

面向 2-3 张 RTX 4090 的论文路线配置见 [configs/sci_route.yaml](C:/Users/yunxiang/Desktop/WVLA0/configs/sci_route.yaml)，实验矩阵说明见 [paper/sci_route.md](C:/Users/yunxiang/Desktop/WVLA0/paper/sci_route.md).

导出推荐实验矩阵：

```bash
python scripts/export_sci_matrix.py --config configs/sci_route.yaml
```

导出可执行命令计划和本机环境摘要：

```bash
python scripts/export_sci_command_plan.py --config configs/sci_route.yaml
python scripts/check_sci_environment.py --config configs/sci_route.yaml --output outputs/sci_env_summary.json
```

转换真实/导出的演示数据，并汇总 benchmark 结果：

```bash
python scripts/convert_demos.py --input data/libero_demos.npz --source npz --output data/libero_demos.jsonl
python scripts/aggregate_results.py --input-dir outputs/sci_logs --output-json outputs/benchmark_summary.json --output-md outputs/benchmark_summary.md
```

生成并查看服务器训练步骤：

```bash
python scripts/export_server_training_guide.py --output docs/server_training.md
```

在服务器上先 dry-run 完整流水线，确认命令后再按阶段执行：

```bash
python scripts/run_server_pipeline.py --dry-run
python scripts/run_server_pipeline.py --dry-run --export-bash outputs/run_wvla_server_pipeline.sh
python scripts/run_server_pipeline.py --execute --stage check_environment
```

服务器训练文档见 [docs/server_training.md](C:/Users/yunxiang/Desktop/WVLA0/docs/server_training.md)，OpenVLA-OFT 训练模板见 [configs/openvla_oft_train.yaml](C:/Users/yunxiang/Desktop/WVLA0/configs/openvla_oft_train.yaml)。

新增的真实后端适配器：

- `vla_policy/real_vla_adapters.py`：OpenVLA-OFT 与 OpenPI/π0 接入边界。
- `world_model/real_world_model_adapters.py`：IRASim 与 Cosmos Predict2.5 接入边界。
- `evaluation/real_env_adapters.py`：LIBERO 与 SIMPLER 环境接入边界。
- `evaluation/openai_vision_evaluator.py`：OpenAI vision trajectory evaluator 接入边界。
- `experiments/demo_loaders.py`：NPZ/JSONL/LIBERO 演示数据加载和统一转换。
- `evaluation/result_aggregator.py`：跨 task/seed 的结果聚合和表格导出。
- `experiments/adapter_factory.py`：从 SCI YAML 配置构造真实后端适配器。
- `experiments/command_plan.py`：生成多 GPU 实验命令计划。
- `experiments/env_check.py`：检查本地 Python 模块、命令和 GPU 环境。
- `experiments/server_pipeline.py`：服务器端 dry-run、分阶段执行和 bash 脚本导出。
