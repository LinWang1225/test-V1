# 90题组合实验源码与结果快照

结果入口：[结果记录表](../../结果记录表.md)。每个配置固定使用30道HumanEval、30道MATH500和30道LongBench，后者覆盖21个子任务。配置维度、抽样规则、逐题成绩与本次快照位置均在结果表中列出。当前实验仍在运行，未完成项和提前淘汰后的缺题保留为缺失。

## 源码与配置

|路径|用途|
|---|---|
|`src/prepare_inputs.py`、`inputs/`|固定90题、推理输入与评分参考分离、确定性抽样|
|`src/capture_calibration.py`、`src/fit_assets.py`|校准捕获、基底与码本及失真曲线拟合|
|`src/allocation.py`、`src/graph_*.py`、`src/runtime_layer.py`|动态位宽分配、原生vLLM图执行、KV重建|
|`src/generate.py`、`src/quality_io.py`、`src/score.py`|生成、冻结身份核对、官方逐题评分|
|`experiment.json`、`runtime_contract.json`、`run_matrix.csv`|实验定义、执行约定与完整配置矩阵|
|`operations/run_queue_with_studies.py`、`operations/priority_queue.py`|实际队列入口、所选E1优先验证与恢复E0|
|`operations/context_limit_guard.py`、`operations/timeout_control.py`|累计异常淘汰、单题120分钟超时与持久跳过|
|`operations/*policy.json`、`operations/priority_schedule.json`、`run_controls.json`|当前执行范围、筛选政策、排程和排除记录|
|`checks/`、`operations/test_*.py`|算法与执行验证脚本、CPU调度测试|
|`reports/summarize_quality.py`、`reports/update_result_record.py`|报告缓存评分、统一质量统计、更新根目录结果表|
|`../c3_stability_20261117/`|独立的30题C3稳定性补充实验|

动态3-bit配置对每层K/V独立选择0～4层前缀，预算约束与实现见`allocation.py`及`runtime_contract.json`。当前S0实现采用逻辑前缀模拟，物理位平面和硬件流量须另行验证。

## 当前执行与计分规则

三组所选E1优先验证已结束，继续剩余E0；其他E1及全部2-bit扩展暂缓，均匀3-bit取消。配置累计5道有效配对异常题则淘汰，异常包括真实触顶和120分钟超时，同题只计一次；有效配对要求相同请求身份且FP16正常EOS。full4触发时排除同E/B/R整族，动态配置仅排除自身。逐次决定保存在`control_decisions/`。

正常EOS题使用官方得分；真实触顶与超时均计0并计入已处理分母。未运行、正在运行和其他未解决失败不进入分母。两列综合质量分别为：

- 逐题平均质量：100 × 调整后逐题得分之和 ÷ 已处理题数。
- 三类数据集宏平均：（HumanEval准确率 + MATH500准确率 + LongBench子任务宏平均）÷ 3。

不足90题均标注部分结果，不与完整90题成绩直接排名。主表与C3补充实验分别记录。

## 环境与运行入口

这是当前服务器的冻结实验源码快照。依赖仓库内`experiments/staged_vllm_recovery_20261106`、`experiments/full_quality_20261027`的采样/评分及来源清单，以及`src/KVarN`中的vLLM实现。环境版本见根目录`locks/`；推理使用`.venv`，官方评分使用`.venv-eval`。

模型为Qwen3-4B固定revision `1cfa9a7208912126459214e8b04321603b3df60c`。模型目录由父实验的`run_manifest.json`指定，源码与资产身份由`readiness.json`核对。新机器须准备相同版本模型、环境和资产，并核对原机绝对路径；systemd文件是原服务器部署示例，详见[服务说明](../../configs/systemd/README.md)。

源码同步包含固定输入、配置、校准清单、验证记录、统计明细和结果表。模型权重、约4.47 GB的校准张量、约366 MB的拟合资产、原始生成及失败输出保存在实验服务器；生成或重算报告前须准备对应产物。报告CSV保留原始文件路径与SHA-256，便于回到服务器核验。远程的队列与心跳JSON仅代表提交时快照。

在环境、资产及身份核对完成后，从仓库根目录运行当前队列：

```bash
.venv/bin/python experiments/factorial_e2e90_20261110/operations/run_queue_with_studies.py --through primary
```

CPU调度与超时测试：

```bash
.venv/bin/python experiments/factorial_e2e90_20261110/operations/test_priority_queue.py
.venv/bin/python experiments/factorial_e2e90_20261110/operations/test_timeout_control.py
```

有完整原始结果的服务器上，先生成官方评分快照，再使用命令输出的`summary.json`更新统一表格：

```bash
.venv-eval/bin/python experiments/factorial_e2e90_20261110/reports/summarize_quality.py
python experiments/factorial_e2e90_20261110/reports/update_result_record.py --primary-report <本次quality_summary目录>/summary.json
```

本次上传文件的SHA-256及快照信息见`source_snapshot.json`。
