# Qwen3 KV 编码实验

当前90题组合实验：[源码与运行说明](experiments/factorial_e2e90_20261110/README.md)、[结果记录表](结果记录表.md)。结果表按最新快照记录已完成、部分结果及淘汰项，真实触顶与120分钟超时统一计0；逐题平均质量和三类数据集宏平均分别报告。实验尚未全部结束，快照时间及剩余队列见表内说明。

多服务器运行：[代码同步、模型路径配置、样本分片及结果合并](configs/sync/README.md)。
当前论文对照源码位于`experiments/paper_k4v4_quality_20261109`。

实验归档：[总实验记录](总实验记录.md)按54项实验逐项记录目的、环境、数据、配置、对比方法、指标和结论，包含前置项目的33项历史离线与机制实验；[综合分析](实验综合分析_20261109.md)保留跨阶段结果表。已完成、暂停与待运行阶段分别标明。

新主实验：[90题全交叉配置](experiments/factorial_e2e90_20261110/experiment.json)、[固定题目清单](experiments/factorial_e2e90_20261110/inputs/selection.csv)、[启动前验证快照](experiments/factorial_e2e90_20261110/readiness.json)。HumanEval、MATH、LongBench各30题，LongBench覆盖21个子任务。36层解码、KV更新、动态Controller及Attention使用原生vLLM `FULL_DECODE_ONLY` CUDA Graph；864份资产、96组全模型组合及192组图重放一致性检查均通过。真实位平面和硬件流量验证另计。

**当前优先验证顺序（2026-11-24）**：按用户要求先运行`E1_B1_R3_C0_budget3_S0` → `E1_B0_R2_C2_budget3_S0` → `E1_B1_R2_full4`，各90题；三组全部正式评分且每题已生成或已持久记录超时，或按既有规则淘汰后，再从已有结果恢复剩余E0，恢复锚点为`E0_B1_R2_C0_budget3_S0`。其他E1暂缓，E0及所选E1完成后停止本轮队列；暂缓不作为淘汰。2-bit继续暂缓。原矩阵、冻结推理/评分、E1专属码本和失真曲线、既有结果身份保持原样，优先级由[调度政策](experiments/factorial_e2e90_20261110/operations/priority_schedule.json)和`operations/run_queue_with_studies.py`控制，支持服务重启后恢复。当前执行以[实时队列](experiments/factorial_e2e90_20261110/queue_status.json)和[优先验证状态](experiments/factorial_e2e90_20261110/operations/priority_status.json)为准。以下历史原矩阵顺序在该优先批次之后恢复；C3补充实验不插入这三组E1之间。

**当前自动筛选规则（2026-11-20）**：每个量化配置累计 **5道有效配对的真实触顶或120分钟超时题**即淘汰，每题只计一次；有效配对仍要求同题FP16正常EOS及相同请求身份。异常率仅作报表参考，前10题出现1道异常会继续运行。完整4-bit触发仍排除同E/B/R读取族，其余配置只排除自身；主实验、C3补充实验和报表共享`operations/screening_policy.py`读取的[政策文件](experiments/factorial_e2e90_20261110/operations/context_limit_policy.json)。原10题/10%规则为历史规则。新规则会复核并恢复未达到5道的旧自动排除项，手动跳过、整族取消及全部均匀3-bit取消继续有效；原始结果、超时证据和历史决定保留。

**当前运行范围（2026-11-20）**：按用户要求暂缓全部budget2（均匀2-bit及动态2-bit）扩展，仅执行4-bit对照、3-bit主阶段及3-bit C3补充实验。`operations/queue_scope_policy.json`控制此临时阶段限制，服务使用`--through primary`；即使显式传入`--through extension`，在用户恢复budget2前仍限定primary。2-bit配置及已有结果保留，暂缓不作为淘汰记录；此前取消的均匀3-bit配置继续保持取消。

90题正式队列已启动：[队列阶段](experiments/factorial_e2e90_20261110/queue_status.json)、[当前请求](experiments/factorial_e2e90_20261110/status.json)、[执行顺序](experiments/factorial_e2e90_20261110/phase_order.json)。3-bit阶段原计划145个配置；2026-11-11按用户要求提前淘汰`E0_B0_R0`的全部读取配置，保留完整4-bit的41题和均匀3-bit的1题部分结果并排除主比较。其余139个主阶段配置每组90题全部生成并评分后，再放行115个2-bit扩展配置。R1～R3继续独立验证。明确跳过的配置见[运行排除记录](experiments/factorial_e2e90_20261110/run_controls.json)，其余配置的失败或缺失仍会阻塞扩展。用户服务为`kvarn-factorial90-20261110.service`，支持断电恢复。调度变更后已有结果仅在推理算法、模型、输入、生成及评分身份完全一致且逐记录校验通过时复用。`readiness.json`是验证快照，实时运行状态以队列文件为准。

2026-11-12按用户要求，所有量化配置（完整4-bit、均匀读取、动态读取及未来2-bit）独立应用自动淘汰门槛：至少10个有效配对样本，且真实触及40960总上下文边界的比例达到10%。分母只包含同题FP16正常EOS、输入及生成身份匹配的已完成样本。完整4-bit触发时排除同E/B/R的全部读取配置；其余配置触发时只排除该配置。保留部分结果，不记作完成。观察服务为`kvarn-factorial90-context-guard-20261111.service`；[观察状态](experiments/factorial_e2e90_20261110/operations/guard_status.json)、[筛选政策](experiments/factorial_e2e90_20261110/operations/context_limit_policy.json)和逐次决定均独立保存，不修改已冻结的推理算法。后续剩余配置数量以实时排除记录为准；结果应注明经过提前淘汰。停止两个服务的方法见[服务说明](configs/systemd/README.md)。

2026-11-19按用户要求增加[单题120分钟超时政策](experiments/factorial_e2e90_20261110/operations/timeout_policy.json)。正式量化请求（含C3补充实验）从请求执行开始按单调时钟计时，满7200秒在原生engine步边界中止；模型加载及初始图准备不计入，FP16和短输出验证不适用。超时保存到`failures/<配置>/<题号>.json`，保留可取得的中间输出，恢复时跳过并换新工作进程继续；已有旧进程仅有进度日志时明确记录中间输出不可得。淘汰分子改为真实触顶加配对超时，分母为已完成有效配对加配对超时，原10题/10%门槛及淘汰范围不变。超时不评分、不伪装真实触顶或完整质量结果；全部题已评分或已超时后仅放行调度，普通失败和缺失仍阻塞扩展。实现集中在`operations/`调度覆盖层，冻结推理、评分源码和已有结果身份保持不变；[CPU测试](experiments/factorial_e2e90_20261110/operations/test_timeout_control.py)和[GPU验证](experiments/factorial_e2e90_20261110/operations/timeout_runtime_validation.json)独立保存。

2026-11-17按用户要求，取消当前90题矩阵内全部24组均匀3-bit读取配置，其中7组此前已排除，本次新增跳过17组；已有43题生成结果保留，部分结果不记作完整配置。此为依据已测试配置的表现作出的调度取舍，不代表未测试组合已被证明劣于动态读取。当前动态配置继续运行，完整4-bit、均匀2-bit及动态读取的排除状态不因本次调整改变。调整时主阶段保留94组、2-bit扩展保留95组，后续数量仍以实时排除记录为准；[本次决定及保留结果校验](experiments/factorial_e2e90_20261110/control_decisions/manual_skip_all_uniform3_20261117_103026.json)。

此前464题实验：[thinking＋固定种子采样的端到端编码比较](experiments/staged_sampling_windowed_20261105/PROTOCOL.md)。原冻结集合保留作为90题抽样来源，不按数据集截断输入或设置输出上限。

2026-11-17加入[C3曲线稳定性验证](experiments/c3_stability_20261117/protocol.json)，排在`E0_B1_R2_C1_budget3_S0`完成评分或被淘汰之后、下一常规组合之前。固定E0/B0/R3及3-bit预算，对比原C3、仅K按请求级ESS收缩、K/V均收缩、匹配平均收缩系数的固定混合对照，并复用C1结果。固定30道HumanEval，原C3的9题单独注明为事后观察，最多91次新生成；各组继续适用10题/10%触顶筛选。[排程](experiments/c3_stability_20261117/schedule.json)、[队列状态](experiments/c3_stability_20261117/queue_state.json)、[入口切换状态](experiments/c3_stability_20261117/handoff_status.json)和[CPU验证](experiments/c3_stability_20261117/cpu_validation.json)独立保存。新调度入口通过systemd覆盖配置接入，等待当前工作进程边界；原冻结推理源码、资产和主实验结果身份保持一致，补充实验先执行GPU一致性检查，再生成、评分并回到原队列。

此前464题进度：[质量与累计物理流量](experiments/staged_sampling_windowed_20261105/analysis/结果进度.md)。完整生成物理计数在真实端到端生成现场执行；同次回答用于质量评分，逐题与汇总分别保存，不以单步采样外推。

2026-11-18当前组合实验统一大表：[Excel](experiments/factorial_e2e90_20261110/reports/quality_big_table_20261118_162929/组合实验大表.xlsx)、[在线查看本地表格](experiments/factorial_e2e90_20261110/reports/quality_big_table_20261118_162929/report.html)、[已有结果CSV](experiments/factorial_e2e90_20261110/reports/quality_big_table_20261118_162929/已有结果大表.csv)。19行已有结果与全部269个计划配置分别作为整表保存，列出计划/已完成/缺失/触顶题数，各数据集含触顶及去顶后的分子、分母、准确率或质量分，整套计划题成绩、平均质量计算口径，以及自动淘汰/手动排除的标记和原因。未完成整套计划的成绩留空，触顶题保留官方得分，去顶时同时删除分子与分母。最新大表位置保存于[latest_quality_big_table.json](experiments/factorial_e2e90_20261110/reports/latest_quality_big_table.json)。原[逐数据集和LongBench子任务明细](experiments/factorial_e2e90_20261110/reports/quality_record_20261118_151845/逐数据集.csv)仍保留。

后台与断电恢复：[恢复说明](experiments/staged_sampling_windowed_20261105/RECOVERY.md)、[systemd配置](configs/systemd/README.md)。普通用户调度和评分，root执行现场计数的端到端生成。

旧greedy/non-thinking实验已暂停，结果、源码及断点保留在`experiments/staged_algorithm_20261102`，不与新实验混合排名。
