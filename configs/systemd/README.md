# 实验开机恢复

2026-11-20当前运行范围限定4-bit与3-bit：`20-c3-study.conf`使用`--through primary`，`operations/queue_scope_policy.json`将budget2扩展暂缓，队列覆盖入口会将extension请求限制为primary。主阶段结束后不自动启动2-bit；恢复budget2需用户另行指示。配置、排除记录与已有结果保留。

2026-11-20当前90题组合实验淘汰条件改为每个配置累计5道有效配对触顶或超时题，单题7200秒执行期限保持不变。主实验观察服务、C3调度覆盖层及报表共用`operations/screening_policy.py`，比例仅供参考。`operations/reconcile_fixed_count.py`默认只读复核；`--apply`要求队列及观察服务停止，恢复未满足新门槛的旧自动排除项，保留手动取消与历史结果，并重新安排未达门槛的C3实验组。部署时等待当前请求完成后停止队列，复核与测试通过后启动队列和观察服务；后文10题/10%为历史记录。

2026-11-10的90题全交叉实验使用用户服务`kvarn-factorial90-20261110.service`，源码位于`experiments/factorial_e2e90_20261110`。36层解码使用`FULL_DECODE_ONLY`；先运行3-bit主矩阵及对照，所有未被用户明确排除的配置每组90题全部生成并评分后才允许2-bit扩展。原计划145个主阶段配置，2026-11-11按用户要求排除`E0_B0_R0`全部读取配置后为139个；2-bit扩展剩115个。保留完整4-bit的41题和均匀3-bit的1题部分结果，R1～R3继续独立验证。排除记录位于`run_controls.json`，不会被当作已完成结果。执行阶段见该目录的`queue_status.json`，当前请求见`status.json`；验证快照见`readiness.json`。服务显式设置推理环境、`ninja`和CUDA工具链的PATH。可用`systemctl --user status kvarn-factorial90-20261110.service`查看或使用对应`stop`命令停止；已完成且身份一致的请求会在重启时跳过。

多服务器分工请使用[独立分片入口](../sync/README.md)。本目录的日期命名unit是原服务器部署快照，
2026-11-12按用户要求，所有量化配置（完整4-bit、均匀读取、动态读取及未来2-bit）独立应用自动淘汰门槛：至少10个有效配对样本，且真实触及40960总上下文边界的比例达到10%。分母只包含同题FP16正常EOS、输入及生成身份匹配的已完成样本。完整4-bit触发时排除同E/B/R的全部读取配置；其余配置触发时只排除该配置。保留部分结果，不记作完成。政策及实时状态位于实验目录的`operations/context_limit_policy.json`和`operations/guard_status.json`，逐次决定保存在`control_decisions/automatic_prune_*.json`。该服务不改推理、生成上限或评分；删减后的矩阵属于带提前淘汰的实验。停止全部实验时执行`systemctl --user stop kvarn-factorial90-context-guard-20261111.service kvarn-factorial90-20261110.service`，先停止观察服务可避免它在正在执行的淘汰事务中重启队列。

含原机绝对路径；新服务器使用分片入口不需要安装这些root服务。2026-11-09的交接服务在Gaussian完成后跳过U_Clipped，
再启动论文TurboQuant与作者官方KVarN；旧native两组的用户服务已经停用。

用户级服务`kvarn-staged-experiment.service`与wanglin用户的linger配合，在开机后无需SSH登录即可启动。脚本、环境和模型路径必须保持可用。守护脚本放在实验源码目录之外，不改变已冻结的算法指纹。

本机安装：

```sh
mkdir -p ~/.config/systemd/user
cp configs/systemd/kvarn-staged-experiment.service ~/.config/systemd/user/
loginctl enable-linger wanglin
systemctl --user daemon-reload
systemctl --user enable --now kvarn-staged-experiment.service
```

核对：

```sh
loginctl show-user wanglin -p Linger
systemctl --user is-enabled kvarn-staged-experiment.service
systemctl --user status kvarn-staged-experiment.service
journalctl --user -u kvarn-staged-experiment.service -n 30 --no-pager
```

启动后若已有手动队列，守护服务只观察其文件锁，不中断或重复启动。当前手动队列不属于服务cgroup；停止守护服务不会停止这份已存在的手动任务。开机时没有队列，则等待GPU驱动就绪，用前台方式启动恢复队列；此后子进程由systemd统一管理。

异常退出等待60秒重启；10分钟内最多3次启动，重复失败后保留日志并停止重试，防止反复运行错误实验。修复后执行：

```sh
systemctl --user reset-failed kvarn-staged-experiment.service
systemctl --user start kvarn-staged-experiment.service
```

2026-11-05起恢复入口默认指向`experiments/staged_sampling_windowed_20261105`，旧greedy实验已暂停并保留。新队列为thinking+固定请求种子采样，包含全部464题（LongBench 200题、21子任务）。

物理计数器由独立root系统服务`kvarn-sampling-dram.service`提供；普通用户服务调度并评分，root服务在本次真实生成现场计数。root服务先运行实际DRAM探针；用户服务等待其心跳后才启动。管理员可使用`sudo .venv/bin/python scripts/sampling_dram_admin.py --install`安装并启动采集器。认证信息不写入代码或配置。

物理测量在每题真实端到端生成现场进行，prefill与完整decode的硬件聚合值和最终回答属于同一次执行。执行标记拒绝工具额外启动生成，不使用参考token或事后重跑。评分使用同次回答，计数开启时的耗时不作为无profiler服务性能。结果见新目录`analysis/physical_totals.json`。

本服务只覆盖目前已实现的第一阶段六方案队列。队列正常完成后退出成功，后续开机识别完成标记，不重复全量评测。后续阶段需先按实验依赖准备和冻结方案。关闭本实验自启：

```sh
systemctl --user disable --now kvarn-staged-experiment.service
```

无需关闭整个用户的linger，以免影响其他用户服务。实验生成日志位于`experiments/staged_sampling_windowed_20261105/logs/stage1_queue.log`；守护状态另存`autostart_status.json`。未重启服务器进行破坏性测试，采用配置验证、实际服务启停及队列PID一致性检查。

2026-11-05修复：原巨大NVTX区间已停用，改为direct CUPTI单pass连续窗口；每512个输入token或32个decode步骤读取一次真实计数并完整相加，无参考轨迹。

2026-11-19：90题组合队列沿用`20-c3-study.conf`入口`operations/run_queue_with_studies.py`，内部调用`generate_with_timeout.py`和`study_with_timeout.py`实施正式量化请求7200秒执行期限，无需新增systemd覆盖配置。`context_limit_guard.py`将真实触顶与有效配对超时合计筛选，保持原10题/10%与淘汰范围。超时证据位于`failures/`，普通故障不计入；完整质量标记仍要求全部评分，`operations/completion_status.json`另行记录预算内调度覆盖。部署时先停止观察服务与队列，保存超预算旧请求的日志证据，运行CPU测试和独立GPU中止检查，通过后依次启动队列及观察服务。仅重启两个实验用户服务，不重启服务器。

2026-11-24：同一服务入口增加`operations/priority_queue.py`调度覆盖，政策为`operations/priority_schedule.json`。先执行选定的三组E1，再恢复剩余E0；未选择的E1与2-bit均暂缓，不加入淘汰表。三组优先配置的每一道非超时结果都必须具有身份与哈希匹配的正式评分，普通缺失或评分失败会阻止恢复E0。已有淘汰门槛沿用11月20日修订的累计5道有效配对异常题。所有优先级逻辑位于`operations/`，原矩阵和冻结推理文件不变。服务崩溃或断电后仍从相同政策与已落盘结果恢复；切换时尚未完成的请求不记失败或超时，恢复E0时重新生成该题。优先批次期间不插入C3补充实验，恢复E0后继续原补充排程。

2026-11-27：恢复队列时，`priority_queue.run_is_complete`对已完成配置逐题核对输入身份、方法指纹、生成哈希、正式评分及超时证据；核对通过后，调度入口直接复用该配置，避免为每个完成项重复启动读取8GB模型文件的校验进程。仅报告缓存评分不足以放行，普通失败或未知缺失也不算完成。下一次实际生成仍由原入口核对全部冻结模型、源码和资产。复用记录为`operations/completed_run_reuse.json`，CPU与实际数据核对为`operations/completed_run_reuse_validation.json`。
