# gpuq 设计说明

## 1. 需求与设计

| 需求 | 设计 |
| --- | --- |
| 队列状态 | `gpuq status`：每张卡的已用、预留、有效占比、利用率、能否调度、本队列任务；以及排队、运行、已结束的任务（含提交人） |
| 增删任务 | `gpuq add` / `gpuq rm`（运行中的任务加 `--kill`；动别人的任务加 `--force`） |
| 显存占比 < 30% 允许叠加 | 卡的「有效已用显存占比」< `mem_threshold`（默认 0.30）就能放新任务 |
| 多人共享一个队列 | 队列库、配置、任务日志放在共享盘上的 `$GPUQ_HOME` |
| 一个守护进程调度多台机器 | 守护进程 `gpuqd` 在本机直接起任务，在其他机器经 SSH 起任务 |
| 常驻 | 由 supervisord / systemd 托管；`gpuq add` 发现守护进程没在跑会拉起 |

## 2. 有效已用显存

- `有效已用 = 3 次采样（间隔 1s）中已用显存的最大值 + 本队列刚启动任务的预留`。
- `有效已用 / 总显存 < mem_threshold` 时可放任务。按整卡统计，队列外的进程也算在已用里。
- 声明了 `--mem` 的任务，还要求 `总显存 − 有效已用 ≥ --mem`。
- 守护进程每轮重新读取 `config.json`。

## 3. 架构

```
 各机器上的用户
   gpuq add/rm/status/log ──读写（事务）──▶ $GPUQ_HOME/gpuq.db （SQLite，共享盘）
                                                   ▲
   进程管理器 ─托管─▶ gpuqd ────────读写────────────┘
                          │ asyncio：每轮（入队/删除即时唤醒）：并发采样 → 回收 → 释放预留 → 串行决策 → 并发启动
                          ├─ 本机：python3 agent.py（nvidia-smi / NVML、起任务、查活、kill）
                          └─ 其他机器：ssh <别名> python3 - < agent.py（同一份 agent）
   任务目录：$GPUQ_HOME/tasks/<id>/{run.sh, cmd.sh, out.log, rc, pid}（共享盘，任何机器都能读日志）
```

- CLI 只改数据库。只有守护进程决定任务放到哪张卡，所以两个调度方不会同时判定一张卡空闲。
- 代码：`gpuq.py`（CLI 和守护进程）、`agent.py`（在 GPU 机器上执行的探测和启动脚本）。只用标准库，兼容 Python 3.6+。

## 4. 持久化与并发

- SQLite 用回滚日志模式（`journal_mode=DELETE`）。WAL 依赖同一台机器上的共享内存，不能放在共享盘上。写操作都用 `BEGIN IMMEDIATE` 事务。
- 状态变更都是条件更新（`... WHERE id=? AND state='queued'`）。`rm` 和守护进程同时改同一个任务时，只有一方生效。
- 守护进程单实例：用 `fcntl.lockf`（POSIX 记录锁）锁 `$GPUQ_HOME/gpuqd.lock`。共享盘支持 POSIX 锁时，锁跨机器有效。
- 共享目录权限 777，库文件 666，所有使用者都能写。
- 状态机：`queued → starting → running → done/failed/killed/lost`，`queued → removed`。

## 5. 调度循环

每轮（`poll_interval`，有任务入队或删除时提前触发）：

1. 每台机器采样 3 次取最大值，同时查运行中任务是否存活：进程组 PID + `/proc` 启动时间（防 PID 复用）+ `rc` 文件。
2. 回收已结束的任务（done/failed/lost）。处理上次停在 `starting` 的任务：远端已经起了就接管，没起就退回排队。
3. 释放预留：卡上显存比启动时增长 ≥ 预留 × 0.8，或超过 `reserve_ttl`（120s），满足任一条件即释放。
4. 按「优先级降序、入队时间升序」逐个放置。可用卡要满足：有效占比低于阈值、不在冷却期（30s）、不是独占卡。`--exclusive` 只放空卡。多卡任务要在同一台机器上凑齐 N 张。放不下的任务跳过（backfill）。排队超过 `starve_after`（30min）的任务卡位。
5. 每张卡每轮最多放 1 个任务。放上去后立即加预留（`--mem`，未声明时按 30% × 总显存）。
6. 所有 agent 调用（采样、查活、启动、kill）都是异步子进程，超时或取消时杀掉子进程。多台机器的采样、`starting` 复核、同一轮的多个启动并发执行，并发上限 `max_concurrency`（默认 4）。放置决策串行做完、写好预留后再并发启动，所以并发不会抢卡。CLI 写 `meta.kick` 后，守护进程约 1s 内被唤醒。SIGTERM 时优雅退出。单轮超过 `tick_timeout`（300s）会被取消，下一轮继续。

## 6. 启动任务

- 远端生成 `run.sh`，用 `setsid` 起成独立进程组，所以守护进程重启不影响任务。环境变量包括：入队时的环境（含 conda，`--no-env` 关闭）、`CUDA_DEVICE_ORDER=PCI_BUS_ID`、`CUDA_VISIBLE_DEVICES`、`GPUQ_TASK_ID`。工作目录默认是入队时的当前目录。
- 提交人：非 root 账户固定为登录名（按进程 uid 取，不认环境变量）。root 账户：`-u` > `$GPUQ_USER` > 按当前目录推断（`owner_path_patterns`）> root。
- 防改库冒充：队列库是 666。入队时提交者在 `$GPUQ_HOME/stamps/<id>`（粘滞位目录）写一份凭证，内容是任务（命令、目录、环境、执行账户）的摘要，文件属主是提交账户。守护进程启动任务前核对属主和摘要，对不上就判失败。
- 守护进程以 root 运行时，非 root 用户的任务用 `runuser -u <用户>` 执行。
- `rm --kill`：`killpg` 先发 TERM，`kill_grace` 秒（10s）后补发 KILL。
- `gpuq host add --users <账户>`：这台机器只接这些账户提交的任务，其他账户也看不到这台机器的卡。

## 7. 取 GPU 状态

先用 NVML（`nvidia-ml-py`），没装就回退到 `nvidia-smi --query-gpu`。测试用 FakeProvider（读 JSON）。某台机器取数失败时，这一轮跳过它，`status` 显示告警，不会把卡误判为空闲。

## 8. 局限

- 加远端机器前，要先配好从守护进程所在机器到它的 SSH 免密。
- 非 root 用户可能无权调用进程管理器。这类用户在守护进程没起时执行 `add`，会以自己的身份在后台起守护进程。
- 暂无按人配额和公平调度。
