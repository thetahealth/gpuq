#!/usr/bin/env python3
"""gpuq —— 多人共享的 GPU 排队调度 CLI（队列放在共享盘，守护进程统一调度多台机器）。

规则：某张卡「有效已用显存占比」< mem_threshold（默认 30%）时，允许把新任务叠加上去。
有效已用 = 多次采样的已用显存最大值 + 本队列刚启动任务的显存预留。

常用：
  gpuq add [-n 名称] [-g 卡数] [--host H] [--on 0,3] [--mem 20G] [-p 优先级] [--exclusive] [--cwd 远程目录] -- 命令...
  gpuq status [-a] [--json] [-w]     队列与 GPU 状态
  gpuq rm <id...> [--kill]           删除排队任务；运行中的需 --kill
  gpuq log <id> [-f] [-n 100]        查看远程日志
  gpuq show <id> / prio <id> <p> / gpus / clean / host list|add|rm / daemon start|stop|status
"""
import argparse, asyncio, base64, fcntl, hashlib, json, os, pwd, random, re, shlex, signal, socket, sqlite3, subprocess, sys, time, unicodedata

HERE = os.path.dirname(os.path.realpath(__file__))
AGENT = os.path.join(HERE, "agent.py")
HOME = os.path.expanduser(os.environ.get("GPUQ_HOME") or os.path.join(HERE, "data"))
CFG_PATH = os.path.join(HOME, "config.json")
DB_PATH = os.path.join(HOME, "gpuq.db")
LOCK_PATH = os.path.join(HOME, "gpuqd.lock")
DLOG_PATH = os.path.join(HOME, "daemon.log")
STAMP_DIR = os.path.join(HOME, "stamps")  # 提交凭证：文件属主=提交账户，内容=任务摘要（库是 666，防改库冒充）

DEFAULTS = {
    # 每台机器：name=显示名；hostname=该机 `hostname` 输出（守护进程在这台上时直接本地执行）；
    # ssh=从守护进程所在机器 ssh 过去用的别名（可选）；gpus=只允许本队列用的卡（可选）
    "hosts": [],
    "daemon_host": "",           # 守护进程应运行的机器 hostname；add 时只在这台上自动拉起
    "service": {},               # {"start": "...", "stop": "...", "status": "..."} 服务管理命令（supervisord 等）
    "mem_threshold": 0.30,       # 有效已用显存占比 < 此值才可放任务
    "poll_interval": 10,         # 调度周期（秒）
    "samples": 3, "sample_gap": 1.0,
    "reserve_ttl": 120,          # 预留最长保持秒数
    "reserve_release_ratio": 0.8,  # 卡上显存比启动时增长 ≥ 预留×此比例即提前释放
    "cooldown": 30,              # 刚放过任务的卡冷却秒数
    "starve_after": 1800,        # 排队超过此秒数的任务开始「卡位」
    "strict_fifo": False,
    "backend": "auto",           # auto | nvml | smi
    "kill_grace": 10,
    "ssh_timeout": 60,
    "max_concurrency": 4,        # 同时进行的 agent 调用（采样/启动/查活）上限
    "tick_timeout": 300,         # 单轮调度上限（秒）
    "idle_exit": 0,              # 无任务超过此秒数守护进程自动退出（0=常驻，服务模式必须为 0）
    # root 账户提交且未给 -u/$GPUQ_USER 时，按当前目录推断提交人：依次匹配，第 1 个捕获组即名字
    "owner_path_patterns": [r"^/home/([A-Za-z][A-Za-z0-9_.-]+)"],
    "owner_skip": ["gpuq", "data", "shared", "share", "public", "models", "datasets", "tmp", "envs"],
}
ACTIVE = ("queued", "starting", "running")
FINISHED = ("done", "failed", "killed", "lost", "removed")
STATE_ZH = {"queued": "排队", "starting": "启动中", "running": "运行", "done": "完成", "failed": "失败",
            "killed": "已杀", "lost": "丢失", "removed": "已删"}


# ---------------------------------------------------------------- 配置 / 数据库

def load_cfg():
    ensure_home()
    cfg = {}
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            cfg = json.load(f)
    changed = False
    if "instance" not in cfg:
        cfg["instance"] = "%08x" % random.getrandbits(32)
        changed = True
    for k, v in DEFAULTS.items():
        if k not in cfg:
            cfg[k] = v
            changed = True
    if changed:
        save_cfg(cfg)
    return cfg


def save_cfg(cfg):
    ensure_home()
    tmp = CFG_PATH + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    try:
        os.chmod(tmp, 0o666)
    except OSError:
        pass
    os.replace(tmp, CFG_PATH)


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, cmd TEXT, cwd TEXT, env TEXT,
  host_allow TEXT, gpu_allow TEXT, n_gpus INTEGER, mem_mb REAL, priority INTEGER, exclusive INTEGER,
  state TEXT, host TEXT, gpus TEXT, pid INTEGER, pstart TEXT,
  created_at REAL, started_at REAL, ended_at REAL, exit_code INTEGER, error TEXT, attempts INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS tasks_state ON tasks(state);
CREATE TABLE IF NOT EXISTS reservations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, task_id INTEGER, host TEXT, gpu INTEGER, mb REAL,
  baseline REAL, created_at REAL, expires_at REAL);
CREATE TABLE IF NOT EXISTS gpu_state (
  host TEXT, idx INTEGER, uuid TEXT, used REAL, total REAL, util REAL, nprocs INTEGER, ts REAL,
  PRIMARY KEY (host, idx));
CREATE TABLE IF NOT EXISTS host_state (host TEXT PRIMARY KEY, ok INTEGER, error TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def ensure_home():
    if not os.path.isdir(HOME):
        os.makedirs(HOME, exist_ok=True)
        try:
            os.chmod(HOME, 0o777)  # 多人共享：所有使用者可读写
        except OSError:
            pass


def db():
    ensure_home()
    new = not os.path.exists(DB_PATH)
    c = sqlite3.connect(DB_PATH, timeout=60, isolation_level=None)
    c.row_factory = sqlite3.Row
    # 共享盘（GPFS/NFS）上不能用 WAL（依赖同机共享内存），用回滚日志 + POSIX 锁
    c.execute("PRAGMA journal_mode=DELETE")
    c.execute("PRAGMA busy_timeout=60000")
    c.executescript(SCHEMA)
    cols = {r[1] for r in c.execute("PRAGMA table_info(tasks)")}
    for col, typ in (("owner", "TEXT"), ("run_as", "TEXT")):
        if col not in cols:
            c.execute("ALTER TABLE tasks ADD COLUMN %s %s" % (col, typ))
    if new:
        try:
            os.chmod(DB_PATH, 0o666)
        except OSError:
            pass
    return c


class tx:
    """BEGIN IMMEDIATE 写事务。"""
    def __init__(self, c):
        self.c = c

    def __enter__(self):
        self.c.execute("BEGIN IMMEDIATE")
        return self.c

    def __exit__(self, et, ev, tb):
        self.c.execute("COMMIT" if et is None else "ROLLBACK")


def set_meta(c, k, v):
    c.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))


def get_meta(c, k, default=None):
    r = c.execute("SELECT value FROM meta WHERE key=?", (k,)).fetchone()
    return r[0] if r else default


# ---------------------------------------------------------------- 远程调用

def host_cfg(cfg, name):
    for h in cfg["hosts"]:
        if h["name"] == name:
            return h
    return None


def user_ok(h, run_as):
    """主机可限定提交账户（hosts[].users，如 ["root"]，按实际登录账户）：其他账户提交的任务不会被放到这台机器。"""
    users = h.get("users")
    return not users or (run_as or "root") in users


def host_visible(cfg, name):
    """当前账户能看到的主机：限定了账户（users）的机器，名单外的账户在 ls/gpus/host list 里看不到。"""
    h = host_cfg(cfg, name)
    return bool(h) and user_ok(h, login_user())


def remote_root(cfg, h):
    """任务目录（脚本/日志/退出码）。默认放共享盘 HOME/tasks，各机器都能直接读日志。"""
    return h.get("root") or cfg.get("task_root") or os.path.join(HOME, "tasks")


def ssh_base(cfg):
    cdir = os.path.join(os.path.expanduser("~"), ".gpuq-ssh")  # ControlPath 是 socket，放本地盘
    os.makedirs(cdir, exist_ok=True)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
            "-o", "ControlMaster=auto", "-o", "ControlPath=%s/%%C" % cdir, "-o", "ControlPersist=600"]


def transport(h):
    """local：就在这台机器上执行；ssh：经别名过去；None：本机到不了。"""
    if h.get("transport") == "local" or (h.get("hostname") and h["hostname"] == socket.gethostname()):
        return "local"
    if h.get("ssh"):
        return "ssh"
    return None


async def agent_call_async(cfg, h, op, payload=None, timeout=None):
    """异步执行 agent：本机直接起 python 子进程，远端经 ssh（agent 源码走 stdin）。超时会杀掉子进程。"""
    a = dict(payload or {})
    a.update(op=op, root=remote_root(cfg, h), backend=cfg.get("backend", "auto"))
    if h.get("fake_gpus"):
        a["fake_gpus"] = h["fake_gpus"]
    b64 = base64.b64encode(json.dumps(a).encode()).decode()
    timeout = timeout or cfg.get("ssh_timeout", 60)
    tp = transport(h)
    if tp == "local":
        cmd, data = [sys.executable, AGENT, b64], None
    elif tp == "ssh":
        with open(AGENT, "rb") as f:
            cmd, data = ssh_base(cfg) + [h["ssh"], "python3 - " + b64], f.read()
    else:
        raise RuntimeError("本机（%s）无法到达 %s：在 %s 上执行，或给它配置 ssh 别名"
                           % (socket.gethostname(), h["name"], h.get("hostname") or h["name"]))
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.PIPE if data is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(data), timeout)
    except BaseException as e:  # 超时 / 被取消：不留孤儿子进程
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await asyncio.shield(proc.wait())
        if isinstance(e, asyncio.TimeoutError):
            raise RuntimeError("%s 超时（%ss）" % (op, timeout))
        raise
    lines = [l for l in out.decode(errors="replace").splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError((err.decode(errors="replace").strip() or "exit %d" % proc.returncode)[-300:])
    res = json.loads(lines[-1])
    if not res.get("ok"):
        raise AgentError(res.get("error", "agent error"))
    return res["result"]


def agent_call(cfg, h, op, payload=None, timeout=None):
    """CLI 侧的同步入口（rm --kill / host add / clean 等一次性调用）。"""
    return asyncio.run(agent_call_async(cfg, h, op, payload, timeout))


async def gather_limited(n, coros):
    """并发执行，最多 n 路同时跑。"""
    sem = asyncio.Semaphore(n)

    async def run(co):
        async with sem:
            return await co
    return await asyncio.gather(*(run(co) for co in coros))


class AgentError(RuntimeError):
    """agent 明确返回的错误（区别于 SSH 不通/超时）。"""


# ---------------------------------------------------------------- 调度核心

def parse_list(s):
    return json.loads(s) if s else None


def gpu_view(cfg, c, now=None):
    """由 gpu_state + reservations + tasks 组装每张卡的视图：{(host,idx): {...}}。"""
    now = now or time.time()
    view = {}
    for r in c.execute("SELECT * FROM gpu_state"):
        if not host_cfg(cfg, r["host"]):
            continue
        view[(r["host"], r["idx"])] = {"host": r["host"], "idx": r["idx"], "used": r["used"], "total": r["total"],
                                        "util": r["util"], "nprocs": r["nprocs"], "ts": r["ts"], "res": 0.0,
                                        "tasks": [], "excl": False, "last_start": 0.0}
    for r in c.execute("SELECT host,gpu,SUM(mb) mb FROM reservations GROUP BY host,gpu"):
        if (r["host"], r["gpu"]) in view:
            view[(r["host"], r["gpu"])]["res"] = r["mb"]
    for t in c.execute("SELECT id,name,host,gpus,exclusive,started_at,state FROM tasks WHERE host IS NOT NULL "
                       "AND (state IN ('starting','running') OR started_at>?)", (now - cfg["cooldown"],)):
        for g in parse_list(t["gpus"]) or []:
            v = view.get((t["host"], g))
            if not v:
                continue
            if t["state"] in ("starting", "running"):
                v["tasks"].append(t["id"])
                v["excl"] = v["excl"] or bool(t["exclusive"])
            v["last_start"] = max(v["last_start"], t["started_at"] or 0)
    for v in view.values():
        v["eff"] = v["used"] + v["res"]
        v["ratio"] = v["eff"] / v["total"] if v["total"] else 1.0
    return view


def gpu_block_reason(cfg, v, now, task=None):
    """不可放置的原因；可放返回 None。task=None 时只看通用条件。"""
    if v["excl"]:
        return "独占中"
    if v["ratio"] >= cfg["mem_threshold"]:
        return "占比≥%d%%" % round(cfg["mem_threshold"] * 100)
    if now - v["last_start"] < cfg["cooldown"]:
        return "冷却%ds" % (cfg["cooldown"] - (now - v["last_start"]))
    if task is not None:
        if task["mem_mb"] and v["total"] - v["eff"] < task["mem_mb"]:
            return "剩余显存不足"
        if task["exclusive"] and (v["nprocs"] > 0 or v["tasks"] or v["res"] > 0):
            return "非空卡"
    return None


class Scheduler:
    """一轮调度（asyncio）：并发采样各机器 → 回收结束任务 → 并发复核 starting → 释放预留 →
    串行决定放置（决策必须串行，保证同一轮不抢卡）→ 并发启动。数据库操作很短，直接同步执行。"""

    def __init__(self, cfg, c, log=print):
        self.cfg, self.c, self.log = cfg, c, log
        self.conc = max(1, int(cfg.get("max_concurrency", 4)))

    async def call(self, h, op, payload=None, timeout=None):
        async with self.sem:
            return await agent_call_async(self.cfg, h, op, payload, timeout)

    # 1) 采样 + 回收
    async def probe_all(self):
        tasks_by_host = {}
        for t in self.c.execute("SELECT id,host,pid,pstart FROM tasks WHERE state='running'"):
            tasks_by_host.setdefault(t["host"], []).append({"id": t["id"], "pid": t["pid"], "start": t["pstart"]})

        async def one(h):
            try:
                return h, await self.call(h, "probe", {"samples": self.cfg["samples"], "gap": self.cfg["sample_gap"],
                                                       "tasks": tasks_by_host.get(h["name"], [])}), None
            except Exception as e:
                return h, None, str(e) or type(e).__name__
        return await asyncio.gather(*(one(h) for h in self.cfg["hosts"]))

    async def tick(self):
        self.sem = asyncio.Semaphore(self.conc)  # 在运行中的事件循环里创建
        cfg, c, now = self.cfg, self.c, time.time()
        ok_hosts = set()
        for h, res, err in await self.probe_all():
            name = h["name"]
            with tx(c):
                c.execute("INSERT OR REPLACE INTO host_state VALUES(?,?,?,?)", (name, 0 if err else 1, err, now))
                if err:
                    continue
                ok_hosts.add(name)
                c.execute("DELETE FROM gpu_state WHERE host=?", (name,))
                for g in res["gpus"]:
                    c.execute("INSERT INTO gpu_state VALUES(?,?,?,?,?,?,?,?)",
                              (name, g["index"], g["uuid"], g["used"], g["total"], g["util"], g["nprocs"], now))
                for s in res["tasks"]:
                    if s["alive"]:
                        continue
                    rc = s["rc"]
                    st = "lost" if rc is None else ("done" if rc == 0 else "failed")
                    n = c.execute("UPDATE tasks SET state=?,exit_code=?,ended_at=? WHERE id=? AND state='running'",
                                  (st, rc, now, s["id"])).rowcount
                    if n:
                        self.log("#%d %s（exit=%s）" % (s["id"], STATE_ZH[st], rc))
            if err:
                self.log("⚠️ %s 采样失败：%s" % (name, err))
        # 结束任务的预留
        with tx(c):
            c.execute("DELETE FROM reservations WHERE task_id NOT IN (SELECT id FROM tasks WHERE state IN ('starting','running'))")
        # 上次中断在 starting 的任务：并发查远端是否已起
        starting = [t for t in c.execute("SELECT * FROM tasks WHERE state='starting'").fetchall() if t["host"] in ok_hosts]
        if starting:
            await asyncio.gather(*(self.resolve_starting(t) for t in starting))
        # 释放预留：超时或显存已涨上来
        gs = {(r["host"], r["idx"]): r["used"] for r in c.execute("SELECT host,idx,used FROM gpu_state")}
        with tx(c):
            for r in c.execute("SELECT * FROM reservations").fetchall():
                used = gs.get((r["host"], r["gpu"]))
                if now >= r["expires_at"] or (used is not None and r["host"] in ok_hosts and
                                              used - r["baseline"] >= cfg["reserve_release_ratio"] * r["mb"]):
                    c.execute("DELETE FROM reservations WHERE id=?", (r["id"],))
        await self.place(ok_hosts, now)
        set_meta(c, "last_tick", now)

    async def resolve_starting(self, t):
        h = host_cfg(self.cfg, t["host"])
        try:
            r = await self.call(h, "lookup", {"id": t["id"]})
        except Exception as e:
            self.log("#%d 查询启动状态失败：%s" % (t["id"], e))
            return
        with tx(self.c):
            if r["exists"]:
                self.c.execute("UPDATE tasks SET state='running',pid=?,pstart=? WHERE id=? AND state='starting'",
                               (r["pid"], r["start"], t["id"]))
            else:
                self.c.execute("UPDATE tasks SET state='queued',host=NULL,gpus=NULL,started_at=NULL "
                               "WHERE id=? AND state='starting'", (t["id"],))
                self.c.execute("DELETE FROM reservations WHERE task_id=?", (t["id"],))

    # 2) 放置：串行决策 + 预留，再并发启动
    async def place(self, ok_hosts, now):
        cfg, c = self.cfg, self.c
        view = gpu_view(cfg, c, now)
        taken, held, launches = set(), set(), []
        queued = c.execute("SELECT * FROM tasks WHERE state='queued' ORDER BY priority DESC, created_at, id").fetchall()
        for t in queued:
            choice = self.choose(t, view, ok_hosts, now, taken | held)
            if choice is None:
                if cfg["strict_fifo"]:
                    break
                if now - t["created_at"] > cfg["starve_after"]:  # 卡位：它最可能用到的卡不再让给后面的任务
                    for host in self.allowed_hosts(t, ok_hosts):
                        cands = sorted((v for k, v in view.items() if k[0] == host and self.gpu_allowed(t, v)
                                        and k not in taken | held), key=lambda v: v["ratio"])
                        if len(cands) >= t["n_gpus"]:
                            held.update((v["host"], v["idx"]) for v in cands[:t["n_gpus"]])
                continue
            host, gpus = choice
            if self.reserve(t, host, gpus, view, now):
                taken.update((host, g) for g in gpus)
                launches.append((t, host, gpus))
        if launches:
            await asyncio.gather(*(self.start(t, host, gpus, now) for t, host, gpus in launches))

    def allowed_hosts(self, t, ok_hosts):
        allow = parse_list(t["host_allow"])
        return [h["name"] for h in self.cfg["hosts"] if h["name"] in ok_hosts and (not allow or h["name"] in allow)
                and user_ok(h, t["run_as"])]

    def gpu_allowed(self, t, v):
        allow = parse_list(t["gpu_allow"])
        hcfg = host_cfg(self.cfg, v["host"]) or {}
        hallow = hcfg.get("gpus")
        return (not allow or v["idx"] in allow) and (not hallow or v["idx"] in hallow)

    def choose(self, t, view, ok_hosts, now, excluded):
        best = None
        for host in self.allowed_hosts(t, ok_hosts):
            elig = [v for k, v in view.items() if k[0] == host and k not in excluded and self.gpu_allowed(t, v)
                    and gpu_block_reason(self.cfg, v, now, t) is None]
            if len(elig) < t["n_gpus"]:
                continue
            elig.sort(key=lambda v: (v["ratio"], v["idx"]))
            pick = elig[:t["n_gpus"]]
            score = sum(v["ratio"] for v in pick)
            if best is None or score < best[0]:
                best = (score, host, [v["idx"] for v in pick])
        return None if best is None else (best[1], best[2])

    def reserve(self, t, host, gpus, view, now):
        """queued → starting 并写入预留（同步、事务内），同时更新本轮内存视图。"""
        cfg, c = self.cfg, self.c
        with tx(c):
            if not c.execute("UPDATE tasks SET state='starting',host=?,gpus=?,started_at=?,attempts=attempts+1 "
                             "WHERE id=? AND state='queued'", (host, json.dumps(gpus), now, t["id"])).rowcount:
                return False
            for g in gpus:
                v = view[(host, g)]
                mb = t["mem_mb"] or cfg["mem_threshold"] * v["total"]
                c.execute("INSERT INTO reservations(task_id,host,gpu,mb,baseline,created_at,expires_at) "
                          "VALUES(?,?,?,?,?,?,?)", (t["id"], host, g, mb, v["used"], now, now + cfg["reserve_ttl"]))
                v["res"] += mb
                v["eff"] += mb
                v["ratio"] = v["eff"] / v["total"]
                v["last_start"] = now
                v["tasks"].append(t["id"])
                v["excl"] = v["excl"] or bool(t["exclusive"])
        return True

    async def start(self, t, host, gpus, now):
        cfg, c = self.cfg, self.c
        h = host_cfg(cfg, host)
        bad = verify_stamp(t)
        if bad:  # 库被改过或冒充账户：直接判失败，不启动
            with tx(c):
                c.execute("UPDATE tasks SET state='failed',error=?,ended_at=? WHERE id=? AND state='starting'",
                          ("身份校验失败：" + bad, now, t["id"]))
                c.execute("DELETE FROM reservations WHERE task_id=?", (t["id"],))
            self.log("#%d 身份校验失败：%s" % (t["id"], bad))
            return
        try:
            r = await self.call(h, "launch", {"id": t["id"], "cmd": t["cmd"], "cwd": t["cwd"],
                                              "env": json.loads(t["env"] or "{}"), "gpus": gpus,
                                              "run_as": t["run_as"]})
        except AgentError as e:  # 远端明确失败：退回排队，连续 3 次失败判失败
            with tx(c):
                st = "failed" if t["attempts"] + 1 >= 3 else "queued"
                c.execute("UPDATE tasks SET state=?,host=CASE WHEN ?='failed' THEN host END,"
                          "gpus=CASE WHEN ?='failed' THEN gpus END,error=?,ended_at=CASE WHEN ?='failed' THEN ? END "
                          "WHERE id=? AND state='starting'", (st, st, st, str(e), st, now, t["id"]))
                c.execute("DELETE FROM reservations WHERE task_id=?", (t["id"],))
            self.log("#%d 启动失败（%s）：%s" % (t["id"], STATE_ZH[st], e))
            return
        except Exception as e:  # SSH 不通/超时：保持 starting，下一轮 lookup 决定
            self.log("#%d 启动请求未确认：%s（下一轮复核）" % (t["id"], e))
            return
        with tx(c):
            n = c.execute("UPDATE tasks SET state='running',pid=?,pstart=?,error=NULL WHERE id=? AND state='starting'",
                          (r["pid"], r["start"], t["id"])).rowcount
        if not n:  # 启动期间被 rm 了
            try:
                await self.call(h, "kill", {"pid": r["pid"], "start": r["start"], "grace": cfg["kill_grace"]},
                                timeout=cfg["kill_grace"] + 60)
            except Exception:
                pass
            self.log("#%d 启动时已被删除，已终止远端进程" % t["id"])
            return
        self.log("#%d 已启动 → %s GPU %s（pid %s）" % (t["id"], host, ",".join(map(str, gpus)), r["pid"]))


# ---------------------------------------------------------------- 守护进程

def daemon_info():
    """守护进程在跑则返回 (hostname, pid)，否则 None。
    用 POSIX 记录锁（fcntl.lockf）判断——GPFS 等共享盘上跨机器也一致；flock 在共享盘上不可靠。"""
    ensure_home()
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        try:
            host, pid = open(LOCK_PATH).read().split()[:2]
            return host, int(pid)
        except Exception:
            return "?", -1
    else:
        fcntl.lockf(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def daemon_run(cfg):
    ensure_home()
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        info = daemon_info()
        print("守护进程已在运行（%s pid %s），本实例退出" % info if info else "拿不到锁，退出", flush=True)
        time.sleep(10)  # 服务模式下避免被反复秒拉
        return 1
    try:
        os.chmod(LOCK_PATH, 0o666)
    except OSError:
        pass
    os.ftruncate(fd, 0)
    os.write(fd, ("%s %d\n" % (socket.gethostname(), os.getpid())).encode())

    def log(msg):
        print("%s %s" % (time.strftime("%F %T"), msg), flush=True)
    c = db()
    log("gpuqd 启动 %s pid=%d hosts=%s 阈值=%.0f%%（asyncio）" % (socket.gethostname(), os.getpid(),
        [h["name"] for h in cfg["hosts"]], cfg["mem_threshold"] * 100))
    asyncio.run(daemon_main(c, log))
    log("gpuqd 退出")
    return 0


async def wait_any(events, timeout):
    """等到任一 Event 被 set 或超时。"""
    waiters = [asyncio.ensure_future(e.wait()) for e in events]
    try:
        await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for w in waiters:
            w.cancel()


async def kick_watcher(c, wake, stop, interval=1.0):
    """CLI 入队/删除时会更新 meta.kick；变了就唤醒调度循环，不必等满 poll_interval。"""
    last = get_meta(c, "kick")
    while not stop.is_set():
        await wait_any([stop], interval)
        try:
            v = get_meta(c, "kick")
        except sqlite3.Error:
            continue
        if v != last:
            last = v
            wake.set()


async def daemon_main(c, log):
    loop = asyncio.get_running_loop()
    stop, wake = asyncio.Event(), asyncio.Event()
    for sg in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sg, stop.set)
    watcher = asyncio.ensure_future(kick_watcher(c, wake, stop))
    idle_since = None
    try:
        while not stop.is_set():
            cfg = load_cfg()  # 支持热改配置
            wake.clear()
            try:
                # 整轮设上限，防止某台机器卡死拖住调度；被取消的 agent 子进程会被杀掉，starting 下一轮复核
                await asyncio.wait_for(Scheduler(cfg, c, log).tick(), cfg.get("tick_timeout", 300))
            except asyncio.TimeoutError:
                log("tick 超时（>%ss），下一轮继续" % cfg.get("tick_timeout", 300))
            except Exception as e:
                log("tick 异常：%r" % e)
            busy = c.execute("SELECT COUNT(*) FROM tasks WHERE state IN ('queued','starting','running')").fetchone()[0]
            if busy:
                idle_since = None
            else:
                idle_since = idle_since or time.time()
                if cfg.get("idle_exit") and time.time() - idle_since > cfg["idle_exit"]:
                    log("空闲 %ds，自动退出" % cfg["idle_exit"])
                    break
            await wait_any([stop, wake], cfg["poll_interval"])
    finally:
        stop.set()
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


def run_service(cfg, action):
    cmd = (cfg.get("service") or {}).get(action)
    if not cmd:
        return None
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    return r.returncode, r.stdout.decode(errors="replace").strip()


def daemon_start(cfg, quiet=False):
    """确保守护进程在跑：已在跑什么都不做；在 daemon_host 上优先走服务管理命令，否则直接后台拉起。"""
    info = daemon_info()
    if info:
        if not quiet:
            print("守护进程已在运行（%s pid %s）" % info)
        return True
    me = socket.gethostname()
    if cfg.get("daemon_host") and cfg["daemon_host"] != me:
        print("⚠️ 守护进程没有运行，且它应运行在 %s（当前在 %s）：请到那台机器执行 gpuq daemon start。"
              "任务已入队，服务恢复后会自动调度。" % (cfg["daemon_host"], me))
        return False
    how = "服务"
    r = run_service(cfg, "start")
    if r is None or r[0] != 0:
        if r is not None:
            print("⚠️ 服务启动命令失败（%s），改为直接后台启动" % r[1][-200:])
        how = "后台进程"
        with open(DLOG_PATH, "ab") as lf:
            subprocess.Popen([sys.executable, os.path.realpath(__file__), "daemon", "run"], stdin=subprocess.DEVNULL,
                             stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    for _ in range(50):
        time.sleep(0.2)
        info = daemon_info()
        if info:
            print("守护进程已启动（%s，%s pid %s）" % ((how,) + info))
            return True
    print("⚠️ 守护进程未能在 10s 内启动，查看 %s" % DLOG_PATH)
    return False


def daemon_stop(cfg):
    info = daemon_info()
    if not info:
        print("守护进程未运行")
        return
    r = run_service(cfg, "stop")
    if r is None:
        if info[0] != socket.gethostname():
            sys.exit("守护进程在 %s 上（pid %s），请到那台机器停止" % info)
        os.kill(info[1], signal.SIGTERM)
    elif r[0] != 0:
        sys.exit("服务停止命令失败：%s" % r[1][-300:])
    for _ in range(100):
        time.sleep(0.1)
        if not daemon_info():
            print("守护进程已停止（运行中的任务不受影响，服务重启后继续跟踪）")
            return
    print("守护进程未在 10s 内退出")


def kick(c):
    set_meta(c, "kick", "%.6f" % time.time())


# ---------------------------------------------------------------- 显示工具

def dwidth(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def table(headers, rows):
    rows = [[str(x) for x in r] for r in rows]
    w = [max([dwidth(h)] + [dwidth(r[i]) for r in rows]) for i, h in enumerate(headers)]
    fmt = lambda r: "  ".join(x + " " * (w[i] - dwidth(x)) for i, x in enumerate(r)).rstrip()
    return "\n".join([fmt(headers)] + [fmt(r) for r in rows])


def dur(sec):
    if sec is None:
        return "-"
    sec = int(max(0, sec))
    d, sec = divmod(sec, 86400)
    h, sec = divmod(sec, 3600)
    m, s = divmod(sec, 60)
    return ("%dd" % d if d else "") + "%02d:%02d:%02d" % (h, m, s)


def gb(mb):
    return "%.1f" % (mb / 1024.0)


def parse_mem(s):
    s = s.strip().upper().rstrip("B")
    mult = {"G": 1024.0, "M": 1.0, "T": 1024.0 * 1024}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s) * 1024.0  # 无单位按 GB


def task_digest(tid, cmd, cwd, env, run_as):
    return hashlib.sha256(json.dumps([tid, cmd, cwd, env, run_as], ensure_ascii=False).encode()).hexdigest()


def write_stamp(t):
    """入队后由提交者本人写凭证（O_EXCL，粘滞位目录里别人不能删改）。"""
    if not os.path.isdir(STAMP_DIR):
        try:
            os.makedirs(STAMP_DIR, exist_ok=True)
            os.chmod(STAMP_DIR, 0o1777)
        except OSError:
            pass
    path = os.path.join(STAMP_DIR, str(t["id"]))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(task_digest(t["id"], t["cmd"], t["cwd"], t["env"], t["run_as"]))


def verify_stamp(t):
    """守护进程启动任务前核对：凭证属主是 run_as 账户、内容与库里的任务一致。不通过返回原因。"""
    path = os.path.join(STAMP_DIR, str(t["id"]))
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return "缺少提交凭证"
    import stat as _stat
    if not _stat.S_ISREG(st.st_mode):
        return "提交凭证不是普通文件"
    try:
        uid = pwd.getpwnam(t["run_as"] or "root").pw_uid
    except KeyError:
        return "账户 %s 不存在" % t["run_as"]
    if st.st_uid != uid:
        return "提交凭证属主与账户 %s 不符" % t["run_as"]
    with open(path) as f:
        if f.read().strip() != task_digest(t["id"], t["cmd"], t["cwd"], t["env"], t["run_as"]):
            return "任务内容与提交时不一致"
    return None


def task_where(t):
    if t["host"]:
        return "%s:%s" % (t["host"], ",".join(map(str, parse_list(t["gpus"]) or [])))
    return "-"


def short(s, n=40):
    s = " ".join(str(s).split())
    return s if dwidth(s) <= n else s[:n - 1] + "…"


# ---------------------------------------------------------------- 用户

ENV_SKIP = re.compile(r"^(SSH_|TMUX|TERM|PWD$|OLDPWD$|SHLVL$|_$|CUDA_VISIBLE_DEVICES$|DISPLAY$|LS_COLORS$|"
                      r"PS1$|PROMPT_COMMAND$|MAIL$|LOGNAME$|GPUQ_TASK_ID$|XDG_|DBUS_|KRB5|STY$|WINDOW$)")


def login_user():
    """实际登录账户：按进程 uid 查，不看 USER/LOGNAME 等环境变量（可伪造）。"""
    try:
        return pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        return str(os.geteuid())


def current_user():
    """提交人：非 root 账户固定为登录名；root 账户：GPUQ_USER > 按当前目录推断（owner_path_patterns） > root。"""
    lu = login_user()
    if lu != "root":
        return lu, "login"
    u = os.environ.get("GPUQ_USER")
    if u:
        return u, "GPUQ_USER"
    cfg = load_cfg()
    skip = {x.lower() for x in cfg.get("owner_skip", [])}
    cwd = os.getcwd()
    for r in cfg.get("owner_path_patterns", []):
        m = re.match(r, cwd)
        if m and m.group(1).lower() not in skip:
            return m.group(1), "cwd"
    return "root", "default"


# ---------------------------------------------------------------- 命令

def live_probe(cfg, c):
    """守护进程不在时，status/gpus 直接采一次样（不改任务状态）。各机器并发采样。"""
    now = time.time()

    async def one(h):
        try:
            return h, await agent_call_async(cfg, h, "probe", {"samples": 1}), None
        except Exception as e:
            return h, None, str(e) or type(e).__name__

    async def all_():
        return await gather_limited(cfg.get("max_concurrency", 4), [one(h) for h in cfg["hosts"] if user_ok(h, login_user())])
    res = asyncio.run(all_())
    with tx(c):
        for h, r, err in res:
            c.execute("INSERT OR REPLACE INTO host_state VALUES(?,?,?,?)", (h["name"], 0 if err else 1, err, now))
            if r:
                c.execute("DELETE FROM gpu_state WHERE host=?", (h["name"],))
                for g in r["gpus"]:
                    c.execute("INSERT INTO gpu_state VALUES(?,?,?,?,?,?,?,?)",
                              (h["name"], g["index"], g["uuid"], g["used"], g["total"], g["util"], g["nprocs"], now))


GPU_HEADERS = ["主机", "GPU", "显存已用", "占比", "预留GB", "有效占比", "利用率", "可调度", "本队列任务"]


def gpu_rows(cfg, c, now):
    view = gpu_view(cfg, c, now)
    rows, data = [], []
    for k in sorted(view):
        v = view[k]
        if not host_visible(cfg, v["host"]):
            continue
        hc = host_cfg(cfg, v["host"]) or {}
        reason = "不在可用列表" if hc.get("gpus") and v["idx"] not in hc["gpus"] else gpu_block_reason(cfg, v, now)
        rows.append([v["host"], v["idx"], "%s/%s GB" % (gb(v["used"]), gb(v["total"])), "%.1f%%" % (100 * v["used"] / v["total"]),
                     gb(v["res"]) if v["res"] else "-", "%.1f%%" % (100 * v["ratio"]), "%d%%" % round(v["util"] or 0),
                     ("✓" + (" 仅" + "/".join(hc["users"]) + "账户" if hc.get("users") else "")) if reason is None else "✗ " + reason,
                     ",".join("#%d" % i for i in v["tasks"]) or "-"])
        data.append(dict(v, schedulable=reason is None, reason=reason))
    return rows, data


def render_status(cfg, c, show_all, as_json, mine=False):
    now = time.time()
    info = daemon_info()
    last = float(get_meta(c, "last_tick", 0) or 0)
    if not info or now - last > 3 * cfg["poll_interval"] + 30:
        live_probe(cfg, c)
    hs = {r["host"]: r for r in c.execute("SELECT * FROM host_state")}
    rows, gdata = gpu_rows(cfg, c, now)
    q = "SELECT * FROM tasks %s ORDER BY CASE state WHEN 'running' THEN 0 WHEN 'starting' THEN 1 WHEN 'queued' THEN 2 ELSE 3 END, " \
        "CASE WHEN state='queued' THEN -priority ELSE 0 END, CASE WHEN state IN ('queued','running','starting') THEN created_at ELSE -COALESCE(ended_at,created_at) END"
    tasks = c.execute(q % ("" if show_all else "WHERE state IN ('queued','starting','running')")).fetchall()
    if mine:
        me = current_user()[0]
        tasks = [t for t in tasks if t["owner"] == me]
    n_fin = c.execute("SELECT COUNT(*) FROM tasks WHERE state NOT IN ('queued','starting','running')").fetchone()[0]
    if as_json:
        print(json.dumps({"daemon": list(info) if info else None, "last_tick": last, "mem_threshold": cfg["mem_threshold"],
                          "hosts": {k: dict(v) for k, v in hs.items() if host_visible(cfg, k)}, "gpus": gdata,
                          "tasks": [dict(t) for t in tasks]}, ensure_ascii=False, indent=2))
        return
    out = []
    out.append(table(GPU_HEADERS, rows) if rows else "（暂无 GPU 数据）")
    for name, h in hs.items():
        if host_visible(cfg, name) and not h["ok"]:
            out.append("⚠️ %s 不可达：%s" % (name, short(h["error"], 100)))
    dstate = ("守护进程运行中（%s pid %s，上次调度 %ds 前）" % (info[0], info[1], now - last) if info
              else "⚠️ 守护进程未运行（gpuq daemon start；add 时会自动拉起）")
    out.append("叠加阈值：有效已用占比 < %d%% · %s" % (round(cfg["mem_threshold"] * 100), dstate))
    out.append("")
    utils = {(g["host"], g["idx"]): g["util"] for g in gdata}
    trows, nxt = [], True
    for t in tasks:
        if t["state"] == "queued":
            age, mark = now - t["created_at"], ("← 下一个" if nxt else "")
            nxt = False
        elif t["state"] in ("running", "starting"):
            age, mark = now - (t["started_at"] or now), ""
        else:
            age = (t["ended_at"] or now) - (t["started_at"] or t["created_at"])
            mark = ("exit=%s" % t["exit_code"]) if t["exit_code"] is not None else ""
        tu = "-"
        if t["state"] in ("running", "starting") and t["host"]:
            us = [utils.get((t["host"], g)) for g in parse_list(t["gpus"]) or []]
            tu = ",".join("%d%%" % round(u) if u is not None else "?" for u in us) or "-"
        req = "%d卡" % t["n_gpus"] + (" %sG" % gb(t["mem_mb"]) if t["mem_mb"] else "") + (" 独占" if t["exclusive"] else "")
        trows.append(["#%d" % t["id"], STATE_ZH.get(t["state"], t["state"]), t["owner"] or "-", task_where(t),
                      short(t["name"], 28), req, tu, t["priority"], dur(age), mark or (short(t["error"], 30) if t["error"] else "")])
    if trows:
        out.append(table(["ID", "状态", "提交人", "位置", "名称", "需求", "利用率", "优先级", "时长", "备注"], trows))
    else:
        out.append("队列为空")
    if not show_all and n_fin:
        out.append("（另有 %d 个已结束任务，gpuq status -a 查看）" % n_fin)
    print("\n".join(out))


def cmd_add(cfg, c, a):
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("缺少命令：gpuq add [选项] -- <命令>")
    cmd_s = cmd[0] if len(cmd) == 1 else " ".join(shlex.quote(x) for x in cmd)
    hosts = [h.strip() for h in a.host.split(",")] if a.host else None
    for h in hosts or []:
        if not host_cfg(cfg, h):
            sys.exit("未知主机 %s（gpuq host add %s 先添加）" % (h, h))
    on = [int(x) for x in a.on.split(",")] if a.on else None
    if on and len(on) < a.gpus:
        sys.exit("--on 指定的卡数少于 -g")
    me = login_user()
    if a.user and me != "root":
        sys.exit("非 root 账户不能指定提交人，提交人固定为登录名 %s" % me)
    owner, src = (a.user, "-u") if a.user else current_user()
    if not cfg["hosts"]:
        sys.exit("还没有配置 GPU 机器：gpuq host add <名字>")
    usable = [h for h in cfg["hosts"] if (not hosts or h["name"] in hosts) and user_ok(h, me)]
    if not usable:
        sys.exit("账户 %s 不能用 %s（%s）" % (me, ",".join(hosts or [h["name"] for h in cfg["hosts"]]), "；".join(
            "%s 仅限账户 %s" % (h["name"], "/".join(h["users"])) for h in cfg["hosts"] if h.get("users"))))
    env = {} if a.no_env else {k: v for k, v in os.environ.items() if not ENV_SKIP.match(k)}
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    with tx(c):
        cur = c.execute("INSERT INTO tasks(name,cmd,cwd,env,host_allow,gpu_allow,n_gpus,mem_mb,priority,exclusive,"
                        "state,created_at,owner,run_as) VALUES(?,?,?,?,?,?,?,?,?,?, 'queued', ?,?,?)",
                        (a.name or short(cmd_s, 30), cmd_s, os.path.abspath(a.cwd) if a.cwd else os.getcwd(),
                         json.dumps(env), json.dumps(hosts) if hosts else None, json.dumps(on) if on else None, a.gpus,
                         parse_mem(a.mem) if a.mem else None, a.priority, 1 if a.exclusive else 0, time.time(),
                         owner, me))
        tid = cur.lastrowid
        t = c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        write_stamp(t)  # 写在事务里：凭证写不了就不入队
        ahead = c.execute("SELECT COUNT(*) FROM tasks WHERE state='queued' AND id<>? AND priority>=?",
                          (tid, a.priority)).fetchone()[0]
        kick(c)
    print("已入队 #%d（提交人 %s，前面还有 %d 个排队）" % (tid, owner, ahead))
    if src == "default":
        print("提示：root 账户提交时 export GPUQ_USER=<你的名字> 或 add -u <名字>，队列里才能区分是谁的任务")
    if not a.no_daemon:
        daemon_start(cfg, quiet=True)
    if a.wait:
        sys.stdout.flush()
        sys.exit(follow_task(cfg, c, tid, cancel=True))


def cmd_rm(cfg, c, a):
    me = current_user()[0]
    if a.all_queued:
        with tx(c):
            if a.force:
                n = c.execute("UPDATE tasks SET state='removed',ended_at=? WHERE state='queued'", (time.time(),)).rowcount
            else:
                n = c.execute("UPDATE tasks SET state='removed',ended_at=? WHERE state='queued' AND owner=?",
                              (time.time(), me)).rowcount
            kick(c)
        print("已删除 %d 个排队任务%s" % (n, "（所有人）" if a.force else "（%s 的）" % me))
        return
    for tid in a.ids:
        t = c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        if not t:
            print("#%d 不存在" % tid)
            continue
        if t["owner"] and t["owner"] != me and not a.force:
            print("#%d 是 %s 的任务（你是 %s），确认要删加 --force" % (tid, t["owner"], me))
            continue
        if t["state"] == "running" and not a.kill:
            print("#%d 正在运行（%s），加 --kill 终止" % (tid, task_where(t)))
            continue
        if t["state"] in FINISHED:
            print("#%d 已结束（%s），用 gpuq clean 清理记录" % (tid, STATE_ZH[t["state"]]))
            continue
        cancel_task(cfg, c, tid)


def cancel_task(cfg, c, tid, out=print):
    """排队中/启动中 → 退出排队（removed）；运行中 → 标记 killed 并整组 kill。状态变了会重试一次。"""
    for _ in range(3):
        t = c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        if t is None or t["state"] in FINISHED:
            out("#%d 已结束（%s）" % (tid, STATE_ZH.get(t["state"], "?") if t else "不存在"))
            return t["state"] if t else None
        if t["state"] in ("queued", "starting"):
            with tx(c):
                n = c.execute("UPDATE tasks SET state='removed',ended_at=? WHERE id=? AND state=?",
                              (time.time(), tid, t["state"])).rowcount
                c.execute("DELETE FROM reservations WHERE task_id=?", (tid,))
                kick(c)
            if n:
                out("#%d 已退出排队" % tid if t["state"] == "queued" else "#%d 已取消（启动中，守护进程会终止刚起的进程）" % tid)
                return "removed"
            continue
        # running
        with tx(c):
            n = c.execute("UPDATE tasks SET state='killed',ended_at=? WHERE id=? AND state='running'",
                          (time.time(), tid)).rowcount
            c.execute("DELETE FROM reservations WHERE task_id=?", (tid,))
            kick(c)
        if not n:
            continue
        try:
            r = agent_call(cfg, host_cfg(cfg, t["host"]), "kill",
                           {"pid": t["pid"], "start": t["pstart"], "grace": cfg["kill_grace"]},
                           timeout=cfg["kill_grace"] + 60)
            out("#%d 已终止（%s）" % (tid, r.get("signal") or r.get("reason")))
        except Exception as e:
            out("#%d 已标记终止，但远端 kill 失败：%s（pid %s @ %s）" % (tid, e, t["pid"], t["host"]))
        return "killed"
    out("#%d 状态一直在变，请重试" % tid)
    return None


class _Interrupt(Exception):
    pass


def task_log_path(cfg, t):
    h = host_cfg(cfg, t["host"]) or {"name": t["host"]}
    return os.path.expanduser(os.path.join(remote_root(cfg, h), str(t["id"]), "out.log"))


def last_lines(f, n):
    f.seek(0, 2)
    size = f.tell()
    f.seek(max(0, size - 2 * 1024 * 1024))
    data = f.read()
    if size > 2 * 1024 * 1024:
        data = data.split(b"\n", 1)[-1]
    lines = data.splitlines(True)
    return b"".join(lines[-n:]) if n else b""


def follow_task(cfg, c, tid, cancel, lines=None):
    """跟随任务：排队时显示前面还有几个，运行后实时输出日志，结束后返回任务退出码。
    cancel=True（add --wait）：Ctrl-C / 终端断开 / SIGTERM 时让任务退出排队或整组 kill；
    cancel=False（log -f）：Ctrl-C 只停止观看。"""
    err = sys.stderr
    tty = err.isatty()

    def note(msg, end="\n"):
        try:
            if tty:
                err.write("\r\033[K" + msg + end)
            else:
                err.write(msg + "\n")
            err.flush()
        except Exception:
            pass

    def raise_int(*_):
        raise _Interrupt()
    old = {}
    sigs = [signal.SIGINT, signal.SIGTERM] + ([signal.SIGHUP] if cancel else [])
    for sg in sigs:
        old[sg] = signal.signal(sg, raise_int)
    f, last_q, last_q_t, started_note, rc_seen_at = None, None, 0, False, None
    stdout = sys.stdout.buffer

    class out:  # 终端断开（写失败）按中断处理
        @staticmethod
        def write(b):
            try:
                stdout.write(b)
            except (BrokenPipeError, OSError):
                raise _Interrupt()

        @staticmethod
        def flush():
            try:
                stdout.flush()
            except (BrokenPipeError, OSError):
                raise _Interrupt()
    try:
        while True:
            t = c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
            if t is None:
                note("#%d 不存在" % tid)
                return 1
            st = t["state"]
            if st == "queued":
                ahead = c.execute("SELECT COUNT(*) FROM tasks WHERE state='queued' AND (priority>? OR (priority=? AND "
                                  "(created_at<? OR (created_at=? AND id<?))))",
                                  (t["priority"], t["priority"], t["created_at"], t["created_at"], tid)).fetchone()[0]
                msg = "#%d 排队中：前面还有 %d 个，已等 %s%s" % (tid, ahead, dur(time.time() - t["created_at"]),
                                                       "" if daemon_info() else "（⚠️ 守护进程未运行）")
                if tty:
                    note(msg + ("  Ctrl-C 退出排队" if cancel else ""), end="")
                elif (ahead, ) != last_q or time.time() - last_q_t > 60:
                    note(msg)
                    last_q, last_q_t = (ahead, ), time.time()
                time.sleep(1)
                continue
            if t["host"] and not started_note and st in ("starting", "running"):
                note("#%d 已开始 → %s%s" % (tid, task_where(t), "（Ctrl-C 结束任务）" if cancel else ""))
                started_note = True
            path = task_log_path(cfg, t) if t["host"] else None
            if f is None and path and os.path.exists(path):
                f = open(path, "rb")
                if lines is not None:
                    out.write(last_lines(f, lines))
                    out.flush()
                    f.seek(0, 2)
            if f is not None:
                data = f.read()
                if data:
                    out.write(data)
                    out.flush()
            rcf = os.path.join(os.path.dirname(path), "rc") if path else None
            rc = None
            if rcf and os.path.exists(rcf):
                try:
                    rc = int(open(rcf).read().strip())
                except Exception:
                    rc = None
            if rc is not None or st in FINISHED:
                rc_seen_at = rc_seen_at or time.time()
                if time.time() - rc_seen_at < 1.0 and f is not None:  # 给共享盘一点时间把日志尾巴刷出来
                    time.sleep(0.3)
                    continue
                if f is not None:
                    data = f.read()
                    if data:
                        out.write(data)
                        out.flush()
                if rc is None:
                    rc = {"done": 0, "failed": t["exit_code"] if t["exit_code"] is not None else 1,
                          "killed": 137, "lost": 255, "removed": 1}.get(st, 1)
                    note("#%d %s" % (tid, STATE_ZH.get(st, st)) + ("（未运行就被删除）" if st == "removed" else ""))
                else:
                    note("#%d 结束，退出码 %d" % (tid, rc))
                return rc
            time.sleep(0.5)
    except (_Interrupt, KeyboardInterrupt):
        for sg in sigs:
            signal.signal(sg, signal.SIG_IGN)  # 收尾期间不再被打断
        if not cancel:
            note("已停止观看（任务不受影响）")
            return 130
        note("收到中断，正在结束 #%d …" % tid)
        cancel_task(cfg, c, tid, out=note)
        return 130
    finally:
        if f is not None:
            f.close()
        for sg, h in old.items():
            try:
                signal.signal(sg, h)
            except Exception:
                pass


def cmd_log(cfg, c, a):
    t = c.execute("SELECT * FROM tasks WHERE id=?", (a.id,)).fetchone()
    if not t:
        sys.exit("#%d 不存在" % a.id)
    local_ok = not t["host"] or os.path.exists(task_log_path(cfg, t)) or \
        os.path.isdir(os.path.expanduser(remote_root(cfg, host_cfg(cfg, t["host"]) or {})))
    if a.follow and local_ok:  # 排队中也先等着；任务结束后自动退出
        sys.exit(follow_task(cfg, c, a.id, cancel=False, lines=a.lines))
    if not t["host"]:
        sys.exit("#%d 还没有日志（未启动；gpuq log -f 可等它开始）" % a.id)
    h = host_cfg(cfg, t["host"]) or {"name": t["host"]}
    path = os.path.join(remote_root(cfg, h), str(a.id), "out.log")
    tail = ["tail", "-n", str(a.lines)] + (["-F"] if a.follow else [])
    if os.path.exists(os.path.expanduser(path)) or transport(h) == "local":  # 共享盘：本地直接读
        os.execvp("tail", tail + [os.path.expanduser(path)])
    if transport(h) != "ssh":
        sys.exit("日志在 %s 的 %s，本机读不到" % (t["host"], path))
    os.execvp("ssh", ssh_base(cfg) + (["-t"] if a.follow and sys.stdout.isatty() else []) +
              [h["ssh"], " ".join(tail) + " " + shlex.quote(path)])


def cmd_show(cfg, c, a):
    t = c.execute("SELECT * FROM tasks WHERE id=?", (a.id,)).fetchone()
    if not t:
        sys.exit("#%d 不存在" % a.id)
    d = dict(t)
    fmt_t = lambda x: time.strftime("%F %T", time.localtime(x)) if x else "-"
    print("#%d  %s  [%s]" % (d["id"], d["name"], STATE_ZH.get(d["state"], d["state"])))
    for k, v in [("提交人", "%s（以 %s 身份运行）" % (d["owner"], d["run_as"])), ("命令", d["cmd"]), ("工作目录", d["cwd"]),
                 ("环境变量", "%d 个（入队时的环境）" % len(json.loads(d["env"] or "{}"))),
                 ("需求", "%d 卡%s%s" % (d["n_gpus"], "，每卡 %sGB" % gb(d["mem_mb"]) if d["mem_mb"] else "", "，独占" if d["exclusive"] else "")),
                 ("限定主机", d["host_allow"] or "任意"), ("限定卡", d["gpu_allow"] or "任意"), ("优先级", d["priority"]),
                 ("位置", task_where(t)), ("PID", d["pid"] or "-"), ("入队", fmt_t(d["created_at"])),
                 ("开始", fmt_t(d["started_at"])), ("结束", fmt_t(d["ended_at"])), ("退出码", d["exit_code"]),
                 ("错误", d["error"] or "-")]:
        print("  %-6s %s" % (k, v))


def cmd_prio(cfg, c, a):
    with tx(c):
        n = c.execute("UPDATE tasks SET priority=? WHERE id=? AND state='queued'", (a.priority, a.id)).rowcount
        kick(c)
    print("#%d 优先级 → %d" % (a.id, a.priority) if n else "#%d 不在排队中" % a.id)


def cmd_clean(cfg, c, a):
    cutoff = time.time() - a.before * 86400
    rows = c.execute("SELECT id,host FROM tasks WHERE state IN (%s) AND COALESCE(ended_at,created_at)<?"
                     % ",".join("?" * len(FINISHED)), FINISHED + (cutoff,)).fetchall()
    by_host = {}
    for r in rows:
        if r["host"]:
            by_host.setdefault(r["host"], []).append(r["id"])
    for host, ids in by_host.items():
        h = host_cfg(cfg, host)
        if not h:
            continue
        try:
            agent_call(cfg, h, "clean", {"ids": ids})
        except Exception as e:
            print("⚠️ %s 远程日志清理失败：%s" % (host, e))
    with tx(c):
        c.executemany("DELETE FROM tasks WHERE id=?", [(r["id"],) for r in rows])
    for r in rows:  # 凭证尽力删（粘滞位目录里只能删自己的；root 都能删）
        try:
            os.unlink(os.path.join(STAMP_DIR, str(r["id"])))
        except OSError:
            pass
    print("已清理 %d 条已结束任务记录" % len(rows))


def cmd_gpus(cfg, c, a):
    live_probe(cfg, c)
    rows, _ = gpu_rows(cfg, c, time.time())
    print(table(GPU_HEADERS, rows) if rows else "无 GPU 数据")
    for r in c.execute("SELECT * FROM host_state WHERE ok=0"):
        if host_visible(cfg, r["host"]):
            print("⚠️ %s 不可达：%s" % (r["host"], short(r["error"], 100)))


def cmd_host(cfg, c, a):
    if a.action == "list":
        hs = {r["host"]: r for r in c.execute("SELECT * FROM host_state")}
        for h in cfg["hosts"]:
            if not host_visible(cfg, h["name"]):
                continue
            st = hs.get(h["name"])
            extra = ("  限定卡 %s" % h["gpus"]) if h.get("gpus") else ""
            extra += ("  仅限账户 %s" % "/".join(h["users"])) if h.get("users") else ""
            how = "hostname=%s" % h.get("hostname") if h.get("hostname") else ""
            how += (" ssh=%s" % h["ssh"]) if h.get("ssh") else ""
            print("%s  %s%s  %s" % (h["name"], how.strip(), extra,
                                    "-" if not st else ("✓" if st["ok"] else "✗ " + short(st["error"], 80))))
        return
    if a.action == "add":
        if host_cfg(cfg, a.name):
            sys.exit("%s 已存在" % a.name)
        h = {"name": a.name}
        if a.ssh:
            h["ssh"] = a.ssh
            if a.hostname:
                h["hostname"] = a.hostname
        else:  # 不给 ssh 别名 = 就是当前这台机器
            h["hostname"] = a.hostname or socket.gethostname()
        if a.gpus:
            h["gpus"] = [int(x) for x in a.gpus.split(",")]
        if a.users:
            h["users"] = [x.strip() for x in a.users.split(",") if x.strip()]
        try:
            r = agent_call(cfg, h, "probe", {"samples": 1})
            print("%s 连通，%d 张卡" % (a.name, len(r["gpus"])))
        except Exception as e:
            if not a.force:
                sys.exit("%s 探测失败：%s（--force 仍然添加）" % (a.name, e))
        cfg["hosts"].append(h)
        save_cfg(cfg)
        print("已添加 %s" % a.name)
    elif a.action == "rm":
        cfg["hosts"] = [h for h in cfg["hosts"] if h["name"] != a.name]
        save_cfg(cfg)
        print("已移除 %s（其上运行中的任务不受影响，但不再被跟踪）" % a.name)


def main(argv=None):
    p = argparse.ArgumentParser(prog="gpuq", description="多人共享的 GPU 排队调度：有效已用显存占比 < 阈值（默认 30%）即可叠加任务。详见 README.md",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="sub")
    s = sp.add_parser("add", help="入队：gpuq add [选项] -- 命令")
    s.add_argument("-n", "--name")
    s.add_argument("-g", "--gpus", type=int, default=1, help="需要的卡数（同一台机器）")
    s.add_argument("--host", help="限定主机，逗号分隔")
    s.add_argument("--on", help="限定卡号，如 0,3")
    s.add_argument("--mem", help="每张卡预计显存，如 20G / 8000M")
    s.add_argument("-p", "--priority", type=int, default=0)
    s.add_argument("--exclusive", action="store_true", help="独占：只上空卡，且不再往上叠加")
    s.add_argument("--cwd", help="工作目录（默认当前目录）")
    s.add_argument("-e", "--env", action="append", help="额外环境变量 K=V，可多次")
    s.add_argument("--no-env", action="store_true", help="不继承当前 shell 的环境变量（默认继承，含 conda 环境）")
    s.add_argument("-u", "--user", help="提交人（仅 root 账户可指定，默认 $GPUQ_USER；非 root 固定为登录名）")
    s.add_argument("-w", "--wait", action="store_true",
                   help="前台等待：排队时显示进度，运行后实时输出日志，返回任务退出码；Ctrl-C 退出排队/结束任务")
    s.add_argument("--no-daemon", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sp.add_parser("status", aliases=["st", "ls"], help="队列与 GPU 状态")
    s.add_argument("-a", "--all", action="store_true")
    s.add_argument("--json", action="store_true")
    s.add_argument("-w", "--watch", action="store_true")
    s.add_argument("-m", "--mine", action="store_true", help="只看自己的任务")
    s = sp.add_parser("rm", help="删除任务")
    s.add_argument("ids", nargs="*", type=int)
    s.add_argument("--kill", action="store_true", help="终止运行中的任务")
    s.add_argument("--all-queued", action="store_true", help="删除自己所有排队任务（--force 则所有人）")
    s.add_argument("--force", action="store_true", help="允许删除别人的任务")
    s = sp.add_parser("log", help="查看任务日志")
    s.add_argument("id", type=int)
    s.add_argument("-f", "--follow", action="store_true", help="跟随输出；排队中会先等着，任务结束自动退出")
    s.add_argument("-n", "--lines", type=int, default=100)
    s = sp.add_parser("show", help="任务详情")
    s.add_argument("id", type=int)
    s = sp.add_parser("prio", help="修改排队任务优先级")
    s.add_argument("id", type=int)
    s.add_argument("priority", type=int)
    s = sp.add_parser("clean", help="清理已结束任务记录与远程日志")
    s.add_argument("--before", type=float, default=0, help="只清理 N 天前结束的")
    sp.add_parser("gpus", help="实时采样 GPU 状态")
    s = sp.add_parser("host", help="管理主机")
    s.add_argument("action", choices=["list", "add", "rm"])
    s.add_argument("name", nargs="?")
    s.add_argument("--gpus", help="只允许本队列使用这些卡，如 0,1,2")
    s.add_argument("--hostname", help="该机器的 hostname（默认：不给 --ssh 时取当前机器）")
    s.add_argument("--ssh", help="从守护进程所在机器 ssh 过去用的别名")
    s.add_argument("--users", help="只接这些登录账户提交的任务，逗号分隔，如 root")
    s.add_argument("--force", action="store_true")
    s = sp.add_parser("daemon", help="守护进程 start|stop|status|run")
    s.add_argument("action", choices=["start", "stop", "status", "run"])
    a = p.parse_args(argv)
    if not a.sub:
        p.print_help()
        return
    cfg = load_cfg()
    if a.sub == "daemon":
        if a.action == "run":
            sys.exit(daemon_run(cfg))
        if a.action == "start":
            daemon_start(cfg)
            return
        if a.action == "stop":
            return daemon_stop(cfg)
        info = daemon_info()
        c = db()
        last = float(get_meta(c, "last_tick", 0) or 0)
        print("运行中（%s pid %s），上次调度 %ds 前，日志 %s" % (info[0], info[1], time.time() - last, DLOG_PATH)
              if info else "未运行")
        return
    c = db()
    if a.sub in ("status", "st", "ls"):
        if a.watch:
            try:
                while True:
                    sys.stdout.write("\033[H\033[2J")
                    print(time.strftime("%F %T"))
                    render_status(cfg, c, a.all, False, a.mine)
                    time.sleep(3)
            except KeyboardInterrupt:
                return
        return render_status(cfg, c, a.all, a.json, a.mine)
    if a.sub == "host" and a.action in ("add", "rm") and not a.name:
        sys.exit("需要主机名")
    if a.sub == "rm" and not a.ids and not a.all_queued:
        sys.exit("用法：gpuq rm <id...> [--kill] | --all-queued")
    {"add": cmd_add, "rm": cmd_rm, "log": cmd_log, "show": cmd_show, "prio": cmd_prio, "clean": cmd_clean,
     "gpus": cmd_gpus, "host": cmd_host}[a.sub](cfg, c, a)


if __name__ == "__main__":
    main()
