# gpuq remote agent —— 通过 `ssh host python3 - <b64json>` 在 GPU 机器上执行（也可本地直接运行做测试）。
# 只用标准库；输出一行 JSON。保持 Python 3.6 兼容。
import base64, json, os, re, signal, subprocess, sys, time


def sh(cmd, timeout=30):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=timeout)


def proc_start(pid):
    """进程启动时间（/proc/<pid>/stat 第 22 字段），用于防 PID 复用；拿不到返回 None。"""
    try:
        with open("/proc/%d/stat" % pid) as f:
            data = f.read()
        return data[data.rindex(")") + 2:].split()[19]
    except Exception:
        return None


def alive(pid, start):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if not os.path.exists("/proc/%d" % pid):  # 非 Linux（本地测试）只能看 kill -0
        return True
    st = proc_start(pid)
    if st is None:
        return False
    # Zombie 视为已退出
    try:
        with open("/proc/%d/stat" % pid) as f:
            data = f.read()
        if data[data.rindex(")") + 2:].split()[0] == "Z":
            return False
    except Exception:
        pass
    return start in (None, "", "-", st)


# ---------------- GPU 采样 ----------------

def read_gpus_smi():
    r = sh("nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu "
           "--format=csv,noheader,nounits")
    if r.returncode != 0:
        raise RuntimeError("nvidia-smi 失败: " + (r.stderr.strip() or r.stdout.strip())[-200:])
    gpus = {}
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5:
            continue
        idx = int(p[0])
        gpus[idx] = {"index": idx, "uuid": p[1], "used": float(p[2]), "total": float(p[3]),
                     "util": float(p[4]) if p[4].replace(".", "").isdigit() else 0.0}
    r = sh("nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits")
    u2i = {g["uuid"]: i for i, g in gpus.items()}
    for g in gpus.values():
        g["nprocs"] = 0
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if p and p[0] in u2i:
            gpus[u2i[p[0]]]["nprocs"] += 1
    return gpus


def read_gpus_nvml():
    import pynvml  # noqa
    pynvml.nvmlInit()
    gpus = {}
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        try:
            util = float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        except Exception:
            util = 0.0
        try:
            nprocs = len(pynvml.nvmlDeviceGetComputeRunningProcesses(h))
        except Exception:
            nprocs = 0
        uuid = pynvml.nvmlDeviceGetUUID(h)
        gpus[i] = {"index": i, "uuid": uuid.decode() if isinstance(uuid, bytes) else uuid,
                   "used": m.used / 1048576.0, "total": m.total / 1048576.0,
                   "util": util, "nprocs": nprocs}
    return gpus


def read_gpus_fake(path, root):
    """测试用：fake.json = [{"index":0,"total":81920,"used":0}, ...]；
    叠加本 root 下存活任务的 GPUQ_FAKE_MEM_MB（平均分到其各卡上）。"""
    with open(path) as f:
        base = json.load(f)
    gpus = {}
    for g in base:
        gpus[g["index"]] = {"index": g["index"], "uuid": "FAKE-%d" % g["index"], "used": float(g.get("used", 0)),
                            "total": float(g["total"]), "util": float(g.get("util", 0)),
                            "nprocs": int(g.get("nprocs", 0))}
    if os.path.isdir(root):
        for name in os.listdir(root):
            d = os.path.join(root, name)
            try:
                with open(os.path.join(d, "meta.json")) as f:
                    meta = json.load(f)
                pid, start = int(open(os.path.join(d, "pid")).read().split()[0]), None
            except Exception:
                continue
            if os.path.exists(os.path.join(d, "rc")) or not alive(pid, start):
                continue
            mem = float(meta.get("fake_mem", 0))
            for i in meta.get("gpus", []):
                if i in gpus:
                    gpus[i]["used"] += mem / max(1, len(meta["gpus"]))
                    gpus[i]["nprocs"] += 1
    return gpus


def read_gpus(a):
    if a.get("fake_gpus"):
        return read_gpus_fake(a["fake_gpus"], a["root"])
    if a.get("backend") in ("auto", "nvml"):
        try:
            return read_gpus_nvml()
        except Exception:
            if a.get("backend") == "nvml":
                raise
    return read_gpus_smi()


def task_status(a, t):
    d = os.path.join(a["root"], str(t["id"]))
    rc = None
    try:
        rc = int(open(os.path.join(d, "rc")).read().strip())
    except Exception:
        pass
    return {"id": t["id"], "alive": bool(t.get("pid")) and alive(int(t["pid"]), t.get("start")), "rc": rc}


def op_probe(a):
    samples, gap = int(a.get("samples", 3)), float(a.get("gap", 1.0))
    merged = None
    for i in range(samples):
        g = read_gpus(a)
        if merged is None:
            merged = g
        else:
            for k, v in g.items():
                if k in merged:
                    merged[k]["used"] = max(merged[k]["used"], v["used"])  # 取最大值抗瞬时下降
                    merged[k]["util"] = max(merged[k]["util"], v["util"])
                    merged[k]["nprocs"] = max(merged[k]["nprocs"], v["nprocs"])
        if i < samples - 1:
            time.sleep(gap)
    return {"gpus": [merged[k] for k in sorted(merged)],
            "tasks": [task_status(a, t) for t in a.get("tasks", [])]}


def op_lookup(a):
    d = os.path.join(a["root"], str(a["id"]))
    try:
        pid, start = open(os.path.join(d, "pid")).read().split()[:2]
        return {"exists": True, "pid": int(pid), "start": start}
    except Exception:
        return {"exists": False}


def op_launch(a):
    d = os.path.join(a["root"], str(a["id"]))
    ex = op_lookup(a)
    if ex["exists"]:  # 幂等：同一任务不重复启动
        ex["adopted"] = True
        return ex
    os.makedirs(d, exist_ok=True)
    env = a.get("env", {})
    env_lines = "".join("export %s=%s\n" % (k, shq_plain(v)) for k, v in sorted(env.items())
                        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k))
    with open(os.path.join(d, "cmd.sh"), "w") as f:
        f.write(a["cmd"] + "\n")
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"gpus": a["gpus"], "fake_mem": env.get("GPUQ_FAKE_MEM_MB", 0)}, f)
    rc_line = "" if "PATH" in env else "[ -f ~/.bashrc ] && . ~/.bashrc >/dev/null 2>&1\n"  # 未继承环境时才读 bashrc
    run = (
        "#!/bin/bash\n"
        "%s"
        "%s"
        "export CUDA_DEVICE_ORDER=PCI_BUS_ID\n"
        "export CUDA_VISIBLE_DEVICES=%s\n"
        "export GPUQ_TASK_ID=%s\n"
        "cd %s || { echo 127 > %s; exit 127; }\n"
        "echo \"[gpuq] $(date '+%%F %%T') start on $(hostname) GPU=$CUDA_VISIBLE_DEVICES cwd=$PWD\"\n"
        "bash %s\n"
        "rc=$?\n"
        "echo \"[gpuq] $(date '+%%F %%T') exit $rc\"\n"
        "echo $rc > %s.tmp && mv %s.tmp %s\n"
    ) % (rc_line, env_lines, ",".join(str(i) for i in a["gpus"]), a["id"], shq(os.path.expanduser(a.get("cwd") or "~")),
         shq(d + "/rc"), shq(d + "/cmd.sh"), shq(d + "/rc"), shq(d + "/rc"), shq(d + "/rc"))
    with open(os.path.join(d, "run.sh"), "w") as f:
        f.write(run)
    argv = ["bash", os.path.join(d, "run.sh")]
    user = a.get("run_as")
    if user and user != "root" and hasattr(os, "geteuid") and os.geteuid() == 0:
        import pwd
        pw = pwd.getpwnam(user)  # 用户不存在会抛错 → 任务退回排队/失败
        for root, dirs, files in os.walk(d):
            for x in [root] + [os.path.join(root, f) for f in files]:
                os.chown(x, pw.pw_uid, pw.pw_gid)
        argv = ["runuser", "-u", user, "--"] + argv
    log = open(os.path.join(d, "out.log"), "ab")
    if user and user != "root" and hasattr(os, "geteuid") and os.geteuid() == 0:
        os.chown(os.path.join(d, "out.log"), pw.pw_uid, pw.pw_gid)
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    start = proc_start(p.pid) or ""
    with open(os.path.join(d, "pid"), "w") as f:
        f.write("%d %s\n" % (p.pid, start or "-"))
    return {"exists": True, "pid": p.pid, "start": start or "-", "adopted": False}


def op_kill(a):
    pid, start, grace = int(a["pid"]), a.get("start"), float(a.get("grace", 10))
    if start == "-":
        start = None
    if not alive(pid, start):
        return {"killed": False, "reason": "not running"}
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return {"killed": False, "reason": "not running"}
    t0 = time.time()
    while time.time() - t0 < grace:
        if not alive(pid, start):
            return {"killed": True, "signal": "TERM"}
        time.sleep(0.5)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return {"killed": True, "signal": "KILL"}


def op_clean(a):
    import shutil
    n = 0
    for i in a.get("ids", []):
        d = os.path.join(a["root"], str(i))
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return {"removed": n}


def shq(s):
    s = str(s)
    if s.startswith("~/") or s == "~":
        return "~" + ("/" + shq_plain(s[2:]) if len(s) > 2 else "")
    return shq_plain(s)


def shq_plain(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"


OPS = {"probe": op_probe, "launch": op_launch, "lookup": op_lookup, "kill": op_kill, "clean": op_clean}

if __name__ == "__main__":
    args = json.loads(base64.b64decode(sys.argv[1]).decode())
    args["root"] = os.path.expanduser(args["root"])
    try:
        out = {"ok": True, "result": OPS[args["op"]](args)}
    except Exception as e:
        out = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    sys.stdout.write(json.dumps(out) + "\n")
