"""gpuq 单测：用 FakeProvider（假 GPU）+ 本地执行，不需要真 GPU。
运行：python3 tests/test_gpuq.py   （可设 GPUQ_TEST_DIR 指定临时目录所在盘，例如共享盘）
"""
import asyncio, importlib, json, os, shutil, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
GB = 1024.0


class Base(unittest.TestCase):
    gpus = [{"index": i, "total": 80 * GB, "used": 0} for i in range(4)]

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gpuqt-", dir=os.environ.get("GPUQ_TEST_DIR"))
        os.environ["GPUQ_HOME"] = self.dir
        os.environ["GPUQ_USER"] = "tester"
        import gpuq
        self.q = importlib.reload(gpuq)
        self.fake = os.path.join(self.dir, "fake.json")
        self.set_gpus(self.gpus)
        cfg = self.q.load_cfg()
        cfg.update(hosts=[{"name": "fake", "transport": "local", "fake_gpus": self.fake}],
                   samples=1, sample_gap=0, cooldown=0, poll_interval=1, reserve_ttl=120, kill_grace=3)
        self.q.save_cfg(cfg)
        self.cfg = self.q.load_cfg()
        self.c = self.q.db()
        self.logs = []

    def tearDown(self):
        for t in self.c.execute("SELECT * FROM tasks WHERE state='running'").fetchall():
            try:
                os.killpg(t["pid"], 9)
            except Exception:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def set_gpus(self, gpus):
        with open(self.fake, "w") as f:
            json.dump(gpus, f)

    def cli(self, *args, check=True):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "gpuq.py")] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, env=os.environ.copy())
        if check and r.returncode != 0:
            raise AssertionError(r.stdout)
        return r.stdout

    def add(self, *args, cmd="sleep 30"):
        out = self.cli("add", "--no-daemon", *args, "--", cmd)
        return int(out.split("#")[1].split("（")[0])

    def tick(self, **over):
        cfg = dict(self.q.load_cfg(), **over)
        asyncio.run(self.q.Scheduler(cfg, self.c, self.logs.append).tick())

    def task(self, tid):
        return self.c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()

    def wait_state(self, tid, states, timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.tick()
            if self.task(tid)["state"] in states:
                return self.task(tid)
            time.sleep(0.5)
        self.fail("#%d 未进入 %s，当前 %s" % (tid, states, self.task(tid)["state"]))


class TestThreshold(Base):
    def test_boundary(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 299}, {"index": 1, "total": 1000, "used": 300}])
        a = self.add()
        b = self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.assertEqual(json.loads(self.task(a)["gpus"]), [0])  # 29.9% 可放
        self.assertEqual(self.task(b)["state"], "queued")       # 30.0% 不可放；GPU0 已被预留占满

    def test_custom_threshold(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 400}])
        a = self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "queued")
        self.tick(mem_threshold=0.5)
        self.assertEqual(self.task(a)["state"], "running")

    def test_mem_requirement(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 20 * GB}])
        a = self.add("--mem", "70G")
        self.tick()
        self.assertEqual(self.task(a)["state"], "queued")
        self.assertIn("剩余显存不足", self.q.gpu_block_reason(self.cfg, self.q.gpu_view(self.cfg, self.c)[("fake", 0)],
                                                         time.time(), self.task(a)))


class TestAntiThrash(Base):
    def test_one_task_per_gpu_per_tick(self):
        self.set_gpus([{"index": i, "total": 80 * GB, "used": 0} for i in range(2)])
        ids = [self.add() for _ in range(3)]
        self.tick()
        st = [self.task(i) for i in ids]
        running = [t for t in st if t["state"] == "running"]
        self.assertEqual(len(running), 2)
        self.assertEqual(sorted(json.loads(t["gpus"])[0] for t in running), [0, 1])
        self.assertEqual(st[2]["state"], "queued")

    def test_reservation_blocks_stack_until_ttl(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a, b = self.add(), self.add()  # a 不占显存（假任务），只靠预留挡住 b
        self.tick()
        self.tick()
        self.assertEqual(self.task(b)["state"], "queued")
        self.c.execute("UPDATE reservations SET expires_at=?", (time.time() - 1,))
        self.tick()
        self.assertEqual(self.task(b)["state"], "running")  # 预留过期、占比 0% → 允许叠加
        self.assertEqual(self.task(a)["gpus"], self.task(b)["gpus"])

    def test_reservation_released_on_growth_then_stack(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a = self.add("--mem", "8G", "-e", "GPUQ_FAKE_MEM_MB=%d" % (8 * GB))
        b = self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.tick()  # 观测到显存 +8G ≥ 预留×0.8 → 释放；占比 10% < 30% → b 叠加上去
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM reservations WHERE task_id=?", (a,)).fetchone()[0], 0)
        self.assertEqual(self.task(b)["state"], "running")
        self.assertEqual(json.loads(self.task(b)["gpus"]), [0])

    def test_no_stack_when_task_fills_threshold(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a = self.add("--mem", "30G", "-e", "GPUQ_FAKE_MEM_MB=%d" % (30 * GB))
        b = self.add()
        self.tick()
        self.tick()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.assertEqual(self.task(b)["state"], "queued")  # 实际占用 37.5% ≥ 30%

    def test_cooldown(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        self.add("--mem", "1G")
        b = self.add("--mem", "1G")
        self.tick(cooldown=60)
        self.tick(cooldown=60)
        self.assertEqual(self.task(b)["state"], "queued")
        self.tick(cooldown=0)
        self.assertEqual(self.task(b)["state"], "running")


class TestConstraints(Base):
    def test_multi_gpu_and_exclusive(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 100, "nprocs": 1},
                       {"index": 1, "total": 1000, "used": 0}, {"index": 2, "total": 1000, "used": 0}])
        e = self.add("--exclusive")
        m = self.add("-g", "2")
        self.tick()
        self.assertEqual(self.task(e)["state"], "running")
        self.assertIn(json.loads(self.task(e)["gpus"])[0], (1, 2))  # 独占只上空卡
        self.assertEqual(self.task(m)["state"], "running")          # GPU0(10%) + 剩下的空卡，不碰独占卡
        self.assertNotIn(json.loads(self.task(e)["gpus"])[0], json.loads(self.task(m)["gpus"]))
        f = self.add()
        self.c.execute("UPDATE reservations SET expires_at=0")
        self.tick()
        self.assertNotEqual(json.loads(self.task(f)["gpus"] or "[]"), json.loads(self.task(e)["gpus"]))  # 独占卡不叠加

    def test_on_and_priority(self):
        a = self.add("--on", "3")
        lo = self.add("-p", "0")
        hi = self.add("-p", "5")
        self.tick()
        self.assertEqual(json.loads(self.task(a)["gpus"]), [3])
        self.assertEqual(self.task(hi)["state"], "running")
        self.assertEqual(json.loads(self.task(hi)["gpus"]), [0])  # 高优先级先挑最空的卡
        self.assertEqual(self.task(lo)["state"], "running")

    def test_host_users(self):
        me = self.q.login_user()
        cfg = self.q.load_cfg()
        cfg["hosts"][0]["users"] = ["nobody-else"]
        self.q.save_cfg(cfg)
        out = self.cli("add", "--no-daemon", "--host", "fake", "--", "sleep 30", check=False)
        self.assertIn("仅限账户 nobody-else", out)                   # 账户不在名单、指定受限主机：直接拒绝
        cfg["hosts"].append({"name": "open", "transport": "local", "fake_gpus": self.fake})
        self.q.save_cfg(cfg)
        t = self.add()                                              # 只能去 open
        self.tick()
        self.assertEqual(self.task(t)["host"], "open")
        gpus, hl = self.cli("gpus"), self.cli("host", "list")   # 名单外的账户看不到受限主机
        self.assertNotIn("fake ", gpus)
        self.assertIn("open", gpus)
        self.assertNotIn("fake", hl)
        self.assertNotIn("fake", json.dumps(json.loads(self.cli("status", "--json"))["gpus"]))
        cfg["hosts"][0]["users"] = [me]
        self.q.save_cfg(cfg)
        r = self.add("--host", "fake")                              # 名单里的账户可以去，也看得到
        self.tick()
        self.assertEqual(self.task(r)["host"], "fake")
        self.assertIn("仅%s账户" % me, self.cli("gpus"))
        self.assertIn("仅限账户 %s" % me, self.cli("host", "list"))

    def test_non_root_owner_is_login(self):
        me = self.q.login_user()
        if me == "root":
            self.skipTest("需以非 root 运行")
        t = self.add()                                              # GPUQ_USER=tester 被忽略
        self.assertEqual(self.task(t)["owner"], me)
        self.assertEqual(self.task(t)["run_as"], me)
        out = self.cli("add", "--no-daemon", "-u", "root", "--", "true", check=False)
        self.assertIn("不能指定提交人", out)
        os.environ["USER"] = os.environ["LOGNAME"] = "root"        # 改环境变量冒充无效
        try:
            self.assertEqual(self.task(self.add())["run_as"], me)
        finally:
            os.environ["USER"] = os.environ["LOGNAME"] = me

    def test_tampered_task_rejected(self):
        a = self.add(cmd="sleep 30")
        b = self.add(cmd="sleep 30")
        self.c.execute("UPDATE tasks SET cmd='echo pwned' WHERE id=?", (a,))   # 改库换命令
        other = "root" if self.q.login_user() != "root" else "nobody"
        self.c.execute("UPDATE tasks SET run_as=? WHERE id=?", (other, b))     # 改库冒充别的账户
        self.tick()
        self.assertEqual(self.task(a)["state"], "failed")
        self.assertIn("身份校验失败", self.task(a)["error"])
        self.assertEqual(self.task(b)["state"], "failed")
        self.assertIn("身份校验失败", self.task(b)["error"])


class TestLifecycle(Base):
    def test_done_failed_log(self):
        ok = self.add(cmd="echo hello-$CUDA_VISIBLE_DEVICES; exit 0")
        bad = self.add(cmd="exit 3")
        self.wait_state(ok, ("done",))
        t = self.wait_state(bad, ("failed",))
        self.assertEqual(t["exit_code"], 3)
        log = open(os.path.join(self.dir, "tasks", str(ok), "out.log")).read()
        self.assertIn("hello-", log)

    def test_rm_queued_and_kill_running(self):
        self.set_gpus([{"index": 0, "total": 80 * GB, "used": 0}])
        a, b = self.add(cmd="sleep 60"), self.add()
        self.tick()
        self.assertEqual(self.task(a)["state"], "running")
        self.assertIn("已退出排队", self.cli("rm", str(b)))
        self.assertIn("--kill", self.cli("rm", str(a)))
        out = self.cli("rm", str(a), "--kill")
        self.assertIn("已终止", out)
        self.assertEqual(self.task(a)["state"], "killed")
        time.sleep(0.5)
        with self.assertRaises(OSError):
            os.kill(self.task(a)["pid"], 0)
        self.tick()
        self.assertEqual(self.task(b)["state"], "removed")

    def test_rm_other_users_needs_force(self):
        a = self.add()
        self.c.execute("UPDATE tasks SET owner='someone' WHERE id=?", (a,))
        self.assertIn("--force", self.cli("rm", str(a)))
        self.assertEqual(self.task(a)["state"], "queued")
        self.assertIn("已退出排队", self.cli("rm", str(a), "--force"))

    def test_starting_recovery(self):
        a = self.add()
        self.c.execute("UPDATE tasks SET state='starting',host='fake',gpus='[0]',started_at=? WHERE id=?", (time.time(), a))
        self.tick(cooldown=0)
        # 远端没有该任务目录 → 退回排队 → 同一轮重新调度
        self.assertEqual(self.task(a)["state"], "running")

    def test_lost_when_process_vanishes(self):
        a = self.add(cmd="sleep 60")
        self.tick()
        t = self.task(a)
        os.killpg(t["pid"], 9)
        self.wait_state(a, ("lost",))

    def test_status_renders(self):
        x = self.add(cmd="sleep 60")
        self.add("-g", "8")
        self.tick()
        out = self.cli("status", "-a")
        self.assertIn("运行", out)
        self.assertIn(self.task(x)["owner"], out)
        self.assertIn("← 下一个", out)
        json.loads(self.cli("status", "--json"))


class TestConcurrency(Base):
    def test_parallel_add(self):
        procs = [subprocess.Popen([sys.executable, "-c",
                                   "import subprocess,sys\nfor i in range(15): subprocess.run([sys.executable, %r, 'add', '--no-daemon', '--', 'true'], stdout=subprocess.DEVNULL, check=True)"
                                   % os.path.join(ROOT, "gpuq.py")], env=os.environ.copy()) for _ in range(4)]
        for p in procs:
            self.assertEqual(p.wait(), 0)
        n = self.c.execute("SELECT COUNT(DISTINCT id) FROM tasks").fetchone()[0]
        self.assertEqual(n, 60)

    def test_single_daemon(self):
        p1 = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                if self.q.daemon_info():
                    break
                time.sleep(0.1)
            self.assertIsNotNone(self.q.daemon_info())
            t0 = time.time()
            r = subprocess.run([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                               stdout=subprocess.PIPE, universal_newlines=True, timeout=30)
            self.assertEqual(r.returncode, 1)
            self.assertIn("已在运行", r.stdout)
            a = self.add(cmd="exit 0")
            for _ in range(40):
                if self.task(a)["state"] == "done":
                    break
                time.sleep(0.5)
            self.assertEqual(self.task(a)["state"], "done")  # 守护进程真实跑通
        finally:
            p1.terminate()
            p1.wait(10)
        self.assertIsNone(self.q.daemon_info())


class TestWait(Base):
    """add --wait / log -f：需要真实守护进程。"""
    def setUp(self):
        super().setUp()
        self.d = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if self.q.daemon_info():
                break
            time.sleep(0.1)

    def tearDown(self):
        self.d.terminate()
        self.d.wait(10)
        super().tearDown()

    def wait_cli(self, *args):
        return subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "add", "--wait"] + list(args),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                env=os.environ.copy())

    def last_id(self):
        return self.c.execute("SELECT MAX(id) FROM tasks").fetchone()[0]

    def until(self, fn, timeout=20):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if fn():
                return True
            time.sleep(0.2)
        self.fail("超时")

    def test_wait_streams_and_returns_exit_code(self):
        p = self.wait_cli("--", "echo line1; sleep 1; echo line2; exit 4")
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 4)
        self.assertIn("line1", out)
        self.assertIn("line2", out)
        self.assertIn("退出码 4", err)

    def test_ctrl_c_while_queued_leaves_queue(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 900}])  # 卡满，只能排队
        p = self.wait_cli("--", "echo never")
        self.until(lambda: self.last_id() is not None)
        tid = self.last_id()
        time.sleep(1.5)
        p.send_signal(2)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130)
        self.assertIn("已退出排队", err)
        self.assertEqual(self.task(tid)["state"], "removed")

    def test_ctrl_c_while_running_kills(self):
        p = self.wait_cli("--", "echo started; sleep 120")
        self.until(lambda: self.last_id() is not None and self.task(self.last_id())["state"] == "running")
        tid = self.last_id()
        pid = self.task(tid)["pid"]
        time.sleep(1)
        p.send_signal(2)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 130)
        self.assertIn("started", out)
        self.assertIn("已终止", err)
        self.assertEqual(self.task(tid)["state"], "killed")
        time.sleep(0.5)
        with self.assertRaises(OSError):
            os.kill(pid, 0)

    def test_sighup_also_cancels(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 900}])
        p = self.wait_cli("--", "echo never")
        self.until(lambda: self.last_id() is not None)
        time.sleep(1)
        p.send_signal(1)
        p.communicate(timeout=30)
        self.assertEqual(self.task(self.last_id())["state"], "removed")

    def test_log_follow_waits_for_queued_then_exits(self):
        self.set_gpus([{"index": 0, "total": 1000, "used": 900}])
        tid = self.add(cmd="echo from-log; exit 0")
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "log", "-f", str(tid)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=os.environ.copy())
        time.sleep(2)
        self.assertIsNone(p.poll())  # 还在排队，log -f 等着
        self.set_gpus([{"index": 0, "total": 1000, "used": 0}])
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0)
        self.assertIn("from-log", out)

    def test_log_follow_ctrl_c_does_not_kill(self):
        tid = self.add(cmd="sleep 60")
        self.until(lambda: self.task(tid)["state"] == "running")
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "log", "-f", str(tid)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=os.environ.copy())
        time.sleep(1.5)
        p.send_signal(2)
        p.communicate(timeout=30)
        self.assertEqual(self.task(tid)["state"], "running")


class TestAsync(Base):
    """asyncio 实现：多机采样并发、同一轮多个启动并发、超时杀子进程、守护进程被 kick 及时唤醒。"""

    def test_probes_run_concurrently(self):
        cfg = self.q.load_cfg()
        cfg["hosts"] = [{"name": "f%d" % i, "transport": "local", "fake_gpus": self.fake} for i in range(4)]
        self.q.save_cfg(cfg)
        t0 = time.time()
        self.tick(samples=3, sample_gap=1.0)  # 每台至少 2s；串行要 8s+
        el = time.time() - t0
        self.assertLess(el, 5.0, "4 台采样耗时 %.1fs，没有并发" % el)
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM host_state WHERE ok=1").fetchone()[0], 4)

    def test_concurrency_limit(self):
        cfg = self.q.load_cfg()
        cfg["hosts"] = [{"name": "f%d" % i, "transport": "local", "fake_gpus": self.fake} for i in range(4)]
        self.q.save_cfg(cfg)
        t0 = time.time()
        self.tick(samples=2, sample_gap=1.0, max_concurrency=1)  # 限 1 路 → 退化为串行，≥4s
        self.assertGreaterEqual(time.time() - t0, 4.0)

    def test_launches_in_one_tick_are_concurrent_and_distinct(self):
        ids = [self.add(cmd="sleep 30") for _ in range(4)]
        self.tick()
        gpus = sorted(json.loads(self.task(i)["gpus"])[0] for i in ids)
        self.assertEqual(gpus, [0, 1, 2, 3])
        self.assertTrue(all(self.task(i)["state"] == "running" for i in ids))

    def test_agent_timeout_kills_subprocess(self):
        slow = os.path.join(self.dir, "slow_agent.py")
        with open(slow, "w") as f:
            f.write("import os, time\nopen(%r, 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
                    % os.path.join(self.dir, "slow.pid"))
        self.q.AGENT = slow
        h = {"name": "fake", "transport": "local"}
        t0 = time.time()
        with self.assertRaises(RuntimeError) as cm:
            asyncio.run(self.q.agent_call_async(self.cfg, h, "probe", {}, timeout=1))
        self.assertIn("超时", str(cm.exception))
        self.assertLess(time.time() - t0, 5)
        pid = int(open(os.path.join(self.dir, "slow.pid")).read())
        time.sleep(0.2)
        with self.assertRaises(OSError):
            os.kill(pid, 0)

    def test_daemon_wakes_on_kick(self):
        cfg = self.q.load_cfg()
        cfg["poll_interval"] = 30  # 不靠轮询，只靠 kick 唤醒
        self.q.save_cfg(cfg)
        d = subprocess.Popen([sys.executable, os.path.join(ROOT, "gpuq.py"), "daemon", "run"], env=os.environ.copy(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                if self.c.execute("SELECT value FROM meta WHERE key='last_tick'").fetchone():
                    break
                time.sleep(0.2)
            tid = self.add(cmd="exit 0")
            t0 = time.time()
            while time.time() - t0 < 10 and self.task(tid)["state"] == "queued":
                time.sleep(0.2)
            self.assertNotEqual(self.task(tid)["state"], "queued", "入队后 10s 内未被调度（kick 没唤醒）")
        finally:
            d.terminate()
            self.assertEqual(d.wait(10), 0)  # SIGTERM 优雅退出


if __name__ == "__main__":
    unittest.main(verbosity=2)
