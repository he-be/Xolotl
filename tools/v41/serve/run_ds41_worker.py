# run_ds41_worker.py CONFIG: the first part's worker of the network layer split (STRATA_SPLIT_NET_FRONT in the config's
# env) - the engine of a serve config run straight, no HTTP server: exe --serve + args, the config's env and cwd, stdin
# closed, stdout dropped, stderr to the config's log.  exec()s the engine, so this process's PID is the engine's (the
# llmserver wrapper execs systemd-run --scope, which execs ds41_generate).  The worker exits when the master disconnects.
import json, os, sys

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
env = dict(os.environ)
env.update({k: str(v) for k, v in cfg.get("env", {}).items()})
if cfg.get("lib_dirs"):
    env["PATH"] = os.pathsep.join(cfg["lib_dirs"]) + os.pathsep + env.get("PATH", "")
if cfg.get("cwd"):
    os.chdir(cfg["cwd"])
null = os.open(os.devnull, os.O_RDWR)
log = os.open(cfg.get("log", "/tmp/ds41-split-worker.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(null, 0)
os.dup2(null, 1)
os.dup2(log, 2)
os.execvpe(cfg["exe"], [cfg["exe"], "--serve"] + cfg["args"], env)
