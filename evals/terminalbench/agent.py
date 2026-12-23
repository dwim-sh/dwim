"""`dwim` as a Harbor agent, which run.py has Harbor run Terminal-Bench with.

Terminal-Bench scores a task by the state the agent leaves its container
in, so `dwim` runs in the container, where its tools see the files the
tests do. It is the program run.py built, mounted at /opt/dwim/dwim, which
runs on any image with glibc 2.28 or later. The model runs on this
machine, in the `dwim` server run.py started from the same program, which
the container asks at its gateway, this machine: a session checks that
its server is of its own build, and the program mounted is the same file.
With a host for its provider, `dwim` asks the host from the container,
with the key from Harbor's environment.
"""
import asyncio, json, os, shlex, tomllib

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

# Where run.py mounts the program, and the Python that `--tools python`
# runs, which the task's image may lack.
PROGRAM = "/opt/dwim/dwim"
PYTHON = "/opt/dwim/python/bin/python3"

# Where the number of the process `dwim` runs as is kept in the container.
RUNTIME = "/tmp/dwim-runtime"

# Sets `gateway` to the address the container's packets leave by, which
# is the machine it runs on, from the kernel's table of routes: the
# address is there in hexadecimal, its last part first. In the shell
# alone, since a task's image may have no program that would tell.
GATEWAY = (
    "gateway=; while read -r _ to via _; do "
    'if [ "$to" = 00000000 ]; then a=${via#??????}; via=${via%??}; b=${via#????}; via=${via%??}; '
    'gateway=$(printf "%d.%d.%d.%d" 0x$a 0x$b 0x${via#??} 0x${via%??}); break; fi; '
    "done < /proc/net/route; "
    '[ -n "$gateway" ] || { echo "no route out of the container to ask the dwim server by" >&2; exit 1; }'
)

CONFIG = "/tmp/dwim-config"

# The keys to the hosts, given to `dwim` in the container if Harbor has
# them.
KEYS = ("OPENROUTER_API_KEY", "AI_GATEWAY_API_KEY", "CEREBRAS_API_KEY")


class Dwim(BaseAgent):
    """`dwim` answering the task's instruction as a one-off prompt."""

    def __init__(self, logs_dir, model_name=None, *, provider="local", port=None, endpoint=None, args=None, version=None, python=False, **kwargs):
        super().__init__(logs_dir, None, **kwargs)
        self.provider = provider
        self.port = port
        self.endpoint = endpoint
        self.args = list(args or [])
        self._version = version
        self.python = python

    @staticmethod
    def name():
        return "dwim"

    def version(self):
        return self._version

    async def setup(self, environment: BaseEnvironment) -> None:
        """Checks that the program runs in the task's image. That the
        server answers, `dwim` finds out itself: it starts none of its own
        where the server it is told of is on another machine, as the
        container's gateway is."""
        ran = await environment.exec(f"{PROGRAM} --version", timeout_sec=60)
        if ran.return_code != 0:
            raise RuntimeError(f"dwim does not run in this image: {(ran.stderr or ran.stdout or '').strip()}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        """Runs `dwim` on the instruction in the task's directory, with its
        transcript and what it prints in the logs Harbor keeps. Stopped by
        Harbor's time limit, it is killed in the container too, so that it
        does not go on changing files while the tests run."""
        logs = self.environment_logs_dir
        limit = time_limit(environment)
        command = [
            PROGRAM, "--provider", self.provider, "--transcript", f"{logs}/transcript.jsonl",
            *(["--time-limit", str(limit)] if limit else []), *self.args, "--", instruction,
        ]
        script = f"mkdir -p {logs} {RUNTIME} && chmod 700 {RUNTIME} && echo $$ > {RUNTIME}/pid && "
        if self.endpoint:
            config = shlex.quote(json.dumps({"endpoint": {"url": self.endpoint}}))
            script += f"mkdir -p {CONFIG}/dwim && printf %s {config} > {CONFIG}/dwim/config.json && "
        if self.provider == "local":
            script += f"{{ {GATEWAY}; }} && export DWIM_SERVER=$gateway:{int(self.port)} && "
        script += f"exec {shlex.join(command)} > {logs}/dwim.txt 2>&1"
        env = {"XDG_CONFIG_HOME": CONFIG} | {key: os.environ[key] for key in KEYS if os.environ.get(key)}
        if self.python:
            env["DWIM_PYTHON"] = PYTHON
        try:
            ran = await environment.exec(script, env=env)
        except asyncio.CancelledError:
            await asyncio.shield(environment.exec(f"kill $(cat {RUNTIME}/pid) 2>/dev/null; true", timeout_sec=30))
            raise
        context.metadata = {"exit_code": ran.return_code}


def time_limit(environment):
    """The seconds Harbor gives the agent on the task, as the task's
    task.toml and the trial's multiplier make them, or None if either
    cannot be read."""
    try:
        task = tomllib.loads((environment.environment_dir.parent / "task.toml").read_text())
        trial = json.loads((environment.trial_paths.trial_dir / "config.json").read_text())
        return int(task["agent"]["timeout_sec"] * (trial.get("agent_timeout_multiplier") or trial.get("timeout_multiplier") or 1.0))
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None
