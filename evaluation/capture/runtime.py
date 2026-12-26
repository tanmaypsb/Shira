"""Lab-only Docker operations. No default context, image pulls, builds or project-wide removal."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import stat
import subprocess
import time
from typing import Callable

from .contracts import CaptureError, Manifest, RESPONSE_BYTES, digest

HERE = Path(__file__).resolve().parent
COMPOSE = HERE / "compose.yaml"
COMPOSE_HASH = "f3855a5cf748fa62bf12cd242a79033b21e71d07937e1778044309a0c9e816a6"
SERVICES = ("postgres", "tempo", "orders", "gateway", "capture")
MOUNTS = {
    "tempo": (HERE.parents[1] / "infrastructure/tempo/tempo.yaml", "/etc/tempo/tempo.yaml"),
    "capture": (HERE / "client.py", "/client.py"),
}
TMPFS = {"postgres": "/var/lib/postgresql/data", "tempo": "/var/tempo"}


@dataclass(frozen=True)
class Lab:
    context: str
    engine_id: str
    production_id: str
    # Attested local image IDs. The lab operator loads the images independently.
    images: dict[str, str]


def _execute(args: list[str], env: dict, timeout: float, data: bytes = b"", *, logs=False) -> bytes:
    """Bound output as it arrives, including when the Docker CLI hangs or emits an oversized reply."""
    if timeout <= 0 or len(data) > 4096:
        raise CaptureError("command_limit", "rejected")
    end = time.monotonic() + timeout
    try:
        with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT if logs else subprocess.DEVNULL) as proc:
            try:
                proc.stdin.write(data)
                proc.stdin.close()
                output = bytearray()
                with selectors.DefaultSelector() as selector:
                    selector.register(proc.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = end - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise CaptureError("command_timeout", "unavailable")
                        chunk = os.read(proc.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        output.extend(chunk)
                        if len(output) > RESPONSE_BYTES:
                            raise CaptureError("response_overflow", "rejected")
                if proc.wait(timeout=max(0, end - time.monotonic())):
                    raise CaptureError("command_failed")
                return bytes(output)
            finally:
                if proc.poll() is None:
                    proc.kill()
    except (OSError, subprocess.TimeoutExpired):
        pass
    raise CaptureError("command_unavailable", "unavailable")


def _json(data: bytes):
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        pass
    raise CaptureError("invalid_runtime_json", "rejected")


def _socket(endpoint: str) -> Path:
    parent = Path("/run/user") / str(os.getuid())
    if not re.fullmatch(r"unix://" + str(parent) + r"/[a-zA-Z0-9_-]+\.sock", endpoint):
        raise CaptureError("unsafe_endpoint", "rejected")
    path = Path(endpoint.removeprefix("unix://"))
    try:
        info = path.lstat()
        directory = parent.lstat()
        if (not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o007 or not stat.S_ISDIR(directory.st_mode)
                or directory.st_uid != os.getuid() or directory.st_mode & 0o077
                or path.resolve() != path or path.samefile("/var/run/docker.sock")):
            raise CaptureError("unsafe_socket", "rejected")
    except OSError:
        raise CaptureError("socket_identity_unverified", "rejected") from None
    return path


def _validate_lab(lab: Lab):
    if (os.getuid() == 0 or not re.fullmatch(r"shira-lab-[a-z0-9-]+", lab.context)
            or any(key in os.environ for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"))
            or not all(re.fullmatch(r"[a-zA-Z0-9:_-]{8,128}", value) for value in (lab.engine_id, lab.production_id))
            or lab.engine_id == lab.production_id
            or set(lab.images) != set(SERVICES[:-1])
            or any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in lab.images.values())):
        raise CaptureError("lab_identity_required", "rejected")


def validate_config(config: dict, project: str, images: dict, env: dict) -> None:
    """Validate the resolved model, including Compose's implicit settings and expanded mounts."""
    if (config.get("name") != project or set(config.get("services", {})) != set(SERVICES)
            or set(config.get("networks", {})) != {"lab"} or config.get("volumes")
            or set(config) - {"name", "networks", "services"}):
        raise CaptureError("unexpected_compose_resources", "rejected")
    network = config["networks"]["lab"]
    if (network.get("name") != project + "_lab" or network.get("internal") is not True
            or set(network) - {"name", "internal", "driver", "ipam"} or network.get("ipam", {}) != {}
            or network.get("driver", "bridge") != "bridge"):
        raise CaptureError("unsafe_network", "rejected")
    template = _json(COMPOSE.read_bytes())["services"]
    for name, service in config["services"].items():
        expected = template[name]
        allowed = {"networks", "image", "pull_policy", "command", "entrypoint", "environment", "tmpfs", "volumes"}
        if (set(service) - allowed or service.get("entrypoint") is not None
                or set(service.get("networks", {})) != {"lab"}
                or service["networks"]["lab"] not in (None, {})
                or service.get("pull_policy") != "never" or service.get("image") != "sha256:" + images[name]
                or service.get("command") != expected.get("command")
                or service.get("tmpfs", []) != expected.get("tmpfs", [])):
            raise CaptureError("unsafe_service", "rejected")
        expected_env = {
            key: value.replace("${B2_PASSWORD:?}", env["B2_PASSWORD"])
            for key, value in expected.get("environment", {}).items()
        }
        if service.get("environment", {}) != expected_env:
            raise CaptureError("unexpected_environment", "rejected")
        mounts = service.get("volumes", [])
        if len(mounts) != int(name in MOUNTS):
            raise CaptureError("unexpected_mount", "rejected")
        if mounts:
            source, target = MOUNTS[name]
            mount = mounts[0]
            if (source.resolve() != source or not source.is_file()
                    or mount.get("type") != "bind" or mount.get("read_only") is not True
                    or mount.get("source") != str(source) or mount.get("target") != target
                    or mount.get("bind", {}) != {}
                    or set(mount) - {"type", "source", "target", "read_only", "bind"}):
                raise CaptureError("unsafe_mount", "rejected")


class Runtime:
    """Use a validated rootless socket and the exact immutable resource IDs for the entire run."""

    def __init__(self, lab: Lab, manifest: Manifest, save: Callable[[Manifest], None]):
        _validate_lab(lab)
        if manifest.engine_id != lab.engine_id or manifest.images != lab.images:
            raise CaptureError("manifest_engine_mismatch", "rejected")
        self.lab, self.manifest, self.save = lab, Manifest.parse(manifest), save
        self.env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "COMPOSE_DISABLE_ENV_FILE": "1"}
        endpoint = _execute(["docker", "context", "inspect", lab.context, "--format",
                             "{{.Endpoints.docker.Host}}"], self.env, 5).decode().strip()
        self.socket = _socket(endpoint)
        self.identity = self.socket.stat().st_dev, self.socket.stat().st_ino
        self.host = ["docker", "--host", endpoint]
        self.images = {**lab.images, "capture": lab.images["gateway"]}
        self._check_engine()

    def _call(self, *args, timeout=5, data=b"", logs=False):
        info = self.socket.lstat()
        if (info.st_dev, info.st_ino) != self.identity or _socket(self.host[-1]) != self.socket:
            raise CaptureError("socket_changed", "rejected")
        return _execute(self.host + list(args), self.env, timeout, data, logs=logs)

    def _check_engine(self):
        info = _json(self._call("info", "--format", "{{json .}}"))
        if (info.get("ID") != self.lab.engine_id or info.get("ID") == self.lab.production_id
                or info.get("OSType") != "linux"
                or not any("name=rootless" in item.split(",") for item in info.get("SecurityOptions", []))):
            raise CaptureError("wrong_engine", "rejected")

    def _compose(self, *args, timeout=10):
        return self._call("compose", "--env-file", "/dev/null", "-f", str(COMPOSE),
                          "--project-name", self.manifest.project, *args, timeout=timeout)

    def _inspect(self, kind, resource_id):
        if not re.fullmatch(r"[0-9a-f]{64}", resource_id):
            raise CaptureError("invalid_resource_id", "rejected")
        data = _json(self._call(kind, "inspect", resource_id))
        if len(data) != 1 or data[0]["Id"] != resource_id:
            raise CaptureError("resource_mismatch", "rejected")
        return data[0]

    def _discover(self):
        project = self.manifest.project
        found = {}
        for kind in ("container", "network"):
            ids = self._call(kind, "ls", "-aq" if kind == "container" else "-q", "--no-trunc",
                             "--filter", "label=com.docker.compose.project=" + project).decode().splitlines()
            for resource_id in ids:
                obj = self._inspect(kind, resource_id)
                labels = obj["Config"]["Labels"] if kind == "container" else obj["Labels"]
                key = labels.get("com.docker.compose.service" if kind == "container" else "com.docker.compose.network")
                if (labels.get("com.docker.compose.project") != project or key in found
                        or key not in (SERVICES if kind == "container" else ("lab",))
                        or (self.manifest.resources and self.manifest.resources.get(key) != resource_id)):
                    raise CaptureError("foreign_resource", "rejected")
                if kind == "container" and (obj["Image"] != "sha256:" + self.images[key]
                        or obj["Name"] != "/" + project + "-" + key + "-1"):
                    raise CaptureError("foreign_container", "rejected")
                if kind == "network" and (obj["Name"] != project + "_lab" or not obj["Internal"]):
                    raise CaptureError("foreign_network", "rejected")
                found[key] = resource_id
        return found

    def _check_container(self, name, obj):
        host = obj["HostConfig"]
        network = self.manifest.project + "_lab"
        if (host["NetworkMode"] != network or host.get("PortBindings")
                or set(obj["NetworkSettings"]["Networks"]) != {network}
                or host.get("VolumesFrom") or host.get("SecurityOpt")
                or host.get("PublishAllPorts") or host.get("Privileged") or host.get("Devices")
                or host.get("CapAdd") or host.get("PidMode") == "host" or host.get("IpcMode") == "host"
                or host.get("RestartPolicy", {}).get("Name") not in ("", "no", None)):
            raise CaptureError("unsafe_container", "rejected")
        if set(host.get("Tmpfs") or {}) != ({TMPFS[name]} if name in TMPFS else set()):
            raise CaptureError("unexpected_storage", "rejected")
        if any(m["Type"] == "tmpfs" and m["Destination"] != TMPFS.get(name) for m in obj["Mounts"]):
            raise CaptureError("unexpected_storage", "rejected")
        mounts = [m for m in obj["Mounts"] if m["Type"] != "tmpfs"]
        if len(mounts) != int(name in MOUNTS):
            raise CaptureError("unexpected_mount", "rejected")
        if mounts:
            path, target = MOUNTS[name]
            mount = mounts[0]
            if (mount["Type"] != "bind" or mount["RW"] or mount["Source"] != str(path)
                    or mount["Destination"] != target):
                raise CaptureError("unsafe_mount", "rejected")

    def start(self, deadline: float):
        self._check_engine()
        if self._discover() or self.manifest.resources or digest(COMPOSE.read_bytes()) != COMPOSE_HASH:
            raise CaptureError("unsafe_project", "rejected")
        for name, identity in self.lab.images.items():
            if self._call("image", "inspect", "--format", "{{.Id}}", "sha256:" + identity).decode().strip() != "sha256:" + identity:
                raise CaptureError("unverified_image", "rejected")
            self.env["B2_" + name.upper()] = "sha256:" + identity
        self.env["B2_PASSWORD"] = secrets.token_hex(24)
        validate_config(_json(self._compose("config", "--format", "json")), self.manifest.project, self.images, self.env)
        self.manifest = self.manifest.model_copy(update={"creation_started": True})
        self.save(self.manifest)
        self._compose("create", "--no-build", "--no-recreate", "--pull", "never",
                      timeout=min(30, deadline - time.monotonic()))
        owned = self._discover()
        if set(owned) != {*SERVICES, "lab"}:
            raise CaptureError("incomplete_project")
        self.manifest = self.manifest.model_copy(update={"resources": owned})
        self.save(self.manifest)
        self.verify_resources(owned)
        for name in SERVICES:
            self._call("start", owned[name], timeout=min(10, deadline - time.monotonic()))
            if name == "postgres":
                while True:
                    try:
                        self._call("exec", owned[name], "pg_isready", "-U", "shira", "-d", "shira",
                                   timeout=min(3, deadline - time.monotonic()))
                        break
                    except CaptureError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.25)
        self.verify_resources(owned)

    def verify_resources(self, owned):
        for name in SERVICES:
            if name in owned:
                self._check_container(name, self._inspect("container", owned[name]))
        if "lab" in owned:
            network = self._inspect("network", owned["lab"])
            if set(network.get("Containers") or {}) - set(owned.values()):
                raise CaptureError("foreign_network_member", "rejected")

    def request(self, action: str, payload: dict, timeout: float) -> bytes:
        start = time.monotonic_ns()
        raw = self._call("exec", "-i", self.manifest.resources["capture"], "python", "-B", "/client.py",
                         timeout=timeout, data=json.dumps({"action": action, **payload}).encode())
        elapsed_ms = (time.monotonic_ns() - start) / 1e6
        result = _json(raw)
        if not isinstance(result, dict):
            raise CaptureError("invalid_reply", "rejected")
        if result.get("outcome") == "observed":
            duration = result.get("duration_ms")
            if type(duration) not in (int, float) or not 0 <= duration <= elapsed_ms:
                raise CaptureError("invalid_monotonic_duration", "rejected")
        return raw

    def logs(self, service, start, end, timeout):
        if service not in ("orders", "gateway"):
            raise CaptureError("invalid_service", "rejected")
        return self._call("logs", "--timestamps", "--since", start.isoformat(), "--until", end.isoformat(),
                          self.manifest.resources[service], timeout=timeout, logs=True)

    def cleanup(self):
        if not self.manifest.creation_started:
            return
        self._check_engine()
        owned = self._discover()
        # A timed-out create can leave resources before the initial ownership journal was written.
        self.verify_resources(owned)
        for name in reversed(SERVICES):
            if name in owned:
                self._call("container", "rm", "-f", owned[name])
        if "lab" in owned:
            self._call("network", "rm", owned["lab"])
        if self._discover():
            raise CaptureError("cleanup_incomplete")

    def can_recover(self):
        """Never restart a crashed service or attach to an unverified helper."""
        self._check_engine()
        owned = self._discover()
        if owned != self.manifest.resources or set(owned) != {*SERVICES, "lab"}:
            return False
        self.verify_resources(owned)
        return all(self._inspect("container", owned[name])["State"]["Running"] for name in SERVICES)
