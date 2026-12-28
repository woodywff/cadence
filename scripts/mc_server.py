"""Manage local Minecraft dedicated servers for experiments.

Each server instance lives in ``minecraft/instances/<name>/`` and is built from a
version manifest in ``minecraft/manifests/``, which pins every jar (vanilla
server, Fabric launcher, mods) by SHA-1. The JDK is shared system
infrastructure, located through the ``JAVA<major>_HOME`` environment variable
(e.g. ``JAVA17_HOME``).

Example:
    Build an instance and run it in the foreground::

        python scripts/mc_server.py setup --manifest minecraft/manifests/1.19.yaml
        python scripts/mc_server.py run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MC_DIR = ROOT / "minecraft"
CACHE_DIR = MC_DIR / "cache"
INSTANCES_DIR = MC_DIR / "instances"
INSTANCE_META = "instance.yaml"
LAUNCHER_JAR = "fabric-server-launch.jar"
READY_RE = re.compile(r"Done \([\d.]+s\)! For help")
WORLD_DIRS = ("world", "world_nether", "world_the_end")
TEMPLATE_DIRNAME = "world_template"


@dataclass(frozen=True)
class Artifact:
    """A jar pinned by SHA-1, either downloaded or built locally.

    Attributes:
        file: File name in the cache and in the instance.
        sha1: Expected SHA-1.
        urls: Download URLs, tried in order. Empty for locally built jars.
        build: Script that builds the jar into the cache, if not downloadable.
    """

    file: str
    sha1: str
    urls: tuple[str, ...] = ()
    build: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> Artifact:
        """Parse an artifact entry from a manifest.

        Args:
            data: Mapping with ``file``, ``sha1`` and ``url``/``fallback_urls``
                or ``build``.

        Returns:
            Parsed artifact.
        """
        urls = ([data["url"]] if "url" in data else []) + data.get("fallback_urls", [])
        return cls(
            file=data["file"],
            sha1=str(data["sha1"]),
            urls=tuple(urls),
            build=data.get("build"),
        )


@dataclass(frozen=True)
class Manifest:
    """Pinned description of one Minecraft environment version.

    Attributes:
        path: Manifest file path.
        name: Manifest name, e.g. ``"1.19"``.
        java_major: Required Java major version.
        server: Vanilla server jar.
        memory: JVM max heap, e.g. ``"2G"``.
        fabric: Fabric server launcher, or None for a vanilla server.
        mods: Mod jars placed in ``<instance>/mods/``.
        server_properties: Overrides written into ``server.properties``.
        ops: Offline-mode player names granted op level 4.
        files: Extra files (path relative to the instance -> text content),
            e.g. mod configs.
    """

    path: Path
    name: str
    java_major: int
    server: Artifact
    memory: str
    fabric: Artifact | None
    mods: tuple[Artifact, ...]
    server_properties: dict[str, str]
    ops: tuple[str, ...]
    files: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> Manifest:
        """Load a manifest from YAML.

        Args:
            path: Path to the manifest file.

        Returns:
            Parsed manifest.
        """
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        name = str(data["name"])
        server = data["server"]
        fabric = data.get("fabric")
        return cls(
            path=path.resolve(),
            name=name,
            java_major=int(data["java"]["major"]),
            server=Artifact.from_dict(
                {"file": f"server-{name}-{server['sha1'][:8]}.jar", **server}
            ),
            memory=str(server.get("memory", "2G")),
            fabric=Artifact.from_dict(fabric) if fabric else None,
            mods=tuple(Artifact.from_dict(m) for m in data.get("mods", [])),
            server_properties={
                k: str(v) for k, v in data.get("server_properties", {}).items()
            },
            ops=tuple(data.get("ops", [])),
            files={k: str(v) for k, v in data.get("files", {}).items()},
        )


def java_home_candidates(major: int) -> list[Path]:
    """Return JDK home candidates for ``major``, env first then lab defaults.

    Args:
        major: Java major version, e.g. 17.

    Returns:
        Ordered candidate paths for ``JAVA<major>_HOME``.
    """
    var = f"JAVA{major}_HOME"
    candidates: list[Path] = []
    env = os.environ.get(var)
    if env:
        candidates.append(Path(env))
    if os.name == "nt":
        candidates.append(Path(rf"D:\software\Java\temurin-{major}"))
    else:
        candidates.extend(
            [
                Path(f"/usr/lib/jvm/java-{major}-openjdk-amd64"),
                Path(f"/usr/lib/jvm/temurin-{major}-jdk-amd64"),
            ]
        )
    return candidates


def find_java_home(major: int) -> Path:
    """Locate a JDK home directory for a given major version.

    Args:
        major: Java major version, e.g. 17.

    Returns:
        Path to the JDK home.

    Raises:
        SystemExit: If no usable JDK home is found.
    """
    var = f"JAVA{major}_HOME"
    for home in java_home_candidates(major):
        if (home / "bin").is_dir():
            return home
    tried = ", ".join(repr(str(p)) for p in java_home_candidates(major)) or "(none)"
    sys.exit(
        f"{var} is not set or invalid (tried: {tried}).\n"
        f"Install JDK {major} and point {var} at it "
        f"(Windows: D:\\software\\Java\\temurin-{major}; "
        f"Ubuntu: /usr/lib/jvm/java-{major}-openjdk-amd64)."
    )


def find_java(major: int) -> Path:
    """Locate the java executable for a given major version.

    Args:
        major: Java major version, e.g. 17.

    Returns:
        Path to the java executable.

    Raises:
        SystemExit: If ``JAVA<major>_HOME`` is unset or invalid.
    """
    exe = "java.exe" if os.name == "nt" else "java"
    java = find_java_home(major) / "bin" / exe
    if java.is_file():
        return java
    sys.exit(f"java executable missing under {java.parent}")


def offline_uuid(name: str) -> str:
    """Compute the UUID a vanilla server assigns to an offline-mode player.

    Mirrors Java's ``UUID.nameUUIDFromBytes("OfflinePlayer:" + name)``.

    Args:
        name: Player name.

    Returns:
        Dashed UUID string.
    """
    digest = bytearray(hashlib.md5(f"OfflinePlayer:{name}".encode()).digest())
    digest[6] = (digest[6] & 0x0F) | 0x30
    digest[8] = (digest[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(digest)))


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_artifact(artifact: Artifact, subdir: str = "") -> Path:
    """Return a cached, SHA-1-verified copy of an artifact, downloading it if needed.

    Args:
        artifact: Artifact to fetch.
        subdir: Cache subdirectory, e.g. ``"mods"``.

    Returns:
        Path to the verified jar in the cache.

    Raises:
        SystemExit: If no source yields a jar with the expected checksum, or a
            locally built jar is missing.
    """
    cache = CACHE_DIR / subdir
    target = cache / artifact.file
    if target.is_file():
        if _sha1(target) == artifact.sha1:
            return target
        if not artifact.urls:
            sys.exit(f"{target} has SHA-1 {_sha1(target)}, manifest expects {artifact.sha1}.")
    if not artifact.urls:
        sys.exit(f"{artifact.file} not found in {cache}; build it with: python {artifact.build}")
    cache.mkdir(parents=True, exist_ok=True)
    for url in artifact.urls:
        print(f"Downloading {artifact.file}: {url}")
        try:
            urllib.request.urlretrieve(url, target)
        except OSError as exc:
            print(f"  failed: {exc}")
            continue
        if _sha1(target) == artifact.sha1:
            return target
        print("  checksum mismatch, trying next source")
    target.unlink(missing_ok=True)
    sys.exit(f"Could not download {artifact.file} with the expected SHA-1.")


def _sync_mods(manifest: Manifest, mods_dir: Path) -> None:
    """Make ``mods_dir`` contain exactly the manifest's mod jars."""
    mods_dir.mkdir(exist_ok=True)
    wanted = {m.file for m in manifest.mods}
    for stale in mods_dir.glob("*.jar"):
        if stale.name not in wanted:
            stale.unlink()
    for mod in manifest.mods:
        shutil.copy2(fetch_artifact(mod, "mods"), mods_dir / mod.file)


def _write_properties(path: Path, overrides: dict[str, str], port: int) -> None:
    props = {**overrides, "server-port": str(port)}
    lines = ["# Generated by scripts/mc_server.py; edit the manifest instead."]
    lines += [f"{k}={v}" for k, v in props.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup_instance(
    manifest: Manifest, name: str, port: int, extra_properties: dict[str, str] | None = None
) -> Path:
    """Create or refresh a server instance directory.

    Existing world data is kept; config files are regenerated.

    Args:
        manifest: Version manifest to build from.
        name: Instance name (directory under ``minecraft/instances``).
        port: Server port.
        extra_properties: Overrides merged over the manifest's
            ``server_properties``, e.g. ``{"level-seed": "cadence-play-a"}``.

    Returns:
        Instance directory.
    """
    find_java(manifest.java_major)
    inst = INSTANCES_DIR / name
    inst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fetch_artifact(manifest.server), inst / "server.jar")
    if manifest.fabric:
        shutil.copy2(fetch_artifact(manifest.fabric), inst / LAUNCHER_JAR)
    else:
        (inst / LAUNCHER_JAR).unlink(missing_ok=True)
    _sync_mods(manifest, inst / "mods")
    for rel_path, content in manifest.files.items():
        dest = inst / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    (inst / "eula.txt").write_text("eula=true\n", encoding="utf-8")
    properties = {**manifest.server_properties, **(extra_properties or {})}
    _write_properties(inst / "server.properties", properties, port)
    ops = [
        {"uuid": offline_uuid(p), "name": p, "level": 4, "bypassesPlayerLimit": False}
        for p in manifest.ops
    ]
    (inst / "ops.json").write_text(json.dumps(ops, indent=2), encoding="utf-8")
    meta = {"manifest": str(manifest.path.relative_to(ROOT)), "port": port}
    (inst / INSTANCE_META).write_text(yaml.safe_dump(meta), encoding="utf-8")
    print(f"Instance ready: {inst} (port {port})")
    return inst


def restore_world(name: str) -> bool:
    """Hard-reset an instance's world from its template snapshot.

    Args:
        name: Instance name.

    Returns:
        True if a template existed and was restored; False if there is none.
    """
    inst = INSTANCES_DIR / name
    template = inst / TEMPLATE_DIRNAME
    if not template.is_dir():
        return False
    for world in WORLD_DIRS:
        dest = inst / world
        if dest.exists():
            shutil.rmtree(dest)
        src = template / world
        if src.exists():
            shutil.copytree(src, dest)
    return True


def build_world_template(name: str) -> None:
    """Generate the world once with no bot joining, then snapshot it.

    The instance's ``level-seed`` must already be set (see ``setup_instance``).
    Any existing world in this instance is removed first, so only call this on
    a dedicated experiment instance. First generation takes ~80 s.

    Args:
        name: Instance name.

    Raises:
        RuntimeError: If the server does not become ready.
    """
    inst = INSTANCES_DIR / name
    template = inst / TEMPLATE_DIRNAME
    if template.is_dir():
        return
    for world in WORLD_DIRS:
        dest = inst / world
        if dest.exists():
            print(f"Removing existing world {dest} (no template yet)")
            shutil.rmtree(dest)
    ready = False
    for attempt in range(2):
        proc = ServerProcess(name, echo=False)
        try:
            ready = proc.wait_ready(600)
        finally:
            proc.stop()
        if ready:
            break
        # A first Fabric start downloads loader deps; a transient network failure
        # kills the launcher before any log exists. Retry once (deps may be cached).
        print(f"Server {name!r} not ready (attempt {attempt + 1}); retrying ...")
    if not ready:
        log = inst / "logs" / "latest.log"
        tail = ""
        if log.is_file():
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
        raise RuntimeError(f"Server {name!r} failed to generate a world.\n{tail}")
    template.mkdir(parents=True)
    for world in WORLD_DIRS:
        src = inst / world
        if src.exists():
            shutil.copytree(src, template / world)
    print(f"World template saved: {template}")


def server_command(name: str) -> tuple[list[str], Path, int]:
    """Build the command that starts a server instance.

    Args:
        name: Instance name.

    Returns:
        Tuple of (command, instance directory, port).

    Raises:
        SystemExit: If the instance has not been set up.
    """
    inst = INSTANCES_DIR / name
    meta_path = inst / INSTANCE_META
    if not meta_path.is_file():
        sys.exit(f"Instance {name!r} not set up. Run the 'setup' command first.")
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    manifest = Manifest.load(ROOT / meta["manifest"])
    java = find_java(manifest.java_major)
    jar = LAUNCHER_JAR if (inst / LAUNCHER_JAR).is_file() else "server.jar"
    cmd = [str(java), f"-Xmx{manifest.memory}", "-jar", jar, "nogui"]
    return cmd, inst, int(meta["port"])


class ServerProcess:
    """A server instance running in a child process with a piped console.

    Args:
        name: Instance name.
        echo: Print the server console to stdout (it is always in
            ``<instance>/logs/latest.log``).
    """

    def __init__(self, name: str, echo: bool = True) -> None:
        cmd, self.inst, self.port = server_command(name)
        self._echo = echo
        self._ready = threading.Event()
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.inst,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self._proc.stdout:
            if self._echo:
                print(f"[server] {line}", end="")
            if READY_RE.search(line):
                self._ready.set()

    def wait_ready(self, timeout: float) -> bool:
        """Block until the server reports it is ready or exits.

        Args:
            timeout: Seconds to wait.

        Returns:
            True if the server is ready.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._ready.wait(1):
                return True
            if self._proc.poll() is not None:
                return False
        return False

    def stop(self, timeout: float = 60) -> None:
        """Send ``stop`` on the console and wait for a clean exit."""
        if self._proc.poll() is None:
            self._proc.stdin.write("stop\n")
            self._proc.stdin.flush()
            try:
                self._proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()


def run_instance(name: str) -> int:
    """Run a server instance in the foreground until it exits.

    Args:
        name: Instance name.

    Returns:
        Server process exit code.
    """
    cmd, inst, port = server_command(name)
    print(f"Starting {name} on 127.0.0.1:{port}: {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=inst)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="build or refresh an instance")
    p_setup.add_argument(
        "--manifest", type=Path, default=MC_DIR / "manifests" / "1.19.yaml"
    )
    p_setup.add_argument("--instance", default="default")
    p_setup.add_argument("--port", type=int, default=25565)

    p_run = sub.add_parser("run", help="run an instance in the foreground")
    p_run.add_argument("--instance", default="default")

    args = parser.parse_args()
    if args.command == "setup":
        setup_instance(Manifest.load(args.manifest), args.instance, args.port)
    else:
        sys.exit(run_instance(args.instance))


if __name__ == "__main__":
    main()
