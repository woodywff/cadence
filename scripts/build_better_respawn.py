"""Build the Voyager fork of Better Respawn (Fabric, MC 1.19) from source.

Voyager uses xieleo5's fork, which adds a null check when saving player data
(players without a respawn dimension, e.g. a freshly joined bot, would
otherwise break saving). No prebuilt jar of the fork is published, so we build
it. Output goes to ``minecraft/cache/mods/``; its SHA-1 is printed for the
manifest.

Example:
    python scripts/build_better_respawn.py
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "minecraft" / "cache"
BUILD_DIR = CACHE_DIR / "build"
MODS_CACHE = CACHE_DIR / "mods"

COMMIT = "be3c5f62dd3c0de6da0ba40b9424c3edfccf14ea"
SOURCE_URL = (
    "https://ghproxy.net/https://github.com/xieleo5/better-respawn/"
    f"archive/{COMMIT}.zip"
)
GRADLE_DIST_URL = "https\\://mirrors.cloud.tencent.com/gradle/gradle-7.3-bin.zip"
JAR_NAME = "better-respawn-fabric-1.19-2.0.0.jar"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc_server import find_java_home  # noqa: E402


def _java_home() -> Path:
    return find_java_home(17)


def fetch_source() -> Path:
    """Download and extract the fork at the pinned commit.

    Returns:
        Path to the extracted source tree.
    """
    src = BUILD_DIR / f"better-respawn-{COMMIT}"
    if src.is_dir():
        return src
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    archive = BUILD_DIR / f"better-respawn-{COMMIT[:8]}.zip"
    print(f"Downloading source: {SOURCE_URL}")
    urllib.request.urlretrieve(SOURCE_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(BUILD_DIR)
    return src


def patch_build(src: Path) -> None:
    """Build only the Fabric module and fetch Gradle from a reachable mirror.

    Args:
        src: Extracted source tree.
    """
    settings = src / "settings.gradle"
    text = settings.read_text(encoding="utf-8")
    settings.write_text(
        text.replace("include('common', 'fabric', 'forge')", "include('common', 'fabric')"),
        encoding="utf-8",
    )
    # "2.+" now resolves to a Minotaur (Modrinth upload plugin) that needs a newer Gradle.
    root_build = src / "build.gradle"
    root_build.write_text(
        root_build.read_text(encoding="utf-8").replace('version "2.+"', 'version "2.2.0"'),
        encoding="utf-8",
    )
    wrapper = src / "gradle" / "wrapper" / "gradle-wrapper.properties"
    lines = [
        f"distributionUrl={GRADLE_DIST_URL}" if line.startswith("distributionUrl=") else line
        for line in wrapper.read_text(encoding="utf-8").splitlines()
    ]
    wrapper.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(src: Path) -> Path:
    """Run the Gradle build for the Fabric module.

    Args:
        src: Patched source tree.

    Returns:
        Path to the built (remapped) jar.

    Raises:
        SystemExit: If Gradle fails or the jar is missing.
    """
    env = {**os.environ, "JAVA_HOME": str(_java_home())}
    gradlew = src / ("gradlew.bat" if os.name == "nt" else "gradlew")
    if os.name != "nt":
        gradlew.chmod(0o755)
    cmd = [str(gradlew), ":fabric:remapJar", "--no-daemon", "--stacktrace"]
    print(f"Running: {' '.join(cmd)}")
    if subprocess.call(cmd, cwd=src, env=env) != 0:
        sys.exit("Gradle build failed.")
    jar = src / "fabric" / "build" / "libs" / JAR_NAME
    if not jar.is_file():
        sys.exit(f"Expected jar not found: {jar}")
    return jar


def main() -> None:
    """Fetch, patch, build, and cache the jar."""
    src = fetch_source()
    patch_build(src)
    jar = build(src)
    MODS_CACHE.mkdir(parents=True, exist_ok=True)
    target = MODS_CACHE / JAR_NAME
    shutil.copy2(jar, target)
    sha1 = hashlib.sha1(target.read_bytes()).hexdigest()
    print(f"Built {target}\nsha1: {sha1}")


if __name__ == "__main__":
    main()
