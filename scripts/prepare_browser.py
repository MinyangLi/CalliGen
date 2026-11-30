"""Extract missing Ubuntu 24.04 Chromium libraries locally, without sudo."""
from pathlib import Path
import subprocess


def main():
    repo = Path(__file__).resolve().parents[1]
    root = repo / ".browser-libs"
    root.mkdir(exist_ok=True)
    packages = ["libatk1.0-0t64", "libatk-bridge2.0-0t64", "libxfixes3", "libasound2t64", "libatspi2.0-0t64"]
    log_path = root / "bootstrap.log"
    with log_path.open("a") as log:
        result = subprocess.run(["apt-get", "download", *packages], cwd=root,
                                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            (root / "lists/partial").mkdir(parents=True, exist_ok=True)
            options = ["-o", f"Dir::State::lists={root / 'lists'}", "-o", "Debug::NoLocking=1",
                       "-o", "Dir::Cache::pkgcache=", "-o", "Dir::Cache::srcpkgcache="]
            subprocess.run(["apt-get", *options, "update"], cwd=root, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(["apt-get", *options, "download", *packages], cwd=root, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        archives = sorted(root.glob("*.deb"))
        if not archives:
            raise RuntimeError(f"No library packages downloaded. See {log_path}")
        for archive in archives:
            subprocess.run(["dpkg-deb", "-x", str(archive), str(root)], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    print("Extracted browser libraries:", [archive.name for archive in archives])
    print("Library directory:", root / "usr/lib/x86_64-linux-gnu")


if __name__ == "__main__":
    main()
