"""Record the evaluation environment and check that icalfa is unmodified.

`ICALFA_0_3_6_SHA256` lists the files of the PyPI release icalfa==0.3.6
(wheel sha256 621590a41cd843793f669c2c097adab4924132fa693776d4866c9a0846217eeb;
the sdist, c81162af4f3c404824d8710f57b6e7c4f200f36efbb8757ea05fe2f317f33730,
contains byte-identical files). Any difference means the scoring code or the
task data differ from the published benchmark and must be reported as a
deviation.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ICALFA_VERSION = "0.3.6"
ICALFA_0_3_6_SHA256 = {
    "__init__.py": "a76dec65fbafb0da332b79160055d3f807b7ade87129dd78dd1fb30feac3b739",
    "main.py": "c32f02fb73f42c829095bb4844802173317ecbb0a90e50a090e45f2ef423c34c",
    "assets/__init__.py": "2de18714b5b066caadd0009e81b951186e10a93fa02a7fcb490bbe5227f55419",
    "assets/datasets/nl2bash_fs_1.json": "a1188bc914e753febc0edab0dea150fc5cee19ce03e5334260fb9f25ab6349ca",
    "assets/datasets/nl2bash_fs_2.json": "c347fed75de06e7ca87fff6f293d99f3219e2826e8bfdff87f043d552f4cbbeb",
    "assets/datasets/nl2bash_fs_3.json": "21c1bc5d095443ac8cf53c39fde7ae47dd386947ddae8d0f6b5711875cc53c20",
    "assets/datasets/nl2bash_fs_4.json": "e819cb06833c5413a82bfb4e401696e4833dfab5a1c79963d58bcfb45435aca9",
    "assets/datasets/nl2bash_fs_5.json": "764e6f80873074634dee6b8995ea55a23c04ca3a6ffc2b2415b4571769fc17fe",
    "assets/docker/docker.gitignore": "5479a1cafa260c77e836e8601ba9a345d39df777dc9cb07d6a93f0ac29b69166",
    "assets/docker/nl2bash1.Dockerfile": "8e03877b593e7eff870b4bf1dc88d214f314acae92de8ad89b8cc3bb319aead8",
    "assets/docker/nl2bash2.Dockerfile": "824cf9742a62909849c3c3b8a4327bfdea193427899c8f2bcc31e4951511d712",
    "assets/docker/nl2bash3.Dockerfile": "47e01179440805f679745ec139c78645c470d2ae00999e2159fe680236067ac4",
    "assets/docker/nl2bash4.Dockerfile": "18993b00eea481e00aaacabd2695d9300f249b1c28e15ee05b922489f2e426b2",
    "assets/docker/nl2bash5.Dockerfile": "e8e584b64c1df48c914d9f3a36451b63c6bdaae8dda3595ea5b91fbb265e4c37",
    "assets/docker/setup_nl2b_fs_1.sh": "4c18f0d784e387e2162609a5a69a8d5c94802a311a635dfaac748c15059e313c",
    "assets/docker/setup_nl2b_fs_2.sh": "a2f48c6bd83839d4c228d70a66d4114766113f87bd00346715bd601b826ebc06",
    "assets/docker/setup_nl2b_fs_3.sh": "7fb4f2c383f89fdc1c4965e3542f69475a618d5c5f423fce6b11783ccbc1c658",
    "assets/docker/setup_nl2b_fs_4.sh": "c5fb550aa1578fe2454e8ab06221165df90311231cb71d3d9b0ce036a8235274",
    "assets/docker/setup_nl2b_fs_5.sh": "188fd15c14f90f9f31e286f5d4d920b011b303d076bda9d174fc92340af609d0",
    "envs/__init__.py": "4178ed3e1ca6998ae8f5e69795856698b155a4bd09a8ea8e127453c3ee919a1e",
    "envs/ic_env.py": "c70cf12b9d36a894bf94c512fb0de942cf02cf0b8a624cb12f84a96f7eeb73f1",
    "envs/bash/bash_env.py": "432924b71460f62ae935eb7f982bfd3c9bdf2467c6dacf092192dc4e5bd12371",
    "utils/__init__.py": "86d61747d7a807e5146a336b9003af3d749a9288538fdca60991b02864d866cf",
    "utils/data_loader.py": "0c5e10f4982f3d51b58f4ee22c3cabdd5d439f60ef743933f241c0b0e3649ef6",
    "utils/utils.py": "f81fc705caa1c6bc38b7c2e7aafb821718b16847894bb58328f3558b6dd0209a",
}

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "mxbai-embed-large"  # hard-coded inside icalfa's embed mode


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    """Path from the enclosing site-/dist-packages dir: no host or user names in outputs."""
    parts = Path(path).parts
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in ("site-packages", "dist-packages"):
            return "/".join(parts[i:])
    return Path(path).name


def portable_argv(argv: list[str]) -> list[str]:
    """argv with absolute paths under the repository made repo-relative, others reduced to a name."""
    repo = Path(__file__).resolve().parents[1]
    out = []
    for a in argv:
        p = Path(a)
        if p.is_absolute():
            try:
                a = str(p.resolve().relative_to(repo))
            except ValueError:
                a = p.name
        out.append(a)
    return out


def icalfa_package_dir() -> Path:
    import importlib.util

    spec = importlib.util.find_spec("icalfa")
    if spec is None or spec.origin is None:
        raise RuntimeError("icalfa is not installed (pip install icalfa==0.3.6)")
    return Path(spec.origin).parent


def icalfa_integrity() -> dict[str, Any]:
    """Compare the installed icalfa files with the published 0.3.6 release."""
    root = icalfa_package_dir()
    mismatched, missing = [], []
    for rel, expected in ICALFA_0_3_6_SHA256.items():
        path = root / rel
        if not path.exists():
            missing.append(rel)
        elif sha256_file(path) != expected:
            mismatched.append(rel)
    return {"package_dir": portable_path(root),
            "version": importlib.metadata.version("icalfa"),
            "matches_release_0_3_6": not mismatched and not missing,
            "mismatched_files": mismatched, "missing_files": missing}


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _http_json(path: str, payload: dict | None = None, timeout: float = 60) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_info(check_embedding: bool = True) -> dict[str, Any]:
    """Version of the local Ollama server and digest of mxbai-embed-large.

    `check_embedding` calls the exact legacy endpoint icalfa uses
    (/api/embeddings), so an incompatible Ollama release is caught up front.
    """
    info: dict[str, Any] = {"url": OLLAMA_URL, "reachable": False}
    try:
        info["version"] = _http_json("/api/version").get("version")
        info["reachable"] = True
        models = _http_json("/api/tags").get("models", [])
        match = [m for m in models if m.get("name", "").split(":")[0] == EMBED_MODEL]
        info["embed_model"] = ({"name": match[0].get("name"), "digest": match[0].get("digest"),
                                "size": match[0].get("size"),
                                "details": match[0].get("details")} if match else None)
        try:  # eval_nl2bash.ollama_truncate_proxy answers here; plain Ollama does not
            info["proxy"] = _http_json("/proxy/info")
        except Exception:  # noqa: BLE001
            info["proxy"] = None
        if check_embedding and match:
            emb = _http_json("/api/embeddings", {"model": EMBED_MODEL, "prompt": "ls -l"}).get("embedding")
            info["embedding_dim"] = len(emb) if emb else 0
    except Exception as exc:  # noqa: BLE001 - recorded, caller decides
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def docker_info(images: list[str]) -> dict[str, Any]:
    version = _run(["docker", "version", "--format", "{{json .}}"])
    out: dict[str, Any] = {"version": json.loads(version) if version else None, "images": {}}
    for image in images:
        raw = _run(["docker", "image", "inspect", image,
                    "--format", "{{.Id}} {{.Created}} {{.Architecture}}"])
        out["images"][image] = (dict(zip(("id", "created", "architecture"), raw.split(" ", 2)))
                                if raw else None)
    return out


def package_versions(names: list[str]) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_revision(repo: Path) -> dict[str, Any]:
    return {"commit": _run(["git", "-C", str(repo), "rev-parse", "HEAD"]),
            "branch": _run(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty": bool(_run(["git", "-C", str(repo), "status", "--porcelain",
                                "--untracked-files=no"]))}


def collect(images: list[str], with_ollama: bool) -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    info: dict[str, Any] = {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "packages": package_versions(["icalfa", "docker", "scikit-learn", "scipy", "requests",
                                      "datasets", "torch", "numpy"]),
        "repo": git_revision(repo),
        "docker": docker_info(images),
    }
    try:
        info["icalfa_integrity"] = icalfa_integrity()
    except RuntimeError as exc:
        info["icalfa_integrity"] = {"error": str(exc)}
    if with_ollama:
        info["ollama"] = ollama_info()
    return info


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Print the evaluation environment as JSON")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-ollama", action="store_true")
    args = parser.parse_args()
    imgs = [f"intercode-bash-{i}" for i in range(1, 6)]
    report = collect(imgs, with_ollama=not args.no_ollama)
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
