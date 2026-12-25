# SPDX-License-Identifier: Apache-2.0
"""Offline CI verification gate for Meshworks v2 (LF, OPSEC, URL-creds, .ai/ hygiene, unit + integration)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".egg-info"}
_FORBIDDEN_GRAPH_FILENAME_RE = re.compile(
    r"(?i)(?:company|enterprise|internal|private|personal)[-_].*graph.*\.json$"
)
_LEAK_CONTENT_RE = re.compile(r"(?i)\b(?:[a-z0-9-]+\.)*(?:home\.arpa|duckdns\.org)\b")


def find_crlf_files(root: Path = REPO_ROOT) -> list[str]:
    """Return repository-relative paths containing Windows CRLF line endings."""
    bad: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if b"\r\n" in path.read_bytes():
            bad.append(path.relative_to(root).as_posix())
    return bad


def find_tool_repo_data_leaks(root: Path = REPO_ROOT) -> list[str]:
    """Detect forbidden Knowledge Graph files or internal homelab domains inside the tool repo."""
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        rel_posix = path.relative_to(root).as_posix()
        lowered_name = path.name.lower()
        # Reject ad-hoc or live knowledge graph JSON payloads inside the Meshworks tool repo.
        if lowered_name in {"curated-graph.json", "knowledge-graph.json"} or _FORBIDDEN_GRAPH_FILENAME_RE.search(path.name):
            findings.append(f"forbidden_graph_file:{rel_posix}")
        # Reject homelab internal domains outside synthetic tests and sovereign GitLab CI definitions.
        if (
            rel_parts[0] != "tests"
            and path.name != ".gitlab-ci.yml"
            and path.suffix.lower() in {".py", ".json", ".yaml", ".yml", ".md"}
        ):
            text = path.read_text(encoding="utf-8", errors="replace")
            if _LEAK_CONTENT_RE.search(text):
                findings.append(f"homelab_domain_leak:{rel_posix}")
    return sorted(set(findings))


def _check_skill_frontmatter(skill_md: Path) -> tuple[bool, str]:
    raw = skill_md.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return False, "utf8_bom_forbidden"
    lines = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return False, "missing_frontmatter_start"
    end_idx = next((idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"), -1)
    if end_idx < 0:
        return False, "missing_frontmatter_end"
    seen_keys: set[str] = set()
    for ln in lines[1:end_idx]:
        stripped = ln.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        clean_k = key.strip()
        val_s = val.strip()
        if clean_k and val_s:
            seen_keys.add(clean_k)
        if val_s and not (val_s.startswith(('"', "'")) and val_s.endswith(val_s[0])) and ": " in val_s:
            return False, f"unquoted_colon_in_yaml:{clean_k}"
    if "name" not in seen_keys or "description" not in seen_keys:
        return False, "missing_name_or_description"
    return True, ""


def verify_ai_project_hygiene(root: Path = REPO_ROOT) -> dict:
    """Verify lowercase .ai/ structure, design/plan docs, skill YAML frontmatter, and OPSEC."""
    root = Path(root).resolve()
    findings: list[str] = []
    checked = 0
    passed_count = 0

    def _record(ok: bool, issue: str = "") -> None:
        nonlocal checked, passed_count
        checked += 1
        if ok:
            passed_count += 1
        elif issue:
            findings.append(issue)

    names = sorted(p.name for p in root.iterdir())
    if ".ai" not in names and ".AI" not in names:
        return {"passed": True, "checked": 0, "passed_count": 0, "violations": 0, "findings": [], "skipped": "no_ai_dir"}
    _record(".ai" in names and ".AI" not in names and (root / ".ai").is_dir(), "lowercase_ai_dir_invalid")

    gi_ok = False
    gi_file = root / ".gitignore"
    if gi_file.is_file():
        gi_lines = {ln.strip().lstrip("/") for ln in gi_file.read_text(encoding="utf-8", errors="replace").splitlines()}
        gi_ok = any(ln in {".ai/local", ".ai/local/", ".ai/local/*", ".ai/local/**"} for ln in gi_lines)
    _record(gi_ok, "gitignore_missing_ai_local")

    pjson = root / ".ai" / "project.json"
    pjson_ok = False
    if pjson.is_file():
        try:
            pdata = json.loads(pjson.read_text(encoding="utf-8"))
            pjson_ok = isinstance(pdata, dict) and pdata.get("project_id") == "meshworks"
        except Exception:
            pjson_ok = False
    _record(pjson_ok, "invalid_project_json")

    sjson = root / ".agents" / "skills.json"
    sjson_ok = False
    if sjson.is_file():
        try:
            sdata = json.loads(sjson.read_text(encoding="utf-8"))
            entries = sdata.get("entries") if isinstance(sdata, dict) else []
            sjson_ok = isinstance(entries, list) and any(
                isinstance(item, dict) and item.get("path") == ".ai/skills" for item in entries
            )
        except Exception:
            sjson_ok = False
    _record(sjson_ok, "invalid_agents_skills_json")

    for sub in ("design", "plans"):
        sub_dir = root / ".ai" / sub
        mds = sorted(p for p in sub_dir.rglob("*.md") if p.is_file()) if sub_dir.is_dir() else []
        _record(len(mds) >= 1, f"missing_markdown:.ai/{sub}")
        for md in mds:
            text = md.read_text(encoding="utf-8", errors="replace")
            rel = md.relative_to(root).as_posix()
            _record(bool(text.strip()) and _LEAK_CONTENT_RE.search(text) is None, f"invalid_or_leak:{rel}")

    skills_root = root / ".ai" / "skills"
    skill_dirs = sorted(p for p in skills_root.iterdir() if p.is_dir()) if skills_root.is_dir() else []
    _record(len(skill_dirs) >= 1, "missing_repo_skills")
    for sdir in skill_dirs:
        smd = sdir / "SKILL.md"
        ok_fm, err = _check_skill_frontmatter(smd) if smd.is_file() else (False, "missing_skill_md")
        text = smd.read_text(encoding="utf-8", errors="replace") if smd.is_file() else ""
        _record(ok_fm and _LEAK_CONTENT_RE.search(text) is None, f"skill_invalid:{sdir.name}:{err}")

    return {
        "passed": len(findings) == 0,
        "checked": checked,
        "passed_count": passed_count,
        "violations": len(findings),
        "findings": findings,
    }


def _run_suite(label: str, start_dir: Path, top_level_dir: Path) -> tuple[bool, int, float]:
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(
        start_dir=str(start_dir),
        top_level_dir=str(top_level_dir),
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    elapsed = time.perf_counter() - t0
    print(f"[CI] {label} suite: {result.testsRun} tests in {elapsed:.3f}s", flush=True)
    return result.wasSuccessful(), result.testsRun, elapsed


def main() -> int:
    os.chdir(REPO_ROOT)
    crlf_files = find_crlf_files(REPO_ROOT)
    if crlf_files:
        print(f"[FAIL] Found CRLF line endings in: {crlf_files}", file=sys.stderr)
        return 1
    print("[PASS] Zero CRLF line endings detected.")

    leaks = find_tool_repo_data_leaks(REPO_ROOT)
    if leaks:
        print(f"[FAIL] Found tool-repo data leaks: {leaks}", file=sys.stderr)
        return 1
    print("[PASS] Zero tool-repo data leaks detected.")

    # Ensure src/ precedes REPO_ROOT so the clean v2 package layout is always imported first.
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from scripts.check_git_url_credentials import find_credential_url_leaks

    cred_url_findings = find_credential_url_leaks(REPO_ROOT)
    if cred_url_findings:
        formatted = [f.format() for f in cred_url_findings]
        print(f"[FAIL] Found RFC-3986 URL credential leaks: {formatted}", file=sys.stderr)
        return 1
    print("[PASS] Zero RFC-3986 URL credential leaks detected.")

    hygiene = verify_ai_project_hygiene(REPO_ROOT)
    print("[CI] verify_ai_project_hygiene:", json.dumps(hygiene), flush=True)
    if not hygiene["passed"]:
        return 1

    pkg_files = sorted((SRC_ROOT / "meshworks").rglob("*.py"))
    loc_pairs = [(p.relative_to(REPO_ROOT).as_posix(), len(p.read_text(encoding="utf-8").splitlines())) for p in pkg_files]
    max_path, max_loc = max(loc_pairs, key=lambda item: item[1])
    print(f"[CI] src/meshworks modules={len(loc_pairs)}, max_loc={max_loc} ({max_path})", flush=True)
    if max_loc > 600:
        print(f"[FAIL] Module {max_path} exceeded 600 LOC cap ({max_loc} LOC).", file=sys.stderr)
        return 1

    iso_keys = (
        "OMNIBUS_HOME",
        "OMNIBUS_DATA_DIR",
        "BRAIN_HOME",
        "BRAIN_DATA_DIR",
        "MESHWORKS_PREDUMP_DIR",
        "MESHWORKS_ALLOWED_HOST_SUFFIXES",
        "MESHWORKS_LOCAL_LLM_URL",
        "OMNIBUS_LOCAL_LLM_URL",
        "MESHWORKS_LOCAL_LLM_MODEL",
        "OMNIBUS_LOCAL_LLM_MODEL",
        "MESHWORKS_ALLOWED_PRIVATE_LLM_HOSTS",
        "OMNIBUS_ALLOWED_PRIVATE_LLM_HOSTS",
        "MESHWORKS_LOCAL_LLM_TOKEN_ENV",
        "OMNIBUS_LOCAL_LLM_TOKEN_ENV",
        "MESHWORKS_LOCAL_LLM_CA_FILE",
        "OMNIBUS_LOCAL_LLM_CA_FILE",
        "NO_PROXY",
        "no_proxy",
    )
    saved_env = {k: os.environ.get(k) for k in iso_keys}
    with tempfile.TemporaryDirectory(prefix="meshworks-ci-home-") as tmp_root_str:
        os.environ["OMNIBUS_HOME"] = str(Path(tmp_root_str) / "home")
        os.environ["BRAIN_HOME"] = str(Path(tmp_root_str) / "home")
        for key in (
            "OMNIBUS_DATA_DIR",
            "BRAIN_DATA_DIR",
            "MESHWORKS_PREDUMP_DIR",
            "MESHWORKS_ALLOWED_HOST_SUFFIXES",
            "MESHWORKS_LOCAL_LLM_URL",
            "OMNIBUS_LOCAL_LLM_URL",
            "MESHWORKS_LOCAL_LLM_MODEL",
            "OMNIBUS_LOCAL_LLM_MODEL",
            "MESHWORKS_ALLOWED_PRIVATE_LLM_HOSTS",
            "OMNIBUS_ALLOWED_PRIVATE_LLM_HOSTS",
            "MESHWORKS_LOCAL_LLM_TOKEN_ENV",
            "OMNIBUS_LOCAL_LLM_TOKEN_ENV",
            "MESHWORKS_LOCAL_LLM_CA_FILE",
            "OMNIBUS_LOCAL_LLM_CA_FILE",
        ):
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        os.environ["no_proxy"] = "127.0.0.1,localhost"
        try:
            unit_ok, unit_n, unit_s = _run_suite("Unit", REPO_ROOT / "tests" / "unit", REPO_ROOT)
            int_ok, int_n, int_s = _run_suite("Integration", REPO_ROOT / "tests" / "integration", REPO_ROOT)
            print(
                f"[CI] Summary: unit={unit_n} ({unit_s:.3f}s), integration={int_n} ({int_s:.3f}s), total={unit_n + int_n}",
                flush=True,
            )
            return 0 if (unit_ok and int_ok) else 1
        finally:
            for key, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev


if __name__ == "__main__":
    raise SystemExit(main())
