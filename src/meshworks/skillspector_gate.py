# SPDX-License-Identifier: Apache-2.0
"""Local-only NVIDIA SkillSpector receipt validation for pre-dumped cast bundles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from meshworks.security import (
    MAX_BUNDLE_JSON_BYTES,
    MLS_EXTERNAL_CLOUD_CLAMP_RANK,
    read_bounded_json_file,
    resolve_within_bundle,
)


SKILLSPECTOR_RECEIPT_SCHEMA = "meshworks-skillspector-receipt/v1"
SKILLSPECTOR_VERIFICATION_SCHEMA = "meshworks-skillspector-verification/v1"
DEFAULT_MAX_RISK_SCORE = 50
DEFAULT_RECEIPT_FILENAMES: Tuple[str, ...] = (
    "skillspector-receipt.json",
    "skillspector-report.json",
)
EXTERNAL_SOURCE_TIERS: frozenset[str] = frozenset(
    {"external", "third_party", "community", "untrusted", "marketplace"}
)
ADVISORY_BOUNDARY_NOTICE = (
    "Advisory heuristic scan (defense-in-depth only; does NOT guarantee zero data spill "
    "or exfiltration — structural confinement is enforced by MLS rank/compartment boundaries)."
)
_VALID_RECOMMENDATIONS = frozenset({"SAFE", "CAUTION", "DO_NOT_INSTALL"})
_FUTURE_SKEW = timedelta(minutes=5)


def _is_safe_relative_json_path(rel_path: str) -> bool:
    """Return True only for normalized relative POSIX .json paths without traversal or control chars."""
    # Reject empty, control/NUL, absolute, drive/ADS colon, backslash, traversal, or non-JSON paths.
    return bool(
        rel_path
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in rel_path)
        and not rel_path.startswith(("/", "\\"))
        and "\\" not in rel_path
        and ":" not in rel_path
        and not Path(rel_path).is_absolute()
        and ".." not in Path(rel_path).parts
        and ".." not in PurePosixPath(rel_path).parts
        and PurePosixPath(rel_path).suffix.lower() == ".json"
    )


def _read_manifest_if_present(bundle_dir: Path) -> Optional[Dict[str, Any]]:
    manifest_path = bundle_dir / "bundle-manifest.json"
    if not (manifest_path.is_symlink() or manifest_path.exists()):
        return None
    resolved = resolve_within_bundle(bundle_dir, manifest_path)
    if not resolved.is_file():
        return None
    doc = read_bounded_json_file(resolved, max_bytes=MAX_BUNDLE_JSON_BYTES)
    if not isinstance(doc, dict):
        raise ValueError("Malformed bundle-manifest.json: expected JSON object")
    return doc


def compute_bundle_skills_sha256(
    bundle_dir: Path,
    manifest: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compute a deterministic SHA-256 digest covering bundle manifest skill entries and anchor files."""
    root = Path(bundle_dir)
    manifest_doc = dict(manifest) if manifest is not None else (_read_manifest_if_present(root) or {})
    skills = manifest_doc.get("skills") if isinstance(manifest_doc.get("skills"), list) else []
    records: List[Dict[str, Any]] = []
    for entry in skills:
        if not isinstance(entry, Mapping):
            continue
        rel_path = str(entry.get("context_anchor_path") or "").strip()
        anchor_sha256 = ""
        if rel_path:
            if not _is_safe_relative_json_path(rel_path):
                raise ValueError(f"Unsafe context_anchor_path '{rel_path}' outside bundle root '{root}'")
            anchor_path = resolve_within_bundle(root, root / rel_path)
            if anchor_path.is_file():
                anchor_sha256 = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        records.append(
            {
                "id": str(entry.get("id") or ""),
                "version": str(entry.get("version") or ""),
                "source_tier": str(entry.get("source_tier") or ""),
                "context_anchor_path": rel_path,
                "anchor_sha256": anchor_sha256,
            }
        )
    records.sort(key=lambda r: (r["id"], r["context_anchor_path"]))
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_bundle_skillspector_receipt(
    bundle_dir: Path,
    manifest: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Load a SkillSpector receipt from manifest inline field, manifest path, or sibling file."""
    root = Path(bundle_dir)
    manifest_doc = dict(manifest) if manifest is not None else _read_manifest_if_present(root)
    if manifest_doc is not None:
        if "skillspector_receipt" in manifest_doc and manifest_doc.get("skillspector_receipt") is not None:
            inline = manifest_doc["skillspector_receipt"]
            if not isinstance(inline, dict):
                raise ValueError("Malformed manifest skillspector_receipt: expected JSON object")
            return dict(inline), "manifest_inline"
        raw_rel = manifest_doc.get("skillspector_receipt_path")
        if raw_rel is not None and str(raw_rel).strip():
            rel = str(raw_rel).strip()
            if not _is_safe_relative_json_path(rel):
                raise ValueError(f"Unsafe skillspector_receipt_path '{rel}' outside bundle root '{root}'")
            receipt_path = resolve_within_bundle(root, root / rel)
            if not receipt_path.is_file():
                raise ValueError(f"Configured skillspector_receipt_path not found: '{rel}'")
            doc = read_bounded_json_file(receipt_path, max_bytes=MAX_BUNDLE_JSON_BYTES)
            if not isinstance(doc, dict):
                raise ValueError(f"Malformed SkillSpector receipt '{rel}': expected JSON object")
            return doc, "manifest_path"

    for filename in DEFAULT_RECEIPT_FILENAMES:
        candidate = root / filename
        if not (candidate.is_symlink() or candidate.exists()):
            continue
        resolved = resolve_within_bundle(root, candidate)
        if not resolved.is_file():
            continue
        doc = read_bounded_json_file(resolved, max_bytes=MAX_BUNDLE_JSON_BYTES)
        if not isinstance(doc, dict):
            raise ValueError(f"Malformed SkillSpector receipt '{filename}': expected JSON object")
        return doc, "bundle_file"
    return None, "missing"


def build_local_skillspector_receipt(
    *,
    skills: Sequence[Mapping[str, Any]],
    pinned_version: str = "2.13.7",
    mls_egress_clamped: bool = False,
    bundle_sha256: str = "",
    skills_sha256: str = "",
    generated_at: Optional[str] = None,
    covers_all_bundle_skills: bool = False,
) -> Dict[str, Any]:
    """Build a canonical local-only SkillSpector receipt matching CI ``skillspector-report.json``."""
    entries: List[Dict[str, Any]] = []
    for item in skills:
        name = str(item.get("name") or item.get("id") or "").strip()
        score = int(item.get("score", 0))
        rec = str(item.get("recommendation") or "SAFE").upper()
        entries.append(
            {
                "skill": {"name": name},
                "execution_successful": bool(item.get("execution_successful", True)),
                "metadata": {"llm_requested": False},
                "analysis_completeness": {"is_complete": bool(item.get("is_complete", True))},
                "risk_assessment": {"recommendation": rec, "score": score},
            }
        )
    ts = generated_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    receipt: Dict[str, Any] = {
        "schema_version": SKILLSPECTOR_RECEIPT_SCHEMA,
        "scanner": "nvidia-skillspector",
        "pinned_version": str(pinned_version),
        "status": "passed",
        "allowed": True,
        "local_only": True,
        "mls_egress_clamped": bool(mls_egress_clamped),
        "guarantees_zero_exfiltration": False,
        "advisory_notice": ADVISORY_BOUNDARY_NOTICE,
        "blocking_reasons": [],
        "generated_at": ts,
        "covers_all_bundle_skills": bool(covers_all_bundle_skills),
        "raw_report": {
            "execution_successful": True,
            "analysis_completeness": {"is_complete": True},
            "skills": entries,
        },
    }
    if bundle_sha256:
        receipt["bundle_sha256"] = str(bundle_sha256)
    if skills_sha256:
        receipt["skills_sha256"] = str(skills_sha256)
    return receipt


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _check_report_entry(
    entry: Mapping[str, Any],
    label: str,
    *,
    max_risk_score: int,
    fail_on_caution: bool,
    fail_on_incomplete: bool,
    require_local_only: bool,
    reasons: List[str],
) -> Optional[int]:
    if entry.get("execution_successful") is not True:
        reasons.append(f"{label}: execution_successful != true")
    meta = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
    if require_local_only and meta.get("llm_requested") is not False:
        reasons.append(f"{label}: metadata.llm_requested != false (local-only scope violated)")
    comp = entry.get("analysis_completeness") if isinstance(entry.get("analysis_completeness"), Mapping) else {}
    if fail_on_incomplete and comp.get("is_complete") is not True:
        reasons.append(f"{label}: analysis_completeness.is_complete != true")
    risk = entry.get("risk_assessment") if isinstance(entry.get("risk_assessment"), Mapping) else {}
    rec = str(risk.get("recommendation") or "UNKNOWN").upper()
    score = risk.get("score")
    if rec not in _VALID_RECOMMENDATIONS:
        reasons.append(f"{label}: unknown recommendation '{rec}'")
    elif rec == "DO_NOT_INSTALL":
        reasons.append(f"{label}: blocked recommendation=DO_NOT_INSTALL (score={score})")
    elif rec == "CAUTION" and fail_on_caution:
        reasons.append(f"{label}: fail_on_caution blocked CAUTION (score={score})")
    if isinstance(score, bool) or not isinstance(score, int) or score < 0:
        reasons.append(f"{label}: missing non-negative integer risk_assessment.score")
        return None
    if score > max_risk_score:
        reasons.append(f"{label}: score {score} > max_risk_score {max_risk_score}")
    return score


def _result_doc(
    *,
    status: str,
    allowed: bool,
    local_only_verified: bool,
    mls_egress_clamped: bool,
    max_score_observed: Optional[int],
    max_risk_score: int,
    skills_verified: List[str],
    digest_verified: bool,
    blocking_reasons: List[str],
    warnings: List[str],
    scanner: str = "nvidia-skillspector",
) -> Dict[str, Any]:
    return {
        "schema_version": SKILLSPECTOR_VERIFICATION_SCHEMA,
        "scanner": scanner,
        "status": status,
        "allowed": allowed,
        "local_only_verified": local_only_verified,
        "mls_egress_clamped": mls_egress_clamped,
        "guarantees_zero_exfiltration": False,
        "advisory_defense_in_depth_only": True,
        "advisory_notice": ADVISORY_BOUNDARY_NOTICE,
        "max_score_observed": max_score_observed,
        "max_risk_score": int(max_risk_score),
        "skills_verified": skills_verified,
        "digest_verified": digest_verified,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
    }


def verify_skillspector_receipt(
    receipt: Optional[Mapping[str, Any]],
    *,
    bundle_dir: Optional[Path] = None,
    manifest: Optional[Mapping[str, Any]] = None,
    skill_id: Optional[str] = None,
    source_tier: Optional[str] = None,
    classification_rank: int = 0,
    max_risk_score: int = DEFAULT_MAX_RISK_SCORE,
    fail_on_caution: bool = False,
    fail_on_incomplete: bool = True,
    require_local_only: bool = True,
    require_digest_match: bool = False,
    max_age_hours: Optional[float] = None,
    now_utc: Optional[datetime] = None,
    require_receipt: bool = False,
) -> Dict[str, Any]:
    """Validate a SkillSpector receipt fail-closed without weakening Bell-LaPadula MLS controls."""
    is_external = (source_tier or "").strip().lower() in EXTERNAL_SOURCE_TIERS
    must_have_receipt = bool(require_receipt or is_external)

    if receipt is None:
        if must_have_receipt:
            reason = (
                "MISSING_SKILLSPECTOR_RECEIPT: external/third-party skill requires a verified local-only receipt"
                if is_external
                else "MISSING_SKILLSPECTOR_RECEIPT: strict verification requires a SkillSpector receipt"
            )
            return _result_doc(
                status="blocked_missing_receipt",
                allowed=False,
                local_only_verified=False,
                mls_egress_clamped=False,
                max_score_observed=None,
                max_risk_score=max_risk_score,
                skills_verified=[],
                digest_verified=False,
                blocking_reasons=[reason],
                warnings=[],
            )
        return _result_doc(
            status="advisory_missing_receipt",
            allowed=True,
            local_only_verified=False,
            mls_egress_clamped=False,
            max_score_observed=None,
            max_risk_score=max_risk_score,
            skills_verified=[],
            digest_verified=False,
            blocking_reasons=[],
            warnings=["No SkillSpector receipt attached (advisory mode; structural MLS remains enforced)."],
        )

    if not isinstance(receipt, Mapping):
        return _result_doc(
            status="blocked_invalid_receipt",
            allowed=False,
            local_only_verified=False,
            mls_egress_clamped=False,
            max_score_observed=None,
            max_risk_score=max_risk_score,
            skills_verified=[],
            digest_verified=False,
            blocking_reasons=["MALFORMED_RECEIPT: expected JSON object"],
            warnings=[],
        )

    reasons: List[str] = []
    warnings: List[str] = []
    scanner = str(receipt.get("scanner") or "").strip().lower()
    if scanner != "nvidia-skillspector":
        reasons.append(f"INVALID_SCANNER: expected 'nvidia-skillspector', got '{scanner or 'missing'}'")
    if receipt.get("status") != "passed" or receipt.get("allowed") is not True:
        reasons.append("RECEIPT_NOT_PASSED: receipt status must be 'passed' and allowed must be true")
    raw_blockers = receipt.get("blocking_reasons")
    if raw_blockers is not None and (not isinstance(raw_blockers, list) or len(raw_blockers) > 0):
        reasons.append("RECEIPT_HAS_BLOCKING_REASONS: blocking_reasons must be an empty list")
    if receipt.get("guarantees_zero_exfiltration") is True:
        reasons.append("INVALID_EPISTEMIC_CLAIM: guarantees_zero_exfiltration cannot be true")

    local_only_flag = receipt.get("local_only")
    if require_local_only and local_only_flag is False:
        reasons.append("LOCAL_ONLY_VIOLATED: receipt declares local_only=false")

    mls_egress_clamped = receipt.get("mls_egress_clamped") is True
    if int(classification_rank) >= MLS_EXTERNAL_CLOUD_CLAMP_RANK and not mls_egress_clamped:
        reasons.append(
            f"MLS_EGRESS_CLAMP_REQUIRED: rank {classification_rank} requires mls_egress_clamped=true receipt"
        )

    raw_report = receipt.get("raw_report")
    skills_verified: List[str] = []
    max_score_observed: Optional[int] = None
    is_recursive_skills = False
    if not isinstance(raw_report, Mapping) or not raw_report:
        reasons.append("MISSING_RAW_REPORT: receipt must include non-empty raw_report for verification")
    else:
        raw_skills = raw_report.get("skills")
        if isinstance(raw_skills, list):
            is_recursive_skills = True
            if len(raw_skills) == 0:
                reasons.append("ZERO_SKILLS_SCANNED: raw_report.skills must be non-empty")
            if raw_report.get("execution_successful") is not True:
                reasons.append("recursive: execution_successful != true")
            rec_comp = (
                raw_report.get("analysis_completeness")
                if isinstance(raw_report.get("analysis_completeness"), Mapping)
                else {}
            )
            if fail_on_incomplete and rec_comp.get("is_complete") is not True:
                reasons.append("recursive: analysis_completeness.is_complete != true")
            for idx, child in enumerate(raw_skills):
                if not isinstance(child, Mapping):
                    reasons.append(f"skill[{idx}]: expected object entry")
                    continue
                skill_meta = child.get("skill") if isinstance(child.get("skill"), Mapping) else {}
                cname = str(skill_meta.get("name") or f"skill[{idx}]")
                skills_verified.append(cname)
                score = _check_report_entry(
                    child,
                    cname,
                    max_risk_score=max_risk_score,
                    fail_on_caution=fail_on_caution,
                    fail_on_incomplete=fail_on_incomplete,
                    require_local_only=require_local_only,
                    reasons=reasons,
                )
                if score is not None:
                    max_score_observed = score if max_score_observed is None else max(max_score_observed, score)
        else:
            skill_meta = raw_report.get("skill") if isinstance(raw_report.get("skill"), Mapping) else {}
            cname = str(skill_meta.get("name") or skill_id or "bundle")
            skills_verified.append(cname)
            max_score_observed = _check_report_entry(
                raw_report,
                cname,
                max_risk_score=max_risk_score,
                fail_on_caution=fail_on_caution,
                fail_on_incomplete=fail_on_incomplete,
                require_local_only=require_local_only,
                reasons=reasons,
            )

    digest_verified = False
    receipt_bundle_sha = str(receipt.get("bundle_sha256") or "").strip().lower()
    receipt_skills_sha = str(receipt.get("skills_sha256") or "").strip().lower()
    manifest_bundle_sha = str((manifest or {}).get("bundle_sha256") or "").strip().lower()
    if receipt_bundle_sha or require_digest_match:
        if not receipt_bundle_sha or not manifest_bundle_sha:
            reasons.append("MISSING_BUNDLE_DIGEST: bundle_sha256 required for digest verification")
        elif not hmac.compare_digest(receipt_bundle_sha, manifest_bundle_sha):
            reasons.append("RECEIPT_DIGEST_MISMATCH: bundle_sha256 does not match manifest")
        else:
            digest_verified = True
    if receipt_skills_sha or (require_digest_match and bundle_dir is not None):
        if bundle_dir is None or not receipt_skills_sha:
            reasons.append("MISSING_SKILLS_DIGEST: skills_sha256 and bundle_dir required for digest verification")
        else:
            expected_sha = compute_bundle_skills_sha256(Path(bundle_dir), manifest=manifest).lower()
            if not hmac.compare_digest(receipt_skills_sha, expected_sha):
                reasons.append("RECEIPT_DIGEST_MISMATCH: skills_sha256 does not match bundle anchor contents")
            else:
                digest_verified = True

    # Enforce requested skill coverage when strict/external checks run against recursive reports.
    if (
        skill_id
        and is_recursive_skills
        and must_have_receipt
        and skill_id not in skills_verified
        and not (receipt.get("covers_all_bundle_skills") is True and digest_verified)
    ):
        reasons.append(f"SKILL_NOT_COVERED: receipt does not cover skill '{skill_id}'")

    if max_age_hours is not None:
        gen_dt = _parse_iso_utc(receipt.get("generated_at"))
        ref_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if gen_dt is None:
            reasons.append("INVALID_TIMESTAMP: generated_at ISO-8601 UTC timestamp required")
        elif gen_dt > ref_now + _FUTURE_SKEW:
            reasons.append("INVALID_TIMESTAMP: generated_at is in the future")
        elif (ref_now - gen_dt).total_seconds() > float(max_age_hours) * 3600.0:
            reasons.append(f"RECEIPT_EXPIRED: receipt older than max_age_hours={max_age_hours}")

    allowed = len(reasons) == 0
    return _result_doc(
        status="verified" if allowed else "blocked_invalid_receipt",
        allowed=allowed,
        local_only_verified=bool(require_local_only and local_only_flag is not False and allowed),
        mls_egress_clamped=mls_egress_clamped,
        max_score_observed=max_score_observed,
        max_risk_score=max_risk_score,
        skills_verified=skills_verified,
        digest_verified=digest_verified,
        blocking_reasons=reasons,
        warnings=warnings,
        scanner=scanner or "unknown",
    )


def verify_bundle_skillspector_receipt(
    bundle_dir: Optional[Path],
    *,
    manifest: Optional[Mapping[str, Any]] = None,
    skill_id: Optional[str] = None,
    source_tier: Optional[str] = None,
    classification_rank: int = 0,
    max_risk_score: int = DEFAULT_MAX_RISK_SCORE,
    fail_on_caution: bool = False,
    fail_on_incomplete: bool = True,
    require_local_only: bool = True,
    require_digest_match: bool = False,
    max_age_hours: Optional[float] = None,
    now_utc: Optional[datetime] = None,
    require_receipt: bool = False,
) -> Dict[str, Any]:
    """Load and verify a bundle's SkillSpector receipt, attaching ``receipt_source``."""
    root = Path(bundle_dir) if bundle_dir is not None else None
    manifest_doc = dict(manifest) if manifest is not None else (_read_manifest_if_present(root) if root else None)
    receipt, source = load_bundle_skillspector_receipt(root, manifest=manifest_doc) if root else (None, "missing")
    result = verify_skillspector_receipt(
        receipt,
        bundle_dir=root,
        manifest=manifest_doc,
        skill_id=skill_id,
        source_tier=source_tier,
        classification_rank=classification_rank,
        max_risk_score=max_risk_score,
        fail_on_caution=fail_on_caution,
        fail_on_incomplete=fail_on_incomplete,
        require_local_only=require_local_only,
        require_digest_match=require_digest_match,
        max_age_hours=max_age_hours,
        now_utc=now_utc,
        require_receipt=require_receipt,
    )
    result["receipt_source"] = source
    return result


__all__ = [
    "ADVISORY_BOUNDARY_NOTICE",
    "DEFAULT_MAX_RISK_SCORE",
    "DEFAULT_RECEIPT_FILENAMES",
    "EXTERNAL_SOURCE_TIERS",
    "SKILLSPECTOR_RECEIPT_SCHEMA",
    "SKILLSPECTOR_VERIFICATION_SCHEMA",
    "build_local_skillspector_receipt",
    "compute_bundle_skills_sha256",
    "load_bundle_skillspector_receipt",
    "verify_bundle_skillspector_receipt",
    "verify_skillspector_receipt",
]
