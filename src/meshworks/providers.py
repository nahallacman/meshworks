# SPDX-License-Identifier: Apache-2.0
"""OOP provider wire adapters and hardened HTTP transport for Meshworks cast execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import http.client
import json
import math
import os
from pathlib import Path
import socket
import ssl
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
import urllib.error
from urllib.parse import urlparse
import urllib.request

from meshworks.golf import score_golf
from meshworks.security import (
    assert_resolved_endpoint_safe,
    is_blocked_ssrf_ip,
    is_local_cast_endpoint,
    is_loopback_host,
    redact_sensitive_text,
    resolve_envelope_cloud_clamping,
    validate_endpoint_url,
)


MAX_CAST_RESPONSE_BYTES = 2 * 1024 * 1024

SUPPORTED_CAST_PROVIDERS: Tuple[str, ...] = (
    "ollama",
    "openai_compatible",
    "gemini",
    "deterministic_cutoff",
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail closed on HTTP 3xx redirects (including 308) when calling cast provider endpoints."""

    def _block_redirect(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> Any:
        del req, fp, msg, headers
        raise PermissionError(f"HTTP redirects are forbidden for cast provider endpoints (HTTP {code})")

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        del req, fp, msg, headers, newurl
        raise PermissionError(f"HTTP redirects are forbidden for cast provider endpoints (HTTP {code})")

    http_error_301 = _block_redirect
    http_error_302 = _block_redirect
    http_error_303 = _block_redirect
    http_error_307 = _block_redirect
    http_error_308 = _block_redirect


def _validate_header_secret(secret: str) -> str:
    """Reject CR, LF, NUL, or control characters in outbound credential headers without echoing secrets."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in secret):
        raise ValueError("Invalid control characters in provider credential header")
    return secret


def _build_pinned_handlers(
    ep_host: str,
    resolved_addrs: List[Any],
    ssl_ctx: Optional[ssl.SSLContext],
) -> List[Any]:
    """Build urllib HTTP/HTTPS handlers pinned to validated IPs to prevent DNS-rebinding TOCTOU."""
    target_host = ep_host.strip().lower().strip("[]").rstrip(".")
    default_timeout = getattr(socket, "_GLOBAL_DEFAULT_TIMEOUT", None)

    def _pinned_create_connection(
        address: Tuple[str, int],
        timeout: Any = default_timeout,
        source_address: Any = None,
    ) -> socket.socket:
        req_host, req_port = address
        norm_req = str(req_host or "").strip().lower().strip("[]").rstrip(".")
        if norm_req == target_host:
            last_exc: Optional[OSError] = None
            for ip_addr in resolved_addrs:
                try:
                    return socket.create_connection((str(ip_addr), req_port), timeout, source_address)
                except OSError as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
        if is_blocked_ssrf_ip(norm_req):
            raise ValueError(f"Blocked SSRF address during HTTP connect: '{req_host}'")
        return socket.create_connection(address, timeout, source_address)

    class _PinnedHTTPConn(http.client.HTTPConnection):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = _pinned_create_connection

    class _PinnedHTTPSConn(http.client.HTTPSConnection):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = _pinned_create_connection

    class _PinnedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_PinnedHTTPConn, req)

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_PinnedHTTPSConn, req, context=self._context)

    handlers: List[Any] = [_PinnedHTTPHandler()]
    if ssl_ctx is not None:
        handlers.append(_PinnedHTTPSHandler(context=ssl_ctx))
    return handlers


def build_cast_ssl_context(
    ca_bundle: Optional[Path] = None,
    env_map: Optional[Mapping[str, str]] = None,
) -> ssl.SSLContext:
    """Create a strict TLS SSLContext honoring explicit ``ca_bundle`` or ``SSL_CERT_FILE``."""
    env = env_map if env_map is not None else os.environ
    if ca_bundle is not None:
        cand_path = Path(ca_bundle)
        if not cand_path.is_file():
            raise FileNotFoundError(f"CA bundle file not found: {cand_path}")
        ctx = ssl.create_default_context(cafile=str(cand_path))
    else:
        env_ca = str(env.get("SSL_CERT_FILE") or "").strip()
        if env_ca and Path(env_ca).is_file():
            ctx = ssl.create_default_context(cafile=env_ca)
        else:
            ctx = ssl.create_default_context()
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    return ctx


class ProviderAdapter(ABC):
    """Abstract provider wire adapter encapsulating request formatting, parsing, and execution."""

    provider_id: str = ""
    default_endpoint: str = ""
    default_credential_env: Optional[str] = None

    def is_external_cloud(
        self,
        base_url: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> bool:
        """Return True when this provider/endpoint sends payloads to an external cloud API."""
        effective_url = str(base_url or self.default_endpoint).strip()
        return not is_local_cast_endpoint(effective_url, environ=environ)

    def build_headers(
        self,
        api_key: Optional[str],
        env_map: Mapping[str, str],
        credential_env: Optional[str] = None,
    ) -> Dict[str, str]:
        """Build HTTP headers using zero-knowledge env lookup without mutating secrets into envelopes."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        env_name = str(credential_env or "").strip() or (self.default_credential_env or "")
        secret = str(api_key if api_key is not None else (env_map.get(env_name) if env_name else "") or "").strip()
        if secret:
            headers["Authorization"] = f"Bearer {_validate_header_secret(secret)}"
        return headers

    @abstractmethod
    def build_request(
        self,
        profile: Mapping[str, Any],
        system_prompt: str,
        user_prompt: str,
        bound_commands: List[str],
        verification_checks: List[str],
        stop_conditions: List[str],
        target: str,
        playbook: str,
    ) -> Tuple[str, Dict[str, Any]]:
        """Format endpoint URL and JSON request payload for this provider."""

    @abstractmethod
    def extract_output(self, resp_doc: Any) -> Dict[str, Any]:
        """Extract normalized text, token counts, and golf score from raw provider JSON."""

    def execute(
        self,
        envelope: Mapping[str, Any],
        *,
        timeout_s: float = 30.0,
        ca_bundle: Optional[Path] = None,
        api_key: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """Execute a pre-bound cast envelope over hardened HTTP with MLS, SSRF, and response-cap guards."""
        started = time.perf_counter()
        eff_timeout = float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")
        env_map = environ if environ is not None else dict(os.environ)
        out = deepcopy(dict(envelope))
        endpoint = validate_endpoint_url(str(out.get("provider_endpoint") or self.default_endpoint))
        rank, cloud_clamped, allowed_provs = resolve_envelope_cloud_clamping(out)

        if allowed_provs is not None and self.provider_id not in allowed_provs:
            raise PermissionError(
                f"Cast provider '{self.provider_id}' is not permitted by envelope allowed_providers"
            )
        if cloud_clamped and self.is_external_cloud(endpoint, environ=env_map):
            raise PermissionError(
                f"MLS execution airlock blocked: rank {rank} cast cannot execute against external cloud endpoint '{endpoint}'"
            )
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError(f"Unsupported non-HTTP endpoint for live cast execution: '{endpoint}'")

        payload = out.get("provider_request_payload") or {}
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = self.build_headers(
            api_key=api_key,
            env_map=env_map,
            credential_env=out.get("credential_env"),
        )
        parsed_ep = urlparse(endpoint)
        ep_host = (parsed_ep.hostname or "").strip().lower().strip("[]").rstrip(".")
        has_auth_header = "Authorization" in headers or "x-goog-api-key" in headers
        # Never transmit API keys or bearer tokens over plaintext HTTP beyond loopback.
        if has_auth_header and parsed_ep.scheme.lower() == "http" and not is_loopback_host(ep_host):
            raise PermissionError(
                "Refusing to send provider credentials over plaintext HTTP to a non-loopback host"
            )

        resolved_addrs = assert_resolved_endpoint_safe(endpoint, require_private_or_loopback=cloud_clamped)
        # Re-verify plaintext HTTP credential block after DNS resolution in case hostname resolves off-loopback.
        if (
            has_auth_header
            and parsed_ep.scheme.lower() == "http"
            and not all(addr.is_loopback for addr in resolved_addrs)
        ):
            raise PermissionError(
                "Refusing to send provider credentials over plaintext HTTP to a non-loopback resolved IP"
            )
        ssl_ctx = (
            build_cast_ssl_context(ca_bundle=ca_bundle, env_map=env_map)
            if parsed_ep.scheme.lower() == "https"
            else None
        )
        handlers: List[Any] = [
            *_build_pinned_handlers(ep_host, resolved_addrs, ssl_ctx),
            _NoRedirectHandler(),
        ]
        # Bypass ambient HTTP_PROXY for loopback and MLS-clamped private endpoints so traffic never leaks via proxies.
        if is_loopback_host(ep_host) or cloud_clamped:
            handlers.insert(0, urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        req = urllib.request.Request(endpoint, data=body_bytes, headers=headers, method="POST")
        active_secrets = [
            headers[k][7:] if k == "Authorization" and headers[k].startswith("Bearer ") else headers[k]
            for k in ("Authorization", "x-goog-api-key")
            if k in headers
        ]
        try:
            with opener.open(req, timeout=eff_timeout) as resp:
                http_status = int(getattr(resp, "status", 200))
                raw_bytes = resp.read(MAX_CAST_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_CAST_RESPONSE_BYTES:
                raise ValueError(f"Cast provider response exceeded {MAX_CAST_RESPONSE_BYTES} byte limit")
        except urllib.error.HTTPError as exc:
            raw_err = exc.read(1024).decode("utf-8", errors="replace")
            err_preview = redact_sensitive_text(raw_err, extra_secrets=active_secrets)[:300]
            raise RuntimeError(
                f"Cast provider '{self.provider_id}' returned HTTP {exc.code} from {endpoint}: {err_preview}"
            ) from exc

        parsed_resp = json.loads(raw_bytes.decode("utf-8"))
        extracted = self.extract_output(parsed_resp)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        out["brain_checks_performed"] = 0
        out["execution"] = {
            "status": "completed",
            "http_status": http_status,
            "latency_ms": latency_ms,
            **extracted,
        }
        return out


class OllamaAdapter(ProviderAdapter):
    """ProviderAdapter for Ollama ``/api/generate`` endpoints."""

    provider_id = "ollama"
    default_endpoint = "http://127.0.0.1:11434"
    default_credential_env = None

    def build_request(
        self,
        profile: Mapping[str, Any],
        system_prompt: str,
        user_prompt: str,
        bound_commands: List[str],
        verification_checks: List[str],
        stop_conditions: List[str],
        target: str,
        playbook: str,
    ) -> Tuple[str, Dict[str, Any]]:
        del bound_commands, verification_checks, stop_conditions, target, playbook
        base = str(profile["base_url"]).rstrip("/")
        endpoint = base if base.endswith("/api/generate") else f"{base}/api/generate"
        return endpoint, {
            "model": str(profile["model_name"]),
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": int(profile.get("num_predict", 192)),
            },
        }

    def extract_output(self, resp_doc: Any) -> Dict[str, Any]:
        doc = resp_doc if isinstance(resp_doc, dict) else {}
        text = str(doc.get("response") or "").strip()
        return {
            "response_text": text,
            "prompt_tokens": int(doc.get("prompt_eval_count") or 0),
            "completion_tokens": int(doc.get("eval_count") or 0),
            "output_golf_score": score_golf(text) if text else None,
        }


class OpenAICompatibleAdapter(ProviderAdapter):
    """ProviderAdapter for OpenAI-compatible ``/chat/completions`` endpoints."""

    provider_id = "openai_compatible"
    default_endpoint = "http://127.0.0.1:8081/v1"
    default_credential_env = "OPENAI_API_KEY"

    def build_request(
        self,
        profile: Mapping[str, Any],
        system_prompt: str,
        user_prompt: str,
        bound_commands: List[str],
        verification_checks: List[str],
        stop_conditions: List[str],
        target: str,
        playbook: str,
    ) -> Tuple[str, Dict[str, Any]]:
        del bound_commands, verification_checks, stop_conditions, target, playbook
        base = str(profile["base_url"]).rstrip("/")
        endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        return endpoint, {
            "model": str(profile["model_name"]),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": int(profile.get("num_predict", 192)),
            "stream": False,
        }

    def extract_output(self, resp_doc: Any) -> Dict[str, Any]:
        doc = resp_doc if isinstance(resp_doc, dict) else {}
        text = ""
        choices = doc.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
            text = str(msg.get("content") or choices[0].get("text") or "").strip()
        usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
        return {
            "response_text": text,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "output_golf_score": score_golf(text) if text else None,
        }


class GeminiAdapter(ProviderAdapter):
    """ProviderAdapter for Google Gemini ``:generateContent`` cloud endpoints."""

    provider_id = "gemini"
    default_endpoint = "https://generativelanguage.googleapis.com"
    default_credential_env = "GEMINI_API_KEY"

    def is_external_cloud(
        self,
        base_url: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> bool:
        del base_url, environ
        return True

    def build_headers(
        self,
        api_key: Optional[str],
        env_map: Mapping[str, str],
        credential_env: Optional[str] = None,
    ) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        env_name = str(credential_env or "").strip() or "GEMINI_API_KEY"
        secret = str(api_key if api_key is not None else env_map.get(env_name) or "").strip()
        if secret:
            headers["x-goog-api-key"] = _validate_header_secret(secret)
        return headers

    def build_request(
        self,
        profile: Mapping[str, Any],
        system_prompt: str,
        user_prompt: str,
        bound_commands: List[str],
        verification_checks: List[str],
        stop_conditions: List[str],
        target: str,
        playbook: str,
    ) -> Tuple[str, Dict[str, Any]]:
        del bound_commands, verification_checks, stop_conditions, target, playbook
        base = str(profile["base_url"]).rstrip("/")
        model_name = str(profile["model_name"])
        endpoint = (
            base
            if ":generateContent" in base
            else f"{base}/v1beta/models/{model_name}:generateContent"
        )
        return endpoint, {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": int(profile.get("num_predict", 192)),
            },
        }

    def extract_output(self, resp_doc: Any) -> Dict[str, Any]:
        doc = resp_doc if isinstance(resp_doc, dict) else {}
        text = ""
        cands = doc.get("candidates") or []
        if cands and isinstance(cands[0], dict):
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        meta = doc.get("usageMetadata") if isinstance(doc.get("usageMetadata"), dict) else {}
        return {
            "response_text": text,
            "prompt_tokens": int(meta.get("promptTokenCount") or 0),
            "completion_tokens": int(meta.get("candidatesTokenCount") or 0),
            "output_golf_score": score_golf(text) if text else None,
        }


class DeterministicCutoffAdapter(ProviderAdapter):
    """Zero-LLM deterministic cutoff adapter that performs zero network calls."""

    provider_id = "deterministic_cutoff"
    default_endpoint = "local://deterministic-anchor-runner"
    default_credential_env = None

    def is_external_cloud(
        self,
        base_url: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> bool:
        del base_url, environ
        return False

    def build_request(
        self,
        profile: Mapping[str, Any],
        system_prompt: str,
        user_prompt: str,
        bound_commands: List[str],
        verification_checks: List[str],
        stop_conditions: List[str],
        target: str,
        playbook: str,
    ) -> Tuple[str, Dict[str, Any]]:
        del system_prompt, user_prompt
        return str(profile["base_url"]), {
            "mode": "deterministic_cutoff",
            "llm_inference_required": False,
            "target": target,
            "playbook": playbook,
            "commands": list(bound_commands),
            "verification_checks": list(verification_checks),
            "stop_conditions": list(stop_conditions),
        }

    def extract_output(self, resp_doc: Any) -> Dict[str, Any]:
        del resp_doc
        return {
            "response_text": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "output_golf_score": None,
        }

    def execute(
        self,
        envelope: Mapping[str, Any],
        *,
        timeout_s: float = 30.0,
        ca_bundle: Optional[Path] = None,
        api_key: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        del timeout_s, ca_bundle, api_key, environ
        started = time.perf_counter()
        out = deepcopy(dict(envelope))
        cmds = "; ".join(str(c) for c in (out.get("bound_commands") or []))
        checks = "; ".join(str(v) for v in (out.get("verification_checks") or []))
        cutoff_text = f"Cutoff commands: {cmds}. Checks: {checks}".strip()
        out["brain_checks_performed"] = 0
        out["execution"] = {
            "status": "completed_cutoff",
            "http_status": None,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "response_text": cutoff_text,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "output_golf_score": score_golf(cutoff_text),
        }
        return out


_ADAPTER_REGISTRY: Dict[str, ProviderAdapter] = {
    "ollama": OllamaAdapter(),
    "openai_compatible": OpenAICompatibleAdapter(),
    "gemini": GeminiAdapter(),
    "deterministic_cutoff": DeterministicCutoffAdapter(),
}


def validate_provider(provider: str) -> str:
    """Validate and return a canonical provider identifier."""
    cleaned = str(provider or "").strip()
    if cleaned not in _ADAPTER_REGISTRY:
        raise ValueError(
            f"Unsupported cast provider '{cleaned}'. Permitted: {', '.join(SUPPORTED_CAST_PROVIDERS)}"
        )
    return cleaned


def get_provider_adapter(provider: str) -> ProviderAdapter:
    """Return the singleton OOP ProviderAdapter for ``provider``."""
    return _ADAPTER_REGISTRY[validate_provider(provider)]


def is_external_cloud_provider(
    provider: str,
    base_url: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> bool:
    """Return True when provider/endpoint routes payloads to an external cloud API."""
    return get_provider_adapter(provider).is_external_cloud(base_url=base_url, environ=environ)


def build_provider_request_payload(
    profile: Mapping[str, Any],
    system_prompt: str,
    user_prompt: str,
    bound_commands: List[str],
    verification_checks: List[str],
    stop_conditions: List[str],
    target: str,
    playbook: str,
) -> Tuple[str, Dict[str, Any]]:
    """Format an HTTP/local request payload via the active OOP ProviderAdapter."""
    adapter = get_provider_adapter(str(profile["provider"]))
    return adapter.build_request(
        profile=profile,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        bound_commands=bound_commands,
        verification_checks=verification_checks,
        stop_conditions=stop_conditions,
        target=target,
        playbook=playbook,
    )
