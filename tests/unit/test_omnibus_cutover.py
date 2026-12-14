# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Meshworks v2 Brain -> Omnibus env, bundle, graph, and triage cutover."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Any, Dict, Optional
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import meshworks
from meshworks import (
    KnowledgeGraph,
    resolve_external_brain_data_dir,
    resolve_external_omnibus_data_dir,
    resolve_incident_triage,
    resolve_predumped_bundle_path,
)
from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.model_catalog import (
    resolve_external_brain_data_dir as catalog_resolve_brain_data_dir,
    resolve_external_omnibus_data_dir as catalog_resolve_omnibus_data_dir,
)
from meshworks.models import (
    resolve_external_brain_data_dir as models_resolve_brain_data_dir,
    resolve_external_omnibus_data_dir as models_resolve_omnibus_data_dir,
)


GRAPH_MODULE_PATH = SRC_ROOT / "meshworks" / "graph.py"


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))


def _load_isolated_graph_module(
    injected_modules: Dict[str, Optional[types.ModuleType]],
    module_name: str = "_meshworks_graph_cutover_probe",
) -> types.ModuleType:
    """Load ``src/meshworks/graph.py`` in isolation with controlled ``sys.modules`` entries."""
    # Remove real or cached omnibus_engine/brain_engine modules so test injection is deterministic.
    saved: Dict[str, Any] = {}
    scrub_prefixes = ("omnibus_engine", "brain_engine")
    keys_to_scrub = [
        key
        for key in list(sys.modules)
        if key == module_name or any(key == pref or key.startswith(f"{pref}.") for pref in scrub_prefixes)
    ]
    for key in set(keys_to_scrub) | set(injected_modules):
        saved[key] = sys.modules.get(key, _MISSING)
        sys.modules.pop(key, None)

    try:
        for key, mod in injected_modules.items():
            sys.modules[key] = mod  # type: ignore[assignment]
        spec = importlib.util.spec_from_file_location(module_name, GRAPH_MODULE_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(module_name, None)
        for key in list(injected_modules):
            sys.modules.pop(key, None)
        for key, prev in saved.items():
            if prev is _MISSING:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


_MISSING = object()


class OmnibusCutoverUnitTests(unittest.TestCase):
    """Verify Omnibus-first env/home resolution, predumped paths, graph backend selection, and triage CLI."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_omnibus_env_vars_take_precedence_over_brain_env_vars(self) -> None:
        self.assertIs(resolve_external_omnibus_data_dir, models_resolve_omnibus_data_dir)
        self.assertIs(resolve_external_omnibus_data_dir, catalog_resolve_omnibus_data_dir)
        self.assertIs(resolve_external_brain_data_dir, models_resolve_brain_data_dir)
        self.assertIs(resolve_external_brain_data_dir, catalog_resolve_brain_data_dir)
        self.assertIn("resolve_external_omnibus_data_dir", meshworks.__all__)

        with tempfile.TemporaryDirectory(prefix="mw-omnibus-prec-") as tmp:
            root = Path(tmp)
            omni_data = root / "omni-data"
            omni_home = root / "omni-home"
            omni_cfg_data = root / "omni-cfg-data"
            brain_data = root / "brain-data"
            brain_home = root / "brain-home"

            full_env = {
                "OMNIBUS_DATA_DIR": str(omni_data),
                "OMNIBUS_HOME": str(omni_home),
                "BRAIN_DATA_DIR": str(brain_data),
                "BRAIN_HOME": str(brain_home),
            }
            self.assertEqual(resolve_external_omnibus_data_dir(full_env), omni_data)
            self.assertEqual(resolve_external_brain_data_dir(full_env), omni_data)

            home_env = {
                "OMNIBUS_HOME": str(omni_home),
                "BRAIN_DATA_DIR": str(brain_data),
                "BRAIN_HOME": str(brain_home),
            }
            self.assertEqual(resolve_external_omnibus_data_dir(home_env), omni_home / "data")
            self.assertEqual(resolve_external_brain_data_dir(home_env), omni_home / "data")

            _write_lf(omni_home / "config.json", json.dumps({"data_dir": str(omni_cfg_data)}) + "\n")
            self.assertEqual(resolve_external_omnibus_data_dir(home_env), omni_cfg_data)
            self.assertEqual(resolve_external_brain_data_dir(home_env), omni_cfg_data)

    def test_legacy_brain_env_and_home_fallback_compatibility(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-brain-fallback-") as tmp:
            root = Path(tmp)
            fake_user_home = root / "user"
            fake_user_home.mkdir()
            brain_data = root / "legacy-brain-data"
            brain_home = root / "legacy-brain-home"
            brain_cfg_data = root / "legacy-brain-cfg-data"

            # Explicit legacy BRAIN_DATA_DIR and BRAIN_HOME continue working even if ~/.omnibus exists.
            (fake_user_home / ".omnibus").mkdir()
            env_brain_data = {
                "HOME": str(fake_user_home),
                "USERPROFILE": str(fake_user_home),
                "BRAIN_DATA_DIR": str(brain_data),
                "BRAIN_HOME": str(brain_home),
            }
            self.assertEqual(resolve_external_omnibus_data_dir(env_brain_data), brain_data)
            self.assertEqual(resolve_external_brain_data_dir(env_brain_data), brain_data)

            env_brain_home = {
                "HOME": str(fake_user_home),
                "USERPROFILE": str(fake_user_home),
                "BRAIN_HOME": str(brain_home),
            }
            self.assertEqual(resolve_external_omnibus_data_dir(env_brain_home), brain_home / "data")
            self.assertEqual(resolve_external_brain_data_dir(env_brain_home), brain_home / "data")

            _write_lf(brain_home / "config.json", json.dumps({"data_dir": str(brain_cfg_data)}) + "\n")
            self.assertEqual(resolve_external_omnibus_data_dir(env_brain_home), brain_cfg_data)
            self.assertEqual(resolve_external_brain_data_dir(env_brain_home), brain_cfg_data)

            # Implicit home resolution prefers ~/.omnibus when neither or both exist, and falls back to ~/.brain alone.
            empty_user = root / "user-empty"
            empty_user.mkdir()
            empty_env = {"HOME": str(empty_user), "USERPROFILE": str(empty_user)}
            self.assertEqual(resolve_external_omnibus_data_dir(empty_env), empty_user / ".omnibus" / "data")

            legacy_only_user = root / "user-legacy-only"
            (legacy_only_user / ".brain").mkdir(parents=True)
            legacy_env = {"HOME": str(legacy_only_user), "USERPROFILE": str(legacy_only_user)}
            self.assertEqual(resolve_external_omnibus_data_dir(legacy_env), legacy_only_user / ".brain" / "data")
            self.assertEqual(resolve_external_brain_data_dir(legacy_env), legacy_only_user / ".brain" / "data")

            (legacy_only_user / ".omnibus").mkdir(parents=True)
            self.assertEqual(resolve_external_omnibus_data_dir(legacy_env), legacy_only_user / ".omnibus" / "data")
            self.assertEqual(resolve_external_brain_data_dir(legacy_env), legacy_only_user / ".omnibus" / "data")

            # Sandboxed environ omitting HOME/USERPROFILE never touches host ~/.omnibus or ~/.brain.
            isolated = resolve_external_omnibus_data_dir(environ={"MESHWORKS_TEST": "1"})
            self.assertNotEqual(isolated, Path.home() / ".omnibus" / "data")
            self.assertNotEqual(isolated, Path.home() / ".brain" / "data")

    def test_predumped_bundle_path_resolves_from_omnibus_home_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-omnibus-predump-") as tmp:
            root = Path(tmp)
            omni_home = root / "omni-home"
            omni_data = root / "omni-data"
            brain_home = root / "brain-home"
            explicit_predump = root / "explicit-predump"
            arg_bundle = root / "arg-bundle"

            self.assertEqual(
                resolve_predumped_bundle_path(environ={"OMNIBUS_HOME": str(omni_home), "BRAIN_HOME": str(brain_home)}),
                omni_home / "data" / "predumped_bundle",
            )
            self.assertEqual(
                resolve_predumped_bundle_path(
                    environ={"OMNIBUS_DATA_DIR": str(omni_data), "OMNIBUS_HOME": str(omni_home)}
                ),
                omni_data / "predumped_bundle",
            )
            self.assertEqual(
                resolve_predumped_bundle_path(
                    environ={"MESHWORKS_PREDUMP_DIR": str(explicit_predump), "OMNIBUS_HOME": str(omni_home)}
                ),
                explicit_predump,
            )
            self.assertEqual(
                resolve_predumped_bundle_path(
                    bundle_dir=arg_bundle,
                    environ={"MESHWORKS_PREDUMP_DIR": str(explicit_predump), "OMNIBUS_HOME": str(omni_home)},
                ),
                arg_bundle,
            )
            self.assertEqual(
                resolve_predumped_bundle_path(environ={"BRAIN_HOME": str(brain_home)}),
                brain_home / "data" / "predumped_bundle",
            )

    def test_graph_prefers_omnibus_engine_and_falls_back_cleanly(self) -> None:
        class _FakeOmnibusKG:
            backend_tag = "omnibus"

        def _fake_omnibus_builder(**kwargs: Any) -> Dict[str, Any]:
            return {"backend": "omnibus_engine", "kwargs": kwargs}

        _FakeOmnibusKG.__module__ = "omnibus_engine.kg.graph"
        _fake_omnibus_builder.__module__ = "omnibus_engine.kg.graph"

        class _FakeBrainKG:
            backend_tag = "brain"

        def _fake_brain_builder(**kwargs: Any) -> Dict[str, Any]:
            return {"backend": "brain_engine", "kwargs": kwargs}

        _FakeBrainKG.__module__ = "brain_engine.knowledge_graph"
        _fake_brain_builder.__module__ = "brain_engine.knowledge_graph"

        omni_pkg = types.ModuleType("omnibus_engine")
        omni_kg_pkg = types.ModuleType("omnibus_engine.kg")
        omni_graph_mod = types.ModuleType("omnibus_engine.kg.graph")
        omni_graph_mod.KnowledgeGraph = _FakeOmnibusKG  # type: ignore[attr-defined]
        omni_graph_mod.build_ecosystem_knowledge_graph = _fake_omnibus_builder  # type: ignore[attr-defined]

        brain_pkg = types.ModuleType("brain_engine")
        brain_graph_mod = types.ModuleType("brain_engine.knowledge_graph")
        brain_graph_mod.KnowledgeGraph = _FakeBrainKG  # type: ignore[attr-defined]
        brain_graph_mod.build_ecosystem_knowledge_graph = _fake_brain_builder  # type: ignore[attr-defined]

        # 1) When both omnibus_engine and brain_engine exist, omnibus_engine wins.
        mod_omni = _load_isolated_graph_module(
            {
                "omnibus_engine": omni_pkg,
                "omnibus_engine.kg": omni_kg_pkg,
                "omnibus_engine.kg.graph": omni_graph_mod,
                "brain_engine": brain_pkg,
                "brain_engine.knowledge_graph": brain_graph_mod,
            }
        )
        self.assertTrue(mod_omni._OMNIBUS_ENGINE_AVAILABLE)
        self.assertFalse(mod_omni._BRAIN_ENGINE_AVAILABLE)
        self.assertEqual(mod_omni._KG_BACKEND, "omnibus_engine")
        self.assertIs(mod_omni.KnowledgeGraph, _FakeOmnibusKG)
        self.assertEqual(mod_omni.build_ecosystem_knowledge_graph()["backend"], "omnibus_engine")

        # 2) When omnibus_engine is absent, falls back cleanly to brain_engine.
        mod_brain = _load_isolated_graph_module(
            {
                "omnibus_engine": None,
                "brain_engine": brain_pkg,
                "brain_engine.knowledge_graph": brain_graph_mod,
            }
        )
        self.assertFalse(mod_brain._OMNIBUS_ENGINE_AVAILABLE)
        self.assertTrue(mod_brain._BRAIN_ENGINE_AVAILABLE)
        self.assertEqual(mod_brain._KG_BACKEND, "brain_engine")
        self.assertIs(mod_brain.KnowledgeGraph, _FakeBrainKG)
        self.assertEqual(mod_brain.build_ecosystem_knowledge_graph()["backend"], "brain_engine")

        # 3) When omnibus_engine.kg.graph circularly re-exports meshworks.graph, falls back cleanly to stdlib.
        circular_mod = types.ModuleType("omnibus_engine.kg.graph")
        circular_mod.KnowledgeGraph = KnowledgeGraph  # type: ignore[attr-defined]
        circular_mod.build_ecosystem_knowledge_graph = meshworks.build_ecosystem_knowledge_graph  # type: ignore[attr-defined]
        mod_circular = _load_isolated_graph_module(
            {
                "omnibus_engine": omni_pkg,
                "omnibus_engine.kg": omni_kg_pkg,
                "omnibus_engine.kg.graph": circular_mod,
                "brain_engine": None,
            }
        )
        self.assertFalse(mod_circular._OMNIBUS_ENGINE_AVAILABLE)
        self.assertEqual(mod_circular._KG_BACKEND, "stdlib")

        # 4) When neither engine is installed, pure-stdlib KnowledgeGraph supports load_from_omnibus_manifest via OMNIBUS_HOME.
        mod_stdlib = _load_isolated_graph_module({"omnibus_engine": None, "brain_engine": None})
        self.assertFalse(mod_stdlib._OMNIBUS_ENGINE_AVAILABLE)
        self.assertFalse(mod_stdlib._BRAIN_ENGINE_AVAILABLE)
        self.assertEqual(mod_stdlib._KG_BACKEND, "stdlib")

        with tempfile.TemporaryDirectory(prefix="mw-omnibus-kg-") as tmp:
            omni_home = Path(tmp) / "omni-home"
            manifest_path = omni_home / "data" / "skills-manifest.json"
            _write_lf(
                manifest_path,
                json.dumps(
                    {
                        "skills": [
                            {
                                "id": "omnibus-backup",
                                "name": "Omnibus Backup",
                                "source": "personal",
                                "version": "2.0.0",
                                "category": "ops",
                                "description": "Snapshot Omnibus graph state",
                            }
                        ]
                    }
                )
                + "\n",
            )
            with patch.dict(os.environ, {"OMNIBUS_HOME": str(omni_home)}, clear=False):
                kg_omni = mod_stdlib.KnowledgeGraph()
                self.assertEqual(kg_omni.load_from_omnibus_manifest(), 1)
                self.assertIn("skill:omnibus-backup", kg_omni.nodes)

                kg_legacy = mod_stdlib.KnowledgeGraph()
                self.assertEqual(kg_legacy.load_from_brain_manifest(), 1)
                self.assertIn("skill:omnibus-backup", kg_legacy.nodes)

                built = mod_stdlib.build_ecosystem_knowledge_graph()
                self.assertEqual(built["skills_loaded"], 1)
                self.assertIn("skill:omnibus-backup", built["nodes"])

    def test_triage_prefers_omnibus_commands_and_manifest_resolution(self) -> None:
        sync_res = resolve_incident_triage(
            "check omnibus skill sync drift manifest watcher",
            brain_manifest_path=Path("__nonexistent__.json"),
        )
        self.assertEqual(sync_res["status"], "resolved")
        self.assertEqual(sync_res["playbook"], "brain-skill-sync-drift")
        self.assertEqual(
            sync_res["commands"],
            ["omnibus skills sync", "omnibus skills watch status"],
        )

        with tempfile.TemporaryDirectory(prefix="mw-omnibus-triage-") as tmp:
            omni_home = Path(tmp) / "omni-home"
            _write_lf(
                omni_home / "data" / "skills-manifest.json",
                json.dumps(
                    {
                        "skills": [
                            {
                                "id": "zfs-snapshot-audit",
                                "name": "ZFS Snapshot Audit",
                                "source": "personal",
                                "version": "2.1.0",
                                "category": "storage",
                                "description": "Audit Omnibus ZFS snapshots",
                            }
                        ]
                    }
                )
                + "\n",
            )
            with patch.dict(os.environ, {"OMNIBUS_HOME": str(omni_home)}, clear=False):
                dyn_res = resolve_incident_triage("run zfs snapshot audit")
                self.assertEqual(dyn_res["status"], "resolved")
                self.assertEqual(dyn_res["playbook"], "skill-zfs-snapshot-audit")
                self.assertEqual(dyn_res["commands"], ["omnibus skills status"])
                self.assertTrue(dyn_res["brain_skill_enriched"])
                self.assertEqual(dyn_res["brain_skill_tier"], "personal")


if __name__ == "__main__":
    unittest.main()
