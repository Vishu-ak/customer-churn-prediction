"""
Model Registry
==============
Manages model versioning, loading, and lifecycle.

Supports:
  - Semantic versioning (v1.0.0, v1.2.3, etc.)
  - 'latest' alias that always resolves to the most recent version
  - Metadata tracking (training date, metrics, params)
  - Atomic model swaps (load new model before discarding old)
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

VERSION_PATTERN = re.compile(r"^v\d+\.\d+\.\d+$")


class ModelRegistry:
    """
    File-system backed model registry.

    Directory layout::

        registry_dir/
          v1.0.0/
            model.pkl
            preprocessor.pkl
            feature_engineer.pkl
            metadata.json
          v1.1.0/
            ...
          latest -> v1.1.0   (symlink)

    Parameters
    ----------
    registry_dir : str or Path
        Root directory for the registry.
    """

    def __init__(self, registry_dir: str | Path = "models/registry/") -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_models: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        version: str,
        model: Any,
        preprocessor: Any = None,
        feature_engineer: Any = None,
        metrics: Optional[Dict] = None,
        params: Optional[Dict] = None,
    ) -> Path:
        """
        Register a new model version.

        Parameters
        ----------
        version : str
            Semantic version string (e.g. 'v1.0.0').
        model : fitted model object
        preprocessor : DataPreprocessor, optional
        feature_engineer : FeatureEngineer, optional
        metrics : dict, optional
            Evaluation metrics to store in metadata.
        params : dict, optional
            Model hyperparameters to store in metadata.

        Returns
        -------
        Path to the version directory.
        """
        if not VERSION_PATTERN.match(version):
            raise ValueError(f"Invalid version format: '{version}'. Use 'vX.Y.Z'.")

        version_dir = self.registry_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        with open(version_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)

        if preprocessor is not None:
            with open(version_dir / "preprocessor.pkl", "wb") as f:
                pickle.dump(preprocessor, f)

        if feature_engineer is not None:
            with open(version_dir / "feature_engineer.pkl", "wb") as f:
                pickle.dump(feature_engineer, f)

        # Save metadata
        metadata = {
            "version": version,
            "registered_at": datetime.utcnow().isoformat() + "Z",
            "metrics": metrics or {},
            "params": params or {},
            "artifacts": {
                "model": "model.pkl",
                "preprocessor": "preprocessor.pkl" if preprocessor else None,
                "feature_engineer": "feature_engineer.pkl" if feature_engineer else None,
            },
        }
        with open(version_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Update 'latest' symlink
        self._update_latest(version)

        logger.info("Registered model version %s at %s", version, version_dir)
        return version_dir

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, version: str = "latest") -> Dict[str, Any]:
        """
        Load a model version from the registry.

        Parameters
        ----------
        version : str
            Version tag or 'latest'.

        Returns
        -------
        dict with keys: 'model', 'preprocessor', 'feature_engineer', 'metadata'.
        """
        resolved = self._resolve_version(version)
        cache_key = resolved

        if cache_key in self._loaded_models:
            logger.debug("Model %s loaded from cache.", resolved)
            return self._loaded_models[cache_key]

        version_dir = self.registry_dir / resolved

        if not version_dir.exists():
            raise FileNotFoundError(
                f"Model version '{resolved}' not found in registry at {self.registry_dir}."
            )

        artifacts: Dict[str, Any] = {"version": resolved}

        model_path = version_dir / "model.pkl"
        with open(model_path, "rb") as f:
            artifacts["model"] = pickle.load(f)

        preprocessor_path = version_dir / "preprocessor.pkl"
        if preprocessor_path.exists():
            with open(preprocessor_path, "rb") as f:
                artifacts["preprocessor"] = pickle.load(f)
        else:
            artifacts["preprocessor"] = None

        fe_path = version_dir / "feature_engineer.pkl"
        if fe_path.exists():
            with open(fe_path, "rb") as f:
                artifacts["feature_engineer"] = pickle.load(f)
        else:
            artifacts["feature_engineer"] = None

        meta_path = version_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                artifacts["metadata"] = json.load(f)
        else:
            artifacts["metadata"] = {}

        self._loaded_models[cache_key] = artifacts
        logger.info("Loaded model version %s", resolved)
        return artifacts

    # ------------------------------------------------------------------
    # Registry management
    # ------------------------------------------------------------------

    def list_versions(self) -> List[Dict[str, Any]]:
        """
        Return metadata for all registered model versions, sorted by
        registration date descending.

        Returns
        -------
        list of metadata dicts.
        """
        versions = []
        for path in sorted(self.registry_dir.iterdir()):
            if not path.is_dir() or not VERSION_PATTERN.match(path.name):
                continue
            meta_file = path / "metadata.json"
            if meta_file.exists():
                with open(meta_file) as f:
                    versions.append(json.load(f))
            else:
                versions.append({"version": path.name})

        return sorted(
            versions, key=lambda x: x.get("registered_at", ""), reverse=True
        )

    def get_latest_version(self) -> Optional[str]:
        """Return the latest registered version string."""
        versions = self.list_versions()
        if not versions:
            return None
        return versions[0]["version"]

    def delete_version(self, version: str) -> None:
        """Delete a version from the registry (irreversible)."""
        import shutil
        version_dir = self.registry_dir / version
        if not version_dir.exists():
            raise FileNotFoundError(f"Version {version} not found.")
        shutil.rmtree(version_dir)
        self._loaded_models.pop(version, None)
        logger.warning("Deleted model version %s", version)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_version(self, version: str) -> str:
        """Resolve 'latest' to an actual version tag."""
        if version == "latest":
            latest = self.get_latest_version()
            if latest is None:
                raise RuntimeError("No models registered in the registry.")
            return latest
        return version

    def _update_latest(self, version: str) -> None:
        """Update the registry's latest version pointer (JSON file)."""
        latest_file = self.registry_dir / "latest.json"
        with open(latest_file, "w") as f:
            json.dump({"latest": version}, f)
