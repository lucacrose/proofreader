from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import requests

from .config import BASE_URL, VERSION_TAG, get_cache_dir, get_repo_assets_dir


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: Optional[str]) -> bool:
    if not path.exists():
        return False
    if not expected_sha256:
        return True
    return compute_sha256(path).lower() == expected_sha256.lower()


def atomic_download(
    url: str,
    dest_path: Path,
    expected_sha256: Optional[str] = None,
    timeout: int = 60,
) -> Path:
    """Stream download to a temp file, validate SHA-256 if provided, and atomically rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")

    hasher = hashlib.sha256()
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        hasher.update(chunk)

        if expected_sha256 and hasher.hexdigest().lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest_path.name}: expected {expected_sha256}, got {hasher.hexdigest()}"
            )
        tmp_path.replace(dest_path)
        return dest_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass
class ResolvedBundle:
    bundle_dir: Path
    model_version: str
    precision: str
    detector_path: Path
    embedder_path: Path
    ocr_rec_path: Path
    prototypes_path: Path
    fusion_config_path: Path
    ocr_vocab_path: Path
    item_database_path: Path
    detector_input_name: Optional[str] = None
    embedder_input_name: Optional[str] = None
    ocr_input_name: Optional[str] = None
    detector_input_layout: Optional[str] = None
    embedder_input_layout: Optional[str] = None
    ocr_input_layout: Optional[str] = None


class AssetManager:
    """Manages local and remote ONNX bundles with SHA-256 verified atomic caching."""

    def __init__(
        self,
        bundle_dir: Optional[Path] = None,
        version_tag: str = VERSION_TAG,
        base_url: str = BASE_URL,
    ):
        self.explicit_bundle_dir = bundle_dir
        self.version_tag = version_tag
        self.base_url = base_url

    def _resolve_root_dir(self) -> tuple[Path, bool]:
        if self.explicit_bundle_dir is not None:
            return Path(self.explicit_bundle_dir), True

        env_bundle = os.environ.get("PROOFREADER_BUNDLE_DIR")
        if env_bundle:
            return Path(env_bundle).expanduser(), True

        repo_release = get_repo_assets_dir() / "release_v2"
        if (repo_release / "manifest.json").exists():
            return repo_release, True

        cache_root = get_cache_dir() / self.version_tag
        cache_root.mkdir(parents=True, exist_ok=True)
        return cache_root, False

    def _ensure_manifest(self, root_dir: Path, is_local_override: bool) -> dict:
        manifest_path = root_dir / "manifest.json"
        if not manifest_path.exists():
            if is_local_override:
                raise FileNotFoundError(f"Local bundle manifest not found: {manifest_path}")
            url = f"{self.base_url}/releases/download/{self.version_tag}/manifest.json"
            atomic_download(url, manifest_path)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _resolve_asset(
        self,
        root_dir: Path,
        entry: dict,
        default_base_url: str,
        is_local_override: bool,
    ) -> Path:
        filename = entry["filename"]
        target = root_dir / filename
        expected_sha = entry.get("sha256")
        if verify_sha256(target, expected_sha):
            return target
        if is_local_override:
            if not target.exists():
                raise FileNotFoundError(f"Missing asset in local bundle: {target}")
            raise ValueError(f"SHA-256 verification failed for local asset: {target}")

        url = entry.get("url") or f"{default_base_url}/{filename}"
        return atomic_download(url, target, expected_sha256=expected_sha)

    def ensure_bundle(self, precision: str = "fp16") -> ResolvedBundle:
        root_dir, is_local = self._resolve_root_dir()
        manifest = self._ensure_manifest(root_dir, is_local)

        bundles = manifest.get("bundles", {})
        chosen_prec = precision
        if chosen_prec not in bundles:
            for fallback in ("fp16", "int8", "fp32"):
                if fallback in bundles:
                    chosen_prec = fallback
                    break
            else:
                raise KeyError(f"No valid ONNX bundle found in {root_dir / 'manifest.json'}")

        default_base = manifest.get(
            "base_url",
            f"{self.base_url}/releases/download/{self.version_tag}",
        )
        shared = manifest["shared"]
        bundle_files = bundles[chosen_prec]

        detector_path = self._resolve_asset(root_dir, bundle_files["detector"], default_base, is_local)
        embedder_path = self._resolve_asset(root_dir, bundle_files["embedder"], default_base, is_local)
        ocr_rec_path = self._resolve_asset(root_dir, bundle_files["ocr_rec"], default_base, is_local)

        prototypes_path = self._resolve_asset(root_dir, shared["prototypes.npz"], default_base, is_local)
        fusion_config_path = self._resolve_asset(root_dir, shared["fusion_config.json"], default_base, is_local)
        ocr_vocab_path = self._resolve_asset(root_dir, shared["ocr_vocab.txt"], default_base, is_local)
        item_db_path = self._resolve_asset(root_dir, shared["item_database.json"], default_base, is_local)

        return ResolvedBundle(
            bundle_dir=root_dir,
            model_version=str(manifest.get("version", self.version_tag)),
            precision=chosen_prec,
            detector_path=detector_path,
            embedder_path=embedder_path,
            ocr_rec_path=ocr_rec_path,
            prototypes_path=prototypes_path,
            fusion_config_path=fusion_config_path,
            ocr_vocab_path=ocr_vocab_path,
            item_database_path=item_db_path,
            detector_input_name=bundle_files["detector"].get("input_name"),
            embedder_input_name=bundle_files["embedder"].get("input_name"),
            ocr_input_name=bundle_files["ocr_rec"].get("input_name"),
            detector_input_layout=bundle_files["detector"].get("input_layout"),
            embedder_input_layout=bundle_files["embedder"].get("input_layout"),
            ocr_input_layout=bundle_files["ocr_rec"].get("input_layout"),
        )
