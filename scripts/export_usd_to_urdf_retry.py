#!/usr/bin/env python3
"""Export fixed-roller and standard Unitree G1 USD assets to URDF.

This script uses the Isaac Sim USD to URDF exporter extension. It does not edit
the input USD files; exports are first written to a temporary directory and only
copied into assets/urdf after basic URDF and mesh validation succeeds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
os.environ.setdefault("NVIDIA_VISIBLE_DEVICES", "all")
os.environ.setdefault("NVIDIA_DRIVER_CAPABILITIES", "all")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp/runtime-root")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = REPO_ROOT / "logs" / "comparison_100m" / "usd_to_urdf_export_retry.log"
DEFAULT_SUMMARY = REPO_ROOT / "logs" / "comparison_100m" / "usd_to_urdf_export_retry_summary.json"
FIXED_USD = REPO_ROOT / "assets" / "G1_spherical_feet" / "G1_spherical_feet.usd"
LOCAL_STANDARD_USD = REPO_ROOT / "assets" / "G1_spherical_feet" / "g1_minimal_source.usd"
URDF_ROOT = REPO_ROOT / "assets" / "urdf"
TMP_ROOT = Path("/tmp/g1_urdf_export_retry")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def fileno(self) -> int:
        return self.streams[0].fileno()

    def isatty(self) -> bool:
        return self.streams[0].isatty()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_urdf(urdf_path: Path, mesh_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "urdf_path": str(urdf_path),
        "mesh_dir": str(mesh_dir),
        "urdf_exists": urdf_path.is_file(),
        "mesh_dir_exists": mesh_dir.is_dir(),
        "xml_valid": False,
        "robot_name": None,
        "link_count": 0,
        "joint_count": 0,
        "mesh_reference_count": 0,
        "mesh_file_count": 0,
        "mesh_references_missing": [],
        "success": False,
    }
    if not urdf_path.is_file():
        result["failure_reason"] = "URDF file was not created."
        return result

    try:
        tree = ET.parse(urdf_path)
    except Exception as exc:
        result["failure_reason"] = f"URDF XML parse failed: {exc}"
        return result

    root = tree.getroot()
    result["xml_valid"] = True
    if root.tag != "robot":
        result["failure_reason"] = f"URDF root tag is {root.tag!r}, expected 'robot'."
        return result

    result["robot_name"] = root.attrib.get("name")
    links = root.findall("link")
    joints = root.findall("joint")
    result["link_count"] = len(links)
    result["joint_count"] = len(joints)

    mesh_refs = []
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename")
        if filename:
            mesh_refs.append(filename)
    result["mesh_reference_count"] = len(mesh_refs)

    mesh_files = [p for p in mesh_dir.rglob("*") if p.is_file()] if mesh_dir.is_dir() else []
    result["mesh_file_count"] = len(mesh_files)

    missing: list[str] = []
    for filename in mesh_refs:
        if filename.startswith("file://"):
            candidate = Path(filename.removeprefix("file://"))
        elif "://" in filename:
            continue
        else:
            candidate = (urdf_path.parent / filename).resolve()
        if not candidate.exists():
            missing.append(filename)
    result["mesh_references_missing"] = missing[:50]

    if len(links) == 0 or len(joints) == 0:
        result["failure_reason"] = "URDF did not contain both links and joints."
    elif mesh_refs and missing:
        result["failure_reason"] = "One or more URDF mesh references are missing on disk."
    elif mesh_refs and not mesh_files:
        result["failure_reason"] = "URDF references meshes but no mesh files were written."
    else:
        result["success"] = True
    return result


def stage_info(stage, UsdPhysics) -> dict[str, Any]:
    default_prim = stage.GetDefaultPrim()
    articulation_roots: list[str] = []
    rigid_bodies: list[str] = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(prim.GetPath().pathString)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_bodies.append(prim.GetPath().pathString)
    return {
        "default_prim": default_prim.GetPath().pathString if default_prim else None,
        "root_prims": [prim.GetPath().pathString for prim in stage.GetPseudoRoot().GetChildren()],
        "articulation_roots": articulation_roots,
        "rigid_body_count": len(rigid_bodies),
        "rigid_body_examples": rigid_bodies[:12],
    }


def export_one(
    *,
    label: str,
    input_usd: Path,
    final_dir: Path,
    final_urdf_name: str,
    Usd,
    UsdPhysics,
    UsdToUrdf,
    srl_logger,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": label,
        "input_usd": str(input_usd),
        "final_urdf_path": str(final_dir / final_urdf_name),
        "final_mesh_dir": str(final_dir / "meshes"),
        "started_at": utc_now(),
        "success": False,
        "attempts": [],
    }
    try:
        if not input_usd.is_file():
            raise FileNotFoundError(f"Input USD not found: {input_usd}")

        result["input_usd_sha256"] = sha256_file(input_usd)
        stage = Usd.Stage.Open(str(input_usd))
        if stage is None:
            raise RuntimeError(f"Usd.Stage.Open returned None for {input_usd}")
        info = stage_info(stage, UsdPhysics)
        result["stage_info"] = info

        root_candidates: list[str | None] = []

        def add_root_candidate(root_value: str | None) -> None:
            if root_value not in root_candidates:
                root_candidates.append(root_value)

        add_root_candidate(info["default_prim"])
        for articulation_root in info["articulation_roots"]:
            add_root_candidate(articulation_root)
            add_root_candidate(Path(articulation_root).name)
        add_root_candidate(None)

        joint_names = [prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
        result["joint_name_count"] = len(joint_names)
        result["joint_name_examples"] = joint_names[:12]

        attempt_configs: list[tuple[str | None, str, list[str] | None]] = []
        for root in root_candidates:
            attempt_configs.append((root, "default_body_order", None))
        if joint_names:
            for root in root_candidates:
                attempt_configs.append((root, "all_joints_parent_link_is_body_1", joint_names))

        tmp_urdf: Path | None = None
        tmp_mesh_dir: Path | None = None
        tmp_validation: dict[str, Any] | None = None

        print(f"[{label}] input USD: {input_usd}")
        print(f"[{label}] root candidates: {root_candidates}")
        print(f"[{label}] joint count: {len(joint_names)}")

        for attempt_index, (root, body_order_label, parent_link_is_body_1) in enumerate(attempt_configs):
            safe_root = "stage_default" if root is None else root.strip("/").replace("/", "__")
            tmp_dir = TMP_ROOT / label / f"{attempt_index:02d}_{safe_root}_{body_order_label}"
            tmp_urdf = tmp_dir / final_urdf_name
            tmp_mesh_dir = tmp_dir / "meshes"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            attempt: dict[str, Any] = {
                "root": root,
                "body_order_option": body_order_label,
                "parent_link_is_body_1_count": len(parent_link_is_body_1 or []),
                "temporary_urdf_path": str(tmp_urdf),
                "temporary_mesh_dir": str(tmp_mesh_dir),
                "success": False,
            }
            result["attempts"].append(attempt)

            print(f"[{label}] attempt {attempt_index}: root={root}, body_order={body_order_label}, output={tmp_urdf}")
            try:
                converter = UsdToUrdf(
                    stage,
                    root=root,
                    node_names_to_remove=None,
                    edge_names_to_remove=None,
                    parent_link_is_body_1=parent_link_is_body_1,
                    log_level=srl_logger.level_from_name("INFO"),
                )
                converter.save_to_file(
                    urdf_output_path=tmp_urdf,
                    mesh_dir=tmp_mesh_dir,
                    mesh_path_prefix="",
                    use_uri_file_prefix=False,
                    visualize_collision_meshes=False,
                    kinematics_only=False,
                )
                tmp_validation = validate_urdf(tmp_urdf, tmp_mesh_dir)
                attempt["validation"] = tmp_validation
                attempt["success"] = bool(tmp_validation["success"])
                if tmp_validation["success"]:
                    result["selected_root"] = root
                    result["selected_body_order_option"] = body_order_label
                    break
                attempt["failure_reason"] = tmp_validation.get("failure_reason", "Temporary URDF validation failed.")
            except Exception as attempt_exc:
                attempt["failure_reason"] = str(attempt_exc)
                attempt["traceback"] = traceback.format_exc()
                print(f"[{label}] attempt {attempt_index} failed: {attempt_exc}")

        result["temporary_validation"] = tmp_validation
        if tmp_validation is None or not tmp_validation["success"] or tmp_urdf is None or tmp_mesh_dir is None:
            reasons = [a.get("failure_reason", "unknown failure") for a in result["attempts"]]
            raise RuntimeError("All root candidates failed validation: " + " | ".join(reasons))

        final_dir.mkdir(parents=True, exist_ok=True)
        final_mesh_dir = final_dir / "meshes"
        final_mesh_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_urdf, final_dir / final_urdf_name)
        shutil.copytree(tmp_mesh_dir, final_mesh_dir, dirs_exist_ok=True)

        final_validation = validate_urdf(final_dir / final_urdf_name, final_mesh_dir)
        result["final_validation"] = final_validation
        if not final_validation["success"]:
            raise RuntimeError(final_validation.get("failure_reason", "Final URDF validation failed."))

        result["success"] = True
        result["completed_at"] = utc_now()
        print(f"[{label}] export succeeded: {final_dir / final_urdf_name}")
    except Exception as exc:
        result["completed_at"] = utc_now()
        result["success"] = False
        result["failure_reason"] = str(exc)
        result["traceback"] = traceback.format_exc()
        print(f"[{label}] export failed: {exc}")
        print(result["traceback"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Retry USD to URDF export for G1 assets.")
    parser.add_argument("--log-file", default=str(DEFAULT_LOG))
    parser.add_argument("--summary-json", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--headless", action="store_true", default=True)
    args, _ = parser.parse_known_args()

    log_path = Path(args.log_file)
    summary_path = Path(args.summary_json)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    os.makedirs(os.environ["XDG_RUNTIME_DIR"], exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log_fh:
        sys.stdout = Tee(sys.__stdout__, log_fh)
        sys.stderr = Tee(sys.__stderr__, log_fh)

        print("USD to URDF export retry")
        print(f"started_at={utc_now()}")
        print(f"repo_root={REPO_ROOT}")
        print(f"OMNI_KIT_ACCEPT_EULA={os.environ.get('OMNI_KIT_ACCEPT_EULA')}")
        print(f"OMNI_KIT_ALLOW_ROOT={os.environ.get('OMNI_KIT_ALLOW_ROOT')}")
        print(f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES')}")
        print(f"NVIDIA_DRIVER_CAPABILITIES={os.environ.get('NVIDIA_DRIVER_CAPABILITIES')}")

        from isaaclab.app import AppLauncher

        app_launcher = AppLauncher(headless=True)
        simulation_app = app_launcher.app

        summary: dict[str, Any] = {
            "started_at": utc_now(),
            "extension": "isaacsim.asset.exporter.urdf",
            "extension_enabled": False,
            "inputs": {
                "fixed_roller_requested": str(FIXED_USD),
                "standard_local_source": str(LOCAL_STANDARD_USD),
            },
            "exports": {},
            "usd_edited": False,
            "training_run": False,
            "inference_run": False,
            "video_generated": False,
            "fallback_used": False,
            "item_task_created": False,
        }

        try:
            from isaacsim.core.utils.extensions import enable_extension

            enable_extension("isaacsim.asset.exporter.urdf")
            for _ in range(20):
                simulation_app.update()
            summary["extension_enabled"] = True
            print("Enabled extension: isaacsim.asset.exporter.urdf")

            from pxr import Usd, UsdPhysics
            import nvidia.srl.tools.logger as srl_logger
            from nvidia.srl.from_usd.to_urdf import UsdToUrdf

            try:
                from isaaclab_assets import G1_MINIMAL_CFG
                from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, NUCLEUS_ASSET_ROOT_DIR

                summary["inputs"]["standard_isaaclab_g1_minimal_cfg_usd_path"] = G1_MINIMAL_CFG.spawn.usd_path
                summary["inputs"]["nucleus_asset_root_dir"] = NUCLEUS_ASSET_ROOT_DIR
                summary["inputs"]["isaaclab_nucleus_dir"] = ISAACLAB_NUCLEUS_DIR
            except Exception as exc:
                summary["inputs"]["standard_cfg_detection_error"] = str(exc)

            standard_input = LOCAL_STANDARD_USD
            summary["inputs"]["standard_resolved_input_usd"] = str(standard_input)
            summary["inputs"]["standard_resolution_note"] = (
                "Used the local g1_minimal_source.usd copy that is packaged beside the fixed-roller USD. "
                "IsaacLab G1_MINIMAL_CFG path is recorded above when importable."
            )

            summary["exports"]["fixed_roller_g1"] = export_one(
                label="fixed_roller_g1",
                input_usd=FIXED_USD,
                final_dir=URDF_ROOT / "fixed_roller_g1",
                final_urdf_name="fixed_roller_g1.urdf",
                Usd=Usd,
                UsdPhysics=UsdPhysics,
                UsdToUrdf=UsdToUrdf,
                srl_logger=srl_logger,
            )
            summary["exports"]["standard_g1"] = export_one(
                label="standard_g1",
                input_usd=standard_input,
                final_dir=URDF_ROOT / "standard_g1",
                final_urdf_name="standard_g1.urdf",
                Usd=Usd,
                UsdPhysics=UsdPhysics,
                UsdToUrdf=UsdToUrdf,
                srl_logger=srl_logger,
            )
        finally:
            summary["completed_at"] = utc_now()
            summary["all_success"] = all(item.get("success") for item in summary["exports"].values())
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"summary_json={summary_path}")
            simulation_app.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
