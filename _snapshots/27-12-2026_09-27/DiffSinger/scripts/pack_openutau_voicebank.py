#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 09/12/2026 CE (09/12/2569 BE)
# 2. File     : pack_openutau_voicebank.py
# 3. Version  : 1.0
# 4. Credits  : Made And Checked By DELTA SYNTH & Gemini AI
#               Original by Patiphat Wongyai (Delta) & DiffSinger Project
# 5. Location : E:\Thai_RVC_WebUI_v.1.1\DiffSinger\scripts\pack_openutau_voicebank.py
# 6. Changes  :
#    - [v1.0] Initial release: End-to-End Ready-to-Use OpenUtau DiffSinger Voicebank Packager.
#    - [v1.0] Integrates existing export_onnx.py / scripts/export.py / drop_spk.py without modifying runtime/.
#    - [v1.0] Enforces Anti-Empty-ONNX Quality Gate (halts zip packaging if valid .onnx count == 0).
#    - [v1.0] Auto-generates OpenUtau standard files (character.txt, character.yaml, dsconfig.yaml, dsdict.txt).
#    - [v1.0] Supports both Drag-and-Drop (checkpoints or pre-exported ONNX folder) and Auto-Discovery mode.
#    - [v1.0] Writes persistent diagnostic logs to logs/ directory (never deletes log files).
# ==============================================================================

from __future__ import annotations

import argparse
import datetime
import gc
import logging
import os
import re
import shutil
import subprocess
import sys
import traceback
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import yaml
except ImportError:
    yaml = None  # Fallback to manual YAML serialization if PyYAML is unavailable


# ==============================================================================
# Constants & OpenUtau DiffSinger Templates
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DICTIONARIES = (
    "dsdict.txt",
    "dsdict-th.txt",
    "thai_dict.txt",
    "arpasing_dict.txt",
    "japanese_dict.txt",
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
ONNX_EXTENSIONS = {".onnx"}
EMB_EXTENSIONS = {".emb"}
CKPT_EXTENSIONS = {".ckpt", ".pth"}

# Strict Engine Separation: Never mix UTAU VCCV dictionaries into DiffSinger voicebanks
FORBIDDEN_UTAU_DICTS = {"th_vccv_dict.txt", "thai_vccv_dict.txt", "oto.ini"}

DEFAULT_CHARACTER_TXT = """name={singer_name}
author={author}
image={avatar_file}
web={web}
"""

DEFAULT_CHARACTER_YAML = """name: {singer_name}
image: {avatar_file}
author: {author}
voice: {singer_name}
web: {web}
default_phonemizer: {phonemizer}
portrait: {portrait_file}
portrait_opacity: 0.67
text_file: character.txt
"""


# ==============================================================================
# Data Structures (Separation of Concerns: Pure Logic Layer)
# ==============================================================================
@dataclass
class PackageConfig:
    singer_name: str
    author: str = "DELTA SYNTH"
    web: str = "https://deltavocaloid09378.github.io/DELTA-SYNTH-WEB-V/index.html"
    phonemizer: str = "OpenUtau.Core.DiffSinger.DiffSingerPhonemizer"
    sample_rate: int = 44100
    hop_size: int = 512
    win_size: int = 2048
    fft_size: int = 2048
    num_mel_bins: int = 128
    use_cpu: bool = True
    allow_ckpt_fallback: bool = False
    create_zip: bool = True
    freeze_spk: Optional[str] = None
    export_spk: List[str] = field(default_factory=list)


@dataclass
class PackageResult:
    success: bool
    singer_name: str
    voicebank_dir: Optional[Path] = None
    zip_path: Optional[Path] = None
    onnx_files: List[Path] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    log_file: Optional[Path] = None


# ==============================================================================
# Utility Functions
# ==============================================================================
def sanitize_name(name: str) -> str:
    """Clean singer name to be safe for Windows/Linux filesystems."""
    cleaned = re.sub(r'[\\/*?:"<>|]', "", name or "").strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned if cleaned else "DELTA_SYNTH_Singer"


def find_project_roots(explicit_root: Optional[str] = None) -> Tuple[Path, Path]:
    """
    Resolve (diffsinger_root, project_root) automatically.
    Works whether script is placed in DiffSinger/scripts/, DiffSinger/, or project root.
    """
    candidates: List[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root).expanduser().resolve())

    candidates.extend([
        SCRIPT_DIR,
        SCRIPT_DIR.parent,
        SCRIPT_DIR.parent.parent,
        Path.cwd().resolve(),
        Path.cwd().resolve() / "DiffSinger",
    ])

    for cand in candidates:
        if (cand / "scripts" / "export.py").is_file() or (cand / "export_onnx.py").is_file():
            ds_root = cand
            proj_root = cand.parent if cand.name.lower() == "diffsinger" else cand
            return ds_root, proj_root

    # Fallback to script parent
    ds_root = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "scripts" else SCRIPT_DIR
    proj_root = ds_root.parent if ds_root.name.lower() == "diffsinger" else ds_root
    return ds_root, proj_root


def resolve_python_executable(project_root: Path) -> str:
    """Prioritize embedded runtime\\python.exe without modifying anything in runtime/."""
    bundled = project_root / "runtime" / "python.exe"
    if bundled.is_file():
        return str(bundled.resolve())
    return sys.executable or "python"


def setup_logger(log_dir: Path) -> Tuple[logging.Logger, Path]:
    """Create persistent logger in logs/ directory (logs are never deleted)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"voicebank_packager_{ts}.log"

    logger = logging.getLogger(f"DELTA_SYNTH_VB_Packager_{ts}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger, log_path


def clear_memory_safe() -> None:
    """Release RAM and GPU VRAM safely."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def validate_onnx_file(onnx_path: Path, logger: logging.Logger) -> Tuple[bool, str]:
    """Verify ONNX file is non-empty and passes onnx.checker if available."""
    if not onnx_path.is_file():
        return False, "File does not exist"
    size_bytes = onnx_path.stat().st_size
    if size_bytes <= 0:
        return False, "Empty file (0 bytes)"

    try:
        import onnx
        onnx.checker.check_model(str(onnx_path))
        return True, f"VALID ONNX ({size_bytes / (1024 * 1024):.2f} MB)"
    except ImportError:
        return True, f"OK - size verified ({size_bytes / (1024 * 1024):.2f} MB, onnx.checker not installed)"
    except Exception as exc:
        logger.warning("ONNX checker warning for %s: %s", onnx_path.name, exc)
        return False, f"INVALID ONNX: {exc}"


# ==============================================================================
# Core Packaging Engine (Business Logic Layer)
# ==============================================================================
class OpenUtauVoicebankPackager:
    def __init__(
        self,
        ds_root: Path,
        project_root: Path,
        output_root: Path,
        config: PackageConfig,
        logger: logging.Logger,
    ) -> None:
        self.ds_root = ds_root
        self.project_root = project_root
        self.output_root = output_root
        self.config = config
        self.logger = logger
        self.python_exe = resolve_python_executable(project_root)

    def _run_onnx_export(self, input_paths: List[Path], stage_onnx_dir: Path) -> Tuple[bool, str]:
        """
        Invoke existing export_onnx.py or scripts/export.py to convert .ckpt -> .onnx.
        Preserves existing proven export pipeline instead of rewriting exporter internals.
        """
        export_wrapper = self.ds_root / "export_onnx.py"
        if not export_wrapper.is_file():
            export_wrapper = self.ds_root / "scripts" / "export_onnx.py"

        if not export_wrapper.is_file():
            return False, f"export_onnx.py not found in {self.ds_root}"

        stage_onnx_dir.mkdir(parents=True, exist_ok=True)
        cmd: List[str] = [
            self.python_exe,
            "-u",
            str(export_wrapper),
            "--root",
            str(self.ds_root),
            "--out",
            str(stage_onnx_dir),
        ]

        if self.config.use_cpu:
            cmd.append("--cpu")
        if self.config.freeze_spk:
            cmd.extend(["--freeze-spk", self.config.freeze_spk])
        for spk in self.config.export_spk:
            cmd.extend(["--export-spk", spk])

        # Try to match input directories against checkpoints/ for explicit --acoustic-exp / --variance-exp
        ckpt_root = self.ds_root / "checkpoints"
        for p in input_paths:
            target_dir = p if p.is_dir() else p.parent
            try:
                rel = target_dir.resolve().relative_to(ckpt_root.resolve()).as_posix()
                lower_rel = rel.lower()
                if "variance" in lower_rel:
                    cmd.extend(["--variance-exp", rel])
                elif "acoustic" in lower_rel or any(target_dir.glob("*.ckpt")):
                    cmd.extend(["--acoustic-exp", rel])
            except ValueError:
                continue

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(self.ds_root)

        self.logger.info("Running ONNX Exporter: %s", " ".join(cmd))
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.ds_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.rstrip("\r\n")
            if clean:
                self.logger.info("[EXPORT] %s", clean)

        rc = proc.wait()
        if rc != 0:
            return False, f"ONNX export failed with exit code {rc}"
        return True, "ONNX export succeeded"

    def _collect_source_files(self, input_paths: List[Path]) -> Dict[str, List[Path]]:
        """Categorize files from user-provided paths."""
        buckets: Dict[str, List[Path]] = {
            "onnx": [],
            "emb": [],
            "ckpt": [],
            "dsconfig": [],
            "dict": [],
            "image": [],
            "character": [],
        }

        all_files: List[Path] = []
        for raw_p in input_paths:
            p = raw_p.expanduser().resolve()
            if not p.exists():
                self.logger.warning("Input path does not exist: %s", p)
                continue
            if p.is_file():
                all_files.append(p)
            elif p.is_dir():
                for item in sorted(p.rglob("*")):
                    if item.is_file():
                        all_files.append(item)

        for f in all_files:
            name_low = f.name.lower()
            ext_low = f.suffix.lower()

            if name_low in FORBIDDEN_UTAU_DICTS:
                self.logger.warning("Skipped UTAU-only file (Strict Engine Separation): %s", f.name)
                continue

            if ext_low in ONNX_EXTENSIONS:
                buckets["onnx"].append(f)
            elif ext_low in EMB_EXTENSIONS:
                buckets["emb"].append(f)
            elif ext_low in CKPT_EXTENSIONS:
                buckets["ckpt"].append(f)
            elif name_low in ("dsconfig.yaml", "dsconfig.yml"):
                buckets["dsconfig"].append(f)
            elif ext_low == ".txt" and ("dict" in name_low or "phoneme" in name_low):
                buckets["dict"].append(f)
            elif ext_low in IMAGE_EXTENSIONS:
                buckets["image"].append(f)
            elif name_low in ("character.txt", "character.yaml"):
                buckets["character"].append(f)

        return buckets

    def _find_vocoder_onnx(self) -> Optional[Path]:
        """Search for an existing NSF-HiFiGAN ONNX vocoder in standard project locations."""
        search_dirs = [
            self.ds_root / "artifacts" / "nsf_hifigan",
            self.ds_root / "checkpoints" / "nsf_hifigan",
            self.ds_root / "pretrained" / "nsf_hifigan",
            self.project_root / "assets" / "nsf_hifigan",
        ]
        for sdir in search_dirs:
            if sdir.is_dir():
                for cand in sorted(sdir.rglob("*.onnx")):
                    if cand.stat().st_size > 0:
                        return cand
        return None

    def _build_dsconfig(
        self,
        existing_dsconfigs: List[Path],
        copied_onnx_names: List[str],
        copied_emb_names: List[str],
        dict_filename: str,
        vocoder_name: str,
    ) -> Dict[str, object]:
        """Build or update dsconfig.yaml so every referenced model file actually exists."""
        data: Dict[str, object] = {}
        if existing_dsconfigs and yaml is not None:
            try:
                loaded = yaml.safe_load(existing_dsconfigs[0].read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data.update(loaded)
            except Exception as exc:
                self.logger.warning("Could not parse existing dsconfig.yaml (%s); generating clean config.", exc)

        acoustic_onnx = next(
            (n for n in copied_onnx_names if "acoustic" in n.lower() or ("hifigan" not in n.lower() and "vocoder" not in n.lower() and "variance" not in n.lower() and "dur" not in n.lower() and "pitch" not in n.lower())),
            copied_onnx_names[0] if copied_onnx_names else "acoustic.onnx",
        )
        variance_onnx = next(
            (n for n in copied_onnx_names if any(k in n.lower() for k in ("variance", "pitch", "dur"))),
            None,
        )

        data.setdefault("sample_rate", self.config.sample_rate)
        data.setdefault("hop_size", self.config.hop_size)
        data.setdefault("win_size", self.config.win_size)
        data.setdefault("fft_size", self.config.fft_size)
        data.setdefault("num_mel_bins", self.config.num_mel_bins)
        data["phonemes"] = dict_filename
        data["acoustic"] = acoustic_onnx
        data["vocoder"] = vocoder_name
        if variance_onnx:
            data["variance"] = variance_onnx
        if copied_emb_names:
            data["use_spk_id"] = True
            data["speakers"] = copied_emb_names if len(copied_emb_names) > 1 else copied_emb_names[0]
        else:
            data.setdefault("use_spk_id", False)

        return data

    def _write_yaml(self, path: Path, data: Dict[str, object]) -> None:
        if yaml is not None:
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
        else:
            lines = []
            for k, v in data.items():
                if isinstance(v, bool):
                    lines.append(f"{k}: {'true' if v else 'false'}")
                elif isinstance(v, list):
                    lines.append(f"{k}:")
                    for item in v:
                        lines.append(f"  - {item}")
                else:
                    lines.append(f"{k}: {v}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _sync_dictionaries(self, source_dicts: List[Path], vb_dir: Path) -> str:
        """
        Copy dictionaries into the voicebank.
        Ensures a primary dictionary file (dsdict.txt or dictionary.txt) exists for OpenUtau.
        """
        primary_dict = "dsdict.txt"
        copied_any = False

        # 1. Copy user-supplied dictionaries first
        for d in source_dicts:
            dst = vb_dir / d.name
            shutil.copy2(d, dst)
            self.logger.info("[DICT] Included dictionary: %s", d.name)
            if not copied_any:
                primary_dict = d.name
                copied_any = True

        # 2. Copy 3-language DiffSinger dictionaries from DiffSinger/dictionaries/ if present
        proj_dict_dir = self.ds_root / "dictionaries"
        if proj_dict_dir.is_dir():
            sub_dict_dir = vb_dir / "dictionaries"
            for fname in DEFAULT_DICTIONARIES:
                src = proj_dict_dir / fname
                if src.is_file():
                    sub_dict_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, sub_dict_dir / fname)
                    if not copied_any and fname in ("dsdict.txt", "dsdict-th.txt", "thai_dict.txt"):
                        shutil.copy2(src, vb_dir / "dsdict.txt")
                        primary_dict = "dsdict.txt"
                        copied_any = True
                    self.logger.info("[DICT] Synced project dictionary: %s", fname)

        # 3. Guarantee primary dictionary file exists so OpenUtau never crashes on missing phonemes file
        if not (vb_dir / primary_dict).is_file():
            (vb_dir / primary_dict).write_text(
                "# DiffSinger Phoneme Dictionary (Auto-generated placeholder)\n"
                "AP\tAP\n"
                "SP\tSP\n",
                encoding="utf-8",
            )
            self.logger.warning("No dictionary found; created minimal placeholder %s", primary_dict)

        return primary_dict

    def _create_zip_package(self, vb_dir: Path, zip_path: Path) -> Path:
        """Create an OpenUtau-ready .zip archive containing the singer folder at archive root."""
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        root_folder_name = vb_dir.name
        file_count = 0
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(vb_dir.rglob("*")):
                if item.is_file():
                    arcname = Path(root_folder_name) / item.relative_to(vb_dir)
                    zf.write(item, arcname=arcname.as_posix())
                    file_count += 1
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        self.logger.info("[ZIP] Created ready-to-install voicebank archive: %s (%d files, %.2f MB)", zip_path, file_count, size_mb)
        return zip_path

    def package(self, input_paths: List[Path], auto_export: bool = True) -> PackageResult:
        """Execute full Ready-to-Use OpenUtau Voicebank Packaging workflow."""
        singer_clean = sanitize_name(self.config.singer_name)
        vb_dir = self.output_root / f"{singer_clean}_DiffSinger"
        result = PackageResult(success=False, singer_name=singer_clean, voicebank_dir=vb_dir)

        self.logger.info("=" * 68)
        self.logger.info("DELTA SYNTH — Ready-to-Use OpenUtau DiffSinger Voicebank Packager v1.0")
        self.logger.info("Singer Name   : %s", singer_clean)
        self.logger.info("DiffSingerDir : %s", self.ds_root)
        self.logger.info("Target Folder : %s", vb_dir)
        self.logger.info("=" * 68)

        buckets = self._collect_source_files(input_paths)

        # Step 1: If no ONNX found, run ONNX Exporter automatically when .ckpt or auto_export is enabled
        if not buckets["onnx"] and auto_export:
            self.logger.info("[STEP 1/5] No .onnx files found in input. Triggering ONNX export...")
            stage_dir = self.output_root / "_onnx_staging" / singer_clean
            ok, msg = self._run_onnx_export(input_paths, stage_dir)
            if not ok:
                result.errors.append(msg)
                self.logger.error("[HALT] %s", msg)
                if not self.config.allow_ckpt_fallback:
                    return result
            else:
                # Re-collect from staging directory
                staged_buckets = self._collect_source_files([stage_dir])
                for key, vals in staged_buckets.items():
                    buckets[key].extend(vals)
        else:
            self.logger.info("[STEP 1/5] Detected %d pre-exported .onnx file(s).", len(buckets["onnx"]))

        # Step 2: Anti-Empty-ONNX Quality Gate (Prevents broken onnx=0 archives)
        self.logger.info("[STEP 2/5] Verifying ONNX model integrity (Anti-Empty-ONNX Gate)...")
        valid_onnx: List[Path] = []
        for onnx_f in buckets["onnx"]:
            is_valid, status_msg = validate_onnx_file(onnx_f, self.logger)
            self.logger.info("  - %s -> %s", onnx_f.name, status_msg)
            if is_valid:
                valid_onnx.append(onnx_f)
            else:
                result.warnings.append(f"{onnx_f.name}: {status_msg}")

        if not valid_onnx and not self.config.allow_ckpt_fallback:
            err_msg = (
                "QUALITY GATE FAILED: 0 valid .onnx files found. "
                "Halted packaging to prevent creating a broken OpenUtau voicebank (.zip with onnx=0). "
                "Please verify your checkpoint export log or pass pre-exported .onnx files."
            )
            result.errors.append(err_msg)
            self.logger.error(err_msg)
            return result

        # Step 3: Assemble Voicebank Directory
        self.logger.info("[STEP 3/5] Assembling OpenUtau voicebank folder: %s", vb_dir)
        vb_dir.mkdir(parents=True, exist_ok=True)

        copied_onnx_names: List[str] = []
        for onnx_f in valid_onnx:
            dst = vb_dir / onnx_f.name
            shutil.copy2(onnx_f, dst)
            copied_onnx_names.append(dst.name)
            result.onnx_files.append(dst)

        # Include Vocoder ONNX if not already present
        vocoder_name = "nsf_hifigan.onnx"
        existing_vocoder = next((n for n in copied_onnx_names if "hifigan" in n.lower() or "vocoder" in n.lower()), None)
        if existing_vocoder:
            vocoder_name = existing_vocoder
        else:
            found_voc = self._find_vocoder_onnx()
            if found_voc:
                dst_voc = vb_dir / found_voc.name
                shutil.copy2(found_voc, dst_voc)
                vocoder_name = dst_voc.name
                copied_onnx_names.append(dst_voc.name)
                result.onnx_files.append(dst_voc)
                self.logger.info("[VOCODER] Bundled vocoder: %s", dst_voc.name)
            else:
                warn_voc = "NSF-HiFiGAN vocoder (.onnx) not found locally; OpenUtau will use its built-in vocoder or require manual placement."
                result.warnings.append(warn_voc)
                self.logger.warning(warn_voc)

        # Copy speaker embeddings (.emb)
        copied_emb_names: List[str] = []
        for emb_f in buckets["emb"]:
            dst = vb_dir / emb_f.name
            shutil.copy2(emb_f, dst)
            copied_emb_names.append(dst.name)
            self.logger.info("[EMB] Bundled speaker embedding: %s", dst.name)

        # Optional .ckpt fallback if explicitly requested
        if self.config.allow_ckpt_fallback and not valid_onnx and buckets["ckpt"]:
            for ckpt_f in buckets["ckpt"]:
                shutil.copy2(ckpt_f, vb_dir / ckpt_f.name)
                self.logger.warning("[FALLBACK] Copied raw checkpoint: %s", ckpt_f.name)

        # Copy images (icon & portrait)
        avatar_file = "icon.png"
        portrait_file = "portrait.png"
        if buckets["image"]:
            first_img = buckets["image"][0]
            shutil.copy2(first_img, vb_dir / first_img.name)
            avatar_file = first_img.name
            portrait_file = first_img.name
            for extra_img in buckets["image"][1:]:
                shutil.copy2(extra_img, vb_dir / extra_img.name)
                if "portrait" in extra_img.stem.lower() or "full" in extra_img.stem.lower():
                    portrait_file = extra_img.name
                if "icon" in extra_img.stem.lower() or "avatar" in extra_img.stem.lower():
                    avatar_file = extra_img.name

        # Step 4: Generate OpenUtau Standard Metadata & Dictionaries
        self.logger.info("[STEP 4/5] Generating dsconfig.yaml, character.yaml, character.txt, and dictionaries...")
        primary_dict = self._sync_dictionaries(buckets["dict"], vb_dir)

        dsconfig_data = self._build_dsconfig(
            existing_dsconfigs=buckets["dsconfig"],
            copied_onnx_names=copied_onnx_names,
            copied_emb_names=copied_emb_names,
            dict_filename=primary_dict,
            vocoder_name=vocoder_name,
        )
        self._write_yaml(vb_dir / "dsconfig.yaml", dsconfig_data)

        # Preserve user character.txt / character.yaml if provided, otherwise generate clean defaults
        char_txt_src = next((c for c in buckets["character"] if c.name.lower() == "character.txt"), None)
        if char_txt_src:
            shutil.copy2(char_txt_src, vb_dir / "character.txt")
        else:
            (vb_dir / "character.txt").write_text(
                DEFAULT_CHARACTER_TXT.format(
                    singer_name=singer_clean,
                    author=self.config.author,
                    avatar_file=avatar_file,
                    web=self.config.web,
                ),
                encoding="utf-8",
            )

        char_yaml_src = next((c for c in buckets["character"] if c.name.lower() == "character.yaml"), None)
        if char_yaml_src:
            shutil.copy2(char_yaml_src, vb_dir / "character.yaml")
        else:
            (vb_dir / "character.yaml").write_text(
                DEFAULT_CHARACTER_YAML.format(
                    singer_name=singer_clean,
                    author=self.config.author,
                    avatar_file=avatar_file,
                    portrait_file=portrait_file,
                    web=self.config.web,
                    phonemizer=self.config.phonemizer,
                ),
                encoding="utf-8",
            )

        # Step 5: Final Verification & ZIP Packaging
        self.logger.info("[STEP 5/5] Finalizing and verifying OpenUtau Voicebank package...")
        required_files = ["character.txt", "character.yaml", "dsconfig.yaml", primary_dict]
        missing_req = [rf for rf in required_files if not (vb_dir / rf).is_file()]
        if missing_req:
            err = f"Missing required OpenUtau files after build: {', '.join(missing_req)}"
            result.errors.append(err)
            self.logger.error(err)
            return result

        if self.config.create_zip:
            zip_target = self.output_root / f"{singer_clean}_DiffSinger.zip"
            result.zip_path = self._create_zip_package(vb_dir, zip_target)

        result.success = True
        self.logger.info("=" * 68)
        self.logger.info("[SUCCESS] OpenUtau Voicebank Ready!")
        self.logger.info("  - Folder     : %s", vb_dir)
        if result.zip_path:
            self.logger.info("  - ZIP File   : %s (Drag & Drop directly into OpenUtau)", result.zip_path)
        self.logger.info("  - ONNX Count : %d file(s)", len(result.onnx_files))
        self.logger.info("=" * 68)
        return result


# ==============================================================================
# CLI Entry Point
# ==============================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DELTA SYNTH — Ready-to-Use OpenUtau DiffSinger Voicebank Packager v1.0",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Input file(s) or folder(s): pre-exported .onnx folder, .ckpt files, images, or dictionaries.",
    )
    parser.add_argument("--name", type=str, default=None, help="Singer name (auto-detected if omitted).")
    parser.add_argument("--author", type=str, default="DELTA SYNTH", help="Author metadata for character.yaml.")
    parser.add_argument("--root", type=str, default=None, help="DiffSinger root directory (auto-detected).")
    parser.add_argument("--out", type=str, default=None, help="Output base directory (default: <Project>/Packed_Voicebanks).")
    parser.add_argument("--no-export", action="store_true", help="Do not trigger ONNX export automatically; pack existing files only.")
    parser.add_argument("--no-zip", action="store_true", help="Create voicebank folder only without .zip archive.")
    parser.add_argument("--gpu", action="store_true", help="Allow GPU export instead of safe CPU FP32 mode.")
    parser.add_argument("--freeze-spk", type=str, default=None, help="(Multi-speaker) Freeze one speaker into ONNX.")
    parser.add_argument("--export-spk", action="append", default=[], help="(Multi-speaker) Export speaker keys.")
    parser.add_argument(
        "--allow-ckpt-fallback",
        action="store_true",
        help="Allow packaging raw .ckpt files if ONNX export is unavailable (NOT recommended for OpenUtau).",
    )
    return parser


def infer_singer_name(explicit_name: Optional[str], input_paths: List[Path]) -> str:
    if explicit_name and explicit_name.strip():
        return sanitize_name(explicit_name)
    for p in input_paths:
        resolved = p.expanduser().resolve()
        if resolved.is_dir():
            cand = resolved.name
            if cand.lower() not in ("acoustic", "variance", "onnx_export", "artifacts", "checkpoints"):
                return sanitize_name(cand)
            if resolved.parent.name:
                return sanitize_name(resolved.parent.name)
        elif resolved.is_file():
            stem = resolved.stem
            if not stem.lower().startswith("model_ckpt_steps"):
                return sanitize_name(stem)
    return "DELTA_SYNTH_Singer"


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    ds_root, project_root = find_project_roots(args.root)
    log_dir = project_root / "logs"
    logger, log_path = setup_logger(log_dir)

    try:
        input_paths = [Path(p.strip('"\'')) for p in args.inputs] if args.inputs else []
        output_root = Path(args.out).expanduser().resolve() if args.out else (project_root / "Packed_Voicebanks")
        singer_name = infer_singer_name(args.name, input_paths)

        config = PackageConfig(
            singer_name=singer_name,
            author=args.author,
            use_cpu=not args.gpu,
            allow_ckpt_fallback=args.allow_ckpt_fallback,
            create_zip=not args.no_zip,
            freeze_spk=args.freeze_spk,
            export_spk=args.export_spk or [],
        )

        packager = OpenUtauVoicebankPackager(
            ds_root=ds_root,
            project_root=project_root,
            output_root=output_root,
            config=config,
            logger=logger,
        )
        res = packager.package(input_paths=input_paths, auto_export=not args.no_export)
        res.log_file = log_path
        logger.info("Log saved permanently at: %s", log_path)
        return 0 if res.success else 1
    except Exception as exc:
        logger.error("Unhandled error in voicebank packager: %s", exc)
        logger.error(traceback.format_exc())
        return 1
    finally:
        clear_memory_safe()


if __name__ == "__main__":
    sys.exit(main())
