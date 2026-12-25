"""Running Blender for the tests and comparing the results with the references (used by conftest.py)"""

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ADDON_DIR = os.path.dirname(TESTS_DIR)
ADDON_SRC = os.path.join(ADDON_DIR, "src")
OUT_DIR = os.path.join(TESTS_DIR, "out")
USER_DIR = os.path.join(OUT_DIR, "blender_user")
RESULTS_DIR = os.path.join(OUT_DIR, "results")
SCENES = ["single_object", "sequence", "multi_object", "updates"]
# Time limit for every run of Blender in seconds (a scene takes up to about a minute with the software renderer of the CI)
TIMEOUT = 600
DEFAULT_BLENDER = {
    "darwin": "/Applications/Blender.app/Contents/MacOS/Blender",
    "win32": r"C:\Program Files\Blender Foundation\Blender\blender.exe",
}.get(sys.platform, "blender")

# Relative tolerances of the comparison with the references (the reconstruction is not bit-deterministic)
TOLERANCES = {"vertices": 0.0, "faces": 0.0, "edges": 0.0, "area": 1e-4, "volume": 1e-4}

# Image comparison: both images are averaged over blocks of BLOCK x BLOCK pixels (which removes differences of single
# pixels along edges), and an image fails if more than MAX_CHANGED_FRACTION of the blocks differ by more than
# BLOCK_THRESHOLD in any color channel. See the README for how these values were chosen.
BLOCK = 4
BLOCK_THRESHOLD = 0.03
MAX_CHANGED_FRACTION = 0.002


# ---------------------------------------------------------------------------------------------------------------------
# Blender


def run_blender(binary, args, check=True):
    """Runs Blender with the isolated user directory; a Python exception in a script makes it exit with an error"""
    cmd = [binary] if args[0] == "--command" else [binary, "--python-exit-code", "1"]
    env = dict(os.environ, BLENDER_USER_RESOURCES=USER_DIR)
    result = subprocess.run(cmd + args, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    if check and result.returncode != 0:
        raise RuntimeError(f"Blender failed ({' '.join(cmd + args)}):\n{result.stdout[-5000:]}\n{result.stderr[-5000:]}")
    return result


def find_sequence_loader():
    """The Sequence Loader extension is taken from the user's Blender installation (or SEQUENCE_LOADER_DIR)"""
    if "SEQUENCE_LOADER_DIR" in os.environ:
        return os.environ["SEQUENCE_LOADER_DIR"]
    homes = {
        "darwin": "~/Library/Application Support/Blender",
        "win32": os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender"),
    }
    home = os.path.expanduser(homes.get(sys.platform, "~/.config/blender"))
    candidates = sorted(glob.glob(os.path.join(home, "*", "extensions", "*", "sequence_loader", "blender_manifest.toml")))
    if not candidates:
        raise RuntimeError("Sequence Loader extension not found: install it in Blender or set SEQUENCE_LOADER_DIR")
    return os.path.dirname(candidates[-1])


def download_missing_wheels():
    """Downloads the wheels of the add-on if they are missing (existing ones are used as they are, e.g. local builds)"""
    sys.path.insert(0, ADDON_DIR)
    import download_wheels

    if not all(os.path.exists(path) for path in download_wheels.manifest_wheels()):
        download_wheels.download_wheels()


def addon_source_with_wheel(wheel):
    """Returns a copy of ../src that contains only the given wheel, also if its version differs from the manifest"""
    source = os.path.join(OUT_DIR, "addon_with_wheel")
    shutil.rmtree(source, ignore_errors=True)
    shutil.copytree(ADDON_SRC, source, ignore=shutil.ignore_patterns("wheels", "__pycache__"))
    os.makedirs(os.path.join(source, "wheels"))
    shutil.copy(wheel, os.path.join(source, "wheels"))
    manifest_path = os.path.join(source, "blender_manifest.toml")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = f.read()
    entry = f'wheels = ["./wheels/{os.path.basename(wheel)}"]'
    manifest, replaced = re.subn(r"^wheels = \[.*?\]", lambda _: entry, manifest, flags=re.MULTILINE | re.DOTALL)
    if replaced != 1:
        raise RuntimeError(f"Expected one list of wheels in the manifest, found {replaced}")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(manifest)
    return source


def fingerprint(binary, sources):
    """Hash of the Blender version and of all files of the extensions"""
    result = hashlib.sha256(run_blender(binary, ["--version"]).stdout.encode())
    for source in sources:
        for path in sorted(glob.glob(os.path.join(source, "**"), recursive=True)):
            if os.path.isfile(path) and "__pycache__" not in path:
                result.update(os.path.relpath(path, source).encode())
                with open(path, "rb") as f:
                    result.update(f.read())
    return result.hexdigest()


def install_extensions(binary, reinstall, wheel=None):
    """Packages the add-on from ../src and the installed Sequence Loader and installs both into the isolated user dir

    This is skipped if nothing changed since the last installation.
    """
    if wheel:
        addon_source = addon_source_with_wheel(wheel)
    else:
        addon_source = ADDON_SRC
        download_missing_wheels()
    sources = (addon_source, find_sequence_loader())
    fingerprint_path = os.path.join(USER_DIR, "fingerprint")
    current = fingerprint(binary, sources)
    if not reinstall and os.path.exists(fingerprint_path):
        with open(fingerprint_path) as f:
            if f.read() == current:
                return

    shutil.rmtree(USER_DIR, ignore_errors=True)
    packages = os.path.join(OUT_DIR, "packages")
    shutil.rmtree(packages, ignore_errors=True)
    os.makedirs(packages)
    for source in sources:
        run_blender(binary, ["--command", "extension", "build", "--source-dir", source, "--output-dir", packages])
    for package in sorted(glob.glob(os.path.join(packages, "*.zip"))):
        run_blender(binary, ["--command", "extension", "install-file", "-r", "user_default", "-e", package])
    with open(fingerprint_path, "w") as f:
        f.write(current)


def build_release_packages(binary):
    """Builds the packages for the extension page (one per platform) and returns their directory"""
    download_missing_wheels()
    packages = os.path.join(OUT_DIR, "release_packages")
    shutil.rmtree(packages, ignore_errors=True)
    os.makedirs(packages)
    run_blender(binary, ["--command", "extension", "build", "--source-dir", ADDON_SRC, "--output-dir", packages, "--split-platforms"])
    return packages


def build_scenes(binary):
    shutil.rmtree(os.path.join(OUT_DIR, "scenes"), ignore_errors=True)
    run_blender(binary, ["-b", "--python", os.path.join(TESTS_DIR, "blender", "build_scenes.py"), "--", OUT_DIR])


def run_scene(binary, scene):
    """Runs the scenario of a scene, returns its results or raises a RuntimeError; the log is written in both cases"""
    result_dir = os.path.join(RESULTS_DIR, scene)
    shutil.rmtree(result_dir, ignore_errors=True)
    os.makedirs(result_dir)
    scene_file = os.path.join(OUT_DIR, "scenes", f"{scene}.blend")
    args = ["-b", scene_file, "--python", os.path.join(TESTS_DIR, "blender", "run_scene.py"), "--", RESULTS_DIR]
    try:
        result = run_blender(binary, args, check=False)
        log, problem = result.stdout + result.stderr, f"exited with code {result.returncode}" if result.returncode != 0 else None
    except subprocess.TimeoutExpired as e:
        # The output is not decoded in this case
        log = "".join(output.decode(errors="replace") for output in (e.stdout, e.stderr) if output)
        problem = f"did not finish within {TIMEOUT} s"
    with open(os.path.join(result_dir, "blender.log"), "w") as f:
        f.write(log)

    result_file = os.path.join(result_dir, "results.json")
    if problem is None and not os.path.exists(result_file):
        problem = "did not write results"
    if problem is not None:
        raise RuntimeError(f"Blender {problem} ({scene}):\n{log[-5000:]}")
    with open(result_file) as f:
        return json.load(f)


def handler_errors(log):
    """Exceptions raised in Blender's handlers (which Blender only prints): {(handler, exception): count}"""
    errors = {}
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Error in bpy.app.handlers."):
            handler = line[len("Error in bpy.app.handlers.") :].split("[")[0]
            # The exception is the first line after the traceback that is not indented
            exception = next((l for l in lines[i + 2 :] if l and not l.startswith(" ")), "?")
            errors[(handler, exception)] = errors.get((handler, exception), 0) + 1
    return errors


# ---------------------------------------------------------------------------------------------------------------------
# Comparison of the surface statistics


def _compare(path, ref, new, problems, tolerance=1e-4):
    if isinstance(ref, dict) and isinstance(new, dict):
        for key in sorted(set(ref) | set(new)):
            # Hashes and names depend on the order of the vertices or on Blender's naming, the matrix on the scene setup
            if key.endswith("hash") or key in ("mesh", "object", "matrix_world"):
                continue
            if key not in ref or key not in new:
                problems.append(f"{path}.{key}: only in the {'reference' if key in ref else 'new result'}")
                continue
            _compare(f"{path}.{key}", ref[key], new[key], problems, TOLERANCES.get(key, tolerance))
    elif isinstance(ref, list) and isinstance(new, list):
        if len(ref) != len(new):
            problems.append(f"{path}: {ref} != {new}")
        else:
            for i, (a, b) in enumerate(zip(ref, new)):
                _compare(f"{path}[{i}]", a, b, problems, tolerance)
    elif isinstance(ref, (int, float)) and isinstance(new, (int, float)) and not isinstance(ref, bool):
        if abs(ref - new) > tolerance * max(1.0, abs(ref)):
            problems.append(f"{path}: {ref} != {new}")
    elif ref != new:
        problems.append(f"{path}: {ref} != {new}")


def _surfaces_of_step(step):
    """Surface statistics of a step, keyed by frame and object"""
    per_frame = step.get("stats_per_frame") or {"-": step.get("stats")}
    result = {}
    for frame, stats in per_frame.items():
        for entry in (stats or {}).get("entries", []):
            result[f"{frame}/{entry['input']['object']}"] = entry["surface"]
    return result


def compare_with_reference(results, reference):
    """Differences of the surface statistics and of the outcome of the checks"""
    problems = []
    ref_steps = {s["name"]: s for s in reference["steps"]}
    for step in results["steps"]:
        ref = ref_steps.get(step["name"])
        if ref is None:
            problems.append(f"{step['name']}: not in the reference")
            continue
        _compare(step["name"], _surfaces_of_step(ref), _surfaces_of_step(step), problems)
    ref_checks = {c["name"]: c["passed"] for c in reference["checks"]}
    for check in results["checks"]:
        if check["name"] in ref_checks and check["passed"] != ref_checks[check["name"]]:
            before, now = ("passed", "failed") if ref_checks[check["name"]] else ("failed", "passed")
            problems.append(f"check '{check['name']}': {before} in the reference, {now} now")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Comparison of the images


def load_pixels(path):
    """RGB pixels of an image in [0, 1]"""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def block_average(image, block=BLOCK):
    h, w = (image.shape[0] // block) * block, (image.shape[1] // block) * block
    return image[:h, :w].reshape(h // block, block, w // block, block, -1).mean(axis=(1, 3))


def image_difference(reference, image):
    """Fraction of blocks that changed by more than the threshold, and the largest change of a block"""
    if reference.shape != image.shape:
        return 1.0, 1.0
    diff = np.abs(block_average(reference) - block_average(image)).max(axis=-1)
    return float((diff > BLOCK_THRESHOLD).mean()), float(diff.max())


def write_difference_image(reference, image, path):
    """Writes a PNG of the new image (darkened) with the changed blocks in red"""
    diff = np.abs(block_average(reference) - block_average(image)).max(axis=-1)
    changed = np.repeat(np.repeat(diff > BLOCK_THRESHOLD, BLOCK, axis=0), BLOCK, axis=1)
    out = image[: changed.shape[0], : changed.shape[1]] * 0.5
    out[changed] = (1.0, 0.0, 0.0)
    Image.fromarray(np.round(out * 255).astype(np.uint8)).save(path)
