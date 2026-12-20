import os
import shutil

import pytest

import harness


def pytest_addoption(parser):
    group = parser.getgroup("blender", "Blender test scenes of splashsurf_studio")
    group.addoption("--blender", default=os.environ.get("BLENDER", harness.DEFAULT_BLENDER), help="path of the Blender executable")
    group.addoption("--reinstall", action="store_true", help="rebuild and reinstall the extensions (after changing the add-on)")
    group.addoption(
        "--references",
        default=os.path.join(harness.OUT_DIR, "references"),
        help="directory of the reference results (default: out/references)",
    )
    group.addoption("--update-references", action="store_true", help="store the results as the new references")


@pytest.fixture(scope="session")
def blender(request):
    """Installs the extensions into the isolated user directory and builds the scenes (once per session)"""
    binary = request.config.getoption("--blender")
    if not shutil.which(binary) and not os.path.exists(binary):
        pytest.skip(f"Blender not found: {binary} (use --blender or BLENDER)")
    harness.install_extensions(binary, request.config.getoption("--reinstall"))
    harness.build_scenes(binary)
    return binary


@pytest.fixture(scope="session")
def scene_results(request, blender):
    """Returns the results of a scene, running its scenario in Blender on first use"""
    cache = {}
    references = request.config.getoption("--references")
    update = request.config.getoption("--update-references")

    def get(scene):
        if scene not in cache:
            results, log = harness.run_scene(blender, scene)
            if results is None:
                pytest.fail(f"Blender did not write results for {scene}:\n{log[-5000:]}")
            if update:
                shutil.rmtree(os.path.join(references, scene), ignore_errors=True)
                shutil.copytree(os.path.join(harness.RESULTS_DIR, scene), os.path.join(references, scene))
            cache[scene] = results
        return cache[scene]

    return get


@pytest.fixture
def reference_dir(request, scene):
    """Directory of the reference results of the scene (skips the test if there is none)"""
    if request.config.getoption("--update-references"):
        pytest.skip("references were updated")
    path = os.path.join(request.config.getoption("--references"), scene)
    if not os.path.exists(os.path.join(path, "results.json")):
        pytest.skip(f"no reference results in {path} (create them with --update-references)")
    return path
