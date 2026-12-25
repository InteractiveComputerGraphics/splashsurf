import os
import shutil

import pytest

import harness


def pytest_addoption(parser):
    # Explicit defaults are required: without them the options do not exist if pytest runs from the root of the repository
    group = parser.getgroup("blender", "Blender test scenes of splashsurf_studio")
    group.addoption("--blender", default=os.environ.get("BLENDER"), help=f"path of the Blender executable (default: {harness.DEFAULT_BLENDER})")
    group.addoption("--reinstall", action="store_true", default=False, help="reinstall the extensions even if nothing changed")
    group.addoption("--wheel", default=None, help="run the scenes with this pySplashsurf wheel instead of the one in the manifest")
    group.addoption(
        "--references",
        default=os.path.join(harness.OUT_DIR, "references"),
        help="directory of the reference results (default: out/references)",
    )
    group.addoption("--update-references", action="store_true", default=False, help="store the results as the new references")


@pytest.fixture(scope="session")
def blender_binary(request):
    """Path of the Blender executable (skips the tests only if none was requested and there is none at the default location)"""
    requested = request.config.getoption("--blender")
    binary = shutil.which(requested or harness.DEFAULT_BLENDER)
    if binary is None:
        if requested:
            pytest.fail(f"Blender not found: {requested}")
        pytest.skip(f"Blender not found: {harness.DEFAULT_BLENDER} (use --blender or BLENDER)")
    return binary


@pytest.fixture(scope="session")
def blender(request, blender_binary):
    """Installs the extensions into the isolated user directory and builds the scenes (once per session)"""
    harness.install_extensions(blender_binary, request.config.getoption("--reinstall"), request.config.getoption("--wheel"))
    harness.build_scenes(blender_binary)
    return blender_binary


@pytest.fixture(scope="session")
def scene_results(request, blender):
    """Returns the results of a scene, running its scenario in Blender on first use"""
    cache = {}
    references = request.config.getoption("--references")
    update = request.config.getoption("--update-references")

    def get(scene):
        if scene not in cache:
            try:
                cache[scene] = harness.run_scene(blender, scene)
            except RuntimeError as e:
                # Also stored, so that the other tests of the scene do not run it again
                cache[scene] = e
            if update and not isinstance(cache[scene], RuntimeError):
                shutil.rmtree(os.path.join(references, scene), ignore_errors=True)
                shutil.copytree(os.path.join(harness.RESULTS_DIR, scene), os.path.join(references, scene))
        if isinstance(cache[scene], RuntimeError):
            pytest.fail(str(cache[scene]))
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
