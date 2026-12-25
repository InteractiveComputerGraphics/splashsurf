"""Builds the packages for the extension page and checks their content (see README.md)"""

import glob
import os
import tomllib
import zipfile

import pytest

import harness

# End of the file name of the pySplashsurf wheel for each platform of Blender
WHEEL_PLATFORMS = {
    "linux-x64": "manylinux_2_17_x86_64.whl",
    "macos-arm64": "macosx_15_0_arm64.whl",
    "windows-arm64": "win_arm64.whl",
    "windows-x64": "win_amd64.whl",
}


@pytest.fixture(scope="module")
def manifest():
    with open(os.path.join(harness.ADDON_SRC, "blender_manifest.toml"), "rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="module")
def packages(blender_binary):
    return harness.build_release_packages(blender_binary)


def package_name(manifest, platform):
    return f"{manifest['id']}-{manifest['version']}-{platform.replace('-', '_')}.zip"


def test_one_package_per_platform(manifest, packages):
    assert sorted(manifest["platforms"]) == sorted(WHEEL_PLATFORMS)
    assert sorted(os.listdir(packages)) == sorted(package_name(manifest, platform) for platform in WHEEL_PLATFORMS)


@pytest.mark.parametrize("platform", WHEEL_PLATFORMS)
def test_package_content(platform, manifest, packages):
    """A package contains the scripts, the manifest and the wheel of its platform, but no other files (e.g. images)"""
    with zipfile.ZipFile(os.path.join(packages, package_name(manifest, platform))) as package:
        files = [name for name in package.namelist() if not name.endswith("/")]
        package_manifest = tomllib.loads(package.read("blender_manifest.toml").decode("utf-8"))

    wheels = [os.path.normpath(wheel) for wheel in manifest["wheels"] if wheel.endswith(WHEEL_PLATFORMS[platform])]
    assert len(wheels) == 1, f"expected one wheel for {platform} in the manifest"
    scripts = [os.path.basename(path) for path in glob.glob(os.path.join(harness.ADDON_SRC, "*.py"))]
    assert sorted(files) == sorted(["blender_manifest.toml", *scripts, *(wheel.replace(os.sep, "/") for wheel in wheels)])

    # Blender adds the platform of the package to its manifest
    assert package_manifest["build"]["generated"]["platforms"] == [platform]
