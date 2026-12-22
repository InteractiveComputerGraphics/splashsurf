"""Downloads the pySplashsurf wheels of the add-on from PyPI into src/wheels

The files are taken from the `wheels` list in src/blender_manifest.toml, so the version of pySplashsurf is only set there.
Requires Python 3.11 or newer (without additional packages).
"""

import argparse
import hashlib
import json
import os
import sys
import tomllib
import urllib.error
import urllib.request

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")


def manifest_wheels():
    """Paths of all wheels that are listed in the manifest of the add-on"""
    with open(os.path.join(SRC_DIR, "blender_manifest.toml"), "rb") as f:
        return [os.path.normpath(os.path.join(SRC_DIR, wheel)) for wheel in tomllib.load(f)["wheels"]]


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def pypi_files(name, version):
    """Returns the URL and SHA-256 checksum of every file of a release on PyPI"""
    try:
        release = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(f"{name} {version} is not available on PyPI") from e
        raise
    return {file["filename"]: (file["url"], file["digests"]["sha256"]) for file in release["urls"]}


def download_wheels(force=False):
    """Downloads missing wheels and checks existing ones, raises a RuntimeError if a wheel is not the one from PyPI"""
    wheels = manifest_wheels()
    releases = {}
    for path in wheels:
        filename = os.path.basename(path)
        release = tuple(filename.split("-")[:2])
        if release not in releases:
            releases[release] = pypi_files(*release)
        if filename not in releases[release]:
            raise RuntimeError(f"{filename} is not available on PyPI")
        url, checksum = releases[release][filename]

        if os.path.exists(path) and not force:
            with open(path, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != checksum:
                    raise RuntimeError(f"{path} differs from the file on PyPI (e.g. a local build), use --force to replace it")
            print(f"Up to date: {filename}")
            continue

        data = fetch(url)
        if hashlib.sha256(data).hexdigest() != checksum:
            raise RuntimeError(f"Wrong checksum of the downloaded file {filename}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
        print(f"Downloaded: {filename}")

    # Blender packages all files in the source folder, also wheels that are not listed in the manifest
    for directory in {os.path.dirname(path) for path in wheels}:
        for filename in sorted(os.listdir(directory)):
            if os.path.join(directory, filename) not in wheels:
                print(f"Warning: {filename} is not listed in the manifest, remove it before building the add-on")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the pySplashsurf wheels listed in src/blender_manifest.toml from PyPI")
    parser.add_argument("--force", action="store_true", help="replace existing wheels, e.g. local builds")
    try:
        download_wheels(parser.parse_args().force)
    except (RuntimeError, urllib.error.URLError) as e:
        sys.exit(f"Error: {e}")
