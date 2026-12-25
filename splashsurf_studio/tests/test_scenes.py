"""Renders the test scenes in Blender and checks the surfaces of the add-on (see README.md)"""

import json
import os

import pytest

import harness

pytestmark = pytest.mark.parametrize("scene", harness.SCENES)


def test_checks(scene, scene_results, subtests):
    """The checks of the expected behavior recorded during the scenario (one subtest per check)"""
    results = scene_results(scene)
    assert results["checks"], "no checks recorded"
    for check in results["checks"]:
        with subtests.test(check["name"]):
            assert check["passed"], check["detail"]


def test_no_handler_errors(scene, scene_results):
    """No exceptions in Blender's handlers (of the add-on or of the Sequence Loader) while the scenario runs"""
    scene_results(scene)
    with open(os.path.join(harness.RESULTS_DIR, scene, "blender.log")) as f:
        errors = harness.handler_errors(f.read())
    assert not errors, "exceptions in handlers:\n" + "\n".join(f"{n}x {handler}: {exception}" for (handler, exception), n in errors.items())


def test_matches_reference(scene, scene_results, reference_dir):
    """Surface statistics and outcome of the checks are the same as in the reference results"""
    results = scene_results(scene)
    with open(os.path.join(reference_dir, "results.json")) as f:
        reference = json.load(f)
    problems = harness.compare_with_reference(results, reference)
    assert not problems, f"{len(problems)} differences to the reference:\n" + "\n".join(problems[:50])


def test_images(scene, scene_results, reference_dir, subtests):
    """Every rendered image looks like the reference image (one subtest per image)"""
    results = scene_results(scene)
    images = [image for step in results["steps"] for image in step.get("images", [])]
    assert images, "no images rendered"
    for image in images:
        with subtests.test(image):
            reference_path = os.path.join(reference_dir, image)
            assert os.path.exists(reference_path), f"no reference image {reference_path}"
            reference = harness.load_pixels(reference_path)
            new = harness.load_pixels(os.path.join(harness.RESULTS_DIR, scene, image))
            changed, largest = harness.image_difference(reference, new)
            if changed > harness.MAX_CHANGED_FRACTION:
                diff_path = os.path.join(harness.RESULTS_DIR, scene, os.path.splitext(image)[0] + "_diff.png")
                harness.write_difference_image(reference, new, diff_path)
            assert changed <= harness.MAX_CHANGED_FRACTION, (
                f"{changed:.2%} of the {harness.BLOCK}x{harness.BLOCK} blocks changed by more than "
                f"{harness.BLOCK_THRESHOLD} (largest change {largest:.3f}), see {os.path.splitext(image)[0]}_diff.png"
            )
