import json
import re

import numpy as np
import pytest

import nir
from tests.fixtures.generate import MARGIN, ROOT, f32, generate, neurons, simulate

NAMES = sorted(neurons())


def load(folder):
    return (
        nir.read(folder / "graph.nir"),
        np.load(folder / "input.npy"),
        np.load(folder / "expected.npy"),
        json.loads((folder / "manifest.json").read_text()),
    )


def version_is_older(found, minimum):
    """Compare the released version and optional ``.devN`` suffix used by NIR."""
    pattern = r"(\d+)\.(\d+)\.(\d+)(?:\.dev(\d+))?"

    def parts(value):
        match = re.match(pattern, value)
        assert match, f"unexpected NIR version: {value}"
        major, minor, patch, dev = match.groups()
        return int(major), int(minor), int(patch), int(dev) if dev else float("inf")

    return parts(found) < parts(minimum)


def skip_if_too_old(name):
    # Older versions can't read or write some graphs, so check before loading them
    minimum = json.loads((ROOT / name / "manifest.json").read_text())["min_nir_version"]
    if minimum and version_is_older(nir.__version__, minimum):
        pytest.skip(f"{name} requires NIR >= {minimum}")


def test_every_fixture_is_listed():
    assert sorted(path.parent.name for path in ROOT.glob("*/graph.nir")) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_fixture(name):
    skip_if_too_old(name)
    graph, inputs, expected, manifest = load(ROOT / name)
    steps = np.atleast_1d(manifest["dt"])
    expected = expected.reshape(len(steps), len(inputs), *graph.nodes["neuron"].r.shape)

    assert inputs.dtype == expected.dtype == np.float32
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", manifest["nir_version"])
    assert re.fullmatch(r"NumPy \d+\.\d+\.\d+\S*, forward Euler", manifest["reference"])
    assert manifest["integrator"] == "forward_euler"
    assert manifest["spike_condition"] == (
        None if manifest["output"] == "voltage" else "v > v_threshold"
    )
    assert manifest["steps"] == len(inputs)
    assert manifest["nodes"] == {k: type(v).__name__ for k, v in graph.nodes.items()}
    assert expected.any()
    for dt, output in zip(steps, expected):
        np.testing.assert_allclose(
            simulate(graph, inputs, dt, manifest["time_unit"]),
            output,
            atol=manifest["atol"],
            rtol=manifest["rtol"],
        )


def test_files_match_the_generator(tmp_path):
    for name in NAMES:
        skip_if_too_old(name)
    generate(tmp_path)
    for name in NAMES:
        old_graph, old_inputs, old_expected, old = load(ROOT / name)
        graph, inputs, expected, new = load(tmp_path / name)
        np.testing.assert_array_equal(inputs, old_inputs)
        np.testing.assert_allclose(
            expected, old_expected, atol=old["atol"], rtol=old["rtol"]
        )
        for key in ("nir_version", "reference"):
            old.pop(key), new.pop(key)
        assert new == old
        assert old_graph.edges == graph.edges
        assert old_graph.nodes.keys() == graph.nodes.keys()
        for node_name, node in graph.nodes.items():
            for key, value in vars(node).items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(
                        value, getattr(old_graph.nodes[node_name], key)
                    )


def test_dt_pair():
    expected = np.load(ROOT / "lif_dt_pair" / "expected.npy")
    np.testing.assert_array_equal(
        expected[0], np.load(ROOT / "lif_default" / "expected.npy")
    )
    assert expected[0].sum() != expected[1].sum()


def test_warns_close_to_threshold():
    graph = nir.NIRGraph(
        nodes={"neuron": nir.LIF(f32([1]), f32([1]), f32([0]), f32([1]), f32([0]))},
        edges=[],
    )
    with pytest.warns(UserWarning, match="v_threshold"):
        simulate(graph, f32([[1]]), 1.0, "s", MARGIN)


def test_seconds_give_the_same_output():
    graph, inputs, expected, manifest = load(ROOT / "lif_default")
    graph.nodes["neuron"].tau = graph.nodes["neuron"].tau / 1000
    np.testing.assert_array_equal(
        simulate(graph, inputs, manifest["dt"], "s"), expected
    )


@pytest.mark.parametrize(
    "neuron, inputs, expected",
    [
        # dt = 0.5 s and tau = 1 s, worked out by hand
        (nir.LI(f32([1]), f32([1]), f32([0.25])), [0, 0], [0.125, 0.1875]),
        (
            nir.LIF(f32([1]), f32([1]), f32([0.25]), f32([0.5]), f32([-0.25])),
            [1, 1],
            [1, 0],
        ),
        # v lands on the threshold at the first step and does not spike
        (nir.IF(f32([1]), f32([0.5]), f32([-0.25])), [1, 1, 1], [0, 1, 0]),
        (
            nir.CubaLIF(
                tau_syn=f32([1]),
                tau_mem=f32([1]),
                r=f32([1]),
                v_leak=f32([0.25]),
                v_threshold=f32([0.5]),
                v_reset=f32([-0.25]),
                w_in=f32([2]),
            ),
            [1, 1],
            [0, 1],
        ),
    ],
)
def test_simulate_by_hand(neuron, inputs, expected):
    graph = nir.NIRGraph(nodes={"neuron": neuron}, edges=[])
    output = simulate(graph, f32(inputs)[:, None], 0.5, "s")
    np.testing.assert_array_equal(output[:, 0], f32(expected))
