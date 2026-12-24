"""Write the shared fixtures: python -m tests.fixtures.generate

Each folder holds graph.nir, input.npy, expected.npy and manifest.json. The expected
output comes from the forward Euler loop in `simulate`.
"""

import json
from pathlib import Path

import numpy as np

import nir

ROOT = Path(__file__).parent

# The primitives table gives the time constants in ms. dt is always in seconds.
TIME_UNIT = "ms"
SECONDS = {"s": 1.0, "ms": 1e-3}

# A parameter with another value is listed under "non_default" in the manifest.
DEFAULTS = {"r": 1.0, "v_leak": 0.0, "v_reset": 0.0, "w_in": 1.0}


def f32(values):
    return np.asarray(values, dtype=np.float32)


def tau(seconds):
    return f32(np.asarray(seconds) / SECONDS[TIME_UNIT])


def simulate(graph, inputs, dt, time_unit):
    """Integrate, compare, reset.

    Everything starts at 0.
    """
    neuron = graph.nodes["neuron"]
    affine = graph.nodes.get("affine")

    def rate(time_constant):
        return f32(dt / (time_constant * SECONDS[time_unit]))

    v = np.zeros_like(neuron.r)
    current = np.zeros_like(neuron.r)
    outputs = []
    for x in inputs:
        if affine is not None:
            x = affine.weight @ x + affine.bias

        if isinstance(neuron, nir.IF):
            v = v + f32(dt) * neuron.r * x
        elif isinstance(neuron, nir.CubaLIF):
            # Both updates use the values from the previous step
            dv = (neuron.v_leak - v) + neuron.r * current
            current = current + rate(neuron.tau_syn) * (neuron.w_in * x - current)
            v = v + rate(neuron.tau_mem) * dv
        else:
            v = v + rate(neuron.tau) * ((neuron.v_leak - v) + neuron.r * x)

        if isinstance(neuron, nir.LI):
            outputs.append(v)
        else:
            spikes = v > neuron.v_threshold
            v = np.where(spikes, neuron.v_reset, v)
            outputs.append(spikes)
    return f32(outputs)


def lif(r=1.0, v_leak=0.0, v_reset=0.0, v_threshold=0.5, tau_mem=0.01):
    return nir.LIF(
        tau=tau(tau_mem),
        r=f32(r),
        v_leak=f32(v_leak),
        v_threshold=f32(v_threshold),
        v_reset=f32(v_reset),
    )


def neurons():
    """Name, neuron and the time steps to run it with."""
    ones = np.ones(1)
    default = {
        "r": ones,
        "v_leak": 0 * ones,
        "v_reset": 0 * ones,
        "v_threshold": 0.5 * ones,
        "tau_mem": 0.01 * ones,
    }
    shifted = {**default, "r": 1.5 * ones, "v_leak": ones / 8, "v_reset": -ones / 4}
    return {
        "lif_default": (lif(**default), [1e-3]),
        "lif_non_default": (lif(**shifted), [1e-3]),
        # Same graph and input as lif_default, two time steps
        "lif_dt_pair": (lif(**default), [1e-3, 1e-4]),
        # Parameter shapes: () here, (3,) below, (1,) everywhere else
        "lif_scalar": (lif(), [1e-3]),
        "lif_per_neuron": (
            lif(
                r=[1, 1, 1],
                v_leak=[0, 0, 0],
                v_reset=[0, 0, 0],
                v_threshold=[0.5, 0.75, 1],
                tau_mem=[0.005, 0.01, 0.02],
            ),
            [1e-3],
        ),
        "affine_lif": (lif(**default), [1e-3]),
        "li": (
            nir.LI(tau=tau([0.01]), r=f32([1]), v_leak=f32([0])),
            [1e-3],
        ),
        "if": (
            nir.IF(r=f32([1]), v_threshold=f32([0.0055]), v_reset=f32([0])),
            [1e-3],
        ),
        "cubalif": (
            nir.CubaLIF(
                tau_syn=tau([0.005]),
                tau_mem=tau([0.01]),
                r=f32([1]),
                v_leak=f32([0]),
                v_threshold=f32([0.5]),
                v_reset=f32([0]),
                w_in=f32([1]),
            ),
            [1e-3],
        ),
    }


def build(name):
    neuron, steps = neurons()[name]
    shape = neuron.r.shape
    # Silence, a constant drive, a weak one, a negative one, a strong one, silence
    levels = np.repeat(f32([0, 1, 0.25, -0.5, 2, 0]), [4, 36, 12, 12, 32, 32])
    inputs = np.broadcast_to(
        levels.reshape(-1, *[1] * len(shape)), (len(levels), *shape)
    )
    nodes = {"neuron": neuron}
    if name == "affine_lif":
        nodes = {
            "affine": nir.Affine(weight=f32([[1.5, -0.5]]), bias=f32([0.25])),
            **nodes,
        }
        inputs = np.stack([levels, np.roll(levels, 8)], axis=1)
    nodes = {
        "input": nir.Input(np.array(inputs.shape[1:], dtype=int)),
        **nodes,
        "output": nir.Output(np.array(shape, dtype=int)),
    }
    edges = list(zip(nodes, list(nodes)[1:]))
    return nir.NIRGraph(nodes=nodes, edges=edges), f32(inputs), steps


def manifest(graph, inputs, steps):
    neuron = graph.nodes["neuron"]
    is_li = isinstance(neuron, nir.LI)
    return {
        "nir_version": nir.__version__,
        "nodes": {key: type(node).__name__ for key, node in graph.nodes.items()},
        "dt": steps if len(steps) > 1 else steps[0],
        "dt_unit": "s",
        "time_unit": TIME_UNIT,
        "initial_state": 0.0,
        "steps": len(inputs),
        "reference": f"NumPy {np.__version__}, forward Euler",
        "update_order": ["integrate"] if is_li else ["integrate", "compare", "reset"],
        "reset": None if is_li else "to v_reset",
        "output": "voltage" if is_li else "spikes",
        "non_default": [
            key
            for key, value in DEFAULTS.items()
            if hasattr(neuron, key) and np.any(getattr(neuron, key) != value)
        ],
        "atol": 1e-6 if is_li else 0.0,
        "rtol": 1e-5 if is_li else 0.0,
    }


def generate(root=ROOT):
    for name in neurons():
        graph, inputs, steps = build(name)
        outputs = [simulate(graph, inputs, dt, TIME_UNIT) for dt in steps]
        folder = Path(root) / name
        folder.mkdir(parents=True, exist_ok=True)
        nir.write(folder / "graph.nir", graph)
        np.save(folder / "input.npy", inputs)
        # With two time steps, the first axis of expected.npy follows dt
        np.save(
            folder / "expected.npy", outputs[0] if len(steps) == 1 else f32(outputs)
        )
        text = json.dumps(manifest(graph, inputs, steps), indent=2)
        (folder / "manifest.json").write_text(text + "\n")


if __name__ == "__main__":
    generate()
