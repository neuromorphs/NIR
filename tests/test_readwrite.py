import inspect
import os
import sys
import tempfile

import numpy as np
import pytest

import nir
from tests import mock_affine, mock_conv, mock_linear

ALL_NODES = []
for name, obj in inspect.getmembers(sys.modules["nir.ir"]):
    if inspect.isclass(obj) and obj.__module__ == "nir.ir":
        ALL_NODES.append(obj)


def assert_equivalence(ir: nir.NIRGraph, ir2: nir.NIRGraph):
    for ik, v in ir.nodes.items():
        if isinstance(ir.nodes[ik], nir.NIRGraph):
            # Handle nested graphs
            assert isinstance(ir2.nodes[ik], nir.NIRGraph)
            assert_equivalence(ir.nodes[ik], ir2.nodes[ik])
        else:
            for k, v in ir.nodes[ik].__dict__.items():
                if isinstance(v, (np.ndarray, list, tuple)):
                    assert np.array_equal(v, getattr(ir2.nodes[ik], k))
                elif isinstance(v, dict):
                    d = getattr(ir2.nodes[ik], k)
                    for a, b in d.items():
                        assert np.array_equal(v[a], b)
                else:
                    assert v == getattr(ir2.nodes[ik], k)
    for i, _ in enumerate(ir.edges):
        assert ir.edges[i][0] == ir2.edges[i][0]
        assert ir.edges[i][1] == ir2.edges[i][1]


def factory_test_graph(ir: nir.NIRGraph):
    ir2 = nir.NIRGraph.from_dict(ir.to_dict())
    assert_equivalence(ir, ir2)
    with tempfile.TemporaryFile() as fp:
        nir.write(fp, ir)
        ir2 = nir.read(fp)
    assert_equivalence(ir, ir2)


def factory_test_metadata(ir: nir.NIRGraph):
    def compare_dicts(d1, d2):
        for k, v in d1.items():
            if isinstance(v, np.ndarray):
                assert np.array_equal(v, d2[k])
            elif isinstance(v, bytes):
                assert v.decode("utf8") == d2[k]
            else:
                assert v == d2[k]

    metadata = {"some": "metadata", "with": 2, "data": np.array([1, 2, 3])}
    for node in ir.nodes.values():
        node.metadata = metadata
        compare_dicts(node.metadata, metadata)
    tmp = tempfile.mktemp()
    nir.write(tmp, ir)
    ir2 = nir.read(tmp)
    for node in ir2.nodes.values():
        compare_dicts(node.metadata, metadata)


def test_simple():
    ir = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type=np.array([2])),
            "a": mock_affine(2, 2),
            "output": nir.Output(output_type=None),
        },
        edges=[("input", "a"), ("a", "a"), ("a", "output")],
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_nested():
    i = np.array([2])
    nested = nir.NIRGraph(
        nodes={
            "a": nir.I(r=np.array([1, 1])),
            "b": nir.NIRGraph(
                nodes={
                    "a": nir.Input(i),
                    "b": nir.Delay(np.array([1, 1])),
                    "c": nir.Output(i),
                },
                edges=[("a", "b"), ("b", "c")],
            ),
            "c": nir.Output(np.array([1, 1])),
        },
        edges=[("a", "b"), ("b", "a")],
    )
    factory_test_graph(nested)
    factory_test_metadata(nested)


def _wrap_in_graph(node: nir.NIRNode) -> nir.NIRGraph:
    return nir.NIRGraph(
        nodes={
            "in": nir.Input(np.array([3])),
            "sub": node,
            "out": nir.Output(np.array([2])),
        },
        edges=[("in", "sub"), ("sub", "out")],
        type_check=False,
    )


@pytest.mark.parametrize("depth", [1, 2])
def test_nested_read_without_type_check(depth):
    # The Linear node expects 5 inputs but receives 3: the innermost graph
    # only loads if type checking is disabled in subgraphs as well
    ir = _wrap_in_graph(nir.Linear(weight=np.ones((2, 5))))
    for _ in range(depth):
        ir = _wrap_in_graph(ir)

    with tempfile.TemporaryFile() as fp:
        nir.write(fp, ir)
        ir2 = nir.read(fp, type_check=False)
        with pytest.raises(ValueError):
            nir.read(fp, type_check=True)
    assert_equivalence(ir, ir2)


def test_nested_from_dict_without_type_check():
    ir = _wrap_in_graph(_wrap_in_graph(nir.Linear(weight=np.ones((2, 5)))))

    graph_dict = ir.to_dict()
    graph_dict["type_check"] = False
    ir2 = nir.NIRGraph.from_dict(graph_dict)
    assert_equivalence(ir, ir2)
    # The dictionary of the subgraph is left untouched
    assert "type_check" not in graph_dict["nodes"]["sub"]
    # The setting of the parent applies to the whole graph
    graph_dict = ir.to_dict()
    graph_dict["type_check"] = False
    graph_dict["nodes"]["sub"]["type_check"] = True
    assert_equivalence(ir, nir.NIRGraph.from_dict(graph_dict))

    with pytest.raises(ValueError):
        nir.NIRGraph.from_dict({**ir.to_dict(), "type_check": True})
    with pytest.raises(ValueError):
        nir.NIRGraph.from_dict(ir.to_dict())


@pytest.mark.skip("Not implemented")  # TODO: Implement broadcast type checking
def test_conv1d():
    ir = nir.NIRGraph.from_list(
        mock_affine(2, 100),
        mock_conv(100, (1, 100, 100)),
        mock_affine(100, 2),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_conv1d_2():
    ir = nir.NIRGraph.from_list(
        mock_conv((100, 100), (1, 2, 3, 3)),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_depthwise_conv2d():
    # groups == C_in, weight layout (C_out, C_in / groups, k_h, k_w) as in PyTorch
    ir = nir.NIRGraph.from_list(
        nir.Input(input_type=np.array([4, 8, 8])),
        nir.Conv2d(
            input_shape=None,
            weight=np.random.randn(4, 1, 3, 3),
            stride=1,
            padding=0,
            dilation=1,
            groups=4,
            bias=np.random.randn(4),
        ),
        nir.Output(output_type=None),
    )
    assert np.array_equal(ir.nodes["conv2d"].input_type["input"], [4, 8, 8])
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_integrator():
    r = np.array([1, 1])
    ir = nir.NIRGraph(
        nodes={"a": mock_affine(2, 2), "b": nir.I(r)},
        edges=[("a", "b")],
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_integrate_and_fire():
    r = np.array([1, 1])
    v_threshold = np.array([1, 1])
    v_reset = np.array([0, 0])
    ir = nir.NIRGraph(
        nodes={"a": mock_affine(2, 2), "b": nir.IF(r, v_reset, v_threshold)},
        edges=[("a", "b")],
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_leaky_integrator():
    tau = np.array([1, 1, 1])
    r = np.array([1, 1, 1])
    v_leak = np.array([1, 1, 1])

    ir = nir.NIRGraph.from_list(mock_affine(2, 3), nir.LI(tau, r, v_leak))
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_linear():
    tau = np.array([1, 1, 1])
    r = np.array([1, 1, 1])
    v_leak = np.array([1, 1, 1])
    ir = nir.NIRGraph.from_list(mock_linear(2, 3), nir.LI(tau, r, v_leak))
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_leaky_integrator_and_fire():
    tau = np.array([1, 1, 1])
    r = np.array([1, 1, 1])
    v_leak = np.array([1, 1, 1])
    v_reset = np.array([0, 0, 0])
    v_threshold = np.array([3, 3, 3])
    ir = nir.NIRGraph.from_list(
        mock_affine(2, 3),
        nir.LIF(tau, r, v_leak, v_reset, v_threshold),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_current_based_leaky_integrator():
    tau_mem = np.array([1, 1, 1])
    tau_syn = np.array([2, 2, 2])
    r = np.array([1, 1, 1])
    v_leak = np.array([1, 1, 1])
    w_in = np.array([2, 2, 2])
    ir = nir.NIRGraph.from_list(
        mock_affine(2, 3),
        nir.CubaLI(tau_mem, tau_syn, r, v_leak, w_in=w_in),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_current_based_leaky_integrator_and_fire():
    tau_mem = np.array([1, 1, 1])
    tau_syn = np.array([2, 2, 2])
    r = np.array([1, 1, 1])
    v_leak = np.array([1, 1, 1])
    v_reset = np.array([0, 0, 0])
    v_threshold = np.array([3, 3, 3])
    w_in = np.array([2, 2, 2])
    ir = nir.NIRGraph.from_list(
        mock_affine(2, 3),
        nir.CubaLIF(tau_mem, tau_syn, r, v_leak, v_reset, v_threshold, w_in=w_in),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_scale():
    ir = nir.NIRGraph.from_list(
        nir.Input(input_type=np.array([3])),
        nir.Scale(scale=np.array([1, 2, 3])),
        nir.Output(output_type=np.array([3])),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_simple_with_read_write():
    ir = nir.NIRGraph.from_list(
        nir.Input(input_type=np.array([3])),
        mock_affine(3, 3),
        nir.Output(output_type=np.array([3])),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_delay():
    delay = np.array([1, 2, 3])
    ir = nir.NIRGraph.from_list(
        nir.Input(np.array([3])),
        nir.Delay(delay),
        nir.Output(np.array([3])),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_threshold():
    threshold = np.array([1, 2, 3])
    ir = nir.NIRGraph.from_list(
        nir.Input(np.array([3])),
        nir.Threshold(threshold),
        nir.Output(np.array([3])),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_flatten():
    ir = nir.NIRGraph.from_list(
        nir.Input(input_type=np.array([2, 3])),
        nir.Flatten(
            start_dim=0,
            end_dim=1,
            input_type={"input": np.array([2, 3])},
        ),
        nir.Output(output_type=np.array([6])),
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_sum_pool_2d():
    ir = nir.NIRGraph.from_list(
        [
            nir.Input(input_type=np.array([2, 10, 10])),
            nir.SumPool2d(
                kernel_size=np.array([2, 2]),
                stride=np.array([2, 2]),
                padding=np.array([0, 0]),
            ),
            nir.Output(output_type=np.array([2, 5, 5])),
        ]
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


@pytest.mark.parametrize("pool", [nir.SumPool2d, nir.AvgPool2d])
@pytest.mark.parametrize(
    "input_shape, kernel_size, stride, padding",
    [
        ((2, 10, 10), (2, 2), (2, 2), (0, 0)),
        ((3, 9, 7), (3, 2), (2, 1), (1, 0)),
        ((1, 8, 8), (3, 3), (1, 1), (1, 1)),
        ((4, 11, 6), (2, 3), (3, 2), (0, 1)),
    ],
)
def test_pool_2d_read_from_file_and_infer_types(
    tmp_path, pool, input_shape, kernel_size, stride, padding
):
    # Regression test for #150: graphs with pooling nodes can be read back
    # from a file, and the output type can be inferred after reading
    ir = nir.NIRGraph.from_list(
        nir.Input(input_type=np.array(input_shape)),
        pool(
            kernel_size=np.array(kernel_size),
            stride=np.array(stride),
            padding=np.array(padding),
        ),
        nir.Output(output_type=None),
    )
    path = tmp_path / "pool.nir"
    nir.write(path, ir)
    ir2 = nir.read(path)

    pool_nodes = [node for node in ir2.nodes.values() if isinstance(node, pool)]
    assert len(pool_nodes) == 1
    node = pool_nodes[0]
    assert np.array_equal(node.kernel_size, kernel_size)
    assert np.array_equal(node.stride, stride)
    assert np.array_equal(node.padding, padding)

    ir2.infer_types()
    expected = [input_shape[0]] + [
        (input_shape[i + 1] + 2 * padding[i] - kernel_size[i]) // stride[i] + 1
        for i in range(2)
    ]
    assert np.array_equal(node.output_type["output"], expected)
    assert ir2.check_types()


def test_avg_pool_2d():
    ir = nir.NIRGraph.from_list(
        [
            nir.Input(input_type=np.array([2, 10, 10])),
            nir.AvgPool2d(
                kernel_size=np.array([2, 2]),
                stride=np.array([2, 2]),
                padding=np.array([0, 0]),
            ),
            nir.Output(output_type=np.array([2, 5, 5])),
        ]
    )
    factory_test_graph(ir)
    factory_test_metadata(ir)


def test_deserialize():
    # Test reading the NIRGraphs from the paper
    current_path = os.path.abspath(__file__)
    nir_base = os.path.dirname(os.path.dirname(current_path))

    nir_files = [
        "paper/03_rnn/braille_noDelay_noBias_subtract.nir",
        "paper/03_rnn/braille_noDelay_bias_zero.nir",
        "paper/01_lif/lif_norse.nir",
        "paper/01_lif/debug_spike_representation/two_lif_neurons.nir",
    ]

    for file in nir_files:
        try:
            nir.read(os.path.join(nir_base, file))
        except Exception as e:
            print(f"Failed to read {file}: {e}")
            raise


def test_read_without_type_check():
    # Fails due to type mismatches
    with pytest.raises(ValueError):
        nir.NIRGraph.from_list(
            nir.Linear(weight=np.zeros((2, 2))),
            nir.Linear(weight=np.zeros((1, 1))),
            type_check=True,
        )
    # Works
    nir.NIRGraph.from_list(
        nir.Linear(weight=np.zeros((2, 2))),
        nir.Linear(weight=np.zeros((1, 1))),
        type_check=False,
    )


# Every node type nir.read can rebuild, taken from the registry used by
# dict2NIRNode. NIRGraph is left out: graphs are covered by the other tests.
SINGLE_NODE_TYPES = sorted(set(nir.ir.__all_ir) - {"NIRGraph"})

# One valid instance per type. The constructor arguments cannot be derived from
# the class alone (shapes must be consistent), so they are listed here, and
# test_single_node_examples_cover_all_types fails when a new type has none.
SINGLE_NODE_EXAMPLES = {
    "Affine": lambda: nir.Affine(np.ones((3, 2)), np.ones(3)),
    "AvgPool2d": lambda: nir.AvgPool2d(
        np.array([2, 2]), np.array([2, 2]), np.array([0, 0])
    ),
    "Conv1d": lambda: nir.Conv1d(8, np.ones((4, 2, 3)), 1, 0, 1, 1, np.zeros(4)),
    "Conv2d": lambda: nir.Conv2d(
        (8, 8), np.ones((4, 2, 3, 3)), 1, "same", 1, 1, np.zeros(4)
    ),
    "CubaLI": lambda: nir.CubaLI(*[np.ones(2)] * 4),
    "CubaLIF": lambda: nir.CubaLIF(*[np.ones(2)] * 5),
    "Delay": lambda: nir.Delay(np.ones(2)),
    "Flatten": lambda: nir.Flatten(np.array([2, 3]), start_dim=0),
    "I": lambda: nir.I(np.ones(2)),
    "IF": lambda: nir.IF(np.ones(2), np.ones(2)),
    "Input": lambda: nir.Input(np.array([2])),
    "LI": lambda: nir.LI(*[np.ones(2)] * 3),
    "LIF": lambda: nir.LIF(*[np.ones(2)] * 4),
    "Linear": lambda: nir.Linear(np.ones((3, 2))),
    "Output": lambda: nir.Output(np.array([2])),
    "Scale": lambda: nir.Scale(np.ones(2)),
    "SparseConv2D": lambda: nir.SparseConv2D(
        np.array([0, 1]), np.array([2, 0]), np.ones(2), (2, 3)
    ),
    "SumPool2d": lambda: nir.SumPool2d(
        np.array([2, 2]), np.array([2, 2]), np.array([0, 0])
    ),
    "Threshold": lambda: nir.Threshold(np.ones(2)),
}


def test_single_node_examples_cover_all_types():
    assert sorted(SINGLE_NODE_EXAMPLES) == SINGLE_NODE_TYPES


@pytest.mark.parametrize("type_check", [True, False])
@pytest.mark.parametrize("node_type", SINGLE_NODE_TYPES)
def test_read_single_node(tmp_path, node_type, type_check):
    # A node that is not a graph can be written, so it must be readable as well
    node = SINGLE_NODE_EXAMPLES[node_type]()
    assert type(node).__name__ == node_type
    path = tmp_path / "node.nir"
    nir.write(path, node)
    node2 = nir.read(path, type_check=type_check)
    assert type(node2) is type(node)
    expected, actual = node.to_dict(), node2.to_dict()
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert np.array_equal(actual[key], value), key


def test_serialize_deserialize_data():
    graph_data = nir.NIRGraphData(
        nodes={
            "node1": nir.NIRNodeData(
                observables={
                    "time-gridded": nir.TimeGriddedData(
                        data=np.array([[[0.1, 0.2], [0.3, 0.4]]]),
                        dt=0.1,
                    ),
                    "event": nir.EventData(
                        idx=np.array([0, 1, 0]),
                        time=np.array([0.1, 0.2, 0.3]),
                        n_neurons=2,
                        t_max=1.0,
                    ),
                    "valued-event": nir.ValuedEventData(
                        idx=np.array([0, 1]),
                        time=np.array([0.15, 0.25]),
                        value=np.array([0.5, 0.8]),
                        n_neurons=2,
                        t_max=1.0,
                    ),
                }
            )
        }
    )

    with tempfile.NamedTemporaryFile() as f:
        nir.write_data(f.name, graph_data)
        graph_data2 = nir.read_data(f.name)

    for node_key in graph_data.nodes:
        node_data = graph_data.nodes[node_key]
        node_data2 = graph_data2.nodes[node_key]
        for obs_key in node_data.observables:
            obs = node_data.observables[obs_key]
            obs2 = node_data2.observables[obs_key]
            assert obs.__class__ == obs2.__class__
            for attr in obs.__dict__:
                v1 = getattr(obs, attr)
                v2 = getattr(obs2, attr)
                if isinstance(v1, np.ndarray):
                    assert np.array_equal(v1, v2)
                else:
                    assert v1 == v2


def test_write_zero_dim_arrays():
    # 0-d arrays cannot be compressed by HDF5 and must still be writable
    ir = nir.NIRGraph.from_list(
        nir.Threshold(threshold=np.array(1.0)), type_check=False
    )
    ir.metadata = {"dt": np.array(1e-4)}
    with tempfile.TemporaryFile() as fp:
        nir.write(fp, ir)
        ir2 = nir.read(fp, type_check=False)
    assert ir2.metadata["dt"] == 1e-4
    assert ir2.nodes["threshold"].threshold == 1.0
