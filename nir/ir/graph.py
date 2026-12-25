import copy
from collections import Counter
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .conv import Conv1d, Conv2d
from .flatten import Flatten
from .node import NIRNode
from .pooling import AvgPool2d, SumPool2d
from .typing import Edge, Edges, Nodes, Types
from .utils import (
    calc_flatten_output,
    calculate_conv_output,
    ensure_str,
    parse_shape_argument,
)


@dataclass(eq=False)
class NIRGraph(NIRNode):
    """Neural Intermediate Representation (NIR) Graph containing a number of nodes and
    edges.

    A graph of computational nodes and identity edges.

    Arguments:
        nodes: Dictionary of nodes in the graph.
        edges: List of edges in the graph.
        metadata: Dictionary of metadata for the graph.
        type_check: Whether to check that input and output types match for all nodes in the graph.
            Will not be stored in the graph as an attribute. Defaults to True.
    """

    nodes: Nodes  # List of computational nodes
    edges: Edges  # List of edges between nodes

    def __init__(
        self,
        nodes: Nodes,
        edges: Edges,
        metadata: dict[str, Any] = dict,
        type_check: bool = True,
    ):
        self.nodes = nodes
        self.edges = self._collect_edges(edges)
        self.metadata = metadata
        self.validate_structure()

        # Check that all nodes have input and output types, if requested (default)
        if type_check:
            self.infer_types()
            self.check_types()

        # input_type and output_type are derived from the graph's Input/Output
        # nodes in __post_init__; they are not constructor arguments.
        self.__post_init__()

    def _collect_edges(self, edges: Edges) -> Edges:
        """
        Edges can be expressed in one of two forms:
        Node-wise ("node1", "node2"),
        Port-wise ("node1.output_port", "node2.input_port").

        We normalise the node-wise form to the portwise, testing assumptions
        and ambiguities.
        """

        def invalid_edge(edge: Edge) -> tuple[bool, str]:
            # Spec compliance: each endpoint must be '<node>' or '<node>.<port>'
            specs = [end.split(".") for end in edge]
            if any(len(spec) > 2 for spec in specs):
                return True, (
                    "port specification must be of the form '<node>' or '<node>.<port>'"
                )
            (src_node, *src_rest), (dst_node, *dst_rest) = specs
            src_port = src_rest[0] if src_rest else None
            dst_port = dst_rest[0] if dst_rest else None

            if src_node not in self.nodes:
                return True, f"source node {src_node!r} does not exist"
            if dst_node not in self.nodes:
                return True, f"destination node {dst_node!r} does not exist"
            if (
                src_port is not None
                and src_port not in self.nodes[src_node].output_type
            ):
                return True, f"node {src_node!r} has no output port {src_port!r}"
            if dst_port is not None and dst_port not in self.nodes[dst_node].input_type:
                return True, f"node {dst_node!r} has no input port {dst_port!r}"
            return False, ""

        # Check input: parsing, node & port existence.
        bad = [
            (edge, msg)
            for edge, (is_bad, msg) in zip(edges, map(invalid_edge, edges))
            if is_bad
        ]
        if bad:
            raise ValueError(
                "Invalid edges:\n" + "\n".join(f"  {edge}: {msg}" for edge, msg in bad)
            )

        def fill_edge(
            src_node: str, src_port: str | None, dst_node: str, dst_port: str | None
        ) -> tuple[str, str]:

            src_nirnode = self.nodes[src_node]
            dst_nirnode = self.nodes[dst_node]

            if src_port is None:
                if len(src_nirnode.output_type) != 1:
                    raise ValueError(
                        f"Node {src_node!r} has {len(src_nirnode.output_type)} "
                        "output ports; specify one explicitly."
                    )
                src_port = next(iter(src_nirnode.output_type))
            if dst_port is None:
                if len(dst_nirnode.input_type) != 1:
                    raise ValueError(
                        f"Node {dst_node!r} has {len(dst_nirnode.input_type)} "
                        "input ports; specify one explicitly."
                    )
                dst_port = next(iter(dst_nirnode.input_type))

            return f"{src_node}.{src_port}", f"{dst_node}.{dst_port}"

        def split_end(end: str) -> tuple[str, str | None]:
            node, *port = end.split(".")
            return node, (port[0] if port else None)

        # Normalise: ("a", "b") -> ("a.output", "b.input")
        normalised = [fill_edge(*split_end(src), *split_end(dst)) for src, dst in edges]

        return normalised

    @property
    def inputs(self):
        return {
            name: node for name, node in self.nodes.items() if isinstance(node, Input)
        }

    @property
    def outputs(self):
        return {
            name: node for name, node in self.nodes.items() if isinstance(node, Output)
        }

    @staticmethod
    def from_list(*nodes: NIRNode, type_check: bool = True) -> "NIRGraph":
        """Create a sequential graph from a list of nodes by labelling them after
        indices."""

        if len(nodes) > 0 and isinstance(nodes[0], (list, tuple)):
            nodes = [*nodes[0]]

        def unique_node_name(node, counts):
            basename = node.__class__.__name__.lower()
            id = counts[basename]
            name = f"{basename}{f'_{id}' if id > 0 else ''}"
            counts[basename] += 1
            return name

        if len(nodes) == 0:
            raise ValueError("Cannot create a graph from an empty list of nodes")

        counts = Counter()
        if not isinstance(nodes[0], Input):
            node_dict = {"input": Input(input_type=nodes[0].input_type)}
        else:
            node_dict = {}
        edges = []

        for node in nodes:
            name = unique_node_name(node, counts)
            node_dict[name] = node

        if not isinstance(nodes[-1], Output):
            node_dict["output"] = Output(output_type=nodes[-1].output_type)

        names = list(node_dict)
        for i in range(len(names) - 1):
            edges.append((names[i], names[i + 1]))

        return NIRGraph(
            nodes=node_dict,
            edges=edges,
            type_check=type_check,
        )

    def __post_init__(self):
        self._update_input_output_types()

        # Assign the metadata attribute if left unset to avoid issues with serialization
        if not isinstance(self.metadata, dict):
            self.metadata = {}

    def _update_input_output_types(self):
        input_node_keys = [
            k for k, node in self.nodes.items() if isinstance(node, Input)
        ]
        self.input_type = (
            {
                node_key: self.nodes[node_key].input_type["input"]
                for node_key in input_node_keys
            }
            if len(input_node_keys) > 0
            else None
        )
        output_node_keys = [
            k for k, node in self.nodes.items() if isinstance(node, Output)
        ]
        self.output_type = {
            node_key: self.nodes[node_key].output_type["output"]
            for node_key in output_node_keys
        }

    def to_dict(self) -> dict[str, Any]:
        # Not built from NIRNode.to_dict: asdict() would deep-copy every node,
        # weights included, only for the copy to be replaced by the node dicts.
        ret = {
            f.name: copy.deepcopy(getattr(self, f.name))
            for f in fields(self)
            if f.name not in ("input_type", "output_type", "nodes")
        }
        ret["nodes"] = {k: n.to_dict() for k, n in self.nodes.items()}
        ret["type"] = type(self).__name__
        return ret

    @classmethod
    def from_dict(cls, kwargs: dict[str, Any]) -> "NIRGraph":
        from . import dict2NIRNode

        kwargs_local = kwargs.copy()  # Copy the input to avoid overwriting attributes

        # Assert that we have nodes and edges
        assert "nodes" in kwargs, "The incoming dictionary must hade a 'nodes' entry"
        assert "edges" in kwargs, "The incoming dictionary must hade a 'edges' entry"
        # Assert that the type is well-formed
        if "type" in kwargs:
            assert kwargs["type"] == "NIRGraph", (
                "You are calling NIRGraph.from_dict with a different type "
                f"{kwargs['type']}. Either remove the entry or use <Specific NIRNode>.from_dict, such as Input.from_dict"
            )
        kwargs_local["type"] = "NIRGraph"

        # Forward type_check to the subgraphs, which would otherwise be checked
        # by default even when the caller disabled type checking
        type_check = kwargs_local.get("type_check", True)
        kwargs_local["nodes"] = {
            k: dict2NIRNode(
                {**n, "type_check": type_check} if n.get("type") == "NIRGraph" else n
            )
            for k, n in kwargs_local["nodes"].items()
        }
        # h5py deserializes edges into a numpy array of type bytes and dtype=object,
        # hence using ensure_str here
        kwargs_local["edges"] = [
            (ensure_str(a), ensure_str(b)) for a, b in kwargs_local["edges"]
        ]
        return super().from_dict(kwargs_local)

    def _node_edges(self) -> list[tuple[str, str]]:
        """Edges with ports stripped, i.e. (src_node, dst_node)."""
        return [(src.split(".")[0], dst.split(".")[0]) for src, dst in self.edges]

    def _to_port_edge(self, src_node: str, dst_node: str) -> Edge:
        """Turn a node-level edge into node.port form using each node's single port."""
        src_port = next(iter(self.nodes[src_node].output_type))
        dst_port = next(iter(self.nodes[dst_node].input_type))
        return f"{src_node}.{src_port}", f"{dst_node}.{dst_port}"

    def validate_structure(self):
        """Validate the structural integrity of the graph.

        Checks that all edge endpoints reference existing nodes and flags duplicate
        edges. Called at the start of infer_types() so that structural problems surface
        as clear errors rather than confusing type inference failures.

        Raises ValueError with a specific message for each violation.
        """
        node_keys = set(self.nodes.keys())

        for src, dst in self._node_edges():
            if src not in node_keys:
                raise ValueError(
                    f"Edge ({src!r}, {dst!r}) references source node "
                    f"{src!r} which does not exist in the graph. "
                    f"Available nodes: {sorted(node_keys)}"
                )
            if dst not in node_keys:
                raise ValueError(
                    f"Edge ({src!r}, {dst!r}) references destination node "
                    f"{dst!r} which does not exist in the graph. "
                    f"Available nodes: {sorted(node_keys)}"
                )

        edge_set = set()
        for edge in self.edges:
            edge_tuple = (edge[0], edge[1])
            if edge_tuple in edge_set:
                raise ValueError(f"Duplicate edge: ({edge[0]!r}, {edge[1]!r})")
            edge_set.add(edge_tuple)

        # Fan-in: an input port may be driven by at most one edge (decision pending).
        dsts = [dst for _, dst in self.edges]
        collisions = sorted({d for d in dsts if dsts.count(d) > 1})
        if collisions:
            raise ValueError(f"Input ports receive more than one edge: {collisions}")

        for name, node in self.nodes.items():
            if isinstance(node, NIRGraph):
                try:
                    node.validate_structure()
                except ValueError as e:
                    raise ValueError(f"In subgraph {name!r}: {e}") from e

    def check_types(self):
        """Check that all nodes in the graph have input and output types.

        Will raise ValueError if any node has no input or output type, or if the types
        are inconsistent.
        """
        for edge in self._node_edges():
            pre_node = self.nodes[edge[0]]
            post_node = self.nodes[edge[1]]

            if isinstance(post_node, NIRGraph):
                post_node.check_types()

            # make sure all types are defined
            undef_out_type = pre_node.output_type is None or any(
                v is None for v in pre_node.output_type.values()
            )
            if undef_out_type:
                raise ValueError(f"pre node {edge[0]} has no output type")
            undef_in_type = post_node.input_type is None or any(
                v is None for v in post_node.input_type.values()
            )
            if undef_in_type:
                raise ValueError(f"post node {edge[1]} has no input type")

            # make sure the length of types is equal
            if len(pre_node.output_type) != len(post_node.input_type):
                pre_repr = f"len({edge[0]}.output)={len(pre_node.output_type)}"
                post_repr = f"len({edge[1]}.input)={len(post_node.input_type)}"
                raise ValueError(f"type length mismatch: {pre_repr} -> {post_repr}")

            # make sure the type values match up
            if len(pre_node.output_type.keys()) == 1:
                post_input_type = next(iter(post_node.input_type.values()))
                pre_output_type = next(iter(pre_node.output_type.values()))
                if not np.array_equal(post_input_type, pre_output_type):
                    pre_repr = f"{edge[0]}.output: {pre_output_type}"
                    post_repr = f"{edge[1]}.input: {post_input_type}"
                    raise ValueError(f"type mismatch: {pre_repr} -> {post_repr}")
            else:
                raise NotImplementedError(
                    "multiple input/output types not supported yet"
                )
        return True

    def infer_types(self):
        """Infer the types of all nodes in this graph. Will modify the input_type and
        output_type of nodes in the graph as needed. Assumes that the input_type of the
        graph is set. Moves from the input nodes to the output nodes. Raises ValueError
        if types are inconsistent.

        Assumes that all input types are of form: {'input': ...} and all output types are of form:
        {'output': ...}.

        Currently supports the inference of output types for Conv1d, Conv2d, SumPool2d,
        AvgPool2d, and Flatten nodes.
        """
        if not self.nodes:
            return

        self.validate_structure()
        edges = self._node_edges()

        # Ensure all graph inputs flow through an Input node
        all_node_keys = set(self.nodes.keys())
        destination_nodes = {edge[1] for edge in edges}
        root_nodes = all_node_keys - destination_nodes

        new_nodes: dict[str, NIRNode] = {}
        new_edges: Edges = []

        for node_key in root_nodes:
            node = self.nodes[node_key]
            if not isinstance(node, Input):
                # This is a root node that is not an Input node.
                # It must have its input_type defined to create a preceding Input node.
                undef_input_type = node.input_type is None or any(
                    v is None for v in node.input_type.values()
                )
                if undef_input_type:
                    raise ValueError(
                        f"Root node '{node_key}' of type {type(node).__name__} is not an "
                        f"Input node and has no defined input_type. Cannot infer graph input."
                    )

                # Prepend an Input node
                input_node_name = f"input_{node_key}"
                i = 0
                original_name = input_node_name
                while input_node_name in self.nodes or input_node_name in new_nodes:
                    input_node_name = f"{original_name}_{i}"
                    i += 1

                new_input_node = Input(input_type=node.input_type)
                new_nodes[input_node_name] = new_input_node
                new_edges.append((input_node_name, node_key))
            else:
                undef_input_type = node.input_type is None or any(
                    v is None for v in node.input_type.values()
                )
                if undef_input_type:
                    raise ValueError(
                        f"Input node '{node_key}' has no defined input_type. Cannot infer graph without input types."
                    )

        if new_nodes:
            self.nodes.update(new_nodes)
            edges.extend(new_edges)

        # Start type inference from input nodes
        ready = [e for e in edges if e[0] in self.inputs]
        if len(ready) == 0:
            raise ValueError(
                "Failed to start type inference: No input nodes found. "
                "This may be due to a cyclic dependency at the graph's input. "
                "Please add an `Input` node manually to define an entry point, "
                "or disable type checking (`type_check=False`)."
            )

        seen = {e[0] for e in ready}
        while len(ready) > 0:
            pre_key, post_key = ready.pop()
            pre_node = self.nodes[pre_key]
            post_node = self.nodes[post_key]

            if isinstance(post_node, NIRGraph):
                post_node.infer_types()

            # check if post input_type needs to be defined
            undef_post_input_type = post_node.input_type is None or any(
                v is None for v in post_node.input_type.values()
            )
            type_mismatch = any(
                [
                    len(post_node.input_type) != len(pre_node.output_type),
                    not np.array_equal(
                        np.array(list(pre_node.output_type.values())),
                        np.array(list(post_node.input_type.values())),
                    ),
                ]
            )
            if undef_post_input_type:
                # define post input_type to be the same as pre output_type
                post_node.input_type = {
                    k.replace("output", "input"): v
                    for k, v in pre_node.output_type.items()
                }
            elif type_mismatch:
                # set post input_type to be the same as pre output_type
                pre_repr = (
                    f"{pre_key}.output: {np.array(list(pre_node.output_type.values()))}"
                )
                post_repr = (
                    f"{post_key}.input: {np.array(list(post_node.input_type.values()))}"
                )
                raise ValueError(
                    f"Type inference error: type mismatch: {pre_repr} -> {post_repr}"
                )

            # make sure that output nodes have output_type = input_type
            if isinstance(post_node, Output):
                post_node.output_type = {
                    k.replace("input", "output"): v
                    for k, v in post_node.input_type.items()
                }

            # check if post output_type needs to be defined
            undef_post_output_type = post_node.output_type is None or any(
                v is None for v in post_node.output_type.values()
            )
            if undef_post_output_type:
                # define post output_type
                if isinstance(post_node, (Conv1d, Conv2d)):
                    if isinstance(post_node, Conv1d):
                        post_node.input_shape = post_node.input_type["input"][1]
                    else:
                        post_node.input_shape = tuple(post_node.input_type["input"][1:])
                    output_shape = calculate_conv_output(
                        post_node.input_shape,
                        post_node.padding,
                        post_node.dilation,
                        post_node.weight.shape[2:],
                        post_node.stride,
                    )
                    output_type = np.array([post_node.weight.shape[0], *output_shape])
                    post_node.output_type = {"output": output_type}

                elif isinstance(post_node, (SumPool2d, AvgPool2d)):
                    output_shape = calculate_conv_output(
                        pre_node.output_type["output"][1:],
                        post_node.padding,
                        1,
                        post_node.kernel_size,
                        post_node.stride,
                    )
                    output_type = np.array(
                        [post_node.input_type["input"][0], *output_shape]
                    )
                    post_node.output_type = {"output": output_type}

                elif isinstance(post_node, Flatten):
                    post_node.output_type = {
                        "output": calc_flatten_output(
                            post_node.input_type["input"],
                            post_node.start_dim,
                            post_node.end_dim,
                        )
                    }
                    n_inputs = np.prod(post_node.input_type["input"])
                    n_outputs = np.prod(post_node.output_type["output"])
                    assert (
                        n_inputs == n_outputs
                    ), "Flatten must not change the number of elements"

            seen.add(post_key)
            ready += [e for e in edges if e[0] == post_key and e[1] not in seen]

        # Ensure all graph outputs flow through an Output node
        all_node_keys = set(self.nodes.keys())
        source_nodes = {edge[0] for edge in edges}
        leaf_nodes = all_node_keys - source_nodes

        if not leaf_nodes:
            raise ValueError(
                "Type inference failed: No output nodes found. "
                "This may be due to a cyclic dependency at the graph's output. "
                "Please add an `Output` node manually to define an exit point, "
                "or disable type checking (`type_check=False`)."
            )

        new_nodes: dict[str, NIRNode] = {}
        new_edges: Edges = []

        for node_key in leaf_nodes:
            node = self.nodes[node_key]
            if not isinstance(node, Output):
                # This is a leaf node that is not an Output node.
                # It must have its output_type defined to create a succeeding Output
                # node.
                undef_output_type = node.output_type is None or any(
                    v is None for v in node.output_type.values()
                )
                if undef_output_type:
                    # This should not happen if type inference was successful
                    raise ValueError(
                        f"Leaf node '{node_key}' of type {type(node).__name__} "
                        "is not an Output node and has no defined output_type. "
                        "Cannot infer graph output."
                    )

                # Append an Output node
                output_node_name = f"output_{node_key}"
                i = 0
                original_name = output_node_name
                while output_node_name in self.nodes or output_node_name in new_nodes:
                    output_node_name = f"{original_name}_{i}"
                    i += 1

                new_output_node = Output(output_type=node.output_type)
                new_nodes[output_node_name] = new_output_node
                new_edges.append((node_key, output_node_name))

        if new_nodes:
            self.nodes.update(new_nodes)
            edges.extend(new_edges)

        self.edges = [self._to_port_edge(s, d) for s, d in edges]
        self._update_input_output_types()


@dataclass(eq=False)
class Input(NIRNode):
    """Input Node.

    This is a virtual node, which allows feeding in data into the graph.
    """

    # Shape of incoming data. Overrides the keyword-only input_type from
    # NIRNode so it can be passed positionally as the node's defining argument.
    input_type: Types

    def __post_init__(self):
        self.input_type = parse_shape_argument(self.input_type, "input")
        self.output_type = {"output": self.input_type["input"]}

    def to_dict(self) -> dict[str, Any]:
        ret = super().to_dict()
        ret["shape"] = self.input_type["input"]
        return ret

    @classmethod
    def from_dict(cls, node: dict[str, Any]) -> "NIRNode":
        node["input_type"] = {"input": node["shape"]}
        del node["shape"]
        return super().from_dict(node)


@dataclass(eq=False)
class Output(NIRNode):
    """Output Node.

    Defines an output of the graph.
    """

    # Type of outgoing data. Overrides the keyword-only output_type from
    # NIRNode so it can be passed positionally
    output_type: Types

    def __post_init__(self):
        self.output_type = parse_shape_argument(self.output_type, "output")
        self.input_type = {"input": self.output_type["output"]}

    def to_dict(self) -> dict[str, Any]:
        ret = super().to_dict()
        ret["shape"] = self.output_type["output"]
        return ret

    @classmethod
    def from_dict(cls, node: dict[str, Any]) -> "NIRNode":
        node["output_type"] = {"output": node["shape"]}
        del node["shape"]
        return super().from_dict(node)


@dataclass(eq=False)
class Identity(NIRNode):
    """Identity Node.

    This is a virtual node, which allows for the identity operation.
    """

    # Shape of incoming data. Overrides the keyword-only input_type from
    # NIRNode so it can be passed positionally
    input_type: Types

    def __post_init__(self):
        self.output_type = self.input_type

    def to_dict(self) -> dict[str, Any]:
        ret = super().to_dict()
        ret["shape"] = self.output_type["output"]
        return ret

    @classmethod
    def from_dict(cls, node: dict[str, Any]) -> "NIRNode":
        return super().from_dict(node)
