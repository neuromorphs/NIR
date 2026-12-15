from typing import NewType

import numpy as np

from .node import NIRNode

# Port map
NodeName = NewType("NodeName", np.ndarray)
PortName = NewType("PortName", np.ndarray)
PortShape = NewType("PortShape", np.ndarray)
PortIndex = NewType("PortIndex", np.ndarray)
Ports = dict[PortName, PortShape]

# Edges
Edge = tuple[
    NodeName,
    NodeName,
    list[tuple[tuple[PortName, list[PortIndex]], tuple[PortName, list[PortIndex]]]],
]
Edges = list[Edge]

# Nodes are uniquely named computational units
Nodes = dict[NodeName, "NIRNode"]
# Types is a dict mapping strings to tensor shapes
Types = dict[str, np.ndarray]
