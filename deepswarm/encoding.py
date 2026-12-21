"""Shared encoding schema and decoding helpers for DeepSwarm topologies."""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

SKELETON: Tuple[str, ...] = (
    "conv2d",
    "pool2d",
    "conv2d",
    "pool2d",
    "flatten",
    "dense",
    "dense",
)


@dataclass(frozen=True)
class Dimension:
    """One choice dimension tied to a specific layer occurrence and parameter."""

    layer_index: int
    layer_type: str
    param: str
    source_param: str
    values: tuple


def _output_param(layer_type: str, param: str) -> str:
    """Map a search-space parameter name to its canonical topology key."""
    if layer_type == "pool2d" and param == "type":
        return "pool_type"
    return param


class EncodingSchema:
    """Per-occurrence encoding between coordinates, choices and topologies."""

    def __init__(self, search_space: dict, skeleton: Sequence[str] = SKELETON):
        self.search_space = search_space
        self.skeleton = tuple(skeleton)

        dimensions: List[Dimension] = []
        fixed: Dict[int, Dict[str, Any]] = {}

        for layer_index, layer_type in enumerate(self.skeleton):
            params = search_space.get(layer_type)
            if not isinstance(params, dict):
                continue
            for source_param, values in params.items():
                if not isinstance(values, (list, tuple)) or len(values) == 0:
                    continue
                param = _output_param(layer_type, source_param)
                if len(values) == 1:
                    fixed.setdefault(layer_index, {})[param] = values[0]
                    continue
                dimensions.append(
                    Dimension(
                        layer_index=layer_index,
                        layer_type=layer_type,
                        param=param,
                        source_param=source_param,
                        values=tuple(values),
                    )
                )

        self.dimensions: Tuple[Dimension, ...] = tuple(dimensions)
        self.fixed: Dict[int, Dict[str, Any]] = fixed

    @property
    def dimension_count(self) -> int:
        return len(self.dimensions)

    @property
    def space_size(self) -> int:
        size = 1
        for dimension in self.dimensions:
            size *= len(dimension.values)
        return size

    def decode(self, position: Sequence[float]) -> List[dict]:
        """Decode continuous coordinates in [0, 1] into a fresh topology."""
        indices = []
        for i, dimension in enumerate(self.dimensions):
            u = float(position[i])
            if math.isnan(u):
                u = 0.0
            elif u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0
            index = min(int(u * len(dimension.values)), len(dimension.values) - 1)
            indices.append(index)
        return self._build_topology(indices)

    def decode_choices(self, choices: Sequence[int]) -> List[dict]:
        """Decode a sequence of choice indices into a fresh topology."""
        indices = []
        for i, dimension in enumerate(self.dimensions):
            choice = int(choices[i])
            if choice < 0 or choice >= len(dimension.values):
                raise ValueError(
                    f"Choice {choice} out of range for dimension {i} "
                    f"({dimension.layer_type}.{dimension.param})"
                )
            indices.append(choice)
        return self._build_topology(indices)

    def encode_choices(self, topology: Sequence[dict]) -> Tuple[int, ...]:
        """Encode a canonical topology back into per-occurrence choice indices."""
        choices = []
        for i, dimension in enumerate(self.dimensions):
            if dimension.layer_index >= len(topology):
                raise ValueError(
                    f"Topology is missing layer index {dimension.layer_index} "
                    f"for dimension {i} ({dimension.layer_type}.{dimension.param})"
                )
            node = topology[dimension.layer_index]
            value = node.get(dimension.param)
            try:
                index = dimension.values.index(value)
            except ValueError as exc:
                raise ValueError(
                    f"Value {value!r} is not valid for dimension {i} "
                    f"({dimension.layer_type}.{dimension.param})"
                ) from exc
            choices.append(index)
        return tuple(choices)

    def legacy_topology_map(self) -> List[dict]:
        """Return the legacy topology-map representation of choice dimensions."""
        return [
            {
                "layer_type": dimension.layer_type,
                "param": dimension.source_param,
                "values": list(dimension.values),
            }
            for dimension in self.dimensions
        ]

    def _build_topology(self, indices: Sequence[int]) -> List[dict]:
        nodes: List[dict] = [{"type": layer_type} for layer_type in self.skeleton]
        for layer_index, params in self.fixed.items():
            nodes[layer_index].update(params)
        for dimension, index in zip(self.dimensions, indices):
            nodes[dimension.layer_index][dimension.param] = dimension.values[index]
        return nodes


class EncodingMixin:
    """Compatibility mixin providing shared decoding to continuous optimizers."""

    def _init_encoding(self, search_space: dict) -> None:
        self._encoding = EncodingSchema(search_space)
        self.topology_map = self._encoding.legacy_topology_map()
        self.dimensions = self._encoding.dimension_count

    def _discretize_position(self, position: Sequence[float]) -> List[dict]:
        return self._encoding.decode(position)

    def _create_topology_map(self):
        schema = EncodingSchema(getattr(self, "search_space", {}))
        return schema.legacy_topology_map(), schema.dimension_count
