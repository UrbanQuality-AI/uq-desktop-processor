"""OSM attribute normalization utilities and topology-level classification rules."""

from typing import Any, Literal

type OnewayDirection = Literal["forward", "reverse", "both"]
type TopologyGroup = tuple[int, bool, bool]
type RoadToken = tuple[str, str]


def _is_truthy(value: Any) -> bool:
    """
    Check whether a value represents a commonly used truthy OSM value.

    The comparison is case-insensitive and accepts numeric and textual forms

    :param value: Value to interpret as a boolean.
    :return: True when the value represents an affirmative state.

    Example::
        In: _is_truthy("yes")
        Out: True
    """
    # Accept common OSM / CSV affirmative forms, including Polish "tak".
    return str(value).strip().lower() in {"1", "1.0", "true", "yes", "y"}


def _normalize_text(value: Any, default: str = "") -> str:
    """
    Convert an attribute value to normalized text with a safe fallback.

    Missing values and common textual null forms such as ``nan``, ``none``,
    and ``null`` are replaced with the provided default.

    :param value: Value to normalize.
    :param default: Text returned when the value is missing or null-like.
    :return: Stripped string representation or the default value.

    Example::
        In: _normalize_text(None, "unknown")
        Out: "unknown"
    """
    if value is None:
        return default

    # Treat common textual nulls as missing attributes.
    normalized_value = str(value).strip()
    return default if normalized_value.lower() in {"nan", "none", "null"} else normalized_value


def _parse_oneway_direction(value: Any, junction: Any = "", highway: Any = "") -> OnewayDirection:
    """
    Normalize an OSM ``oneway`` attribute to a routing direction.

    Explicit values are mapped to ``forward``, ``reverse``, or ``both``.
    Missing values on roundabouts and motorway-class roads are treated as
    forward-only according to common OSM semantics.

    :param value: Raw OSM ``oneway`` attribute.
    :param junction: Optional OSM ``junction`` attribute.
    :param highway: Optional OSM ``highway`` attribute.
    :return: ``forward``, ``reverse``, or ``both``.

    Example::
        In: _parse_oneway_direction("yes")
        Out: "forward"
    """
    normalized_oneway = _normalize_text(value).lower()

    # Explicit OSM oneway values.
    if normalized_oneway in {"1", "yes", "true", "t", "tak", "y"}:
        return "forward"
    if normalized_oneway in {"-1", "reverse", "backward"}:
        return "reverse"
    if normalized_oneway in {"0", "no", "false", "n"}:
        return "both"

    # Some OSM road types are implicitly one-way when no explicit value exists.
    if not normalized_oneway:
        normalized_junction = _normalize_text(junction).lower()
        normalized_highway = _normalize_text(highway).lower()

        if normalized_junction in {"roundabout", "circular"} or normalized_highway in {
            "motorway",
            "motorway_link",
        }:
            return "forward"

    # Default to bidirectional travel when direction is unspecified.
    return "both"


def _get_row_value(row: Any, key: str, default: Any = "") -> Any:
    """
    Read an attribute from a mapping-like row, including pandas Series.

    :param row: Mapping or pandas Series holding OSM attributes.
    :param key: Attribute name to read.
    :param default: Value returned when the attribute is missing or NaN.
    :return: Attribute value, or ``default`` when absent.

    Example::
        In: _get_row_value({"highway": "residential"}, "highway")
        Out: "residential"
    """
    # Support both mapping lookups and pandas Series indexing.
    try:
        value = row[key]
    except (KeyError, TypeError, IndexError):
        if hasattr(row, "get"):
            return row.get(key, default)
        return default

    if value is None:
        return default

    # pandas uses NaN for missing values; treat it like an absent attribute.
    try:
        if value != value:  # noqa: PLR0124 - NaN check
            return default
    except (TypeError, ValueError):
        pass

    return value


def _get_topology_group(row: Any) -> TopologyGroup:
    """
    Determine the topological level of an OSM road feature.

    The group combines the numeric OSM layer with bridge and tunnel flags.
    Features in different groups should generally not connect at simple
    geometric crossings.

    :param row: Mapping-like road feature containing OSM attributes.
    :return: Tuple ``(layer, is_bridge, is_tunnel)``.

    Example::
        In: _get_topology_group({"layer": "1", "bridge": "yes"})
        Out: (1, True, False)
    """
    # Layer is often stored as text; fall back to ground level on parse errors.
    raw_layer = _normalize_text(_get_row_value(row, "layer", "0"), "0")

    try:
        topology_layer = int(float(raw_layer))
    except (TypeError, ValueError):
        topology_layer = 0

    normalized_bridge = _normalize_text(_get_row_value(row, "bridge", "")).lower()
    normalized_tunnel = _normalize_text(_get_row_value(row, "tunnel", "")).lower()

    # Any non-negative bridge/tunnel tag counts as a vertical separator.
    is_bridge = bool(normalized_bridge) and normalized_bridge not in {"0", "no", "false", "none"}
    is_tunnel = bool(normalized_tunnel) and normalized_tunnel not in {"0", "no", "false", "none"}

    return topology_layer, is_bridge, is_tunnel


def _get_road_token(row: Any) -> RoadToken:
    """
    Build a stable identifying token for a road feature.

    The road name is preferred when available. Otherwise common OSM identifier
    fields are checked before falling back to generated source identifiers.

    :param row: Mapping-like road feature containing OSM attributes.
    :return: Tuple containing identifier type and normalized identifier value.

    Example::
        In: _get_road_token({"name": "Main Street"})
        Out: ("name", "Main Street")
    """
    # Prefer the human-readable road name when present.
    road_name = _normalize_text(_get_row_value(row, "name", ""))
    if road_name:
        return "name", road_name

    # Prefer original OSM identifiers before generated processing identifiers.
    for identifier_field in ("osm_id", "osmid", "way_id", "id"):
        identifier_value = _normalize_text(_get_row_value(row, identifier_field, ""))
        if identifier_value:
            return identifier_field, identifier_value

    # Last resort: pipeline-generated source / base identifiers.
    fallback_identifier = _normalize_text(_get_row_value(row, "source_id", _get_row_value(row, "base_id", "?")))
    return "source", fallback_identifier
