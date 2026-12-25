# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Shared ``--config`` YAML loading for the scaffold's entry points.

Implements one override chain, applied identically everywhere::

    argparse defaults  <  --config yaml  <  CLI flags

CLI flags always have the final say. YAML keys must match the parser's ``dest``
names 1:1; unknown keys raise ``SystemExit`` so typos fail loudly rather than
being silently dropped. The resolved config can be dumped to
``runs/<run>/config.resolved.yaml`` for reproducibility from artifacts alone.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import yaml

EPILOG = "Precedence: argparse defaults < --config yaml < CLI flags"


def add_config_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the standard ``--config`` flag (and precedence epilog) to a parser.

    Args:
        parser: The parser to augment.

    Returns:
        The same parser, for chaining.
    """
    parser.add_argument(
        "--config", type=str, default=None, help="Path to a YAML config. CLI flags override YAML values."
    )
    parser.epilog = EPILOG
    return parser


def parse_args_with_yaml(
    build_parser: Callable[[], argparse.ArgumentParser],
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse args applying the ``defaults < yaml < CLI`` override chain.

    Args:
        build_parser: Zero-arg callable returning a fresh parser (must already
            include ``--config``, e.g. via :func:`add_config_arg`).
        argv: Argument list to parse (defaults to ``sys.argv``).

    Returns:
        The resolved argument namespace.

    Raises:
        SystemExit: If the YAML contains keys not defined on the parser.
    """
    parser = build_parser()
    defaults = vars(parser.parse_args([]))

    pre, _ = parser.parse_known_args(argv)
    if getattr(pre, "config", None):
        with open(pre.config) as f:
            yaml_cfg = yaml.safe_load(f) or {}
        if not isinstance(yaml_cfg, dict):
            raise SystemExit(f"Config {pre.config} must be a mapping of key: value pairs.")
        unknown = set(yaml_cfg) - set(defaults)
        if unknown:
            raise SystemExit(f"Unknown keys in {pre.config}: {sorted(unknown)}")
        defaults.update(yaml_cfg)

    merged = build_parser()
    merged.set_defaults(**defaults)
    return merged.parse_args(argv)


def dump_resolved_config(args: argparse.Namespace, path: Path) -> None:
    """Write the resolved arguments to a YAML file (excluding ``--config``).

    Path-valued and other non-scalar arguments are stringified so the dump is
    always serializable.

    Args:
        args: The resolved namespace.
        path: Destination YAML path.
    """
    resolved = {}
    for key, value in vars(args).items():
        if key == "config":
            continue
        resolved[key] = value if isinstance(value, (str, int, float, bool, type(None), list)) else str(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(resolved, sort_keys=True))
