"""Authenticate local OTLP writers and discover their isolated training sources."""

from __future__ import annotations

import hmac
import json
import re
from pathlib import Path

from .spool import private_dir

INBOX = "team-otlp"
_MEMBER = re.compile("[a-z0-9][a-z0-9_-]{0,63}")


def authorized(header, token):
    return bool(token) and hmac.compare_digest(
        header.encode(), b"Bearer " + token.encode()
    )


def _credentials(raw):
    try:
        pairs = json.loads(raw, object_pairs_hook=lambda items: tuple(items))
    except (ValueError, RecursionError):
        raise ValueError("Invalid DRAFTFIT_TEAM_TOKENS JSON.") from None
    if not isinstance(pairs, tuple) or not pairs:
        raise ValueError("Set DRAFTFIT_TEAM_TOKENS to a non-empty JSON object.")
    aliases, tokens = set(), set()
    for name, token in pairs:
        if not _MEMBER.fullmatch(name) or name in aliases:
            raise ValueError(
                "Use unique lowercase member IDs (letters, digits, dash, underscore)."
            )
        if (
            not isinstance(token, str)
            or not re.fullmatch(r"[!-~]{32,256}", token)
            or token in tokens
        ):
            raise ValueError(
                "Give each team member a distinct 32–256 character bearer token."
            )
        aliases.add(name)
        tokens.add(token)
    return pairs


def team_destination(root, raw):
    """Bind credentials only at startup. The sender never supplies a filesystem path."""
    members = _credentials(raw)
    inbox = private_dir(root / INBOX)
    routes = [(token, private_dir(inbox / name)) for name, token in members]

    def destination(header):
        selected = None
        for token, path in routes:
            if authorized(header, token):
                selected = path
        return selected

    return destination


def check_member_path(path: Path, contributor):
    """Enforce the inbox owner for a folder, a file and resolved aliases."""
    path = path.resolve(strict=True)
    if path.name == INBOX or (path / INBOX).is_dir():
        raise ValueError("Use --team or register individual member folders.")
    for parent in path.parents:
        if parent.name == INBOX:
            member = path.relative_to(parent).parts[0]
            if not _MEMBER.fullmatch(member) or contributor != member:
                raise ValueError(
                    "Match the registered team folder with its contributor ID."
                )


def team_sources(root: Path):
    inbox = root.expanduser() / INBOX
    if not inbox.is_dir():
        raise ValueError("Select a team receiver's output directory.")
    members = []
    for folder in sorted(private_dir(inbox).iterdir()):
        if not _MEMBER.fullmatch(folder.name) or not folder.is_dir():
            raise ValueError("Unexpected entry in the team inbox.")
        path = private_dir(folder).resolve(strict=True)
        members.append(dict(kind="otel", path=str(path), contributor=folder.name))
    if not members:
        raise ValueError("No registered team folders.")
    return members
