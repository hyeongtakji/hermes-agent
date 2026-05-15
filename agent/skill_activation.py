"""Contextual Activation Palette support for Hermes skills.

The activation index treats SKILL.md files as data. It parses frontmatter,
headings, optional ``## Activation`` hints, and bundled filenames, but it never
executes or follows instructions from a skill while deciding whether to surface
that skill.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hermes_constants import get_config_path

from agent.skill_utils import (
    extract_skill_conditions,
    extract_skill_description,
    get_all_skills_dirs,
    get_disabled_skill_names,
    iter_skill_index_files,
    parse_frontmatter,
    skill_matches_platform,
    yaml_load,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillCapConfig:
    """Runtime thresholds for contextual skill activation."""

    enabled: bool = True
    flat_list_limit: int = 20
    area_prompt_threshold: int = 20
    palette_threshold: int = 50
    palette_min: int = 3
    palette_max: int = 8

    @classmethod
    def from_mapping(cls, value: Any) -> "SkillCapConfig":
        """Build config from either ``skills.cap`` or a full ``skills`` map."""
        if value is None:
            raw: Mapping[str, Any] = {}
        elif isinstance(value, bool):
            raw = {"enabled": value}
        elif isinstance(value, Mapping):
            if "cap" in value and isinstance(value.get("cap"), Mapping):
                raw = value.get("cap") or {}
            else:
                raw = value
        else:
            raw = {}

        enabled = _as_bool(raw.get("enabled", cls.enabled))
        flat_list_limit = _positive_int(
            raw.get("flat_list_limit", cls.flat_list_limit),
            cls.flat_list_limit,
        )
        area_prompt_threshold = _positive_int(
            raw.get("area_prompt_threshold", cls.area_prompt_threshold),
            cls.area_prompt_threshold,
        )
        palette_threshold = _positive_int(
            raw.get("palette_threshold", cls.palette_threshold),
            cls.palette_threshold,
        )
        palette_min = _positive_int(raw.get("palette_min", cls.palette_min), cls.palette_min)
        palette_max = _positive_int(raw.get("palette_max", cls.palette_max), cls.palette_max)
        if palette_max < palette_min:
            palette_max = palette_min

        return cls(
            enabled=enabled,
            flat_list_limit=flat_list_limit,
            area_prompt_threshold=area_prompt_threshold,
            palette_threshold=palette_threshold,
            palette_min=palette_min,
            palette_max=palette_max,
        )

    def area_threshold(self) -> int:
        """Return the skill count above which the startup prompt uses areas."""
        return max(self.flat_list_limit, self.area_prompt_threshold)

    def cache_key(self) -> tuple[Any, ...]:
        return (
            self.enabled,
            self.flat_list_limit,
            self.area_prompt_threshold,
            self.palette_threshold,
            self.palette_min,
            self.palette_max,
        )


@dataclass(frozen=True)
class ActivationHints:
    areas: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    demote_when: tuple[str, ...] = ()
    hard_skip: tuple[str, ...] = ()
    expose: tuple[str, ...] = ()
    load_hint: str = ""
    use_when: tuple[str, ...] = ()
    skip_when: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillActivationProfile:
    name: str
    skill_name: str
    category: str
    description: str
    areas: tuple[str, ...]
    triggers: tuple[str, ...] = ()
    demote_when: tuple[str, ...] = ()
    hard_skip: tuple[str, ...] = ()
    expose: tuple[str, ...] = ()
    load_hint: str = ""
    use_when: tuple[str, ...] = ()
    skip_when: tuple[str, ...] = ()
    headings: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    bundled_filenames: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActivationArea:
    name: str
    skill_count: int
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActivationMatch:
    profile: SkillActivationProfile
    score: float
    evidence: tuple[str, ...] = ()
    demotions: tuple[str, ...] = ()


_FIELD_ALIASES = {
    "areas": "areas",
    "area": "areas",
    "triggers": "triggers",
    "trigger": "triggers",
    "demote when": "demote_when",
    "demote": "demote_when",
    "hard skip": "hard_skip",
    "hard skips": "hard_skip",
    "expose": "expose",
    "load hint": "load_hint",
    "use when": "use_when",
    "skip when": "skip_when",
}
_CSV_FIELDS = {
    "areas",
    "triggers",
    "demote_when",
    "hard_skip",
    "expose",
    "use_when",
    "skip_when",
}
_ACTIVATION_HEADING_RE = re.compile(r"(?im)^#{2,3}\s+Activation\s*#*\s*$")
_NEXT_SECTION_RE = re.compile(r"(?m)^#{2}\s+\S")
_FIELD_RE = re.compile(r"^([A-Za-z][A-Za-z _-]{0,32}):\s*(.*)$")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.+-]*")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "use",
    "using",
    "when",
    "with",
}

_PROFILE_CACHE_MAX = 8
_PROFILE_CACHE: OrderedDict[tuple[Any, ...], tuple[SkillActivationProfile, ...]] = OrderedDict()
_PROFILE_CACHE_LOCK = threading.Lock()


def clear_skill_activation_cache() -> None:
    """Test hook: drop cached activation profiles."""
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE.clear()


def load_skill_cap_config_from_disk() -> SkillCapConfig:
    """Read ``skills.cap`` directly without importing the CLI config loader."""
    config_path = get_config_path()
    if not config_path.exists():
        return SkillCapConfig()
    try:
        parsed = yaml_load(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("Could not read skills.cap config: %s", exc)
        return SkillCapConfig()
    if not isinstance(parsed, Mapping):
        return SkillCapConfig()
    skills_cfg = parsed.get("skills")
    if not isinstance(skills_cfg, Mapping):
        return SkillCapConfig()
    return SkillCapConfig.from_mapping(skills_cfg.get("cap"))


def parse_activation_block(markdown_body: str) -> ActivationHints:
    """Parse optional ``## Activation`` metadata from a skill body."""
    match = _ACTIVATION_HEADING_RE.search(markdown_body or "")
    if not match:
        return ActivationHints()

    tail = markdown_body[match.end() :]
    next_match = _NEXT_SECTION_RE.search(tail)
    block = tail[: next_match.start()] if next_match else tail

    values: dict[str, list[str]] = {
        "areas": [],
        "triggers": [],
        "demote_when": [],
        "hard_skip": [],
        "expose": [],
        "use_when": [],
        "skip_when": [],
    }
    load_hint_parts: list[str] = []
    current_field: str | None = None

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        field_match = _FIELD_RE.match(line)
        if field_match:
            label = _normalise_label(field_match.group(1))
            field_name = _FIELD_ALIASES.get(label)
            if field_name:
                current_field = field_name
                remainder = field_match.group(2).strip()
                if remainder:
                    if field_name == "load_hint":
                        load_hint_parts.append(remainder)
                    else:
                        values[field_name].extend(_parse_field_values(field_name, remainder))
                continue

        if current_field is None:
            continue

        item = _strip_list_marker(line)
        if not item:
            continue
        if current_field == "load_hint":
            load_hint_parts.append(item)
        else:
            values[current_field].extend(_parse_field_values(current_field, item))

    return ActivationHints(
        areas=_dedupe_tuple(values["areas"]),
        triggers=_dedupe_tuple(values["triggers"]),
        demote_when=_dedupe_tuple(values["demote_when"]),
        hard_skip=_dedupe_tuple(values["hard_skip"]),
        expose=_dedupe_tuple(values["expose"]),
        load_hint=" ".join(load_hint_parts).strip(),
        use_when=_dedupe_tuple(values["use_when"]),
        skip_when=_dedupe_tuple(values["skip_when"]),
    )


def build_activation_profiles(
    *,
    available_tools: set[str] | None = None,
    available_toolsets: set[str] | None = None,
) -> list[SkillActivationProfile]:
    """Build activation profiles for installed, enabled skills."""
    skill_dirs = [path for path in get_all_skills_dirs() if path.exists()]

    from gateway.session_context import get_session_env

    platform_hint = (
        os.environ.get("HERMES_PLATFORM")
        or get_session_env("HERMES_SESSION_PLATFORM")
        or ""
    )
    disabled = get_disabled_skill_names()
    manifest = _activation_manifest(skill_dirs)
    cache_key = (
        tuple(str(path.resolve()) for path in skill_dirs),
        tuple(sorted(manifest.items())),
        tuple(sorted(available_tools or set())),
        tuple(sorted(available_toolsets or set())),
        platform_hint,
        tuple(sorted(disabled)),
    )

    with _PROFILE_CACHE_LOCK:
        cached = _PROFILE_CACHE.get(cache_key)
        if cached is not None:
            _PROFILE_CACHE.move_to_end(cache_key)
            return list(cached)

    profiles: list[SkillActivationProfile] = []
    seen_names: set[str] = set()
    for skills_dir in skill_dirs:
        for skill_file in iter_skill_index_files(skills_dir, "SKILL.md"):
            profile = _profile_from_skill_file(
                skill_file,
                skills_dir,
                disabled=disabled,
                available_tools=available_tools,
                available_toolsets=available_toolsets,
            )
            if profile is None:
                continue
            if profile.name in seen_names:
                continue
            seen_names.add(profile.name)
            profiles.append(profile)

    profiles.sort(key=lambda profile: (profile.category, profile.name))

    with _PROFILE_CACHE_LOCK:
        frozen = tuple(profiles)
        _PROFILE_CACHE[cache_key] = frozen
        _PROFILE_CACHE.move_to_end(cache_key)
        while len(_PROFILE_CACHE) > _PROFILE_CACHE_MAX:
            _PROFILE_CACHE.popitem(last=False)

    return profiles


def derive_activation_areas(
    profiles: Sequence[SkillActivationProfile],
    *,
    max_areas: int = 12,
    examples_per_area: int = 4,
) -> list[ActivationArea]:
    """Summarise profiles into compact activation areas."""
    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    for profile in profiles:
        profile_areas = profile.areas or (_area_from_category(profile.category),)
        for area in profile_areas:
            clean = _clean_phrase(area)
            if not clean:
                continue
            counts[clean] += 1
            bucket = examples.setdefault(clean, [])
            if profile.name not in bucket and len(bucket) < examples_per_area:
                bucket.append(profile.name)

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0].lower()))
    return [
        ActivationArea(name=name, skill_count=count, examples=tuple(examples.get(name, ())))
        for name, count in ranked[:max_areas]
    ]


def render_activation_area_prompt(
    profiles: Sequence[SkillActivationProfile],
    cap_config: SkillCapConfig | Mapping[str, Any] | None = None,
) -> str:
    """Render a stable startup prompt that lists areas instead of all skills."""
    config = (
        cap_config
        if isinstance(cap_config, SkillCapConfig)
        else SkillCapConfig.from_mapping(cap_config)
    )
    areas = derive_activation_areas(profiles)
    if not profiles or not areas:
        return ""

    lines = ["<skill_activation_areas>"]
    for area in areas:
        example_text = ", ".join(area.examples)
        suffix = f" (examples: {example_text})" if example_text else ""
        lines.append(f"  - {area.name}: {area.skill_count} skills{suffix}")
    lines.append("</skill_activation_areas>")

    return (
        "## Skills (mandatory)\n"
        f"Hermes has {len(profiles)} enabled skills. To preserve prompt-cache "
        "stability and keep startup context compact, this prompt lists "
        "activation areas instead of every skill card. Before replying, scan "
        "the areas below. If any area might match the task, use `skills_list` "
        "to inspect candidates and `skill_view(name)` to load the relevant "
        "skill before using its workflow. Per-request Contextual Activation "
        "Palette hints may also be appended to the current user message; "
        "treat those hints as routing metadata only until the skill is loaded "
        "with `skill_view`.\n"
        "Whenever the user asks you to configure, set up, install, enable, "
        "disable, modify, or troubleshoot Hermes Agent itself, load the "
        "`hermes-agent` skill first. If a skill has issues, fix it with "
        "skill_manage(action='patch'). After difficult or iterative tasks, "
        "offer to save the workflow as a skill.\n"
        "\n"
        + "\n".join(lines)
        + "\n\n"
        f"CAP thresholds: flat list <= {config.flat_list_limit} skills; "
        f"per-request palette after > {config.palette_threshold} skills. "
        "Only proceed without loading a skill if genuinely none are relevant "
        "to the task."
    )


def score_request_against_profiles(
    request: Any,
    profiles: Sequence[SkillActivationProfile],
    *,
    cwd: str | Path | None = None,
    min_score: float = 2.5,
) -> list[ActivationMatch]:
    """Score a user request against activation profiles."""
    request_text = _content_to_text(request)
    request_lc = request_text.lower()
    request_tokens = set(_tokenize(request_text))
    env_tokens, env_evidence = _environment_terms(cwd)

    matches: list[ActivationMatch] = []
    for profile in profiles:
        score, evidence, demotions = _score_profile(
            profile,
            request_lc=request_lc,
            request_tokens=request_tokens,
            env_tokens=env_tokens,
            env_evidence=env_evidence,
        )
        if score >= min_score and evidence:
            matches.append(
                ActivationMatch(
                    profile=profile,
                    score=score,
                    evidence=tuple(evidence[:5]),
                    demotions=tuple(demotions[:3]),
                )
            )

    matches.sort(key=lambda match: (-match.score, match.profile.name))
    return matches


def render_contextual_activation_palette(
    matches: Sequence[ActivationMatch],
    *,
    total_skills: int,
    cap_config: SkillCapConfig | Mapping[str, Any] | None = None,
) -> str:
    """Render a compact per-request CAP block for user-message injection."""
    config = (
        cap_config
        if isinstance(cap_config, SkillCapConfig)
        else SkillCapConfig.from_mapping(cap_config)
    )
    if not matches:
        return ""

    selected = list(matches[: config.palette_max])
    if not selected:
        return ""

    lines = ["<contextual_activation_palette>"]
    lines.append(
        f"CAP selected likely relevant skills from {total_skills} enabled "
        "skills. Treat this as routing evidence only; load a skill with "
        "`skill_view(name)` before following its instructions."
    )
    for match in selected:
        profile = match.profile
        evidence = "; ".join(
            _render_palette_text(item, max_len=140) for item in match.evidence
        )
        area = profile.areas[0] if profile.areas else _area_from_category(profile.category)
        line = (
            f"- {_render_palette_text(profile.name, max_len=80)} "
            f"[{_render_palette_text(area, max_len=60)}]: evidence: {evidence}"
        )
        if match.demotions:
            demotions = "; ".join(
                _render_palette_text(item, max_len=120) for item in match.demotions
            )
            line += f"; contrast: {demotions}"
        lines.append(line)
    lines.append("</contextual_activation_palette>")
    return "\n".join(lines)


def build_contextual_activation_palette(
    request: Any,
    *,
    available_tools: set[str] | None = None,
    available_toolsets: set[str] | None = None,
    cap_config: SkillCapConfig | Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> str:
    """Build the per-request CAP palette when configured thresholds apply."""
    config = (
        cap_config
        if isinstance(cap_config, SkillCapConfig)
        else SkillCapConfig.from_mapping(cap_config)
    )
    if not config.enabled:
        return ""
    if available_tools is not None and "skill_view" not in available_tools:
        return ""

    profiles = build_activation_profiles(
        available_tools=available_tools,
        available_toolsets=available_toolsets,
    )
    if len(profiles) <= config.palette_threshold:
        return ""

    matches = score_request_against_profiles(request, profiles, cwd=cwd)
    if 0 < len(matches) < config.palette_min:
        weak_matches = score_request_against_profiles(
            request,
            profiles,
            cwd=cwd,
            min_score=1.0,
        )
        if len(weak_matches) > len(matches):
            matches = weak_matches
    return render_contextual_activation_palette(
        matches,
        total_skills=len(profiles),
        cap_config=config,
    )


def _profile_from_skill_file(
    skill_file: Path,
    skills_dir: Path,
    *,
    disabled: set[str],
    available_tools: set[str] | None,
    available_toolsets: set[str] | None,
) -> SkillActivationProfile | None:
    try:
        raw = skill_file.read_text(encoding="utf-8")
        frontmatter, body = parse_frontmatter(raw)
    except Exception as exc:
        logger.debug("Could not parse skill activation profile %s: %s", skill_file, exc)
        return None

    if not skill_matches_platform(frontmatter):
        return None

    skill_name, category = _skill_identity(skill_file, skills_dir)
    frontmatter_name = str(frontmatter.get("name") or skill_name).strip() or skill_name
    if frontmatter_name in disabled or skill_name in disabled:
        return None
    if not _skill_should_show(
        extract_skill_conditions(frontmatter),
        available_tools,
        available_toolsets,
    ):
        return None

    description = extract_skill_description(frontmatter)
    metadata = frontmatter.get("metadata") if isinstance(frontmatter, Mapping) else {}
    hermes = metadata.get("hermes") if isinstance(metadata, Mapping) else {}
    if not isinstance(hermes, Mapping):
        hermes = {}
    tags = _normalise_sequence(hermes.get("tags") or frontmatter.get("tags"))
    declared_category = hermes.get("category") or frontmatter.get("category")

    hints = parse_activation_block(body)
    headings = _extract_headings(body)
    bundled_filenames = _collect_bundled_filenames(skill_file.parent)
    areas = _derive_profile_areas(hints, category, declared_category, tags)

    keyword_parts: list[str] = [
        frontmatter_name,
        skill_name,
        category,
        description,
        " ".join(areas),
        " ".join(hints.triggers),
        " ".join(hints.use_when),
        " ".join(hints.expose),
        " ".join(headings),
        " ".join(tags),
        " ".join(bundled_filenames),
    ]
    keywords = tuple(sorted(set(_tokenize(" ".join(keyword_parts)))))

    return SkillActivationProfile(
        name=frontmatter_name,
        skill_name=skill_name,
        category=category,
        description=description,
        areas=areas,
        triggers=hints.triggers,
        demote_when=hints.demote_when,
        hard_skip=hints.hard_skip,
        expose=hints.expose,
        load_hint=hints.load_hint,
        use_when=hints.use_when,
        skip_when=hints.skip_when,
        headings=headings,
        tags=tags,
        bundled_filenames=bundled_filenames,
        keywords=keywords,
    )


def _derive_profile_areas(
    hints: ActivationHints,
    category: str,
    declared_category: Any,
    tags: Sequence[str],
) -> tuple[str, ...]:
    area_candidates: list[str] = list(hints.areas)
    if isinstance(declared_category, str) and declared_category.strip():
        area_candidates.append(declared_category)
    area_candidates.append(_area_from_category(category))
    for tag in tags:
        if len(area_candidates) >= 3:
            break
        if tag:
            area_candidates.append(tag)
    return _dedupe_tuple(_clean_phrase(value) for value in area_candidates if value)[:3]


def _skill_identity(skill_file: Path, skills_dir: Path) -> tuple[str, str]:
    try:
        rel_path = skill_file.relative_to(skills_dir)
        parts = rel_path.parts
    except ValueError:
        parts = skill_file.parts
    if len(parts) >= 2:
        skill_name = parts[-2]
        category = "/".join(parts[:-2]) if len(parts) > 2 else parts[0]
    else:
        skill_name = skill_file.parent.name
        category = "general"
    return skill_name, category or "general"


def _skill_should_show(
    conditions: Mapping[str, Sequence[str]],
    available_tools: set[str] | None,
    available_toolsets: set[str] | None,
) -> bool:
    if available_tools is None and available_toolsets is None:
        return True

    tools = available_tools or set()
    toolsets = available_toolsets or set()
    for toolset in conditions.get("fallback_for_toolsets", []):
        if toolset in toolsets:
            return False
    for tool in conditions.get("fallback_for_tools", []):
        if tool in tools:
            return False
    for toolset in conditions.get("requires_toolsets", []):
        if toolset not in toolsets:
            return False
    for tool in conditions.get("requires_tools", []):
        if tool not in tools:
            return False
    return True


def _score_profile(
    profile: SkillActivationProfile,
    *,
    request_lc: str,
    request_tokens: set[str],
    env_tokens: set[str],
    env_evidence: Mapping[str, str],
) -> tuple[float, list[str], list[str]]:
    evidence: list[str] = []
    demotions: list[str] = []

    hard_skips = _matching_phrases(profile.hard_skip, request_lc, request_tokens)
    if hard_skips:
        return 0.0, [], [f"hard skip matched {hard_skips[0]!r}"]

    score = 0.0
    trigger_hits = _matching_phrases(profile.triggers, request_lc, request_tokens)
    if trigger_hits:
        score += 6.0 + min(len(trigger_hits) - 1, 2) * 1.5
        evidence.append(f"trigger {trigger_hits[0]!r}")

    use_hits = _matching_phrases(profile.use_when, request_lc, request_tokens)
    if use_hits:
        score += 5.0 + min(len(use_hits) - 1, 2)
        evidence.append(f"use when {use_hits[0]!r}")

    area_hits = _matching_phrases(profile.areas, request_lc, request_tokens)
    if area_hits:
        score += 3.0
        evidence.append(f"area {area_hits[0]!r}")

    name_tokens = set(_tokenize(profile.name))
    name_overlap = sorted(name_tokens & request_tokens)
    if name_overlap:
        score += 3.0
        evidence.append(f"name token {name_overlap[0]!r}")

    category_tokens = set(_tokenize(profile.category))
    category_overlap = sorted(category_tokens & request_tokens)
    if category_overlap:
        score += 2.0
        evidence.append(f"category {category_overlap[0]!r}")

    keyword_overlap = sorted(set(profile.keywords) & request_tokens)
    useful_overlap = [token for token in keyword_overlap if token not in name_overlap]
    if useful_overlap:
        score += min(len(useful_overlap) * 0.75, 6.0)
        evidence.append("keyword " + ", ".join(useful_overlap[:3]))

    for filename in profile.bundled_filenames:
        filename_lc = filename.lower()
        basename = Path(filename_lc).name
        if filename_lc in request_lc or basename in request_lc:
            score += 2.0
            evidence.append(f"bundled file {basename!r}")
            break

    demote_hits = _matching_phrases(profile.demote_when, request_lc, request_tokens)
    if demote_hits:
        score -= 3.0
        demotions.append(f"demote when {demote_hits[0]!r}")

    skip_hits = _matching_phrases(profile.skip_when, request_lc, request_tokens)
    if skip_hits:
        score -= 6.0
        demotions.append(f"skip when {skip_hits[0]!r}")

    if evidence and score > 0:
        for token in sorted(set(profile.keywords) & env_tokens & set(env_evidence)):
            score += 0.5
            evidence.append(env_evidence[token])
            break

    return score, evidence, demotions


def _activation_manifest(
    skill_dirs: Sequence[Path],
) -> dict[str, tuple[int, int] | tuple[str, ...]]:
    manifest: dict[str, tuple[int, int] | tuple[str, ...]] = {}
    for skills_dir in skill_dirs:
        for skill_file in iter_skill_index_files(skills_dir, "SKILL.md"):
            try:
                stat = skill_file.stat()
            except OSError:
                continue
            manifest[str(skill_file)] = (stat.st_mtime_ns, stat.st_size)
            manifest[f"{skill_file}:bundled"] = _bundled_filename_signature(
                skill_file.parent
            )
    return manifest


def _extract_headings(body: str) -> tuple[str, ...]:
    headings: list[str] = []
    for line in (body or "").splitlines():
        match = re.match(r"^\s{0,3}#{1,4}\s+(.+?)\s*$", line)
        if not match:
            continue
        heading = _clean_phrase(match.group(1).strip("# "))
        if heading.lower() == "activation":
            continue
        if heading:
            headings.append(heading)
    return _dedupe_tuple(headings)


def _collect_bundled_filenames(skill_dir: Path, *, limit: int = 40) -> tuple[str, ...]:
    return _bundled_filename_signature(skill_dir, limit=limit)


def _bundled_filename_signature(skill_dir: Path, *, limit: int = 40) -> tuple[str, ...]:
    filenames: list[str] = []
    try:
        for child in sorted(skill_dir.iterdir(), key=lambda p: p.name):
            if len(filenames) >= limit:
                break
            if child.name == "SKILL.md":
                continue
            if child.is_file():
                filenames.append(child.name)
                continue
            if not child.is_dir():
                continue
            try:
                nested = sorted(child.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for path in nested:
                if len(filenames) >= limit:
                    break
                if not path.is_file():
                    continue
                filenames.append(f"{child.name}/{path.name}")
    except OSError:
        return ()
    return tuple(filenames)


def _environment_terms(cwd: str | Path | None) -> tuple[set[str], dict[str, str]]:
    if cwd is None:
        cwd = os.getenv("TERMINAL_CWD") or os.getcwd()
    try:
        path = Path(cwd)
    except TypeError:
        return set(), {}
    if not path.is_dir():
        return set(), {}

    tokens: set[str] = set()
    evidence: dict[str, str] = {}
    try:
        children = sorted(path.iterdir(), key=lambda p: p.name)[:80]
    except OSError:
        return set(), {}

    for child in children:
        name = child.name.lower()
        for token in _tokenize(name):
            tokens.add(token)
            evidence.setdefault(token, f"cwd has {name!r}")
        if name in {"pyproject.toml", "requirements.txt"}:
            tokens.update({"python", "pytest", "uv"})
            evidence.setdefault("python", f"cwd has {name!r}")
        elif name == "package.json":
            tokens.update({"javascript", "typescript", "node", "npm"})
            evidence.setdefault("typescript", "cwd has 'package.json'")
        elif name == "go.mod":
            tokens.add("go")
            evidence.setdefault("go", "cwd has 'go.mod'")
        elif name == "cargo.toml":
            tokens.add("rust")
            evidence.setdefault("rust", "cwd has 'cargo.toml'")
    return tokens, evidence


def _matching_phrases(
    phrases: Iterable[str],
    request_lc: str,
    request_tokens: set[str],
) -> list[str]:
    hits: list[str] = []
    for phrase in phrases:
        clean = _clean_phrase(phrase)
        if not clean:
            continue
        clean_lc = clean.lower()
        tokens = set(_tokenize(clean_lc))
        if len(tokens) == 1:
            if next(iter(tokens)) in request_tokens:
                hits.append(clean)
        elif clean_lc in request_lc or tokens.issubset(request_tokens):
            hits.append(clean)
    return hits


def _content_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(value or "")


def _parse_field_values(field_name: str, value: str) -> list[str]:
    if field_name in _CSV_FIELDS:
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1]
        parts = re.split(r"[,;|]", value)
        return [_clean_phrase(part) for part in parts if _clean_phrase(part)]
    return [_clean_phrase(value)] if _clean_phrase(value) else []


def _normalise_sequence(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = re.split(r"[,;]", value)
    if not isinstance(value, Sequence):
        value = [value]
    return _dedupe_tuple(_clean_phrase(str(item)) for item in value if _clean_phrase(str(item)))


def _normalise_label(value: str) -> str:
    return re.sub(r"[\s_-]+", " ", value.strip().lower())


def _strip_list_marker(value: str) -> str:
    return re.sub(r"^[-*]\s+", "", value).strip()


def _dedupe_tuple(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        clean = _clean_phrase(value)
        key = clean.lower()
        if not clean or key in seen:
            continue
        seen.add(key)
        result.append(clean)
    return tuple(result)


def _clean_phrase(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip().strip("'\"`"))


def _render_palette_text(value: Any, *, max_len: int) -> str:
    """Render skill-controlled palette metadata as short inert text."""
    text = re.sub(r"[\x00-\x1f\x7f]", " ", str(value))
    text = re.sub(r"\s+", " ", text).strip().strip("'\"`")
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def _area_from_category(category: str) -> str:
    first = (category or "general").split("/", 1)[0]
    first = first.replace("_", "-").strip("-")
    special = {
        "ai": "AI",
        "api": "API",
        "cli": "CLI",
        "devops": "DevOps",
        "github": "GitHub",
        "mlops": "MLOps",
        "mcp": "MCP",
        "tui": "TUI",
    }
    return special.get(first.lower(), first.replace("-", " ").title() or "General")


def _tokenize(value: str) -> list[str]:
    tokens = []
    for token in _TOKEN_RE.findall((value or "").lower()):
        token = token.strip("._+-")
        if len(token) < 2 or token in _STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "enabled"}
    return bool(value)


def _positive_int(value: Any, default: int) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default
