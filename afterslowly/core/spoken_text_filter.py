"""Streaming and single-shot plain-spoken-text filter for TTS broadcast hygiene.

Single source of truth for:
- ``SILENT_REPLY_TOKEN`` and ``StreamingSilentTokenGuard`` (zero-latency suppression
  of ``[SILENT]`` responses)
- ``StreamingSpokenTextCleaner`` (streaming Markdown, code fence, path/command inline
  code, file link, URL, table, heading, list marker, and non-spoken HTML/UI/artifact
  filtering while preserving meaningful line breaks for low-latency clause chunking)
- ``StreamingSpokenTextFilter`` (unified streaming facade combining silent-token guard
  and spoken-text cleaner)
- ``clean_spoken_text`` and ``has_speakable_text``
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import html
import re

SILENT_REPLY_TOKEN = "[SILENT]"

_MAX_MARKDOWN_HOLD_CHARS = 2048
_MAX_INLINE_CODE_HOLD_CHARS = 512
_MAX_TABLE_HOLD_CHARS = 512

# Generic HTML/XML/LLM tags whose entire inner content is non-spoken.
# Harness-specific tags (e.g. T3/Antigravity UI or prompt tags) should be
# injected via `extra_blocked_tags` / `extra_blocked_tag_prefixes`.
DEFAULT_BLOCKED_TAG_NAMES: frozenset[str] = frozenset(
    {
        "script",
        "style",
        "svg",
        "table",
        "details",
        "pre",
        "code",
        "video",
        "audio",
        "iframe",
        "canvas",
        "noscript",
        "template",
        "thinking",
        "thought",
        "reasoning",
        "scratchpad",
        "tool_call",
        "tool_response",
        "tool-call",
        "tool-response",
        "function_calls",
        "function_call",
        "invoke",
        "parameter",
        "artifact",
        "system-reminder",
        "system_message",
    }
)
DEFAULT_BLOCKED_TAG_PREFIXES: frozenset[str] = frozenset()
DEFAULT_URL_SCHEMES: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "ftp",
        "file",
        "ws",
        "wss",
    }
)

# Backwards-compatible internal alias.
_BLOCKED_TAG_NAMES = DEFAULT_BLOCKED_TAG_NAMES

# Tags that separate blocks/lines when stripped inline so adjacent words don't glue together.
_BREAK_HTML_TAGS = frozenset(
    {
        "br",
        "hr",
        "p",
        "div",
        "li",
        "tr",
        "td",
        "th",
        "blockquote",
        "section",
        "article",
        "header",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }
)

_ONLY_SPACES_RE = re.compile(r"^[ \t]+$")
_FENCE_OPEN_BT_RE = re.compile(r"^[ \t]*(`{3,})[^`\n]*$")
_FENCE_OPEN_TILDE_RE = re.compile(r"^[ \t]*(~{3,})[^\n]*$")
_INCOMPLETE_FENCE_PREFIX_RE = re.compile(r"^[ \t]*(?:`{1,2}|~{1,2})$")
_PIPE_LINE_START_RE = re.compile(r"^[ \t]*\|")
_TABLE_SEP_RE = re.compile(
    r"^[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)*\|?|:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?)[ \t]*$"
)
_TABLE_SEP_PARTIAL_RE = re.compile(r"^[ \t|:\-]*$")
_HR_OR_UNDERLINE_RE = re.compile(r"^[ \t]*([-*_=─━═·])(?:[ \t]*\1){2,}[ \t]*$")
_INCOMPLETE_HR_PREFIX_RE = re.compile(
    r"^[ \t]*(?:[-*_=─━═·]|([-*_=─━═·])(?:[ \t]*\1)+[ \t]*|:?-{2,}:?[ \t|:\-]*)$"
)

_BLOCKQUOTE_PREFIX_RE = re.compile(
    r"^[ \t]*(?:>[ \t]*)+(?:\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*)?",
    re.IGNORECASE,
)
_INCOMPLETE_BLOCKQUOTE_RE = re.compile(
    r"^[ \t]*(?:>[ \t]*)+(?:$|\[(?:![A-Za-z]*)?$)",
)
_ALERT_MARKER_RE = re.compile(
    r"(?i)(?:^|(?<=\s))\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*"
)

_HEADING_PREFIX_RE = re.compile(r"^[ \t]{0,3}#{1,6}(?:[ \t]+|$)")
_INCOMPLETE_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}$")
_HEADING_TRAILING_HASH_RE = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")

_LIST_MARKER_RE = re.compile(
    r"^[ \t]*(?:[-*+•◦▪▫‣⁃]|\d{1,3}[.)]|\(\d{1,3}\))[ \t]+(?:\[[ xX]\][ \t]+)?"
)
_STANDALONE_CHECKBOX_RE = re.compile(r"^[ \t]*\[[ xX]\][ \t]+")
_INCOMPLETE_LIST_PREFIX_RE = re.compile(
    r"^[ \t]*(?:[-*+•◦▪▫‣⁃]|(?:\d{1,3}[.)]?|\(\d{0,3}\)?)|(?:[-*+•◦▪▫‣⁃]|\d{1,3}[.)]|\(\d{1,3}\))[ \t]+\[(?:[ xX]?)?\]?)$"
)
_CHECKBOX_PREFIX_RE = re.compile(r"^\[[ xX]\][ \t]+")
_INCOMPLETE_CHECKBOX_RE = re.compile(r"^\[(?:[ xX]?)?\]?$")

_REF_DEF_LINE_RE = re.compile(r"^[ \t]*\[[^\]\n]+\]:[ \t]*\S")
_INCOMPLETE_REF_DEF_RE = re.compile(r"^[ \t]*\[[^\]\n]*\]?:?[ \t]*$")

# Single-line balanced bracket/paren fragments (linear-time, disjoint branches).
_MD_BRACKET_INNER = r"(?:\\.|[^\\\[\]\n]|\[(?:\\.|[^\\\[\]\n])*\])*"
_MD_PAREN_INNER = r"(?:\\.|[^\\()\n]|\((?:\\.|[^\\()\n])*\))*"
_MD_ANGLE_DEST = r"<[^>\n]+>(?:\s+[^)\n]*)?"
_MD_LINK_TARGET = (
    r"(?:"
    + _MD_ANGLE_DEST
    + r"|(?:[a-zA-Z][a-zA-Z0-9+.-]*://|(?:mailto|tel):|[a-zA-Z]:[/\\]|[/~#]|\.\.?/)"
    + _MD_PAREN_INNER
    + r"|[A-Za-z0-9._-]+(?:/[A-Za-z0-9._:@#?=&%~+-]+)+(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'))?[ \t]*"
    + r"|[A-Za-z0-9._-]+\.[A-Za-z][A-Za-z0-9]{0,7}(?:[:#?][^\s)\n]*)?(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'))?[ \t]*"
    + r")"
)
_MARKDOWN_IMAGE_RE = re.compile(
    rf"!\[{_MD_BRACKET_INNER}\]\((?:\s*{_MD_ANGLE_DEST}|{_MD_PAREN_INNER})\)"
)
_MARKDOWN_REF_IMAGE_RE = re.compile(
    rf"!\[{_MD_BRACKET_INNER}\]\[[^\]\n]*\]"
)
_MARKDOWN_LINK_RE = re.compile(
    rf"(?<!!)\[({_MD_BRACKET_INNER})\]\(\s*({_MD_LINK_TARGET})\)"
)
_MARKDOWN_REF_LINK_RE = re.compile(
    rf"(?<!!)\[({_MD_BRACKET_INNER})\]\[([^\]\n]+)\]"
)

_URL_BODY = r"(?:[^\s()\]>\"'，。！？；：、]|\([^\s()\]>\"'，。！？；：、]*\))+"
_RAW_WWW_URL_RE = re.compile(
    rf"(?<![A-Za-z0-9._-])\(?www\.[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/{_URL_BODY})?\)?",
    re.IGNORECASE,
)

_KNOWN_FILE_EXTS = (
    r"py|pyi|ts|tsx|js|jsx|mjs|cjs|md|mdx|json|jsonl|yaml|yml|toml|swift|rs|go|"
    r"java|kt|kts|c|cc|cpp|cxx|h|hpp|cs|rb|php|sh|bash|zsh|fish|css|scss|less|"
    r"html|htm|xml|sql|csv|tsv|txt|log|pdf|png|jpg|jpeg|gif|webp|svg|wav|mp3|"
    r"m4a|env|lock|cfg|ini|conf|diff|patch|plist|pbxproj|gradle|dockerfile"
)
_ABS_ROOT_SEGMENTS = (
    r"Users|home|tmp|var|etc|opt|usr|srv|mnt|media|private|Volumes|Applications|"
    r"Library|System|abs|path|workspace|root|app|data|src|repo|repos|projects"
)
_BARE_FILE_PATH_RE = re.compile(
    rf"(?:"
    rf"(?<![A-Za-z0-9_:/])/(?:{_ABS_ROOT_SEGMENTS})(?:/[^\s)\]>\"'，。！？；：、]+)+"
    rf"|(?<![A-Za-z0-9_:/])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+\.[A-Za-z][A-Za-z0-9]{{0,7}}(?:(?::\d+(?:-\d+)?)|(?:#L\d+(?:-L?\d+)?))?"
    rf"|(?<![A-Za-z0-9_])(?:\.{{1,2}}|~)/[A-Za-z0-9._/@#~:+%-]+"
    rf"|(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s)\]>\"'，。！？；：、]+"
    rf"|(?<![A-Za-z0-9_])[A-Za-z]:/(?:[A-Za-z0-9._-]+/)+[^\s)\]>\"'，。！？；：、]*"
    rf"|(?<![A-Za-z0-9_./:-])[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+\.(?:{_KNOWN_FILE_EXTS})(?:(?::\d+(?:-\d+)?)|(?:#L\d+(?:-L?\d+)?))?(?![A-Za-z0-9_])"
    rf")"
)
_TRAILING_PATH_RE = re.compile(
    rf"(?:"
    rf"(?<![A-Za-z0-9_:/])/(?:{_ABS_ROOT_SEGMENTS})(?:/[^\s)\]>\"'，。！？；：、]*)?"
    rf"|(?<![A-Za-z0-9_:/])/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._:#-]+"
    rf"|(?<![A-Za-z0-9_:/])/(?:[A-Za-z0-9._-]+/)+"
    rf"|(?<![A-Za-z0-9_])(?:\.{{1,2}}|~)/[^\s)\]>\"'，。！？；：、]*"
    rf"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s)\]>\"'，。！？；：、]*"
    rf"|(?<![A-Za-z0-9_./:-])[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]*)+(?:(?::\d*(?:-\d*)?)|(?:#L?\d*(?:-L?\d*)?))?"
    rf")$"
)

_FILE_LINK_TARGET_RE = re.compile(
    r"^(?:<)?(?:file://|/|~/|\.\.?/|[A-Za-z]:[/\\]|[A-Za-z0-9._-]+/[A-Za-z0-9._/@#~:+%-]+|[A-Za-z0-9._-]+\.(?:"
    + _KNOWN_FILE_EXTS
    + r")(?:[:#?]|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _UrlPatterns:
    autolink_re: re.Pattern[str]
    raw_url_re: re.Pattern[str]
    trailing_raw_url_re: re.Pattern[str]
    inline_code_url_re: re.Pattern[str]
    file_like_label_re: re.Pattern[str]
    link_label_url_re: re.Pattern[str]


def _normalize_lower_set(items: Iterable[str] | None) -> frozenset[str]:
    if not items:
        return frozenset()
    return frozenset(s.strip().lower() for s in items if isinstance(s, str) and s.strip())


@lru_cache(maxsize=32)
def _compile_url_patterns(schemes: tuple[str, ...]) -> _UrlPatterns:
    ordered = sorted(schemes, key=len, reverse=True)
    scheme_prefix = "(?:" + "|".join(re.escape(s) for s in ordered) + ")"
    colonless_hold = ["https?", "mailto"] + [re.escape(s) for s in ordered if "-" in s]
    colonless_prefix = "(?:" + "|".join(colonless_hold) + ")"

    autolink_re = re.compile(
        rf"<(?:{scheme_prefix}://|mailto:|tel:)[^>\s\n]+>",
        re.IGNORECASE,
    )
    raw_url_re = re.compile(
        rf"\(?(?:{scheme_prefix}://|mailto:){_URL_BODY}\)?",
        re.IGNORECASE,
    )
    trailing_raw_url_re = re.compile(
        rf"(?:(?<![A-Za-z0-9._-])\(?{scheme_prefix}:(?:/(?:/[^\s)\]>\"'，。！？；：、]*)?)?"
        rf"|(?<![A-Za-z0-9._-])\(?{colonless_prefix}"
        rf"|(?<![A-Za-z0-9._-])\(?mailto:[^\s)\]>\"'，。！？；：、]*"
        rf"|(?<![A-Za-z0-9._-])\(?www\.[^\s)\]>\"'，。！？；：、]*)$",
        re.IGNORECASE,
    )
    inline_code_url_re = re.compile(
        rf"^(?:{scheme_prefix}://|mailto:|www\.)\S+$",
        re.IGNORECASE,
    )
    file_like_label_re = re.compile(
        rf"^(?:"
        rf"(?:{scheme_prefix}://|mailto:|www\.)\S+"
        rf"|(?:[~/]|\.\.?/|[A-Za-z]:[/\\])\S+"
        rf"|[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?"
        rf"|[A-Za-z0-9._-]+\.(?:{_KNOWN_FILE_EXTS})(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?"
        rf")$",
        re.IGNORECASE,
    )
    link_label_url_re = re.compile(
        rf"^(?:{scheme_prefix}://|mailto:|www\.)",
        re.IGNORECASE,
    )
    return _UrlPatterns(
        autolink_re=autolink_re,
        raw_url_re=raw_url_re,
        trailing_raw_url_re=trailing_raw_url_re,
        inline_code_url_re=inline_code_url_re,
        file_like_label_re=file_like_label_re,
        link_label_url_re=link_label_url_re,
    )


_DEFAULT_URL_PATTERNS = _compile_url_patterns(tuple(sorted(DEFAULT_URL_SCHEMES)))
_PATH_OR_LINE_REF_LABEL_RE = re.compile(
    r"^(?:[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)?|[A-Za-z0-9._-]+\.[A-Za-z0-9]+(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?))$"
)

_HTML_ANCHOR_RE = re.compile(
    r"<a\b[^>]*\bhref\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))[^>]*>(.*?)</a>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(
    r"</?([A-Za-z][A-Za-z0-9:_-]*)(?:\s+[^<>]*)?\s*/?>"
)
_HTML_COMMENT_INLINE_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_ENTITY_RE = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]+|#\d+|#x[0-9A-Fa-f]+);")

_CITATION_BRACKET_RE = re.compile(
    r"(?:\s*\[\d+(?:\s*[-,–]\s*\d+)*\]|\s*【\d+(?:\s*[-,–]\s*\d+)*】|\s*\[\^[^\]\s\n]+\])"
)
_STAR_EMPHASIS_RE = re.compile(r"(?<!\s)\*(?!\s)|(?<=\s)\*(?=\S)|(?<=\S)\*(?=\s)")
_UNDER_EMPHASIS_RE = re.compile(
    r"(?<![A-Za-z0-9])_(?![A-Za-z0-9])|(?<![A-Za-z0-9])_(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])_(?![A-Za-z0-9])"
)
_ESCAPED_FORMAT_CHAR_RE = re.compile(r"\\([*_~`])")
_ESCAPED_MD_CHAR_RE = re.compile(r"\\([\\{}\[\]()#+\-.!|<>])")
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*\)|（\s*）|\[\s*\]|【\s*】")
_TRAILING_OPEN_PAREN_RE = re.compile(r"[ \t]*[（(][ \t]*$")
_INLINE_CODE_PLACEHOLDER_PREFIX = "\ue000IC"
_INLINE_CODE_PLACEHOLDER_SUFFIX = "\ue001"
_INLINE_CODE_PLACEHOLDER_RE = re.compile(r"\ue000IC(\d+)\ue001")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?，。！？；：、])")
_SPACE_AROUND_NEWLINE_RE = re.compile(r"[ \t]*\n[ \t]*")
_MULTI_NEWLINE_RE = re.compile(r"\n+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Matches an opening or closing HTML/XML tag at any position in a segment.
_HTML_EVENT_RE = re.compile(
    r"<!--|<([A-Za-z][A-Za-z0-9:_-]*)(?=\s|/?>)([^<>]*)>"
)

# Well-known spoken dot-brand names that should NOT be mistaken for `.js` filenames in inline code.
_SPOKEN_DOT_BRANDS = frozenset(
    {
        "node.js",
        "next.js",
        "vue.js",
        "nuxt.js",
        "react.js",
        "three.js",
        "express.js",
        "chart.js",
        "d3.js",
        "alpine.js",
        "ember.js",
        "electron.js",
        "p5.js",
        "tone.js",
        "reveal.js",
        "mermaid.js",
    }
)

_INLINE_CODE_PATH_RE = re.compile(
    rf"^(?:"
    rf"/(?:{_ABS_ROOT_SEGMENTS})(?:/[^\s]*)?"
    rf"|/[A-Za-z0-9._-]+/[A-Za-z0-9._/@#~:+%-]*"
    rf"|(?:\.{{1,2}}|~)/[^\s]+"
    rf"|[A-Za-z]:[\\/][^\s]*"
    rf"|[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*/"
    rf"|[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+\.[A-Za-z][A-Za-z0-9]{{0,7}}(?:(?::\d+(?:-\d+)?)|(?:#L\d+(?:-L?\d+)?))?"
    rf"|[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/[A-Za-z0-9._/@#~:+%-]+"
    rf"|[A-Za-z0-9._-]+\.(?:{_KNOWN_FILE_EXTS})(?:(?::\d+(?:-\d+)?)|(?:#L\d+(?:-L?\d+)?))?"
    rf"|[A-Za-z0-9._-]+\.[A-Za-z0-9]+(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)"
    rf"|\.(?:env|gitignore|gitmodules|dockerignore|editorconfig|prettierrc|eslintrc|npmrc|nvmrc|zshrc|bashrc|bash_profile|profile|htaccess)(?:\.[^\s]+)?"
    rf")$",
    re.IGNORECASE,
)

_DATE_SLASH_RE = re.compile(r"^\d{2,4}/\d{1,2}/\d{1,2}$")

_UNAMBIGUOUS_SHELL_COMMANDS = frozenset(
    {
        "git",
        "gh",
        "uv",
        "pip",
        "pip3",
        "pipx",
        "python",
        "python3",
        "pytest",
        "mypy",
        "ruff",
        "flake8",
        "uvicorn",
        "gunicorn",
        "poetry",
        "conda",
        "npm",
        "npx",
        "pnpm",
        "yarn",
        "bun",
        "deno",
        "tsc",
        "eslint",
        "prettier",
        "cargo",
        "rustc",
        "rustup",
        "javac",
        "mvn",
        "gradle",
        "swiftc",
        "xcodebuild",
        "xcrun",
        "clang",
        "gcc",
        "g++",
        "cmake",
        "bazel",
        "docker",
        "docker-compose",
        "podman",
        "kubectl",
        "helm",
        "terraform",
        "ansible",
        "gcloud",
        "aws",
        "sqlite3",
        "psql",
        "mysql",
        "redis-cli",
        "mongosh",
        "brew",
        "apt",
        "apt-get",
        "dpkg",
        "yum",
        "dnf",
        "pacman",
        "apk",
        "systemctl",
        "journalctl",
        "launchctl",
        "bash",
        "zsh",
        "fish",
        "tmux",
        "nvim",
        "vim",
        "nano",
        "curl",
        "wget",
        "ssh",
        "scp",
        "sftp",
        "rsync",
        "sudo",
        "chmod",
        "chown",
        "mkdir",
        "rmdir",
        "rm",
        "cp",
        "mv",
        "ls",
        "cd",
        "pwd",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "sed",
        "awk",
        "xargs",
        "tar",
        "gzip",
        "gunzip",
        "unzip",
        "jq",
        "yq",
        "lsof",
        "pkill",
        "killall",
        "nohup",
        "pbcopy",
        "pbpaste",
        "shasum",
        "sha256sum",
        "echo",
        "printf",
        "export",
        "unset",
    }
)

_SUBCOMMAND_SHELL_RULES: dict[str, frozenset[str]] = {
    "go": frozenset(
        {
            "run",
            "build",
            "test",
            "mod",
            "get",
            "install",
            "fmt",
            "vet",
            "env",
            "tool",
            "generate",
            "doc",
            "clean",
        }
    ),
    "swift": frozenset({"build", "test", "run", "package", "format"}),
    "make": frozenset(
        {"build", "test", "clean", "install", "all", "check", "lint", "run", "dev", "dist"}
    ),
}

_SHELL_PROMPT_PREFIX_RE = re.compile(r"^[$%]\s+\S+")
_SHELL_OPERATOR_RE = re.compile(r"(?:\s(?:&&|\|\||\|)\s|;\s+\S|(?:\s|^)(?:>>|2>&1)\b|\$\()")
_SHELL_ENV_PREFIX_RE = re.compile(r"^[A-Z_][A-Z0-9_]*=\S+\s+\S+")
_SHELL_EXEC_PATH_CMD_RE = re.compile(r"^(?:\./|\.\./|~/|/)[^\s]+\s+\S+")
_SHELL_FLAG_TOKEN_RE = re.compile(
    r"^\S+(?:\s+\S+)*\s+--?[A-Za-z][A-Za-z0-9_-]*(?:=\S+)?(?:\s|$)"
)
_AMBIGUOUS_CMD_WITH_PATH_OR_NUM_RE = re.compile(
    r"^(?:cat|head|tail|find|touch|open|source|sh|node|sleep|kill|watch|sort|uniq|wc|cut|tr)\s+"
    r"(?:-|(?:[.~]?/|\.\./|[A-Za-z]:[\\/])|\S+\.(?:"
    + _KNOWN_FILE_EXTS
    + r")\b|\d+\b)"
)


def is_silent_token(text: str, *, token: str = SILENT_REPLY_TOKEN) -> bool:
    """Return True iff ``text`` (trimmed) matches the silent-skip sentinel token."""
    return (text or "").strip().upper() == token.strip().upper()


def has_speakable_text(text: str) -> bool:
    """Return True iff ``text`` contains at least one speakable alphanumeric character."""
    return bool(text) and any(ch.isalnum() for ch in text)


def _is_blocked_tag(
    name: str,
    *,
    blocked_tags: frozenset[str] = DEFAULT_BLOCKED_TAG_NAMES,
    blocked_tag_prefixes: frozenset[str] = DEFAULT_BLOCKED_TAG_PREFIXES,
) -> bool:
    lower = name.lower()
    if lower in blocked_tags:
        return True
    return any(lower.startswith(prefix) for prefix in blocked_tag_prefixes)


def _is_inline_code_path_or_command(
    code: str,
    *,
    url_patterns: _UrlPatterns = _DEFAULT_URL_PATTERNS,
    shell_commands: frozenset[str] = _UNAMBIGUOUS_SHELL_COMMANDS,
) -> bool:
    """Return True iff inline-code content looks like a file path, URL, or shell command."""
    s = code.strip()
    if not s:
        return True
    if s.lower() in _SPOKEN_DOT_BRANDS:
        return False
    if _DATE_SLASH_RE.match(s):
        return False
    if url_patterns.inline_code_url_re.match(s) or _INLINE_CODE_PATH_RE.match(s):
        return True
    if (
        _SHELL_PROMPT_PREFIX_RE.match(s)
        or _SHELL_OPERATOR_RE.search(s)
        or _SHELL_ENV_PREFIX_RE.match(s)
        or _SHELL_EXEC_PATH_CMD_RE.match(s)
        or _SHELL_FLAG_TOKEN_RE.match(s)
        or _AMBIGUOUS_CMD_WITH_PATH_OR_NUM_RE.match(s)
    ):
        return True
    parts = s.split()
    if len(parts) >= 2:
        cmd = parts[0]
        if cmd in shell_commands:
            return True
        subcmds = _SUBCOMMAND_SHELL_RULES.get(cmd)
        if subcmds is not None and parts[1] in subcmds:
            return True
        if (
            cmd.lower() not in _SPOKEN_DOT_BRANDS
            and not _DATE_SLASH_RE.match(cmd)
            and _INLINE_CODE_PATH_RE.match(cmd)
        ):
            return True
    return False


def _should_drop_link_label(
    label: str,
    target: str,
    *,
    url_patterns: _UrlPatterns = _DEFAULT_URL_PATTERNS,
    shell_commands: frozenset[str] = _UNAMBIGUOUS_SHELL_COMMANDS,
) -> bool:
    stripped = label.strip()
    if not stripped:
        return True
    # If the label is wrapped in inline code, unwrap and apply the inline-code policy.
    if stripped.startswith("`") and stripped.endswith("`") and len(stripped) >= 2:
        inner = stripped.strip("`").strip()
        if _is_inline_code_path_or_command(
            inner, url_patterns=url_patterns, shell_commands=shell_commands
        ):
            return True
        stripped = inner
    # Strip formatting markers to inspect underlying label text.
    plain_label = stripped.replace("**", "").replace("__", "").replace("~~", "").strip("*_ ")
    if not plain_label:
        return True
    # If label itself is a raw URL, always drop.
    if url_patterns.link_label_url_re.match(plain_label):
        return True
    # If label contains an explicit path or line reference (e.g. `backend/a.py` or `http.ts:42`), drop.
    if _PATH_OR_LINE_REF_LABEL_RE.match(plain_label):
        return True
    # If link target is a file link and label looks like a filename/path (e.g. `[prompts.py](/abs/prompts.py)`), drop.
    if _FILE_LINK_TARGET_RE.match(target.strip()) and url_patterns.file_like_label_re.match(
        plain_label
    ):
        return True
    return False


def _replace_markdown_link(
    match: re.Match[str],
    *,
    url_patterns: _UrlPatterns = _DEFAULT_URL_PATTERNS,
    shell_commands: frozenset[str] = _UNAMBIGUOUS_SHELL_COMMANDS,
) -> str:
    label = match.group(1)
    target = match.group(2)
    if _should_drop_link_label(
        label, target, url_patterns=url_patterns, shell_commands=shell_commands
    ):
        return ""
    return label


def _replace_markdown_ref_link(
    match: re.Match[str],
    *,
    url_patterns: _UrlPatterns = _DEFAULT_URL_PATTERNS,
    shell_commands: frozenset[str] = _UNAMBIGUOUS_SHELL_COMMANDS,
) -> str:
    label = match.group(1)
    if _should_drop_link_label(
        label, "file://ref", url_patterns=url_patterns, shell_commands=shell_commands
    ):
        return ""
    return label


def _replace_html_anchor(
    match: re.Match[str],
    *,
    url_patterns: _UrlPatterns = _DEFAULT_URL_PATTERNS,
    shell_commands: frozenset[str] = _UNAMBIGUOUS_SHELL_COMMANDS,
) -> str:
    href = match.group(1) or match.group(2) or match.group(3) or ""
    label = match.group(4) or ""
    if _should_drop_link_label(
        label, href, url_patterns=url_patterns, shell_commands=shell_commands
    ):
        return ""
    return label


def _replace_html_tag(match: re.Match[str]) -> str:
    tag_name = match.group(1).lower()
    if tag_name in _BREAK_HTML_TAGS:
        return " "
    return ""


def _strip_url_preserving_trailing_punct(match: re.Match[str]) -> str:
    token = match.group(0)
    # If the URL was wrapped in parentheses like `(https://example.com)`, strip the whole thing.
    if token.startswith("(") and token.endswith(")"):
        return ""
    # Preserve sentence-ending punctuation directly glued to a bare URL (e.g. `file:///tmp/raw.log.`).
    trailing = ""
    while token and token[-1] in ".,;:!?":
        trailing = token[-1] + trailing
        token = token[:-1]
    if token.startswith("("):
        return "(" + trailing
    return trailing


def _strip_path_preserving_trailing_punct(match: re.Match[str]) -> str:
    token = match.group(0)
    trailing = ""
    while token and token[-1] in ".,;:!?":
        trailing = token[-1] + trailing
        token = token[:-1]
    return trailing


def _inline_code_ranges(
    text: str, *, include_unclosed: bool = False
) -> list[tuple[int, int]]:
    """Return ``[(start, end), ...]`` byte ranges of inline-code spans in ``text``."""
    if "`" not in text:
        return []
    ranges: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        idx = text.find("`", i)
        if idx == -1:
            break
        j = idx
        while j < n and text[j] == "`":
            j += 1
        k = j - idx

        search_limit = text.find("\n\n", j)
        if search_limit == -1:
            search_limit = n

        pos = j
        found_end = -1
        while pos < search_limit:
            next_bt = text.find("`", pos, search_limit)
            if next_bt == -1:
                break
            end_bt = next_bt
            while end_bt < search_limit and text[end_bt] == "`":
                end_bt += 1
            if end_bt - next_bt == k:
                found_end = end_bt
                break
            pos = end_bt

        if found_end != -1:
            ranges.append((idx, found_end))
            i = found_end
        else:
            if (
                include_unclosed
                and n - idx <= _MAX_INLINE_CODE_HOLD_CHARS
                and "\n\n" not in text[idx:]
            ):
                ranges.append((idx, n))
                break
            i = j
    return ranges


def _pos_in_ranges(pos: int, ranges: list[tuple[int, int]]) -> bool:
    for start, end in ranges:
        if start <= pos < end:
            return True
        if pos < start:
            return False
    return False


def _extract_inline_code_spans(
    text: str,
    *,
    url_patterns: _UrlPatterns = _DEFAULT_URL_PATTERNS,
    shell_commands: frozenset[str] = _UNAMBIGUOUS_SHELL_COMMANDS,
) -> tuple[str, list[str]]:
    """Replace kept inline-code spans with placeholders and drop path/URL/command spans.

    Protecting kept inline-code terms behind private-use placeholders ensures
    subsequent HTML tag stripping, emphasis stripping, and empty-bracket cleanup
    cannot corrupt literal terms such as ``List<String>``, ``2*3=6``, or ``foo()``.
    """
    if "`" not in text:
        return text, []
    out: list[str] = []
    placeholders: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "`":
            j = text.find("`", i)
            if j == -1:
                out.append(text[i:])
                break
            out.append(text[i:j])
            i = j
            continue

        j = i
        while j < n and text[j] == "`":
            j += 1
        k = j - i

        search_limit = text.find("\n\n", j)
        if search_limit == -1:
            search_limit = n

        pos = j
        found_end = -1
        while pos < search_limit:
            next_bt = text.find("`", pos, search_limit)
            if next_bt == -1:
                break
            end_bt = next_bt
            while end_bt < search_limit and text[end_bt] == "`":
                end_bt += 1
            if end_bt - next_bt == k:
                found_end = end_bt
                break
            pos = end_bt

        if found_end != -1:
            inner = text[j : found_end - k].strip()
            if inner and not _is_inline_code_path_or_command(
                inner, url_patterns=url_patterns, shell_commands=shell_commands
            ):
                idx = len(placeholders)
                placeholders.append(inner.replace("`", ""))
                out.append(
                    f"{_INLINE_CODE_PLACEHOLDER_PREFIX}{idx}{_INLINE_CODE_PLACEHOLDER_SUFFIX}"
                )
            i = found_end
        else:
            # Stray unmatched backticks: drop only the backtick characters, keep prose.
            i = j
    return "".join(out), placeholders


def _strip_inline_code_spans(text: str, *, remove_all: bool = False) -> str:
    """Process complete `` `...` `` / `` ``...`` `` inline code spans in linear time.

    By default (``remove_all=False``), ONLY inline code spans that look like file
    paths, URLs, or shell commands are removed; normal inline code terms/words have
    their backticks stripped while keeping the spoken term intact.
    Any stray unmatched backtick sequence is stripped without dropping surrounding prose.
    """
    if "`" not in text:
        return text
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "`":
            j = text.find("`", i)
            if j == -1:
                out.append(text[i:])
                break
            out.append(text[i:j])
            i = j
            continue

        # Count opening backtick run length k
        j = i
        while j < n and text[j] == "`":
            j += 1
        k = j - i

        # Search for matching run of exactly k backticks before a blank line (\n\n)
        search_limit = text.find("\n\n", j)
        if search_limit == -1:
            search_limit = n

        pos = j
        found_end = -1
        while pos < search_limit:
            next_bt = text.find("`", pos, search_limit)
            if next_bt == -1:
                break
            end_bt = next_bt
            while end_bt < search_limit and text[end_bt] == "`":
                end_bt += 1
            if end_bt - next_bt == k:
                found_end = end_bt
                break
            pos = end_bt

        if found_end != -1:
            if not remove_all:
                inner = text[j : found_end - k].strip()
                if inner and not _is_inline_code_path_or_command(inner):
                    out.append(inner.replace("`", ""))
            i = found_end
        else:
            # Stray unmatched backticks: drop only the backtick characters, keep prose.
            i = j
    return "".join(out)


def _find_incomplete_inline_code(text: str) -> int:
    """Return index of an unclosed inline code span at the tail of ``text``, or ``len(text)``."""
    n = len(text)
    if "`" not in text:
        return n
    i = 0
    while i < n:
        idx = text.find("`", i)
        if idx == -1:
            return n
        j = idx
        while j < n and text[j] == "`":
            j += 1
        k = j - idx

        # Check for matching run of exactly k backticks
        pos = j
        found_end = -1
        while pos < n:
            next_bt = text.find("`", pos)
            if next_bt == -1:
                break
            end_bt = next_bt
            while end_bt < n and text[end_bt] == "`":
                end_bt += 1
            if end_bt - next_bt == k:
                found_end = end_bt
                break
            pos = end_bt

        if found_end != -1:
            i = found_end
            continue

        # Unclosed backtick run at idx
        if n - idx <= _MAX_INLINE_CODE_HOLD_CHARS and "\n\n" not in text[idx:]:
            return idx
        i = j
    return n


def _scan_bracket_construct(text: str, start: int, bracket_pos: int) -> tuple[str, int]:
    """Scan a potential ``![...](...)``, ``[...](...)``, ``[...][...]``, or ``![...][...]`` construct.

    Returns one of:
    - ``("complete", end_idx)``: construct (or standalone ``[...]`` not followed by ``(``/``[``) is complete.
    - ``("incomplete", start)``: construct may continue in a subsequent streaming chunk.
    - ``("not_construct", next_i)``: hit a newline before closing delimiter; resume scanning at ``next_i``.
    """
    n = len(text)
    depth = 0
    j = bracket_pos
    close_bracket = -1
    while j < n:
        c = text[j]
        if c == "\n":
            return ("not_construct", bracket_pos + 1)
        if c == "\\" and j + 1 < n:
            j += 2
            continue
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                close_bracket = j
                break
        j += 1

    if close_bracket == -1:
        return ("incomplete", start)

    after = close_bracket + 1
    if after == n:
        # Chunk ended right after `]`; next chunk might start with `(` or `[`.
        return ("incomplete", start)

    if text[after] == "(":
        paren_depth = 0
        k = after
        close_paren = -1
        while k < n:
            c = text[k]
            if c == "\n":
                return ("not_construct", bracket_pos + 1)
            if c == "\\" and k + 1 < n:
                k += 2
                continue
            if c == "(":
                paren_depth += 1
            elif c == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    close_paren = k
                    break
            k += 1

        if close_paren == -1:
            return ("incomplete", start)
        return ("complete", close_paren + 1)

    if text[after] == "[":
        k = after + 1
        while k < n:
            c = text[k]
            if c == "\n":
                return ("not_construct", bracket_pos + 1)
            if c == "]":
                return ("complete", k + 1)
            k += 1
        return ("incomplete", start)

    return ("complete", after)


def _can_start_image_before_bang(prev_char: str) -> bool:
    """Return True if a lone trailing ``!`` preceded by ``prev_char`` could start ``![alt](url)``.

    Normal sentence-ending exclamations follow a word or closing punctuation (e.g.
    ``Got it!``, ``你好!``, ``Really?!``, ``**Great**!``) and must emit immediately
    without waiting for the next streaming chunk.
    """
    return prev_char == "" or prev_char.isspace() or prev_char in "[（(。，：；、！？”’「『《【{—–:;,>/"


def _find_pending_bracket_start(text: str, *, prev_char: str = "") -> int:
    """Return index where any incomplete streaming Markdown image/link/citation starts, or ``len(text)``."""
    n = len(text)
    i = 0
    last_image_end = -1
    while i < n:
        ch = text[i]
        if ch == "!":
            if i + 1 == n:
                before = text[i - 1] if i > 0 else prev_char
                if i == last_image_end or _can_start_image_before_bang(before):
                    return i
                i += 1
                continue
            if text[i + 1] == "[":
                status, pos = _scan_bracket_construct(text, start=i, bracket_pos=i + 1)
                if status == "incomplete":
                    if n - i <= _MAX_MARKDOWN_HOLD_CHARS:
                        return i
                    i += 1
                else:
                    if status == "complete":
                        last_image_end = pos
                    i = pos
                continue
        elif ch == "[":
            status, pos = _scan_bracket_construct(text, start=i, bracket_pos=i)
            if status == "incomplete":
                if n - i <= _MAX_MARKDOWN_HOLD_CHARS:
                    return i
                i += 1
            else:
                i = pos
            continue
        elif ch == "【":
            close_idx = text.find("】", i + 1)
            if close_idx == -1:
                if n - i <= 24 and re.match(r"^【[\d\s,\-–]*$", text[i:]):
                    return i
                i += 1
                continue
            i = close_idx + 1
            continue
        i += 1
    return n


_OPEN_ANCHOR_RE = re.compile(r"<a\b[^>]*>", re.IGNORECASE)
_CLOSE_ANCHOR_RE = re.compile(r"</a>", re.IGNORECASE)


def _find_incomplete_html_start(text: str) -> int:
    """Return index of an unclosed ``<tag...``, ``<!--...``, or ``<a ...>...`` at the tail of ``text``."""
    n = len(text)
    if "<" not in text:
        return n
    code_ranges = _inline_code_ranges(text, include_unclosed=False)
    # 1. Check for an unclosed `<a ...>...` anchor span so split file/URL links are evaluated whole.
    anchor_hold = n
    last_open_a: re.Match[str] | None = None
    for m in _OPEN_ANCHOR_RE.finditer(text):
        if _pos_in_ranges(m.start(), code_ranges):
            continue
        last_open_a = m
    if last_open_a is not None and not _CLOSE_ANCHOR_RE.search(text, last_open_a.end()):
        if n - last_open_a.start() <= _MAX_INLINE_CODE_HOLD_CHARS:
            anchor_hold = last_open_a.start()

    # 2. Check for an unclosed `<...` tag or `<!--` comment at the very tail.
    idx = text.rfind("<")
    tag_hold = n
    if idx != -1 and not _pos_in_ranges(idx, code_ranges) and n - idx <= _MAX_MARKDOWN_HOLD_CHARS:
        tail = text[idx:]
        if ">" not in tail:
            if len(tail) == 1 or tail[1].isalpha() or tail[1] in ("/", "!"):
                tag_hold = idx
    return min(anchor_hold, tag_hold)


def _has_pipe_outside_code(line: str) -> bool:
    if "|" not in line:
        return False
    stripped = _strip_inline_code_spans(line, remove_all=True)
    stripped = _MARKDOWN_IMAGE_RE.sub("", stripped)
    stripped = _MARKDOWN_LINK_RE.sub(r"\1", stripped)
    return "|" in stripped


class StreamingSilentTokenGuard:
    """Suppresses streamed output matching ``SILENT_REPLY_TOKEN`` without leaking prefixes.

    Normal replies that do not start with a prefix of ``SILENT_REPLY_TOKEN`` pass
    straight through on the very first chunk with zero added buffering latency.
    """

    def __init__(self, token: str = SILENT_REPLY_TOKEN) -> None:
        self.token = token
        self._token_upper = token.strip().upper()
        self._buffer = ""
        self._decided_emit = False
        self._decided_silent = False

    def push(self, chunk: str) -> str:
        if not chunk or self._decided_silent:
            return ""
        if self._decided_emit:
            return chunk

        self._buffer += chunk
        stripped = self._buffer.strip()
        if not stripped:
            return ""
        if self._token_upper.startswith(stripped.upper()):
            return ""

        self._decided_emit = True
        out = self._buffer
        self._buffer = ""
        return out

    def flush(self) -> tuple[str, bool]:
        """Finalize at end-of-turn and return ``(remaining_text, is_silent)``."""
        if self._decided_silent:
            return "", True
        if self._decided_emit:
            return "", False

        stripped = self._buffer.strip()
        if stripped.upper() == self._token_upper:
            self._decided_silent = True
            self._buffer = ""
            return "", True

        self._decided_emit = True
        out = self._buffer
        self._buffer = ""
        return out, False


class StreamingSpokenTextCleaner:
    """Low-latency streaming filter that keeps only clean plain spoken text for TTS.

    Strips:
    - Fenced code blocks (```` ``` ```` / `~~~`, any fence length >= 3)
    - Inline code spans that look like file paths, URLs, or shell commands (while
      keeping normal inline code terms/words without backticks so they can be spoken)
    - Markdown tables (with or without outer pipes)
    - Markdown headings (`#`..`######`, trailing `#`, setext underlines)
    - List markers (`-`, `*`, `+`, `•`, `1.`, `1)`, `(1)`) and task checkboxes (`[x]`, `[ ]`)
    - Blockquotes (`> `) and GitHub/artifact alerts (`[!NOTE]`, `[!WARNING]`, etc.)
    - Horizontal rules / dividers (`---`, `***`, `___`, `===`)
    - Markdown images, file links, reference links/definitions, autolinks, raw URLs, and bare file paths
    - Non-spoken HTML/XML/UI/artifact tags (`<thinking>`, `<details>`, `<artifact>`,
      `<tool_call>`, `<script>`, `<style>`, `<svg>`, `<table>`, `<!-- ... -->`, etc.,
      plus any harness-specific tags/prefixes/URL schemes injected by the caller)
    - Inline Markdown emphasis (`**`, `*`, `__`, `_`, `~~`), numeric citations (`[1, 2]`), and footnotes

    Preserves meaningful line breaks as single ``\\n`` characters so downstream clause
    chunkers can flush headings, list items, and newline-terminated lines immediately
    for minimal Time-To-First-Audio (TTFA).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        extra_blocked_tags: Iterable[str] | None = None,
        extra_blocked_tag_prefixes: Iterable[str] | None = None,
        extra_url_schemes: Iterable[str] | None = None,
        extra_shell_commands: Iterable[str] | None = None,
    ) -> None:
        self.enabled = enabled
        extra_tags = _normalize_lower_set(extra_blocked_tags)
        self._blocked_tags: frozenset[str] = (
            DEFAULT_BLOCKED_TAG_NAMES | extra_tags if extra_tags else DEFAULT_BLOCKED_TAG_NAMES
        )
        extra_prefixes = _normalize_lower_set(extra_blocked_tag_prefixes)
        self._blocked_tag_prefixes: frozenset[str] = (
            DEFAULT_BLOCKED_TAG_PREFIXES | extra_prefixes
            if extra_prefixes
            else DEFAULT_BLOCKED_TAG_PREFIXES
        )
        extra_schemes = _normalize_lower_set(extra_url_schemes)
        if extra_schemes:
            all_schemes = tuple(sorted(DEFAULT_URL_SCHEMES | extra_schemes))
            self._url_patterns: _UrlPatterns = _compile_url_patterns(all_schemes)
        else:
            self._url_patterns = _DEFAULT_URL_PATTERNS
        extra_cmds = _normalize_lower_set(extra_shell_commands)
        self._shell_commands: frozenset[str] = (
            _UNAMBIGUOUS_SHELL_COMMANDS | extra_cmds
            if extra_cmds
            else _UNAMBIGUOUS_SHELL_COMMANDS
        )
        self._pending: str = ""
        self._at_line_start: bool = True
        self._in_heading: bool = False
        self._after_list_marker: bool = False
        self._line_emitted: bool = False

        self._emitted_any: bool = False
        self._ended_with_space: bool = False
        self._ended_with_newline: bool = False
        self._ended_with_ascii_alnum: bool = False
        self._last_emitted_char: str = ""
        self._pending_separator: bool = False

        # Multi-line suppressors
        self._fence_char: str | None = None
        self._fence_len: int = 0
        self._fence_line_discarded: bool = False

        self._in_html_comment: bool = False
        self._blocked_tag: str | None = None
        self._blocked_tag_depth: int = 0

        self._in_table: bool = False
        self._pending_table_header: str | None = None
        self._discarding_line: bool = False

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self.enabled:
            return chunk
        return self._process(chunk, final=False)

    def flush(self) -> str:
        if not self.enabled:
            out = self._pending
            self._pending = ""
            return out
        return self._process("", final=True)

    def _emit_newline(self, out_parts: list[str]) -> None:
        """Emit a single line break if spoken content has been emitted and no newline is already trailing."""
        if self._emitted_any and not self._ended_with_newline:
            out_parts.append("\n")
            self._ended_with_newline = True
            self._ended_with_space = False
            self._ended_with_ascii_alnum = False
            self._last_emitted_char = "\n"
            self._pending_separator = False

    def _emit_cleaned(
        self,
        raw: str,
        out_parts: list[str],
        *,
        strip_pipes: bool = False,
        rstrip_space: bool = False,
    ) -> None:
        cleaned = self._clean_inline(raw, strip_pipes=strip_pipes)
        if rstrip_space:
            cleaned = cleaned.rstrip(" \t")
        self._emit_cleaned_direct(cleaned, out_parts)

    def _emit_cleaned_direct(self, cleaned: str, out_parts: list[str]) -> None:
        if not cleaned:
            return

        if not self._emitted_any or self._ended_with_newline:
            cleaned = cleaned.lstrip(" \t\n")
            if not cleaned:
                return
            self._pending_separator = False
        else:
            if self._pending_separator:
                cleaned = cleaned.lstrip(" \t")
                if not cleaned:
                    return
                if not self._ended_with_space and not cleaned.startswith("\n"):
                    cleaned = " " + cleaned
                self._pending_separator = False
            elif self._ended_with_space:
                cleaned = cleaned.lstrip(" \t")
                if not cleaned:
                    return

        out_parts.append(cleaned)
        self._emitted_any = True
        self._line_emitted = True
        last = cleaned[-1]
        self._ended_with_newline = last == "\n"
        self._ended_with_space = last in (" ", "\t")
        self._ended_with_ascii_alnum = last.isascii() and last.isalnum()
        self._last_emitted_char = last

    def _process(self, chunk: str, *, final: bool) -> str:
        buf = self._pending + chunk
        self._pending = ""

        if not buf and not final:
            return ""

        # Normalize CRLF / CR line endings without splitting a trailing `\r` across chunks.
        trailing_cr = False
        if not final and buf.endswith("\r"):
            buf = buf[:-1]
            trailing_cr = True
        if "\r" in buf:
            buf = buf.replace("\r\n", "\n").replace("\r", "\n")

        out_parts: list[str] = []

        while buf or (final and self._pending_table_header is not None):
            # 1. Inside an HTML comment `<!-- ... -->`
            if self._in_html_comment:
                end_idx = buf.find("-->")
                if end_idx != -1:
                    buf = buf[end_idx + 3 :]
                    self._in_html_comment = False
                    continue
                if not final and buf:
                    self._pending = buf[-2:]
                buf = ""
                break

            # 2. Inside a blocked HTML/XML/UI tag (`<thinking>`, `<details>`, etc.)
            if self._blocked_tag is not None:
                tag_pat = re.compile(
                    rf"<(/?){re.escape(self._blocked_tag)}(?=[\s/>])([^<>]*)>",
                    re.IGNORECASE,
                )
                pos = 0
                exited = False
                for m in tag_pat.finditer(buf):
                    is_close = m.group(1) == "/"
                    attrs = m.group(2) or ""
                    is_self_closing = attrs.rstrip().endswith("/")
                    if is_close:
                        self._blocked_tag_depth -= 1
                        if self._blocked_tag_depth <= 0:
                            buf = buf[m.end() :]
                            self._blocked_tag = None
                            self._blocked_tag_depth = 0
                            self._pending_separator = True
                            exited = True
                            break
                    elif not is_self_closing:
                        self._blocked_tag_depth += 1
                    pos = m.end()
                if exited:
                    continue
                if not final and buf:
                    last_lt = buf.rfind("<", pos)
                    if last_lt != -1 and len(buf) - last_lt <= len(self._blocked_tag) + 32:
                        self._pending = buf[last_lt:]
                buf = ""
                break

            # 3. Discarding the remainder of a non-spoken line (e.g. ref definition or long table row)
            if self._discarding_line:
                nl = buf.find("\n")
                if nl != -1:
                    buf = buf[nl + 1 :]
                    self._discarding_line = False
                    self._at_line_start = True
                    self._in_heading = False
                    self._after_list_marker = False
                    self._line_emitted = False
                    self._emit_newline(out_parts)
                    continue
                buf = ""
                break

            # 4. Inside a fenced code block (``` or ~~~)
            if self._fence_char is not None:
                if self._fence_line_discarded:
                    nl = buf.find("\n")
                    if nl != -1:
                        buf = buf[nl + 1 :]
                        self._fence_line_discarded = False
                        continue
                    buf = ""
                    break

                nl = buf.find("\n")
                if nl != -1 or final:
                    line = buf[:nl] if nl != -1 else buf
                    rest = buf[nl + 1 :] if nl != -1 else ""
                    close_re = re.compile(
                        rf"^[ \t]*(?:>[ \t]*)*{re.escape(self._fence_char)}{{{self._fence_len},}}[ \t]*$"
                    )
                    if close_re.match(line):
                        self._fence_char = None
                        self._fence_len = 0
                        self._at_line_start = True
                        self._in_heading = False
                        self._after_list_marker = False
                        self._line_emitted = False
                        self._emit_newline(out_parts)
                    buf = rest
                    continue

                # Incomplete line inside code fence: only keep if it could still be a closing fence.
                partial_close = re.compile(
                    rf"^[ \t]*(?:>[ \t]*)*{re.escape(self._fence_char)}*[ \t]*$"
                )
                if len(buf) < 64 and partial_close.match(buf):
                    self._pending = buf
                else:
                    self._fence_line_discarded = True
                buf = ""
                break

            # 5. Inside a Markdown table
            if self._in_table:
                nl = buf.find("\n")
                if nl != -1 or final:
                    line = buf[:nl] if nl != -1 else buf
                    rest = buf[nl + 1 :] if nl != -1 else ""
                    if not line.strip():
                        self._in_table = False
                        self._at_line_start = True
                        self._line_emitted = False
                        self._emit_newline(out_parts)
                        buf = rest
                        continue
                    if "|" in line:
                        self._at_line_start = True
                        self._line_emitted = False
                        self._emit_newline(out_parts)
                        buf = rest
                        continue
                    # Non-blank line without `|`: table has ended; fall through to process normally.
                    self._in_table = False
                    self._at_line_start = True
                    self._line_emitted = False
                    self._emit_newline(out_parts)
                else:
                    if "|" in buf:
                        self._discarding_line = True
                        buf = ""
                        break
                    if len(buf) <= _MAX_TABLE_HOLD_CHARS and not any(
                        p in buf for p in ("。", "！", "？", "!", "?")
                    ):
                        self._pending = buf
                        buf = ""
                        break
                    self._in_table = False
                    self._at_line_start = True
                    self._line_emitted = False
                    self._emit_newline(out_parts)

            # 6. Pending pipe-less table header lookahead
            if self._pending_table_header is not None:
                if not buf and final:
                    header = self._pending_table_header
                    self._pending_table_header = None
                    self._emit_cleaned(header, out_parts, strip_pipes=True, rstrip_space=True)
                    break

                nl = buf.find("\n")
                if nl != -1 or final:
                    line = buf[:nl] if nl != -1 else buf
                    rest = buf[nl + 1 :] if nl != -1 else ""
                    if _TABLE_SEP_RE.match(line):
                        self._pending_table_header = None
                        self._in_table = True
                        self._at_line_start = True
                        self._line_emitted = False
                        self._emit_newline(out_parts)
                        buf = rest
                        continue
                    header = self._pending_table_header
                    self._pending_table_header = None
                    self._emit_cleaned(header, out_parts, strip_pipes=True, rstrip_space=True)
                    self._emit_newline(out_parts)
                    self._at_line_start = True
                    self._line_emitted = False
                    continue

                if len(buf) < _MAX_TABLE_HOLD_CHARS and _TABLE_SEP_PARTIAL_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break

                header = self._pending_table_header
                self._pending_table_header = None
                self._emit_cleaned(header, out_parts, strip_pipes=True, rstrip_space=True)
                self._emit_newline(out_parts)
                self._at_line_start = True
                self._line_emitted = False
                continue

            if not buf:
                break

            # 7. Task checkbox right after a stripped list marker (e.g. `"- "` then `"[x] done"`)
            if self._after_list_marker:
                if not final and _INCOMPLETE_CHECKBOX_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break
                cb_match = _CHECKBOX_PREFIX_RE.match(buf)
                self._after_list_marker = False
                if cb_match:
                    buf = buf[cb_match.end() :]
                    continue

            # 8. Line-start Markdown block construct detection
            if self._at_line_start:
                # Consume leading newlines
                if buf.startswith("\n"):
                    i = 0
                    while i < len(buf) and buf[i] == "\n":
                        i += 1
                    buf = buf[i:]
                    self._at_line_start = True
                    self._in_heading = False
                    self._after_list_marker = False
                    self._line_emitted = False
                    self._emit_newline(out_parts)
                    continue

                nl = buf.find("\n")
                line = buf[:nl] if nl != -1 else buf

                # Pure horizontal whitespace at line start (wait for content before deciding block type)
                if nl == -1 and not final and _ONLY_SPACES_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break

                # (a) Fenced code block opening (``` or ~~~)
                if nl == -1 and not final:
                    if (
                        _INCOMPLETE_FENCE_PREFIX_RE.match(buf)
                        or _FENCE_OPEN_BT_RE.match(buf)
                        or _FENCE_OPEN_TILDE_RE.match(buf)
                    ):
                        self._pending = buf
                        buf = ""
                        break
                else:
                    fm = _FENCE_OPEN_BT_RE.match(line) or _FENCE_OPEN_TILDE_RE.match(line)
                    if fm:
                        self._fence_char = fm.group(1)[0]
                        self._fence_len = len(fm.group(1))
                        self._fence_line_discarded = False
                        self._line_emitted = False
                        self._emit_newline(out_parts)
                        buf = buf[nl + 1 :] if nl != -1 else ""
                        continue

                # (b) Pipe-prefixed table row (`| col1 | col2 |`)
                if _PIPE_LINE_START_RE.match(buf):
                    self._in_table = True
                    continue

                # (c) Table separator (`---|---`) or horizontal rule / setext underline (`---`, `===`, `***`)
                if nl != -1 or final:
                    if _TABLE_SEP_RE.match(line):
                        self._in_table = True
                        self._emit_newline(out_parts)
                        buf = buf[nl + 1 :] if nl != -1 else ""
                        continue
                    if _HR_OR_UNDERLINE_RE.match(line):
                        self._emit_newline(out_parts)
                        buf = buf[nl + 1 :] if nl != -1 else ""
                        continue
                elif len(buf) < 128 and _INCOMPLETE_HR_PREFIX_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break

                # (d) Blockquote (`> `) and GitHub/artifact alerts (`> [!NOTE]`)
                if nl == -1 and not final and _INCOMPLETE_BLOCKQUOTE_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break
                bq = _BLOCKQUOTE_PREFIX_RE.match(buf)
                if bq:
                    buf = buf[bq.end() :]
                    # Stay at logical line start so `> - item` or `> ### Heading` also strips.
                    self._at_line_start = True
                    continue

                # (e) ATX Heading (`# ` .. `###### `)
                if nl == -1 and not final and _INCOMPLETE_HEADING_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break
                hm = _HEADING_PREFIX_RE.match(buf)
                if hm:
                    buf = buf[hm.end() :]
                    self._at_line_start = False
                    self._in_heading = True
                    continue

                # (f) List markers & task checkboxes (`- `, `* `, `+ `, `• `, `1. `, `1) `, `(1) `, `[x] `)
                if nl == -1 and not final and _INCOMPLETE_LIST_PREFIX_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break
                lm = _LIST_MARKER_RE.match(buf)
                if lm:
                    buf = buf[lm.end() :]
                    self._at_line_start = False
                    if not buf and not final:
                        self._after_list_marker = True
                    continue
                cb = _STANDALONE_CHECKBOX_RE.match(buf)
                if cb:
                    buf = buf[cb.end() :]
                    self._at_line_start = False
                    continue

                # (g) Reference link / footnote definition (`[ref]: https://...` or `[^1]: ...`)
                if _REF_DEF_LINE_RE.match(buf):
                    self._discarding_line = True
                    continue
                if nl == -1 and not final and len(buf) <= _MAX_MARKDOWN_HOLD_CHARS and _INCOMPLETE_REF_DEF_RE.match(buf):
                    self._pending = buf
                    buf = ""
                    break

                # Line starts with normal text
                self._at_line_start = False

            # 9. Process current line content up to the next `\n`
            nl = buf.find("\n")
            has_nl = nl != -1
            segment = buf[:nl] if has_nl else buf
            rest = buf[nl + 1 :] if has_nl else ""

            # Check for HTML comments or blocked opening tags inside `segment`
            # (ignoring any matches inside inline code spans such as `` `<thinking>` ``).
            handled_html = False
            code_ranges = (
                _inline_code_ranges(segment, include_unclosed=(not has_nl and not final))
                if "`" in segment
                else []
            )
            for ev in _HTML_EVENT_RE.finditer(segment):
                if code_ranges and _pos_in_ranges(ev.start(), code_ranges):
                    continue
                if ev.group(0) == "<!--":
                    prefix = segment[: ev.start()]
                    if prefix:
                        self._emit_cleaned(prefix, out_parts)
                    self._in_html_comment = True
                    buf = segment[ev.end() :] + ("\n" + rest if has_nl else rest)
                    handled_html = True
                    break
                tag_name = ev.group(1) or ""
                attrs = ev.group(2) or ""
                if _is_blocked_tag(
                    tag_name,
                    blocked_tags=self._blocked_tags,
                    blocked_tag_prefixes=self._blocked_tag_prefixes,
                ) and not attrs.rstrip().endswith("/"):
                    prefix = segment[: ev.start()]
                    if prefix:
                        self._emit_cleaned(prefix, out_parts)
                    self._blocked_tag = tag_name.lower()
                    self._blocked_tag_depth = 1
                    buf = segment[ev.end() :] + ("\n" + rest if has_nl else rest)
                    handled_html = True
                    break
            if handled_html:
                continue

            # Pipe-less table header detection (only if nothing emitted yet on this line)
            if not self._line_emitted and _has_pipe_outside_code(segment):
                if has_nl and not final:
                    self._pending_table_header = segment
                    self._at_line_start = True
                    self._in_heading = False
                    self._line_emitted = False
                    buf = rest
                    continue
                if not has_nl and not final and len(segment) <= _MAX_TABLE_HOLD_CHARS:
                    self._pending = segment
                    buf = ""
                    break
                if has_nl and final:
                    self._pending_table_header = segment
                    self._at_line_start = True
                    self._in_heading = False
                    self._line_emitted = False
                    buf = rest
                    continue

            if has_nl or final:
                if self._in_heading:
                    if self._ended_with_space or not self._line_emitted:
                        segment = _HEADING_TRAILING_HASH_RE.sub("", segment)
                    else:
                        segment = re.sub(r"[ \t]+#+[ \t]*$", "", segment)
                self._emit_cleaned(segment, out_parts, rstrip_space=has_nl)
                if has_nl:
                    self._at_line_start = True
                    self._in_heading = False
                    self._after_list_marker = False
                    self._line_emitted = False
                    self._emit_newline(out_parts)
                buf = rest
                continue

            # Incomplete trailing line (`not has_nl and not final`): hold ambiguous trailing constructs
            prev_char = (
                ""
                if (not self._line_emitted or self._pending_separator or self._ended_with_newline)
                else self._last_emitted_char
            )
            split_pos = len(segment)
            split_pos = min(split_pos, _find_incomplete_inline_code(segment))
            split_pos = min(split_pos, _find_pending_bracket_start(segment, prev_char=prev_char))
            split_pos = min(split_pos, _find_incomplete_html_start(segment))

            safe = segment[:split_pos]
            tail = segment[split_pos:]

            # Hold trailing Markdown delimiter chars (`*`, `_`, `~`, `\`, and trailing spaces/`#` inside headings)
            if safe:
                max_delim_hold = 12 if self._in_heading else 3
                delim_chars = (
                    ("*", "_", "~", "\\", "#", " ", "\t")
                    if self._in_heading
                    else ("*", "_", "~", "\\")
                )
                hold = 0
                for ch in reversed(safe):
                    if ch in delim_chars and hold < max_delim_hold:
                        hold += 1
                    else:
                        break
                if hold:
                    tail = safe[-hold:] + tail
                    safe = safe[:-hold]

            # Hold trailing opening parens `(` / `（` so cross-chunk stripped links/code
            # like `已经完成 (` + `[http.ts:42](/abs/http.ts:42)` + `)` never emit empty `()`.
            if safe:
                paren_match = _TRAILING_OPEN_PAREN_RE.search(safe)
                if paren_match:
                    tail = paren_match.group(0) + tail
                    safe = safe[: paren_match.start()]

            # Hold an in-progress raw URL or bare file path at the very end of `safe`
            if not tail and safe:
                url_match = self._url_patterns.trailing_raw_url_re.search(safe)
                if url_match and len(url_match.group(0)) <= _MAX_MARKDOWN_HOLD_CHARS:
                    tail = url_match.group(0)
                    safe = safe[: url_match.start()]
                else:
                    path_match = _TRAILING_PATH_RE.search(safe)
                    if path_match and len(path_match.group(0)) <= _MAX_MARKDOWN_HOLD_CHARS:
                        tail = path_match.group(0)
                        safe = safe[: path_match.start()]

            if safe:
                cleaned_safe = self._clean_inline(safe)
                if cleaned_safe:
                    paren_after = _TRAILING_OPEN_PAREN_RE.search(cleaned_safe)
                    if paren_after:
                        held_paren = paren_after.group(0)
                        cleaned_prefix = cleaned_safe[: paren_after.start()]
                        if cleaned_prefix:
                            self._emit_cleaned_direct(cleaned_prefix, out_parts)
                        tail = held_paren + tail
                    else:
                        self._emit_cleaned_direct(cleaned_safe, out_parts)
            self._pending = tail
            buf = ""
            break

        if trailing_cr:
            self._pending += "\r"

        return "".join(out_parts)

    def _clean_inline(self, text: str, *, strip_pipes: bool = False) -> str:
        if not text:
            return ""

        # 1. Extract inline code spans (`...`, ``...``) first: drop path/URL/command spans,
        #    and protect kept spoken terms behind placeholders so HTML/emphasis/bracket passes
        #    cannot corrupt `<String>`, `2*3=6`, `<thinking>`, `foo_bar`, or `foo()`.
        placeholders: list[str] = []
        if "`" in text:
            text, placeholders = _extract_inline_code_spans(
                text,
                url_patterns=self._url_patterns,
                shell_commands=self._shell_commands,
            )

        # 2. Strip inline HTML comments, anchors, autolinks, and tags.
        if "<!--" in text:
            text = _HTML_COMMENT_INLINE_RE.sub("", text)
        if "<" in text:
            text = self._url_patterns.autolink_re.sub("", text)
            text = _HTML_ANCHOR_RE.sub(
                lambda m: _replace_html_anchor(
                    m,
                    url_patterns=self._url_patterns,
                    shell_commands=self._shell_commands,
                ),
                text,
            )
            text = _HTML_TAG_RE.sub(_replace_html_tag, text)

        # 3. Strip Markdown images, linked badges, Markdown links, reference links, and alerts.
        if "!" in text:
            text = _MARKDOWN_IMAGE_RE.sub("", text)
            text = _MARKDOWN_REF_IMAGE_RE.sub("", text)
            text = _ALERT_MARKER_RE.sub("", text)
        if "[" in text:
            text = _MARKDOWN_LINK_RE.sub(
                lambda m: _replace_markdown_link(
                    m,
                    url_patterns=self._url_patterns,
                    shell_commands=self._shell_commands,
                ),
                text,
            )
            text = _MARKDOWN_REF_LINK_RE.sub(
                lambda m: _replace_markdown_ref_link(
                    m,
                    url_patterns=self._url_patterns,
                    shell_commands=self._shell_commands,
                ),
                text,
            )

        # 4. Strip raw URLs, bare `www.` URLs, and bare file paths.
        if "://" in text or "mailto:" in text.lower():
            text = self._url_patterns.raw_url_re.sub(_strip_url_preserving_trailing_punct, text)
        if "www." in text.lower():
            text = _RAW_WWW_URL_RE.sub(_strip_url_preserving_trailing_punct, text)
        if "/" in text or "\\" in text:
            text = _BARE_FILE_PATH_RE.sub(_strip_path_preserving_trailing_punct, text)

        # 5. Strip numeric citations (`[1, 2]`, `【1】`) and inline footnotes (`[^1]`).
        if "[" in text or "【" in text:
            text = _CITATION_BRACKET_RE.sub("", text)

        # 6. Strip inline Markdown formatting (`**`, `__`, `~~`, `*italic*`, `_italic_`).
        if "\\" in text:
            text = _ESCAPED_FORMAT_CHAR_RE.sub("", text)
            text = _ESCAPED_MD_CHAR_RE.sub(r"\1", text)
        text = text.replace("**", "").replace("__", "").replace("~~", "")
        if "*" in text:
            text = _STAR_EMPHASIS_RE.sub("", text)
        if "_" in text:
            if self._ended_with_ascii_alnum and text.startswith("_"):
                # Preserve snake_case `_` split across chunks (e.g. `foo` + `_bar`).
                if len(text) > 1 and text[1].isascii() and text[1].isalnum():
                    text = "_" + _UNDER_EMPHASIS_RE.sub("", text[1:])
                else:
                    text = _UNDER_EMPHASIS_RE.sub("", text)
            else:
                text = _UNDER_EMPHASIS_RE.sub("", text)
        if strip_pipes and "|" in text:
            text = text.replace("|", " ")

        # 7. Decode common HTML entities (e.g. `&nbsp;`, `&quot;`, `&amp;`).
        if "&" in text and _HTML_ENTITY_RE.search(text):
            text = html.unescape(text).replace("\u00a0", " ")

        # 8. Remove empty brackets left behind after stripping links/URLs/code.
        text = _EMPTY_BRACKETS_RE.sub("", text)

        # 9. Restore protected inline-code terms intact.
        if placeholders:
            text = _INLINE_CODE_PLACEHOLDER_RE.sub(
                lambda m: placeholders[int(m.group(1))], text
            )

        # 10. Normalize newlines and whitespace cleanly (preserving single line breaks).
        text = _MULTI_NEWLINE_RE.sub("\n", text)
        text = _MULTI_SPACE_RE.sub(" ", text)
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        return text


class StreamingSpokenTextFilter:
    """Single-source-of-truth streaming filter combining ``[SILENT]`` guard and spoken-text cleaner.

    Use this once at the agent or engine ingress boundary so raw LLM chunks are
    evaluated for ``[SILENT]`` and cleaned of non-spoken markup in a single pass.
    """

    def __init__(
        self,
        *,
        clean_markdown: bool = True,
        enable_silent_guard: bool = True,
        silent_token: str = SILENT_REPLY_TOKEN,
        extra_blocked_tags: Iterable[str] | None = None,
        extra_blocked_tag_prefixes: Iterable[str] | None = None,
        extra_url_schemes: Iterable[str] | None = None,
        extra_shell_commands: Iterable[str] | None = None,
    ) -> None:
        self._guard = StreamingSilentTokenGuard(token=silent_token) if enable_silent_guard else None
        self._cleaner = StreamingSpokenTextCleaner(
            enabled=clean_markdown,
            extra_blocked_tags=extra_blocked_tags,
            extra_blocked_tag_prefixes=extra_blocked_tag_prefixes,
            extra_url_schemes=extra_url_schemes,
            extra_shell_commands=extra_shell_commands,
        )
        self._is_silent: bool = False

    @property
    def is_silent(self) -> bool:
        return self._is_silent

    def push(self, chunk: str) -> str:
        if not chunk or self._is_silent:
            return ""
        cleaned = self._cleaner.push(chunk)
        if not cleaned:
            return ""
        if self._guard is not None:
            return self._guard.push(cleaned)
        return cleaned

    def flush(self) -> tuple[str, bool]:
        """Finalize the stream and return ``(remaining_spoken_text, is_silent)``."""
        flushed = self._cleaner.flush()
        if self._guard is None:
            return flushed, False

        parts: list[str] = []
        if flushed:
            pushed = self._guard.push(flushed)
            if pushed:
                parts.append(pushed)
        remainder, is_silent = self._guard.flush()
        if is_silent:
            self._is_silent = True
            return "", True
        if remainder:
            parts.append(remainder)
        return "".join(parts), False


def clean_spoken_text(
    text: str,
    *,
    extra_blocked_tags: Iterable[str] | None = None,
    extra_blocked_tag_prefixes: Iterable[str] | None = None,
    extra_url_schemes: Iterable[str] | None = None,
    extra_shell_commands: Iterable[str] | None = None,
) -> str:
    """Single-shot spoken-text filter returning clean plain text ready for TTS."""
    if not text:
        return ""
    cleaner = StreamingSpokenTextCleaner(
        enabled=True,
        extra_blocked_tags=extra_blocked_tags,
        extra_blocked_tag_prefixes=extra_blocked_tag_prefixes,
        extra_url_schemes=extra_url_schemes,
        extra_shell_commands=extra_shell_commands,
    )
    cleaned = cleaner.push(text) + cleaner.flush()
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_AROUND_NEWLINE_RE.sub("\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned.strip()


__all__ = [
    "DEFAULT_BLOCKED_TAG_NAMES",
    "DEFAULT_BLOCKED_TAG_PREFIXES",
    "DEFAULT_URL_SCHEMES",
    "SILENT_REPLY_TOKEN",
    "StreamingSilentTokenGuard",
    "StreamingSpokenTextCleaner",
    "StreamingSpokenTextFilter",
    "clean_spoken_text",
    "has_speakable_text",
    "is_silent_token",
]
