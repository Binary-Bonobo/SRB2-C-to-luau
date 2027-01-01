#!/usr/bin/env python3
"""Clang-AST based C -> Luau translator for the SRB2 codebase (C null-pointer semantics and startup traceback v8).

This is deliberately an AST frontend: the C preprocessor, header search,
conditional compilation, typedef resolution, and expression parsing are done
by Clang. Unsupported constructs are reported instead of silently rewritten.
"""
from __future__ import annotations

import argparse
import faulthandler
import dataclasses
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable


class TranslationError(RuntimeError):
    pass


# Detailed per-function diagnostics go to a file only when explicitly enabled.
# Writing and flushing hundreds/thousands of lines to captured stderr can block
# build runners whose parent process does not drain the pipe continuously.
_DETAIL_TRACE = None


def trace_detail(message: str) -> None:
    stream = _DETAIL_TRACE
    if stream is not None:
        stream.write(message + "\n")
        stream.flush()


LUAU_KEYWORDS = {"and", "break", "do", "else", "elseif", "end", "false", "for", "function", "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while", "continue", "export", "type"}
# External platform APIs are lowered to explicit Roblox compatibility stubs only
# when no implementation is compiled in the selected C source set.
EXTERNAL_PLATFORM_PREFIXES = ("I_", "SDL_", "SDLNet_", "TTF_", "Mix_", "IMG_")

def clean_name(s: str) -> str:
    """Return a legal Luau local/type/function identifier for a C name."""
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", s) and s not in LUAU_KEYWORDS:
        return s
    if s in LUAU_KEYWORDS:
        return "_c_" + s
    return "_c_" + re.sub(r"[^A-Za-z0-9_]", "_", s)

def clean_field(s: str) -> str:
    """Return field/table-key syntax, using brackets for Luau keywords."""
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", s) and s not in LUAU_KEYWORDS:
        return s
    return "[" + luau_string(s) + "]"


def luau_string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r") + '"'


def c_literal_bytes(lit: str) -> bytes:
    """Decode Clang's quoted C string spelling into the bytes it denotes."""
    body = lit[lit.find('"') + 1:lit.rfind('"')] if '"' in lit else lit
    simple = {"n": 10, "t": 9, "r": 13, "a": 7, "b": 8, "f": 12, "v": 11, "e": 27, "\\": 92, '"': 34, "'": 39, "?": 63}
    out = bytearray()
    for m in re.finditer(r"\\x([0-9A-Fa-f]+)|\\([0-7]{1,3})|\\(.)|([^\\]+)", body, re.S):
        hx, octal, esc, plain = m.groups()
        if hx: out.append(int(hx, 16) & 255)
        elif octal: out.append(int(octal, 8) & 255)
        elif esc: out.extend([simple[esc]] if esc in simple else esc.encode())
        else: out.extend(plain.encode())
    return bytes(out)


def luau_bytes(data: bytes) -> str:
    return '"' + "".join(chr(c) if 32 <= c < 127 and c not in (34, 92) else "\\%03d" % c for c in data) + '"'


def children(node: dict[str, Any]) -> list[dict[str, Any]]:
    return [x for x in node.get("inner", []) if isinstance(x, dict)]


def strip_implicit(node: dict[str, Any]) -> dict[str, Any]:
    while node.get("kind") in {"ImplicitCastExpr", "ParenExpr", "ExprWithCleanups", "FullExpr", "ConstantExpr", "MaterializeTemporaryExpr", "CXXBindTemporaryExpr"} and children(node):
        node = children(node)[0]
    return node


def node_file(node: dict[str, Any], main_file: Path | None = None) -> str | None:
    """Resolve a Clang declaration's file, including elided main-file names.

    Clang's JSON AST may omit a repeated ``file`` field for locations in the
    current translation unit.  A location with an integer byte offset and no
    ``includedFrom`` provenance is then in the main input file.  Returning the
    last explicit header filename in that case leaves the caller's sticky
    ``current_file`` tracker pointing at the header and silently filters out
    real definitions later in the .c file (notably Z_* in z_zone.c).

    Explicit file names always take precedence over this inference.  Macro
    expansion/spelling locations are examined before inferring the main file.
    """
    locations: list[dict[str, Any]] = []
    loc = node.get("loc")
    if isinstance(loc, dict):
        locations.append(loc)

    source_range = node.get("range", {})
    if isinstance(source_range, dict):
        for endpoint in ("begin", "end"):
            candidate = source_range.get(endpoint)
            if isinstance(candidate, dict):
                locations.append(candidate)

    # First search every location for an explicit filename. Do not infer the
    # main file from an early offset until range endpoints have had a chance
    # to provide the actual filename.
    for location in locations:
        if isinstance(location.get("file"), str):
            return location["file"]
        for sub in ("expansionLoc", "spellingLoc"):
            nested = location.get(sub, {})
            if isinstance(nested, dict) and isinstance(nested.get("file"), str):
                return nested["file"]

    if main_file is not None:
        # `includedFrom` is Clang's indication that an otherwise file-elided
        # location belongs to an included header.  Without that marker, an
        # offset-bearing location is in the main translation unit.
        for location in locations:
            candidates = [location]
            for sub in ("expansionLoc", "spellingLoc"):
                nested = location.get(sub)
                if isinstance(nested, dict):
                    candidates.append(nested)
            for candidate in candidates:
                if isinstance(candidate.get("offset"), int) and not candidate.get("includedFrom"):
                    return str(main_file)
    return None


def c_type(node: dict[str, Any]) -> str:
    return node.get("type", {}).get("desugaredQualType") or node.get("type", {}).get("qualType") or "int"


def type_is_pointer(t: str) -> bool:
    cleaned = t.replace("const ", "").replace("volatile ", "").replace("restrict ", "")
    return bool(re.search(r"\*\s*$", cleaned) or re.search(r"\(\s*\*", cleaned))


def is_null_pointer_value(node: dict[str, Any]) -> bool:
    raw = strip_implicit(node)
    # NULL is frequently spelled as ((void *)0) in SRB2 headers; unwrap the
    # explicit C cast as well as Clang's implicit conversion wrappers.
    while raw.get("kind") in {"CStyleCastExpr", "CXXStaticCastExpr", "CXXReinterpretCastExpr", "CXXConstCastExpr"} and children(raw):
        raw = strip_implicit(children(raw)[0])
    return raw.get("kind") in {"GNUNullExpr", "CXXNullPtrLiteralExpr"} or (
        raw.get("kind") == "IntegerLiteral" and str(raw.get("value", "")) in {"0", "0U", "0L", "0UL"}
    )


def type_is_byte_pointer(t: str) -> bool:
    t = t.replace("const ", "").replace("volatile ", "")
    return bool(re.search(r"\b(UINT8|uint8_t|unsigned char|signed char|char|BYTE|byte)\s*\*\s*$", t))


def type_is_byte_array(t: str) -> bool:
    t = t.replace("const ", "").replace("volatile ", "")
    return bool(re.search(r"\b(UINT8|uint8_t|unsigned char|signed char|char|BYTE|byte)\s*\[[^]]*\]$", t))


def byte_array_size(t: str) -> int | None:
    if not type_is_byte_array(t):
        return None
    dims = re.findall(r"\[(\d+)\]", t)
    if not dims:
        return None
    size = 1
    for dim in dims:
        size *= int(dim)
    return size


def luau_type(t: str, *, is_union: bool = False) -> str:
    """Best-effort Luau annotation. C pointers to aggregates retain table identity."""
    raw = t.strip()
    t = raw.replace("const ", "").replace("volatile ", "").replace("restrict ", "")
    t = re.sub(r"\b(struct|union)\s+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t == "void":
        return "()"
    if t in {"void *", "FILE *", "FILE"}:
        return "any"
    if "(*)" in t or re.search(r"\(\s*\*", t):
        return "((...any) -> any)?"
    if re.match(r"^(signed )?char \*$", t):
        return "string?"
    if type_is_byte_pointer(t):
        return "buffer?"
    if type_is_byte_array(t):
        return "buffer"
    if t.endswith("*"):
        base = t[:-1].strip()
        if base in {"char", "signed char"}:
            return "string?"
        inner = luau_type(base)
        # Luau's optional type suffix is idempotent; avoid invalid `T??`
        # when modelling C pointer-to-pointer fields with nullable bases.
        return inner if inner.endswith("?") else inner + "?"
    if "[" in t and "]" in t:
        base = t.split("[", 1)[0].strip()
        return "{" + luau_type(base) + "}"
    if t in {"float", "double", "long double"}:
        return "number"
    if t in {"bool", "_Bool"}:
        return "boolean"
    if t in {"char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned int", "long", "unsigned long", "long long", "unsigned long long", "size_t", "ssize_t", "intptr_t", "uintptr_t", "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t", "fixed_t", "ufixed_t", "angle_t", "tic_t", "INT8", "UINT8", "INT16", "UINT16", "INT32", "UINT32", "INT64", "UINT64", "boolean", "boolean_t"}:
        return "number"
    # C function typedefs and named structs become Luau table/function types.
    return clean_name(t.split(" ")[-1]) if t else "any"


def default_value(t: str) -> str:
    raw = t.strip()
    t0 = raw.replace("const ", "").replace("volatile ", "").strip()
    if type_is_byte_pointer(t0):
        return "nil"
    if type_is_byte_array(t0):
        size = byte_array_size(t0)
        return f"buffer.create({size})" if size is not None else "buffer.create(0)"
    rows = re.match(r"^(.*?)\[(\d+)\](\[\d+\])$", t0)
    if rows and type_is_byte_array(rows.group(1) + rows.group(3)):
        inner = default_value(rows.group(1) + rows.group(3))
        return f"(function() local t = {{}} for i = 1, {rows.group(2)} do t[i] = {inner} end return t end)()"
    if re.search(r"\(\s*\*(?:\s|const|\*)*\[", t0):
        # void (*name[N])(...): an array of function pointers, not one pointer
        return "{}"
    if "(*)" in t0 or re.search(r"\(\s*\*", t0):
        return "nil"
    if t0.endswith("*"):
        return "nil"
    if "[" in t0 and "]" in t0:
        return "{}"
    if t0 in {"float", "double", "long double"}:
        return "0.0"
    if t0 in {"bool", "_Bool"}:
        return "false"
    if t0 in {"char *", "const char *"}:
        return '""'
    if re.search(r"\b(struct|union)\s+", t0):
        return "{}"
    return "0"


@dataclasses.dataclass
class Record:
    name: str
    fields: list[tuple[str, str]]
    union: bool = False
    source_file: str | None = None
    source_line: int | None = None
    layout_tag: str | None = None
    field_offsets: dict[str, int] = dataclasses.field(default_factory=dict)
    size_bytes: int | None = None


@dataclasses.dataclass
class Decl:
    name: str
    kind: str
    ctype: str
    node: dict[str, Any]
    storage: str = ""


class ClangFrontend:
    def __init__(self, root: Path, clang: str, extra_args: list[str], defines: list[str],
                 includes: list[str], compile_commands: Path | None = None):
        self.root = root.resolve()
        self.clang = clang
        self.extra_args = extra_args
        self.defines = defines
        self.includes = includes
        self.record_sizes_by_tag: dict[str, int] = {}
        self.record_sizes_by_loc: dict[tuple[str, int], int] = {}
        self.record_field_offsets_by_tag: dict[str, dict[str, int]] = {}
        self.record_field_offsets_by_loc: dict[tuple[str, int], dict[str, int]] = {}
        self.compile_commands_path = self._find_compile_commands(compile_commands)
        self.compile_args_by_source = self._load_compile_commands(self.compile_commands_path)
        # Keep a private include tree alive for parser-only compatibility headers.
        # TemporaryDirectory cleans it up when this frontend is released.
        self._compat_temp = tempfile.TemporaryDirectory(prefix="c2luau-clang-")
        self._compat_root = Path(self._compat_temp.name)
        self.curl_header_mode: str | None = None

    def _find_compile_commands(self, requested: Path | None) -> Path | None:
        """Find a CMake compilation database so Clang sees the project's real defines/includes."""
        if requested is not None:
            path = requested if requested.is_absolute() else self.root / requested
            if not path.is_file():
                raise TranslationError(f"Compilation database not found: {path}")
            return path.resolve()
        candidates = [self.root / "compile_commands.json"]
        candidates.extend(sorted(self.root.glob("build*/compile_commands.json")))
        candidates.extend(sorted(self.root.glob("cmake-build*/compile_commands.json")))
        candidates.extend(sorted(self.root.glob("out/build*/compile_commands.json")))
        return next((p.resolve() for p in candidates if p.is_file()), None)

    @staticmethod
    def _expand_response_files(args: list[str], directory: Path) -> list[str]:
        expanded: list[str] = []
        for arg in args:
            if arg.startswith("@"):
                response = Path(arg[1:])
                if not response.is_absolute():
                    response = directory / response
                try:
                    expanded.extend(shlex.split(response.read_text(encoding="utf-8")))
                    continue
                except OSError:
                    pass
            expanded.append(arg)
        return expanded

    def _load_compile_commands(self, path: Path | None) -> dict[Path, list[str]]:
        if path is None:
            return {}
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TranslationError(f"Cannot read compilation database {path}: {exc}") from exc
        result: dict[Path, list[str]] = {}
        paired_path_flags = {"-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros", "-isysroot", "--sysroot", "-target"}
        skip_paired_flags = {"-o", "-MF", "-MT", "-MQ", "-MJ"}
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("file") or not entry.get("directory"):
                continue
            directory = Path(entry["directory"]).resolve()
            source = Path(entry["file"])
            if not source.is_absolute():
                source = directory / source
            source = source.resolve()
            raw = entry.get("arguments")
            if not isinstance(raw, list):
                command = entry.get("command")
                if not isinstance(command, str):
                    continue
                raw = shlex.split(command)
            args = self._expand_response_files([str(x) for x in raw][1:], directory)
            filtered: list[str] = []
            i = 0
            while i < len(args):
                arg = args[i]
                if arg in {"-c", "-MD", "-MMD", "-MP", "-fsyntax-only"}:
                    i += 1
                    continue
                if arg in skip_paired_flags:
                    i += 2
                    continue
                if arg in paired_path_flags and i + 1 < len(args):
                    value = args[i + 1]
                    if arg in {"-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros", "-isysroot", "--sysroot"}:
                        candidate = Path(value)
                        if not candidate.is_absolute():
                            candidate = directory / candidate
                        value = str(candidate.resolve())
                    filtered.extend([arg, value])
                    i += 2
                    continue
                if arg.startswith("-o") and arg != "-ObjC":
                    i += 1
                    continue
                # The compilation database's source operand is replaced by the
                # absolute source operand supplied by parse().
                candidate = Path(arg)
                if not arg.startswith("-") and (candidate == Path(entry["file"]) or (directory / candidate).resolve() == source):
                    i += 1
                    continue
                # CMake sometimes emits joined include flags (for example
                # -I../generated) rather than the two-token form handled above.
                joined_prefixes = ("-idirafter", "-isystem", "-iquote", "-isysroot", "-include", "-imacros", "-I")
                matched_prefix = next((prefix for prefix in joined_prefixes if arg.startswith(prefix) and len(arg) > len(prefix)), None)
                if matched_prefix:
                    value = arg[len(matched_prefix):]
                    candidate = Path(value)
                    if not candidate.is_absolute():
                        candidate = directory / candidate
                    arg = matched_prefix + str(candidate.resolve())
                elif arg.startswith("--sysroot="):
                    value = arg.split("=", 1)[1]
                    candidate = Path(value)
                    if not candidate.is_absolute():
                        candidate = directory / candidate
                    arg = "--sysroot=" + str(candidate.resolve())
                filtered.append(arg)
                i += 1
            result[source] = filtered
        return result

    def _source_compile_args(self, source: Path) -> list[str]:
        return self.compile_args_by_source.get(source.resolve(), [])

    def _curl_compat_header(self, source: Path) -> Path:
        """Create a parser-only libcurl declaration shim when development headers are absent.

        This deliberately models only the types/constants needed to parse d_netfil.c.
        It is not a libcurl implementation and must never be treated as runtime support.
        """
        header = self._compat_root / "curl" / "curl.h"
        header.parent.mkdir(parents=True, exist_ok=True)
        try:
            source_text = source.read_text(encoding="utf-8", errors="replace")
        except OSError:
            source_text = ""

        # Preserve every CURLOPT_*/CURLM_* token used by this source as a distinct
        # integer constant. Their ABI values are intentionally not claimed here;
        # this shim exists solely to let Clang recover the C AST without libcurl-dev.
        curl_type_tokens = {"CURLM", "CURLU", "CURLSH", "CURLWS"}
        constants = sorted(
            name for name in set(re.findall(r"\b(CURL[A-Z0-9_]+)\b", source_text))
            if name not in curl_type_tokens
        )
        reserved_values = {
            "CURL_ERROR_SIZE": "256",
            "CURL_GLOBAL_ALL": "3L",
            "CURL_GLOBAL_DEFAULT": "3L",
            "CURLE_OK": "0",
            "CURLM_OK": "0",
            "CURLMSG_NONE": "0",
            "CURLMSG_DONE": "1",
        }
        next_value = 10000
        constant_lines: list[str] = []
        for name in constants:
            if name in reserved_values:
                value = reserved_values[name]
            else:
                value = str(next_value)
                next_value += 1
            constant_lines.append(f"#ifndef {name}\n#define {name} ({value})\n#endif")

        functions = sorted(set(re.findall(r"\b(curl_[A-Za-z0-9_]+)\s*\(", source_text)))
        known_functions = {
            "curl_easy_init", "curl_easy_cleanup", "curl_easy_setopt", "curl_easy_getinfo",
            "curl_easy_strerror", "curl_multi_init", "curl_multi_cleanup", "curl_multi_setopt",
            "curl_multi_add_handle", "curl_multi_remove_handle", "curl_multi_perform",
            "curl_multi_wait", "curl_multi_poll", "curl_multi_info_read", "curl_multi_strerror", "curl_global_init",
            "curl_global_cleanup", "curl_slist_append", "curl_slist_free_all",
        }
        declarations = [
            "CURL *curl_easy_init(void);",
            "void curl_easy_cleanup(CURL *);",
            "CURLcode curl_easy_setopt(CURL *, CURLoption, ...);",
            "CURLcode curl_easy_getinfo(CURL *, CURLINFO, ...);",
            "const char *curl_easy_strerror(CURLcode);",
            "CURLM *curl_multi_init(void);",
            "CURLMcode curl_multi_cleanup(CURLM *);",
            "CURLMcode curl_multi_setopt(CURLM *, CURLMoption, ...);",
            "CURLMcode curl_multi_add_handle(CURLM *, CURL *);",
            "CURLMcode curl_multi_remove_handle(CURLM *, CURL *);",
            "CURLMcode curl_multi_perform(CURLM *, int *);",
            "CURLMcode curl_multi_wait(CURLM *, struct curl_waitfd *, unsigned int, int, int *);",
            "CURLMcode curl_multi_poll(CURLM *, struct curl_waitfd *, unsigned int, int, int *);",
            "CURLMsg *curl_multi_info_read(CURLM *, int *);",
            "const char *curl_multi_strerror(CURLMcode);",
            "CURLcode curl_global_init(long);",
            "void curl_global_cleanup(void);",
            "struct curl_slist *curl_slist_append(struct curl_slist *, const char *);",
            "void curl_slist_free_all(struct curl_slist *);",
        ]
        # Old-style unspecified-argument prototypes are sufficient for unrecognized
        # libcurl entry points in this parser-only shim; all known pointer-returning
        # APIs above receive accurate return types to avoid invalid AST shapes.
        declarations.extend(f"extern int {name}();" for name in functions if name not in known_functions)
        content = "\n".join([
            "/* c2luau parser-only libcurl declarations; not a runtime implementation. */",
            "#ifndef C2LUAU_CURL_PARSE_COMPAT_H",
            "#define C2LUAU_CURL_PARSE_COMPAT_H",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "typedef struct CurlHandle CURL;",
            "typedef struct CurlMultiHandle CURLM;",
            "typedef struct curl_slist curl_slist;",
            "typedef long long curl_off_t;",
            "typedef int CURLcode;",
            "typedef int CURLMcode;",
            "typedef int CURLoption;",
            "typedef int CURLMoption;",
            "typedef int CURLINFO;",
            "typedef int CURLMSG;",
            "typedef struct CURLMsg { int msg; CURL *easy_handle; union { void *whatever; CURLcode result; } data; } CURLMsg;",
            "typedef int curl_socket_t;",
            "struct curl_waitfd { curl_socket_t fd; short events; short revents; };",
            "typedef size_t (*curl_write_callback)(char *, size_t, size_t, void *);",
            "typedef size_t (*curl_read_callback)(char *, size_t, size_t, void *);",
            *constant_lines,
            *declarations,
            "#endif",
            "",
        ])
        # Write only when content changes so repeated metadata/AST passes are stable.
        if not header.exists() or header.read_text(encoding="utf-8") != content:
            header.write_text(content, encoding="utf-8")
        return header

    @staticmethod
    def _curl_flags_from_tool(tool: str, *args: str) -> list[str]:
        try:
            proc = subprocess.run([tool, *args], capture_output=True, text=True)
        except FileNotFoundError:
            return []
        return shlex.split(proc.stdout) if proc.returncode == 0 else []

    def _curl_fallback_args(self, source: Path) -> list[str]:
        """Use real libcurl headers when installed, otherwise a parser-only shim."""
        if source.name != "d_netfil.c":
            return []

        flags = self._curl_flags_from_tool("pkg-config", "--cflags", "libcurl")
        if not flags:
            flags = self._curl_flags_from_tool("curl-config", "--cflags")

        include_dirs: list[Path] = []
        i = 0
        while i < len(flags):
            flag = flags[i]
            if flag in {"-I", "-isystem", "-iquote"} and i + 1 < len(flags):
                include_dirs.append(Path(flags[i + 1]))
                i += 2
                continue
            if flag.startswith("-I") and len(flag) > 2:
                include_dirs.append(Path(flag[2:]))
            i += 1

        # Common multiarch and local-prefix paths cover minimal CI images that
        # have the header installed but do not ship pkg-config/curl-config.
        include_dirs.extend([
            Path("/usr/local/include"), Path("/usr/include"),
            Path("/usr/include/x86_64-linux-gnu"), Path("/usr/include/aarch64-linux-gnu"),
            Path("/opt/homebrew/include"), Path("/opt/local/include"),
        ])
        header_found = any((directory / "curl" / "curl.h").is_file() for directory in include_dirs)
        if header_found:
            self.curl_header_mode = "system"
            return flags + ["-include", "curl/curl.h"]

        # No development package is installed. Supply enough declarations for the
        # AST frontend to understand the optional networking code, but make the
        # limitation explicit in translation-report.json.
        shim = self._curl_compat_header(source)
        self.curl_header_mode = "parser-shim"
        return ["-I", str(self._compat_root), "-include", str(shim)]

    def _collect_record_layouts(self, text: str) -> None:
        for chunk in text.split("*** Dumping AST Record Layout")[1:]:
            size_match = re.search(r"\[sizeof=(\d+),\s*align=\d+\]", chunk)
            title = re.search(r"^\s*0\s*\|\s*(?:struct|union)\s+([^\n]+)", chunk)
            if not size_match or not title:
                continue
            size = int(size_match.group(1))
            name = title.group(1).strip()
            fields: dict[str, int] = {}
            for line in chunk.splitlines():
                # Top-level fields are indented exactly three spaces after `|`;
                # deeper indentation is nested-record detail and is not a field
                # of the record named in this layout block.
                match = re.match(r"^\s*(\d+)\s*\|   (.+?)\s*$", line)
                if not match:
                    continue
                field_text = match.group(2)
                if field_text.startswith(("struct ", "union ")) and field_text.endswith(")"):
                    continue
                field_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*\d+)?$", field_text)
                if field_match:
                    fields[field_match.group(1)] = int(match.group(1))
            if "(unnamed at " in name:
                loc = re.search(r"\(unnamed at (.*):(\d+):\d+\)", name)
                if loc:
                    layout_path = (self.root / loc.group(1)).resolve()
                    try:
                        layout_name = layout_path.relative_to(self.root).as_posix()
                    except ValueError:
                        layout_name = layout_path.as_posix()
                    key = (layout_name, int(loc.group(2)))
                    self.record_sizes_by_loc[key] = size
                    self.record_field_offsets_by_loc[key] = fields
            elif name and not name.startswith("("):
                tag = name.split()[0]
                self.record_sizes_by_tag[tag] = size
                self.record_field_offsets_by_tag[tag] = fields

    def parse(self, path: Path, *, ast_cache_path: Path | None = None) -> dict[str, Any]:
        cmd = [self.clang, "-std=gnu2x", "-fsyntax-only", "-Wno-everything", "-Wno-error",
               "-ferror-limit=0", "-Xclang", "-fdump-record-layouts-complete",
               "-Xclang", "-ast-dump=json"]
        cmd += ["-I", str(self.root / "src"), "-I", str(self.root / "src" / "netcode")]
        for p in self.includes:
            cmd += ["-I", str((self.root / p).resolve())]
        # A few SRB2 portability/lookup-table sources intentionally rely on the
        # common C integer typedef headers being present in their includer.
        # These standard headers are harmless for ordinary translation units.
        cmd += ["-include", "stddef.h", "-include", "stdint.h"]
        for d in self.defines:
            cmd.append("-D" + d)
        # Prefer the exact compiler flags emitted by CMake (feature tests,
        # generated config headers, optional-library include paths, target ABI).
        cmd += self._source_compile_args(path)
        cmd += self._curl_fallback_args(path)
        cmd += self.extra_args
        # Compilation databases may carry -Wall/-Werror from the native build;
        # diagnostics are tracked as parse failures only when Clang cannot form an AST.
        cmd += ["-Wno-everything", "-Wno-error"]
        try:
            source_arg = path.relative_to(self.root).as_posix()
        except ValueError:
            source_arg = str(path)
        cmd.append(source_arg)
        try:
            proc = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise TranslationError(f"Clang executable not found: {self.clang}") from e
        if proc.returncode != 0 and path.name == "d_netfil.c":
            curl_failure = re.search(r"unknown type name ['\"](?:CURL|CURLM|CURLcode|CURLMcode|curl_off_t)|undeclared identifier ['\"](?:curl_|CURL)", proc.stderr)
            if curl_failure:
                # The build may expose pkg-config metadata without the matching
                # development headers (or provide stale include flags). Retry with
                # our local declarations while retaining feature macros and paths.
                shim = self._curl_compat_header(path)
                self.curl_header_mode = "parser-shim-retry"
                retry_cmd = [arg for arg in cmd]
                filtered: list[str] = []
                skip_next = False
                for i, arg in enumerate(retry_cmd):
                    if skip_next:
                        skip_next = False
                        continue
                    if arg == "-include" and i + 1 < len(retry_cmd) and retry_cmd[i + 1] == "curl/curl.h":
                        skip_next = True
                        continue
                    filtered.append(arg)
                retry_cmd = filtered
                retry_cmd[1:1] = ["-I", str(self._compat_root), "-include", str(shim)]
                proc = subprocess.run(retry_cmd, cwd=self.root, capture_output=True, text=True)
                if proc.returncode == 0:
                    self.curl_header_mode = "parser-shim-retry"
        if proc.returncode != 0:
            lines = proc.stderr.splitlines()
            errors = [line for line in lines if ": error:" in line or " fatal error:" in line]
            if errors:
                shown = errors[:18]
                if len(errors) > 24:
                    shown += ["... additional diagnostics omitted ..."] + errors[-6:]
                detail = "\n".join(shown)
            else:
                detail = "\n".join(lines[-30:])
            source_display = path.relative_to(self.root) if path.is_relative_to(self.root) else path
            raise TranslationError(f"Clang failed for {source_display}:\n{detail}")
        try:
            marker = proc.stdout.rfind("\n{\n  \"id\":")
            if marker >= 0:
                layout_text = proc.stdout[:marker]
                ast_text = proc.stdout[marker + 1:]
            else:
                layout_text = ""
                ast_text = proc.stdout
            if layout_text:
                self._collect_record_layouts(layout_text)
            if ast_cache_path is not None:
                ast_cache_path.parent.mkdir(parents=True, exist_ok=True)
                ast_cache_path.write_text(ast_text, encoding="utf-8")
            return json.loads(ast_text)
        except json.JSONDecodeError as e:
            raise TranslationError(f"Clang returned invalid AST JSON for {path}: {e}") from e


class OutParams:
    """Whole-program pass: pointer parameters that can become extra return values.

    A parameter qualifies when its function only ever reads or writes `*p`, every
    call passes `&something` free of side effects, and the function itself is
    never used as a value.
    """
    SCALAR = re.compile(r"^(int|unsigned int|short|unsigned short|long|unsigned long|float|double|boolean|fixed_t|angle_t|tic_t|u?int(8|16|32|64)_t|U?INT(16|32|64)) \*$")

    def __init__(self):
        self.candidates: dict[str, set[int]] = {}
        self.rejected: set[tuple[str, int]] = set()
        self.escaped: set[str] = set()

    @staticmethod
    def key(ref: dict[str, Any], statics: set[str], unit: str) -> str:
        name = ref.get("name", "")
        return f"{unit}::{name}" if name in statics else name

    @staticmethod
    def statics_of(ast: dict[str, Any]) -> set[str]:
        return {n.get("name") for n in children(ast) if n.get("kind") == "FunctionDecl" and n.get("storageClass") == "static"}

    def collect(self, ast: dict[str, Any], unit: str) -> None:
        statics = self.statics_of(ast)
        stack = [ast]
        while stack:
            node = stack.pop()
            kids = children(node)
            kind = node.get("kind")
            if kind == "FunctionDecl" and any(k.get("kind") == "CompoundStmt" for k in kids):
                self._definition(node, self.key(node, statics, unit))
            if kind == "CallExpr" and kids:
                callee = strip_implicit(kids[0])
                ref = callee.get("referencedDecl", {})
                if ref.get("kind") == "FunctionDecl":
                    key = self.key(ref, statics, unit)
                    for i, arg in enumerate(kids[1:]):
                        arg = strip_implicit(arg)
                        if not (arg.get("kind") == "UnaryOperator" and arg.get("opcode") == "&" and self._pure(arg)):
                            self.rejected.add((key, i))
                    stack.extend(kids[1:])
                    continue
            if kind == "DeclRefExpr" and node.get("referencedDecl", {}).get("kind") == "FunctionDecl":
                self.escaped.add(self.key(node["referencedDecl"], statics, unit))
            stack.extend(kids)

    def _pure(self, node: dict[str, Any]) -> bool:
        if node.get("kind") in {"CallExpr", "CompoundAssignOperator"} or node.get("opcode") in {"=", "++", "--"}:
            return False
        return all(self._pure(k) for k in children(node))

    def _definition(self, node: dict[str, Any], key: str) -> None:
        params = [k for k in children(node) if k.get("kind") == "ParmVarDecl"]
        for i, param in enumerate(params):
            if not param.get("name") or not self.SCALAR.match(c_type(param)):
                continue
            total, derefs = 0, 0
            stack = [node]
            while stack:
                n = stack.pop()
                kids = children(n)
                stack.extend(kids)
                if n.get("kind") == "DeclRefExpr" and n.get("referencedDecl", {}).get("id") == param.get("id"):
                    total += 1
                if n.get("kind") == "UnaryOperator" and n.get("opcode") == "*" and kids:
                    if strip_implicit(kids[0]).get("referencedDecl", {}).get("id") == param.get("id"):
                        derefs += 1
            if total and total == derefs:
                self.candidates.setdefault(key, set()).add(i)

    def indexes(self, key: str) -> list[int]:
        if key in self.escaped:
            return []
        return sorted(i for i in self.candidates.get(key, ()) if (key, i) not in self.rejected)

    def rewrite(self, ast: dict[str, Any], unit: str) -> None:
        """Annotate the AST so the emitter treats qualifying pointers as plain values."""
        statics = self.statics_of(ast)
        stack = [ast]
        while stack:
            node = stack.pop()
            kids = children(node)
            stack.extend(kids)
            if node.get("kind") == "CallExpr" and kids:
                ref = strip_implicit(kids[0]).get("referencedDecl", {})
                if ref.get("kind") == "FunctionDecl":
                    found = [i for i in self.indexes(self.key(ref, statics, unit)) if i + 1 < len(kids)]
                    if found:
                        node["c2luauOut"] = found
                        for i in found:
                            strip_implicit(kids[i + 1])["c2luauOut"] = True
            if node.get("kind") == "FunctionDecl" and any(k.get("kind") == "CompoundStmt" for k in kids):
                params = [k for k in kids if k.get("kind") == "ParmVarDecl"]
                found = self.indexes(self.key(node, statics, unit))
                if found:
                    node["c2luauReturns"] = [params[i]["name"] for i in found]
                    self._values(node, {params[i]["id"] for i in found})

    def _values(self, node: dict[str, Any], ids: set[str]) -> None:
        kids = children(node)
        if node.get("kind") == "UnaryOperator" and node.get("opcode") == "*" and kids:
            ref = strip_implicit(kids[0]).get("referencedDecl", {})
            if ref.get("id") in ids:
                typ = node.get("type", {})
                node.clear()
                node.update(kind="DeclRefExpr", type=typ, referencedDecl=ref)
                return
        for kid in kids:
            self._values(kid, ids)


LIBC = {"fopen", "fclose", "fread", "fwrite", "fseek", "ftell", "fgets", "fgetc", "fputc", "fprintf",
        "feof", "ferror", "remove", "rename", "access", "strtol", "chdir", "getcwd", "strlen", "strcmp", "strncmp", "strcasecmp", "strncasecmp", "stricmp", "strnicmp", "strcpy", "strncpy", "strcat",
        "strncat", "strlcpy", "strlcat", "strchr", "strrchr", "strstr", "strdup", "strtok", "sprintf", "snprintf", "vsprintf", "sscanf", "fputs", "fflush", "setvbuf", "setlocale",
        "atoi", "toupper", "tolower", "isspace", "isdigit", "isalpha", "isalnum", "isupper", "islower", "isprint", "ispunct",
        "opendir", "readdir", "closedir", "rewinddir", "stat", "lstat", "realpath", "fileno", "fstat", "strerror", "__errno_location", "setbuf"}


# z_zone.c keeps a header in front of every block and finds it with pointer
# subtraction. A Luau buffer cannot be offset that way, so the header lives in a
# side table keyed by the payload buffer.
ZONE_OVERRIDES: dict[str, str] = {
"Z_Malloc2": r'''function(size, tag, user, alignbits, file, line)
    if user == nil and tag >= shared.PU_PURGELEVEL then
        platform.compat["I_Error"]("Z_Malloc: attempted to allocate purgable block (size %s) with no user", shared.sizeu1(size))
    end
    local ptr = buffer.create(size)
    zone[ptr] = { tag = tag, user = user, size = size, file = file, line = line }
    if user ~= nil then platform.system.assignDeref(user, ptr) end
    return ptr
end''',
"Z_Calloc2": r'''function(size, tag, user, alignbits, file, line)
    -- buffer.create is already zero filled
    return shared.__impl_Z_Malloc2(size, tag, user, alignbits, file, line)
end''',
"Z_Free2": r'''function(ptr, file, line)
    if ptr == nil then return end
    local key = zoneKey(ptr)
    local block = zone[key]
    if block == nil then
        -- typed records and arrays are left to the Luau garbage collector
        if typeof(key) ~= "buffer" then return end
        platform.compat["I_Error"]("Z_Free at %s:%d: wrong id", file, line)
        return
    end
    if block.tag ~= shared.PU_LUA then shared.LUA_InvalidateUserdata(ptr) end
    if block.user ~= nil then platform.system.assignDeref(block.user, nil) end
    zone[key] = nil
end''',
"Z_Realloc2": r'''function(ptr, size, tag, user, alignbits, file, line)
    if size == 0 then
        shared.__impl_Z_Free2(ptr, file, line)
        return nil
    end
    if ptr == nil then
        return shared.__impl_Z_Malloc2(size, tag, user, alignbits, file, line)
    end
    local key = zoneKey(ptr)
    local block = zone[key]
    if block == nil then
        if typeof(key) ~= "buffer" then return ptr end
        platform.compat["I_Error"]("Z_ReallocAlign at %s:%d: wrong id", file, line)
    end
    local result = shared.__impl_Z_Malloc2(size, tag, user, alignbits, file, line)
    buffer.copy(result, 0, key, 0, math.min(size, block.size))
    -- the old owner must not be cleared if it now holds the new block
    if block.user == user then block.user = nil end
    shared.__impl_Z_Free2(key, file, line)
    return result
end''',
"Z_FreeTags": r'''function(lowtag, hightag)
    local doomed = {}
    for ptr, block in zone do
        if block.tag >= lowtag and block.tag <= hightag then table.insert(doomed, ptr) end
    end
    for _, ptr in doomed do
        if zone[ptr] then shared.__impl_Z_Free2(ptr, "src/z_zone.c", 402) end
    end
end''',
"Z_IterateTags": r'''function(lowtag, hightag, iterfunc)
    if not iterfunc then platform.compat["I_Error"]("Z_IterateTags: no iterator function was given") end
    local matches = {}
    for ptr, block in zone do
        if block.tag >= lowtag and block.tag <= hightag then table.insert(matches, ptr) end
    end
    for _, ptr in matches do
        if zone[ptr] and platform.libc.truthy(iterfunc(ptr)) then
            shared.__impl_Z_Free2(ptr, "src/z_zone.c", 428)
        end
    end
end''',
"Z_CheckHeap": r'''function(i)
    for ptr, block in zone do
        if block.user ~= nil and platform.system.deref(block.user) ~= ptr then
            platform.compat["I_Error"]("Z_CheckHeap %d: block owned by %s:%d doesn't have a proper user", i, block.file, block.line)
        end
    end
end''',
"Z_ChangeTag2": r'''function(ptr, tag, file, line)
    if ptr == nil then return end
    local block = zone[zoneKey(ptr)]
    if block == nil then return end
    if tag >= shared.PU_PURGELEVEL and block.user == nil then
        platform.compat["I_Error"]("Internal memory management error: tried to make block purgable but it has no owner")
    end
    block.tag = tag
end''',
"Z_SetUser2": r'''function(ptr, newuser, file, line)
    if ptr == nil then return end
    local block = zone[zoneKey(ptr)]
    if block ~= nil then block.user = newuser end
    if newuser ~= nil then platform.system.assignDeref(newuser, ptr) end
end''',
"Z_TagsUsage": r'''function(lowtag, hightag)
    local total = 0
    for _, block in zone do
        if block.tag >= lowtag and block.tag <= hightag then total += block.size end
    end
    return total
end''',
}

ZONE_PRELUDE = r'''local zone = {}
local function zoneKey(ptr)
    if type(ptr) == "table" and typeof(ptr.buf) == "buffer" and (ptr.off or 0) == 0 then
        return ptr.buf
    end
    return ptr
end'''


class CToLuau:
    def __init__(self, root: Path, ast: dict[str, Any], source: Path, out_root: Path,
                 globals_registry: set[str], global_types: dict[str, str], known_functions: set[str],
                 records: dict[str, Record], strict: bool = False, defined_functions: set[str] | None = None):
        self.root = root
        self.ast = ast
        self.source = source
        self.out_root = out_root
        self.globals_registry = globals_registry
        self.global_types = global_types
        self.known_functions = known_functions
        self.defined_functions = defined_functions or set()
        # Non-static functions defined in this translation unit have a concrete
        # shared.__impl_* implementation in this module. Calls within the same
        # module can use it directly instead of depending on a registry wrapper.
        self.unit_function_names: set[str] = set()
        self.records = records
        self.record_names = set(records)
        self.strict = strict
        try:
            self.source_text = source.read_text(encoding="utf-8", errors="replace")
        except OSError:
            self.source_text = ""
        # OffsetOfExpr nodes often refer to the same headers many times. Cache
        # their source text per file; rereading a large header for every node
        # made the emission pass effectively quadratic in disk I/O.
        self._source_text_cache: dict[Path, str] = {source.resolve(): self.source_text}
        self.lines: list[str] = []
        self.indent = 0
        self.errors: list[str] = []
        self.locals: set[str] = set()
        self.local_types: dict[str, str] = {}
        self.static_names: set[str] = set()
        self.pack_statics = False
        self.out_returns: list[str] = []
        self.current_function = ""
        self.loop_depth = 0
        self.switch_depth = 0
        self.control_stack: list[str] = []
        self.loop_contexts: list[tuple[str, str | None]] = []
        self.label_names: set[str] = set()
        self.boxed_locals: set[str] = set()
        self.goto_enabled = False
        # FIELDFROM(type, ptr, field, next) expands to two offsetof nodes.
        # Clang records both nodes at the macro expansion location, so index
        # the source invocation once and associate offsets in AST traversal order.
        self._macro_offset_parts: dict[str, tuple[str, str]] = {}
        self._index_macro_offsetof_nodes()

    def emit(self, s: str = "") -> None:
        if s.startswith("("):
            s = "do end; " + s
        self.lines.append("    " * self.indent + s if s else "")

    def block(self):
        class _Block:
            def __init__(self, parent): self.p = parent
            def __enter__(self): self.p.indent += 1
            def __exit__(self, *exc): self.p.indent -= 1
        return _Block(self)

    def error(self, node: dict[str, Any], msg: str) -> str:
        loc = node.get("loc") or node.get("range", {}).get("begin") or {}
        line = loc.get("line", "?")
        if line == "?":
            for key in ("expansionLoc", "spellingLoc"):
                nested = loc.get(key, {}) if isinstance(loc, dict) else {}
                if nested.get("line") is not None:
                    line = nested["line"]
                    break
        item = f"{self.source.relative_to(self.root)}:{line}: {msg} [{node.get('kind')}]"
        self.errors.append(item)
        if self.strict:
            raise TranslationError(item)
        self.emit("-- C2LUAU_UNSUPPORTED: " + msg.replace("--", "-") + f" ({line})")
        return "nil"

    def is_global(self, name: str) -> bool:
        return name in self.globals_registry and name not in self.locals and name not in self.static_names

    def ident(self, name: str) -> str:
        if name in self.static_names:
            if name in self.locals:
                return clean_name(name) + (".value" if name in self.boxed_locals else "")
            return self.static_target(name)
        if name not in self.defined_functions and name.startswith(EXTERNAL_PLATFORM_PREFIXES):
            return f"platform.compat[{luau_string(name)}]"
        if self.is_global(name):
            return "shared." + clean_field(name)
        if name in self.boxed_locals:
            return clean_name(name) + ".value"
        return clean_name(name)

    def static_target(self, name: str) -> str:
        # Luau allows only 200 locals per chunk; large translation units keep statics in a table.
        return "__s." + clean_name(name) if self.pack_statics else clean_name(name)

    def scalar_pointer_element(self, typ: str) -> str | None:
        """Return the scalar pointee type for a non-byte C pointer.

        C pointers to numeric scalars are represented by buffers when allocated,
        or by reference/table wrappers for address-taken Luau values. They must
        never be emitted as ordinary Luau table indexing without checking the
        representation first.
        """
        raw = re.sub(r"\b(const|volatile|restrict)\b", "", typ).strip()
        if not raw.endswith("*") or raw.endswith("**") or type_is_byte_pointer(raw):
            return None
        base = raw[:-1].strip()
        if not base or "*" in base or "(" in base or re.search(r"\b(struct|union)\b", base):
            return None
        if base == "void" or base.startswith(("struct ", "union ")):
            return None
        if base.startswith("enum ") or luau_type(base) == "number" or base in {"float", "double", "bool", "_Bool", "boolean", "boolean_t"}:
            size = self._c_type_size(base)
            if size in {1, 2, 4, 8}:
                return base
        return None

    def is_scalar_pointer_subscript(self, node: dict[str, Any]) -> bool:
        kids = children(node)
        return bool(kids and self.scalar_pointer_element(c_type(kids[0])))

    def is_byte_subscript(self, node: dict[str, Any]) -> bool:
        kids = children(node)
        if not kids:
            return False
        base = kids[0]
        bt = c_type(base)
        if type_is_byte_pointer(bt):
            return True
        # C array decays to pointer; also handle typedef'd UINT8 arrays.
        if type_is_byte_array(bt):
            return True
        return False

    def is_record_type(self, t: str) -> bool:
        base = t.replace("const ", "").replace("volatile ", "").replace("restrict ", "").strip()
        base = re.sub(r"\[[^]]*\]", "", base).strip()
        while base.endswith("*"):
            base = base[:-1].strip()
        base = re.sub(r"\b(struct|union)\s+", "", base).strip()
        return base in self.record_names

    def is_record_pointer(self, t: str) -> bool:
        return t.strip().endswith("*") and self.is_record_type(t)

    def record_base(self, t: str) -> str | None:
        if not self.is_record_type(t):
            return None
        base = t.replace("const ", "").replace("volatile ", "").replace("restrict ", "").strip()
        base = re.sub(r"\[[^]]*\]", "", base).strip()
        while base.endswith("*"):
            base = base[:-1].strip()
        base = re.sub(r"\b(struct|union)\s+", "", base).strip()
        return base if base in self.record_names else None

    def allocator_name(self, node: dict[str, Any]) -> str | None:
        target = strip_implicit(node)
        found: str | None = None
        def visit(n: dict[str, Any]):
            nonlocal found
            if found is not None:
                return
            if n.get("kind") == "CallExpr":
                kids = children(n)
                callee = strip_implicit(kids[0]) if kids else {}
                if callee.get("kind") == "DeclRefExpr":
                    name = callee.get("referencedDecl", {}).get("name", "")
                    if name in {"malloc", "calloc", "realloc", "Z_Malloc", "Z_Calloc", "Z_Malloc2", "Z_Calloc2", "Z_MallocAlign", "Z_CallocAlign"}:
                        found = name
                        return
            for child in children(n):
                visit(child)
        visit(target)
        return found

    def record_allocation(self, node: dict[str, Any], typ: str) -> str | None:
        # A list of pointers (T **) holds Luau values, so it is a table, not bytes.
        if re.search(r"\*\s*(const\s*)?\*\s*(const)?$", typ.strip()):
            name = self.allocator_name(node)
            if name:
                call = strip_implicit(node)
                while call.get("kind") != "CallExpr" and children(call):
                    call = strip_implicit(children(call)[-1])
                if call.get("kind") == "CallExpr":
                    args = [self.expr(x) for x in children(call)[1:]]
                    helper = "list_realloc" if name == "realloc" else "list_alloc"
                    return f"platform.system.{helper}({', '.join(args)})"
        base = self.record_base(typ)
        if base and self.allocator_name(node):
            return f"types.new_{base}()"
        return None

    def lvalue(self, node: dict[str, Any]) -> str:
        k = node.get("kind")
        kids = children(node)
        if k == "DeclRefExpr":
            ref = node.get("referencedDecl", {})
            return self.ident(ref.get("name", node.get("name", "_unknown")))
        if k in {"MemberExpr"}:
            base = self.member_base(node, kids[0]) if kids else "nil"
            bt = c_type(kids[0]).replace("const ", "").strip() if kids else ""
            if node.get("isArrow") and bt.endswith("*") and not type_is_byte_pointer(bt) and not self.is_record_pointer(bt) and not re.search(r"struct\s+\w+\s*\*", bt):
                base_node = strip_implicit(kids[0])
                if base_node.get("kind") == "DeclRefExpr" and base_node.get("referencedDecl", {}).get("name") in self.boxed_locals:
                    base += ".value"
            name = clean_field(node.get("name", "field"))
            return base + ("." + name if not name.startswith("[") else name)
        if k == "ArraySubscriptExpr" and len(kids) >= 2:
            if self.is_byte_subscript(node):
                base = self.expr(kids[0]); idx = self.expr(kids[1])
                return f"platform.system.ptr_readu8({base}, {idx})"
            scalar_type = self.scalar_pointer_element(c_type(kids[0]))
            if scalar_type:
                return f"platform.system.ptr_read_scalar({self.expr(kids[0])}, {self.expr(kids[1])}, {luau_string(scalar_type)})"
            return f"{self.expr(kids[0])}[({self.expr(kids[1])} + 1)]"
        if k in {"UnaryOperator"} and node.get("opcode") == "*":
            if not kids: return "nil"
            ptype = c_type(kids[0]).replace("const ", "").strip()
            val = self.expr(kids[0])
            if type_is_byte_pointer(ptype):
                return f"platform.system.ptr_readu8({val}, 0)"
            scalar_type = self.scalar_pointer_element(ptype)
            if scalar_type:
                return f"platform.system.ptr_read_scalar({val}, 0, {luau_string(scalar_type)})"
            if self.is_record_pointer(ptype) or re.search(r"struct\s+\w+\s*\*", ptype):
                return val
            return f"platform.system.deref({val})" if ptype.endswith("*") else val
        return self.expr(node)

    def member_base(self, node: dict[str, Any], base: dict[str, Any]) -> str:
        target = base
        while target.get("kind") in {"ImplicitCastExpr", "ParenExpr", "CStyleCastExpr"} and children(target):
            target = children(target)[0]
        if node.get("isArrow") and target.get("kind") == "UnaryOperator" and target.get("opcode") == "&" and children(target):
            return self.expr(children(target)[0])
        text = self.expr(base)
        return "(" + text + ")" if text.startswith("{") else text

    def store(self, lv: str, rhs: str) -> str:
        """A Luau statement writing rhs to a lowered lvalue (which may be a runtime read call)."""
        m = re.match(r"^platform\.system\.deref\((.*)\)$", lv, re.S)
        if m:
            return f"platform.system.assignDeref({m.group(1)}, {rhs})"
        m = re.match(r"^platform\.system\.ptr_readu8\((.*)\)$", lv, re.S)
        if m:
            return f"platform.system.ptr_writeu8({m.group(1)}, {rhs})"
        m = re.match(r"^platform\.system\.ptr_read_scalar\((.*)\)$", lv, re.S)
        if m:
            first = self._split_top_level_comma(m.group(1))
            second = self._split_top_level_comma(first[1]) if first else None
            if first and second:
                return f"platform.system.ptr_write_scalar({first[0]}, {second[0]}, {second[1]}, {rhs})"
        return f"{lv} = {rhs}"

    @staticmethod
    def _is_attribute_node(node: dict[str, Any]) -> bool:
        kind = node.get("kind", "")
        return kind.endswith("Attr") or kind in {"FullComment", "AnnotateAttr"}

    @staticmethod
    def int_division(op: str, typ: str, l: str, r: str) -> str | None:
        """C integer / and % truncate toward zero; Luau's operators do not."""
        if op not in {"/", "%"} or re.search(r"float|double|\*", typ):
            return None
        return f"(math.modf({l} / {r}))" if op == "/" else f"math.fmod({l}, {r})"

    @staticmethod
    def as_int(node: dict[str, Any], condition: str) -> str:
        """A C comparison is the integer 0 or 1 wherever it is used as a value."""
        return condition if node.get("c2luauCond") else f"(if {condition} then 1 else 0)"

    def truth(self, node: dict[str, Any] | None) -> str:
        """A C condition. Luau treats 0 as true, so integers need an explicit test."""
        if not node:
            return "true"
        inner = strip_implicit(node)
        inner["c2luauCond"] = True  # keep comparisons as Luau booleans here
        text = self.expr(node)
        if inner.get("opcode") in {"==", "!=", "<", "<=", ">", ">=", "&&", "||", "!"} or type_is_pointer(c_type(inner)):
            return text
        return f"platform.libc.truthy({text})"

    def _expression_has_side_effects(self, node: dict[str, Any] | None) -> bool:
        """Whether evaluating a C expression can change observable program state.

        C permits value-only expression statements such as ``(void)choice`` and
        ``x + 1``. Luau does not permit arbitrary expression statements, so those
        must disappear when their value is discarded. Expressions that contain
        calls, writes, increments, or vararg consumption are retained.
        """
        if not node:
            return False
        kind = node.get("kind", "")
        kids = children(node)
        if self._is_attribute_node(node):
            return False
        if kind == "GenericSelectionExpr":
            # The controlling expression and unselected associations are unevaluated.
            associations = [
                child for child in kids
                if child.get("associationKind") in {"case", "default"}
            ]
            selected = next((child for child in associations if child.get("selected") is True), None)
            return any(self._expression_has_side_effects(child) for child in children(selected or {}))
        if kind in {"CallExpr", "VAArgExpr", "AtomicExpr", "CXXNewExpr", "CXXDeleteExpr"}:
            return True
        if kind in {"BinaryOperator", "CompoundAssignOperator"}:
            if node.get("opcode") in {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}:
                return True
        if kind == "UnaryOperator" and node.get("opcode") in {"++", "--"}:
            return True
        return any(self._expression_has_side_effects(child) for child in kids)

    def _out_call(self, node: dict[str, Any], keep_result: bool) -> str:
        """A call whose out-pointers come back as extra return values."""
        kids = children(node)
        args = [self.expr(x) for x in kids[1:]]
        stores, names = [], []
        for n, i in enumerate(node["c2luauOut"]):
            target = strip_implicit(children(strip_implicit(kids[i + 1]))[0])
            args[i] = self.expr(target)
            names.append(f"__o{n}")
            stores.append(self.store(self.lvalue(target), f"__o{n}"))
        plain = dict(node)
        del plain["c2luauOut"]
        head = self.expr(plain).split("(", 1)[0]
        body = f"local __r, {', '.join(names)} = {head}({', '.join(args)}); " + "; ".join(stores)
        return f"(function() {body}; return __r end)()" if keep_result else f"do {body} end"

    def _expression_statement(self, node: dict[str, Any] | None) -> str | None:
        """Return a valid Luau statement for a C full-expression, or None if pure."""
        if not self._expression_has_side_effects(node):
            return None
        if strip_implicit(node).get("c2luauOut"):
            return self._out_call(strip_implicit(node), False)  # no closure needed
        expression = self.expr(node)
        # Luau only accepts calls and assignments as expression statements. The
        # do/local wrapper is valid for every expression shape while preserving
        # its effects and explicitly discarding the C result.
        return "do local __c2luau_discarded = " + expression + " end"

    def _emit_expression_statement(self, node: dict[str, Any] | None) -> None:
        statement = self._expression_statement(node)
        if statement is not None:
            self.emit(statement)

    def _stmt_expr(self, node: dict[str, Any]) -> str:
        """Lower GNU ({ ...; value; }) to a Luau IIFE with a returned final value.

        Names declared inside the expression are scoped to the generated closure.
        C control transfers which escape the statement-expression body are rejected
        rather than silently changing their target to the generated Luau closure.
        """
        kids = children(node)
        body = next((child for child in kids if child.get("kind") == "CompoundStmt"), None)
        if body is None:
            return self.error(node, "GNU statement expression has no compound body")

        def has_escaping_control(n: dict[str, Any]) -> str | None:
            kind = n.get("kind")
            if kind in {"ReturnStmt", "GotoStmt", "IndirectGotoStmt", "LabelStmt", "BreakStmt", "ContinueStmt"}:
                return kind
            for child in children(n):
                found = has_escaping_control(child)
                if found:
                    return found
            return None

        escaping = has_escaping_control(body)
        if escaping:
            return self.error(node, f"GNU statement expression contains escaping control flow ({escaping})")

        statements = children(body)
        last = statements[-1] if statements else None
        value_kinds = {
            "BinaryOperator", "CompoundAssignOperator", "CallExpr", "UnaryOperator",
            "ConditionalOperator", "GenericSelectionExpr", "CStyleCastExpr",
            "CXXStaticCastExpr", "CXXReinterpretCastExpr", "CXXConstCastExpr",
            "ArraySubscriptExpr", "MemberExpr", "DeclRefExpr", "IntegerLiteral",
            "FloatingLiteral", "CharacterLiteral", "StringLiteral", "VAArgExpr",
            "CXXBoolLiteralExpr", "GNUNullExpr", "StmtExpr", "OffsetOfExpr",
            "PredefinedExpr", "InitListExpr", "CompoundLiteralExpr",
        }
        if last and strip_implicit(last).get("kind") not in value_kinds:
            last = None

        saved_lines = self.lines
        saved_indent = self.indent
        saved_locals = self.locals
        saved_local_types = self.local_types
        saved_boxed_locals = self.boxed_locals
        saved_goto_enabled = self.goto_enabled
        self.lines = []
        self.indent = 0
        self.locals = set(saved_locals)
        self.local_types = dict(saved_local_types)
        self.boxed_locals = set(saved_boxed_locals)
        self.goto_enabled = False
        try:
            preceding = statements[:-1] if last is not None else statements
            for statement in preceding:
                self.stmt(statement)
            result_type = c_type(node).strip()
            if last is not None and result_type != "void":
                self.emit("return " + self.expr(last))
            elif last is not None:
                self.stmt(last)
            body_lines = self.lines
        finally:
            self.lines = saved_lines
            self.indent = saved_indent
            self.locals = saved_locals
            self.local_types = saved_local_types
            self.boxed_locals = saved_boxed_locals
            self.goto_enabled = saved_goto_enabled

        rendered = "\n".join("    " + line if line else "" for line in body_lines)
        if rendered:
            return "(function()\n" + rendered + "\nend)()"
        return "(function() end)()"

    def _source_location(self, node: dict[str, Any]) -> tuple[str, int] | None:
        loc = node.get("range", {}).get("begin", {})
        if not isinstance(loc, dict):
            loc = node.get("loc", {})
        if not isinstance(loc, dict):
            return None
        for key in ("expansionLoc", "spellingLoc"):
            nested = loc.get(key)
            if isinstance(nested, dict) and isinstance(nested.get("offset"), int):
                filename = nested.get("file") or loc.get("file")
                return (filename, nested["offset"]) if isinstance(filename, str) else ("", nested["offset"])
        value = loc.get("offset")
        if isinstance(value, int):
            filename = loc.get("file")
            return (filename, value) if isinstance(filename, str) else ("", value)
        return None

    def _source_offset(self, node: dict[str, Any]) -> int | None:
        location = self._source_location(node)
        return location[1] if location else None

    def _source_text_for_node(self, node: dict[str, Any]) -> tuple[str, int] | None:
        location = self._source_location(node)
        if location is None:
            return None
        filename, offset = location
        if filename:
            candidate = Path(filename)
            if not candidate.is_absolute():
                candidate = (self.root / candidate).resolve()
            else:
                candidate = candidate.resolve()
            cached = self._source_text_cache.get(candidate)
            if cached is None:
                try:
                    cached = candidate.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    cached = None
                if cached is not None:
                    self._source_text_cache[candidate] = cached
            if cached is not None:
                return cached, offset
        return self.source_text, offset

    @staticmethod
    def _macro_arguments_at(source_text: str, macro_name: str, start: int = 0) -> list[str] | None:
        """Return balanced top-level arguments without copying the rest of a source file."""
        match = re.compile(r"\s*" + re.escape(macro_name) + r"\s*\(").match(source_text, start)
        if not match:
            return None
        open_paren = match.end() - 1
        depth = 0
        quote: str | None = None
        escaped = False
        close = None
        for index in range(open_paren, len(source_text)):
            char = source_text[index]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {"\"", "'"}:
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close = index
                    break
        if close is None:
            return None
        body = source_text[open_paren + 1:close]
        args: list[str] = []
        while True:
            split = CToLuau._split_top_level_comma(body)
            if split is None:
                args.append(body.strip())
                break
            args.append(split[0])
            body = split[1]
        # FIELDFROM's fourth argument sometimes has an explanatory block comment
        # immediately before the identifier (for example /* -> */linecount).
        args = [re.sub(r"/\*.*?\*/|//[^\r\n]*", "", arg, flags=re.S).strip() for arg in args]
        return args

    def _index_macro_offsetof_nodes(self) -> None:
        """Pair Clang OffsetOfExpr nodes emitted from each FIELDFROM invocation."""
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
        invocation_info: dict[tuple[str, int], tuple[str, list[str]]] = {}
        macro_invocation_re = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")

        def visit(node: dict[str, Any]) -> None:
            if node.get("kind") == "OffsetOfExpr" and node.get("id"):
                location = self._source_location(node)
                source_data = self._source_text_for_node(node)
                if location is not None and source_data is not None:
                    source_text, offset = source_data
                    macro_match = macro_invocation_re.match(source_text, offset)
                    if macro_match:
                        macro_name = macro_match.group(1)
                        # Keep this narrow: arbitrary macros can contain offsets in
                        # their arguments, but field/offset wrappers have an
                        # unambiguous layout-oriented name.
                        if macro_name.upper() == "FIELDFROM" or re.search(r"FIELD|OFFSET", macro_name, re.I):
                            filename, source_offset = location
                            key = (filename, source_offset)
                            grouped.setdefault(key, []).append(node)
                            if key not in invocation_info:
                                args = self._macro_arguments_at(source_text, macro_name, offset)
                                if args is not None:
                                    invocation_info[key] = (macro_name, args)
            for child in children(node):
                visit(child)

        visit(self.ast)
        for key, nodes in grouped.items():
            macro_name, args = invocation_info.get(key, ("", []))
            if macro_name.upper() == "FIELDFROM" and len(args) == 4 and len(nodes) >= 2:
                type_name, source_member, target_member = args[0], args[2], args[3]
                # FIELDFROM is `(char *)ptr + offsetof(type, next) -
                # offsetof(type, field)`, so its first AST node is `next`.
                self._macro_offset_parts[nodes[0]["id"]] = (type_name, target_member)
                self._macro_offset_parts[nodes[1]["id"]] = (type_name, source_member)
            elif len(args) == 2:
                # Handle simple wrappers such as FIELD_OFFSET(type, member) or
                # OFFSET_OF(type, member), each of which expands to one offsetof.
                type_name, member = args
                for node in nodes:
                    self._macro_offset_parts[node["id"]] = (type_name, member)

    @staticmethod
    def _split_top_level_comma(text: str) -> tuple[str, str] | None:
        depth = 0
        quote: str | None = None
        escaped = False
        for index, char in enumerate(text):
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {"\"", "'"}:
                quote = char
            elif char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            elif char == "," and depth == 0:
                return text[:index].strip(), text[index + 1:].strip()
        return None

    def _offsetof_source_parts(self, node: dict[str, Any]) -> tuple[str, str] | None:
        source_data = self._source_text_for_node(node)
        if source_data is None:
            return None
        source_text, offset = source_data
        if not source_text:
            return None
        # Only inspect a short prefix to find the opening parenthesis; then
        # scan the original text by absolute offset instead of copying its tail.
        prefix = source_text[offset:offset + 65]
        relative_open = prefix.find("(")
        if relative_open < 0 or relative_open > 64:
            return None
        open_paren = offset + relative_open
        depth = 0
        quote: str | None = None
        escaped = False
        close = None
        for i in range(open_paren, len(source_text)):
            char = source_text[i]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue
            if char in {"\"", "'"}:
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close = i
                    break
        if close is None:
            return None
        split = self._split_top_level_comma(source_text[open_paren + 1:close])
        return split

    def _c_type_size(self, typ: str) -> int | None:
        raw = re.sub(r"\b(const|volatile|restrict)\b", "", typ).strip()
        raw = re.sub(r"\s+", " ", raw)
        primitives = {
            "char": 1, "signed char": 1, "unsigned char": 1,
            "_Bool": 1, "bool": 1,
            "short": 2, "short int": 2, "unsigned short": 2, "unsigned short int": 2,
            "int": 4, "unsigned": 4, "unsigned int": 4,
            "float": 4, "long": 8, "long int": 8, "unsigned long": 8,
            "unsigned long int": 8, "long long": 8, "long long int": 8,
            "unsigned long long": 8, "double": 8, "long double": 16,
            "size_t": 8, "ssize_t": 8, "intptr_t": 8, "uintptr_t": 8,
            # Fixed-width C integer typedefs must remain numeric and retain their
            # element width when used through pointers (e.g. RandomState_Seed's
            # uint32_t * seeds parameter).
            "int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2,
            "int32_t": 4, "uint32_t": 4, "int64_t": 8, "uint64_t": 8,
            "fixed_t": 4, "ufixed_t": 4, "angle_t": 4, "tic_t": 4,
            "boolean_t": 1,
            "INT8": 1, "UINT8": 1, "INT16": 2, "UINT16": 2,
            "INT32": 4, "UINT32": 4, "INT64": 8, "UINT64": 8,
            "void *": 8, "char *": 8,
        }
        if raw in primitives:
            return primitives[raw]
        if raw.endswith("*"):
            return 8
        array = re.match(r"^(.*?)\s*((?:\[\s*\d+\s*\])+)$", raw)
        if array:
            base = array.group(1).strip()
            dims = [int(x) for x in re.findall(r"\[(\s*\d+\s*)\]", array.group(2))]
            element_size = self._c_type_size(base)
            if element_size is None:
                return None
            total = element_size
            for dim in dims:
                total *= dim
            return total
        base = re.sub(r"^(struct|union)\s+", "", raw)
        rec = self.records.get(base)
        if rec and rec.size_bytes is not None:
            return rec.size_bytes
        return None

    def _offsetof(self, node: dict[str, Any]) -> str:
        parts = self._macro_offset_parts.get(node.get("id", ""))
        if parts is None:
            parts = self._offsetof_source_parts(node)
        if not parts:
            return self.error(node, "cannot recover offsetof type/member designator from source")
        type_name, designator = parts
        type_name = re.sub(r"\b(const|volatile|restrict)\b", "", type_name).strip()
        type_name = re.sub(r"^(struct|union)\s+", "", type_name)
        record = self.records.get(type_name)
        if record is None:
            return self.error(node, f"offsetof references unknown record type {type_name}")

        # Parse a standard member designator such as `outer.inner[2].field`.
        tokens: list[tuple[str, str]] = []
        pos = 0
        pattern = re.compile(r"\s*\.?([A-Za-z_][A-Za-z0-9_]*)|\s*\[\s*([^\]]+)\s*\]")
        while pos < len(designator):
            match = pattern.match(designator, pos)
            if not match:
                if designator[pos:].strip() == "":
                    break
                return self.error(node, f"unsupported offsetof member designator {designator}")
            if match.group(1):
                tokens.append(("field", match.group(1)))
            else:
                tokens.append(("index", match.group(2).strip()))
            pos = match.end()

        offset_terms: list[str] = []
        current_record = record
        current_type = ""
        index_nodes = iter(children(node))
        for kind, token in tokens:
            if kind == "field":
                field = next((item for item in current_record.fields if item[0] == token), None)
                if field is None:
                    return self.error(node, f"offsetof field {token} is not present in {current_record.name}")
                field_offset = current_record.field_offsets.get(token)
                if field_offset is None:
                    return self.error(node, f"Clang layout has no offset for {current_record.name}.{token}")
                offset_terms.append(str(field_offset))
                current_type = field[1]
                nested_name = re.sub(r"\b(const|volatile|restrict|struct|union)\b", "", current_type).strip()
                nested_name = re.sub(r"\[[^]]*\]", "", nested_name).strip()
                nested_name = nested_name.rstrip("*").strip()
                current_record = self.records.get(nested_name)
            else:
                array_match = re.match(r"^(.*?)\s*\[\s*(\d*)\s*\]", current_type)
                if not array_match:
                    return self.error(node, f"offsetof index {token} does not apply to an array field")
                element_type = array_match.group(1).strip()
                stride = self._c_type_size(element_type)
                if stride is None:
                    return self.error(node, f"cannot determine sizeof({element_type}) in offsetof")
                idx_node = next(index_nodes, None)
                index_expr = self.expr(idx_node) if idx_node is not None else token
                offset_terms.append(f"(({index_expr}) * {stride})")
                current_type = element_type
                nested_name = re.sub(r"\b(const|volatile|restrict|struct|union)\b", "", current_type).strip().rstrip("*").strip()
                current_record = self.records.get(nested_name)

        if not offset_terms:
            return "0"
        return "(" + " + ".join(offset_terms) + ")"

    @staticmethod
    def _callee_function_name(node: dict[str, Any]) -> str:
        """Find a referenced C function through every Clang callee wrapper.

        Clang's C23 varargs builtins are not consistently represented as an
        ordinary FunctionDecl in every frontend version. Recognize their exact
        builtin spellings even when the reference node carries a different
        declaration kind, and search through all target-specific cast wrappers.
        """
        varargs_builtins = {
            "va_start", "__builtin_va_start", "__builtin_c23_va_start",
            "va_copy", "__builtin_va_copy", "__builtin_c23_va_copy",
            "va_end", "__builtin_va_end", "__builtin_c23_va_end",
        }
        pending = [node]
        while pending:
            current = pending.pop()
            ref = current.get("referencedDecl", {})
            ref_name = ref.get("name") if isinstance(ref, dict) else None
            if ref_name in varargs_builtins:
                return ref_name
            if isinstance(ref, dict) and ref_name:
                # Builtins and target-specific declarations are not always tagged
                # FunctionDecl. The call-site lowering below only applies special
                # mappings to known C/runtime names; other names remain ordinary
                # indirect calls, so accepting any referenced declaration is safe.
                return ref_name
            # Some Clang AST forms put the name directly on a declaration ref.
            direct_name = current.get("name")
            if current.get("kind") == "DeclRefExpr" and direct_name:
                return direct_name
            # Newer builtin AST nodes may expose the builtin spelling on the
            # node itself rather than under referencedDecl.
            if direct_name in varargs_builtins:
                return direct_name
            pending.extend(reversed(children(current)))
        return ""

    def expr(self, node: dict[str, Any] | None) -> str:
        if not node:
            return "nil"
        # Clang wraps integer null-pointer constants (for example `return 0`
        # from a pointer-returning function) in an implicit pointer cast.
        # Stripping that cast before checking its meaning would emit numeric 0
        # into Luau, where byte-pointer helpers expect a buffer or pointer table.
        if type_is_pointer(c_type(node)) and is_null_pointer_value(node):
            return "nil"
        k = node.get("kind", "")
        kids = children(node)
        op = node.get("opcode", "")
        if k in {"ImplicitCastExpr", "ParenExpr", "ExprWithCleanups", "FullExpr", "ConstantExpr", "MaterializeTemporaryExpr", "CXXBindTemporaryExpr", "CXXFunctionalCastExpr", "CStyleCastExpr", "BuiltinBitCastExpr", "CXXStaticCastExpr", "CXXReinterpretCastExpr", "CXXConstCastExpr"}:
            return self.expr(kids[0]) if kids else "nil"
        if k == "DeclRefExpr":
            ref = node.get("referencedDecl", {})
            name = ref.get("name", node.get("name", "_unknown"))
            if ref.get("kind") == "FunctionDecl":
                # A C function used as a value (most importantly in callback
                # tables/struct initializers) must resolve to its function object,
                # not to an undeclared Luau local with the C function's name.
                # Static functions are module-local; external functions use the
                # shared registry trampoline so cross-module definition order is safe.
                if name in self.static_names:
                    return self.static_target(name)
                if name in {"FixedMul", "FixedDiv"}:
                    return "platform.system." + ("fixedMul" if name == "FixedMul" else "fixedDiv")
                if name not in self.defined_functions and name.startswith(EXTERNAL_PLATFORM_PREFIXES):
                    return f"platform.compat[{luau_string(name)}]"
                if name in self.unit_function_names:
                    return "shared.__impl_" + clean_name(name)
                if name in self.known_functions:
                    return "shared." + clean_field(name)
            return self.ident(name)
        if k in {"IntegerLiteral", "CharacterLiteral"}:
            v = node.get("value", "0")
            return str(v)
        if k == "FloatingLiteral":
            return str(node.get("value", "0.0"))
        if k == "CXXBoolLiteralExpr":
            return "true" if node.get("value") else "false"
        if k == "GNUNullExpr" or (k == "CXXNullPtrLiteralExpr"):
            return "nil"
        if k == "StringLiteral":
            return luau_bytes(c_literal_bytes(node.get("value", "")))
        if k == "PredefinedExpr":
            name = node.get("name", "")
            if name in {"__func__", "__FUNCTION__", "__PRETTY_FUNCTION__"}:
                return luau_string(self.current_function)
            if name == "__FILE__":
                return luau_string(self.source.relative_to(self.root).as_posix())
            if name == "__LINE__":
                source_data = self._source_text_for_node(node)
                loc = node.get("range", {}).get("begin", {})
                line = loc.get("line")
                if line is None and source_data is not None:
                    line = source_data[0][:source_data[1]].count("\n") + 1
                return str(line or 0)
            if kids:
                literal = kids[0].get("value")
                if isinstance(literal, str):
                    return luau_string(literal.strip('"'))
            return self.error(node, f"unsupported predefined expression {name}")
        if k == "OffsetOfExpr":
            return self._offsetof(node)
        if k == "StmtExpr":
            return self._stmt_expr(node)
        if self._is_attribute_node(node):
            return "nil"
        if k == "UnaryOperator" and kids:
            val = self.expr(kids[0])
            if op == "&":
                target = strip_implicit(kids[0])
                if target.get("kind") == "DeclRefExpr":
                    ref = target.get("referencedDecl", {})
                    name = ref.get("name", "value")
                    if ref.get("kind") == "FunctionDecl":
                        return self.expr(target)
                    if name in self.boxed_locals and name in self.locals:
                        return clean_name(name)
                if target.get("kind") == "ArraySubscriptExpr" and self.is_byte_subscript(target):
                    base, index = children(target)[:2]
                    return f"platform.system.ptr_add({self.expr(base)}, {self.expr(index)})"
                if target.get("kind") == "ArraySubscriptExpr" and self.is_scalar_pointer_subscript(target):
                    # `&ptr[i]` must be a real byte-addressed pointer, not a
                    # get/set proxy around ptr_read_scalar(...). Runtime APIs
                    # such as memmove expect the buffer pointer representation.
                    base, index = children(target)[:2]
                    scalar_type = self.scalar_pointer_element(c_type(base))
                    byte_offset = f"({self.expr(index)} * platform.system.sizeof({luau_string(scalar_type)}))"
                    return f"platform.system.ptr_add({self.expr(base)}, {byte_offset})"
                target_type = c_type(target)
                # Aggregate objects are native Luau tables; a C pointer is their table identity.
                if self.is_record_type(target_type):
                    return self.lvalue(target)
                # Non-local scalar lvalues use an explicit read/write reference.
                lv = self.lvalue(target)
                if "[" in target_type:
                    return val
                if target.get("kind") in {"DeclRefExpr", "MemberExpr", "ArraySubscriptExpr"} or lv != val:
                    return "{ __c2luau_ref = true, get = function() return " + lv + " end, set = function(v) " + self.store(lv, "v") + " end }"
                return "{ value = " + val + " }"
            if op == "*":
                ptype = c_type(kids[0]).replace("const ", "").strip()
                if type_is_byte_pointer(ptype):
                    return f"platform.system.ptr_readu8({val}, 0)"
                scalar_type = self.scalar_pointer_element(ptype)
                if scalar_type:
                    return f"platform.system.ptr_read_scalar({val}, 0, {luau_string(scalar_type)})"
                if self.is_record_pointer(ptype) or re.search(r"struct\s+\w+\s*\*", ptype):
                    return val
                return f"platform.system.deref({val})" if ptype.endswith("*") else val
            if op == "!":
                return self.as_int(node, "(not (" + self.truth(kids[0]) + "))")
            if op == "~":
                return "bit32.bnot(" + val + ")"
            if op in {"++", "--"}:
                lv = self.lvalue(kids[0]); sign = "+" if op == "++" else "-"
                if type_is_byte_pointer(c_type(kids[0])):
                    moved = f"platform.system.ptr_add({lv}, {1 if op == '++' else -1})"
                else:
                    moved = f"{lv} {sign} 1"
                if node.get("isPostfix"):
                    return f"(function() local __v = {lv}; {self.store(lv, moved)}; return __v end)()"
                return f"(function() {self.store(lv, moved)}; return {lv} end)()"
            if op == "-":
                return "(-" + val + ")"
            if op == "+":
                return val
            return self.error(node, f"unsupported unary operator {op}")
        if k in {"BinaryOperator", "CompoundAssignOperator"} and len(kids) >= 2:
            left, right = kids[0], kids[1]
            if op in {"&&", "||"}:
                # Lower each operand once: doing it twice is exponential in chain length.
                word = "and" if op == "&&" else "or"
                return self.as_int(node, f"({self.truth(left)} {word} {self.truth(right)})")
            l, r = self.expr(left), self.expr(right)
            if op == ",":
                effect = self._expression_statement(left)
                return "(function() " + (effect + "; " if effect else "") + "return " + r + " end)()"
            if op in {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}:
                lv = self.lvalue(left)
                allocated_record = self.record_allocation(right, c_type(left)) if op == "=" else None
                if op == "=" and type_is_pointer(c_type(left)) and is_null_pointer_value(right):
                    r = "nil"
                left_raw = strip_implicit(left)
                if left_raw.get("kind") == "ArraySubscriptExpr" and self.is_byte_subscript(left_raw):
                    base, idx = children(left_raw)[:2]
                    offset = self.expr(idx)
                    read = f"platform.system.ptr_readu8({self.expr(base)}, {offset})"
                    rhs = r if op == "=" else f"({read} {op[:-1]} {r})"
                    return f"(function() local __c2luau_value = {rhs}; platform.system.ptr_writeu8({self.expr(base)}, {offset}, __c2luau_value); return __c2luau_value end)()"
                if left_raw.get("kind") == "UnaryOperator" and left_raw.get("opcode") == "*" and children(left_raw) and type_is_byte_pointer(c_type(children(left_raw)[0])):
                    ptr = self.expr(children(left_raw)[0])
                    read = f"platform.system.ptr_readu8({ptr}, 0)"
                    rhs = r if op == "=" else f"({read} {op[:-1]} {r})"
                    return f"(function() local __c2luau_value = {rhs}; platform.system.ptr_writeu8({ptr}, 0, __c2luau_value); return __c2luau_value end)()"
                if left_raw.get("kind") == "UnaryOperator" and left_raw.get("opcode") == "*" and children(left_raw) and op in {"=", "+=", "-=", "*=", "/=", "%="}:
                    ptr = self.expr(children(left_raw)[0])
                    read = f"platform.system.deref({ptr})"
                    rhs = r if op == "=" else f"({read} {op[:-1]} {r})"
                    return f"platform.system.assignDeref({ptr}, {rhs})"
                if op == "=":
                    r = allocated_record or r
                    return f"(function() {self.store(lv, r)}; return {lv} end)()"
                if op in {"&=", "|=", "^=", "<<=", ">>="}:
                    mapfn = {"&=": "band", "|=": "bor", "^=": "bxor", "<<=": "lshift", ">>=": "arshift"}[op]
                    if op == ">>=" and ("unsigned" in c_type(left) or c_type(left).startswith(("UINT", "uint"))): mapfn = "rshift"
                    rhs = f"bit32.{mapfn}({lv}, {r})"
                else:
                    rhs = self.int_division(op[:-1], c_type(left), lv, r) or f"({lv} {op[:-1]} {r})"
                return f"(function() {self.store(lv, rhs)}; return {lv} end)()"
            left_type = c_type(left)
            right_type = c_type(right)
            if type_is_pointer(left_type) and is_null_pointer_value(right):
                r = "nil"
            if type_is_pointer(right_type) and is_null_pointer_value(left):
                l = "nil"
            if op == "-" and type_is_byte_pointer(left_type) and type_is_byte_pointer(right_type):
                return f"platform.system.ptr_diff({l}, {r})"
            if op in {"+", "-"} and type_is_byte_pointer(left_type):
                delta = r if op == "+" else f"(-{r})"
                return f"platform.system.ptr_add({l}, {delta})"
            if op == "+" and type_is_byte_pointer(right_type):
                return f"platform.system.ptr_add({r}, {l})"
            if op == "-" and self.is_record_pointer(left_type) and self.is_record_pointer(right_type):
                return f"platform.system.record_ptr_diff({l}, {r})"
            if op == "+" and self.is_record_pointer(left_type):
                return f"platform.system.record_ptr_add({l}, {r})"
            if op == "+" and self.is_record_pointer(right_type):
                return f"platform.system.record_ptr_add({r}, {l})"
            truncated = self.int_division(op, c_type(node), l, r)
            if truncated:
                return truncated
            binops = {"+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "&&", "||"}
            if op in binops:
                if op in {"==", "!=", "<", "<=", ">", ">="} and type_is_byte_pointer(left_type) and type_is_byte_pointer(right_type):
                    # Null-pointer equality is ordinary Luau nil equality. Do not
                    # route it through ptr_compare: ptrParts only accepts actual
                    # buffer-backed pointers and must not receive nil.
                    if op in {"==", "!="} and (is_null_pointer_value(left) or is_null_pointer_value(right)):
                        luau_op = "==" if op == "==" else "~="
                        return self.as_int(node, f"({l} {luau_op} {r})")
                    cmp_name = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[op]
                    return self.as_int(node, f"platform.system.ptr_compare({l}, {r}, {luau_string(cmp_name)})")
                luau_op = "and" if op == "&&" else "or" if op == "||" else "~=" if op == "!=" else op
                if op in {"&&", "||"}:
                    l, r = self.truth(left), self.truth(right)
                text = f"({l} {luau_op} {r})"
                return text if op in {"+", "-", "*", "/", "%"} else self.as_int(node, text)
            bitops = {"&": "band", "|": "bor", "^": "bxor", "<<": "lshift", ">>": "arshift"}
            if op in bitops:
                bitfn = bitops[op]
                if op == ">>":
                    left_type = c_type(left)
                    bitfn = "rshift" if "unsigned" in left_type or left_type.startswith("UINT") or left_type.startswith("uint") else "arshift"
                return f"bit32.{bitfn}({l}, {r})"
            return self.error(node, f"unsupported binary operator {op}")
        if k == "ConditionalOperator" and len(kids) >= 3:
            return f"(if {self.truth(kids[0])} then {self.expr(kids[1])} else {self.expr(kids[2])})"
        if k == "GenericSelectionExpr":
            # C11 _Generic's controlling expression is unevaluated. Clang
            # stores it first, followed by the result type and association
            # nodes; exactly one association carries `selected: true`.
            # Only the selected association's expression participates in the
            # generated program, so do not translate (or evaluate) any of the
            # other associations.
            associations = [
                child for child in kids
                if child.get("associationKind") in {"case", "default"}
            ]
            selected = [child for child in associations if child.get("selected") is True]
            if len(selected) != 1:
                return self.error(
                    node,
                    "generic selection must contain exactly one selected association",
                )
            selected_children = children(selected[0])
            if not selected_children:
                return self.error(node, "selected generic association has no expression")
            return self.expr(selected_children[-1])
        if k == "MemberExpr" and kids:
            base = self.member_base(node, kids[0])
            name = clean_field(node.get("name", "field"))
            return base + ("." + name if not name.startswith("[") else name)
        if k == "ArraySubscriptExpr" and len(kids) >= 2:
            base, index = kids[0], kids[1]
            literal = strip_implicit(base)
            if literal.get("kind") == "StringLiteral":
                data = c_literal_bytes(literal.get("value", "")) + b"\0"
                idx = self.expr(index)
                if idx.isdigit() and int(idx) < len(data):
                    return str(data[int(idx)])
                return f"(string.byte({luau_bytes(data)}, {idx} + 1) or 0)"
            if self.is_byte_subscript(node):
                return f"platform.system.ptr_readu8({self.expr(base)}, {self.expr(index)})"
            scalar_type = self.scalar_pointer_element(c_type(base))
            if scalar_type:
                return f"platform.system.ptr_read_scalar({self.expr(base)}, {self.expr(index)}, {luau_string(scalar_type)})"
            return f"{self.expr(base)}[({self.expr(index)} + 1)]"
        if k == "CallExpr" and node.get("c2luauOut"):
            return self._out_call(node, True)
        if k == "CallExpr" and kids:
            args = [
                ("nil" if type_is_pointer(c_type(x)) and is_null_pointer_value(x) else self.expr(x))
                for x in kids[1:]
            ]
            # Do not assume the callee becomes a bare DeclRefExpr after the
            # standard implicit-cast wrappers are stripped. Clang wraps some
            # builtins in target-specific function-pointer cast nodes.
            name = self._callee_function_name(kids[0])
            if name in {"FixedMul", "FixedDiv"} and len(args) == 2:
                return f"platform.system.{ 'fixedMul' if name == 'FixedMul' else 'fixedDiv' }({args[0]}, {args[1]})"
            if name == "FixedInt" and args:
                return f"math.floor({args[0]} / 65536)"
            if name in {"FixedToFloat", "FixedToDouble"} and args:
                return f"({args[0]} / 65536)"
            if name in {"FloatToFixed", "DoubleToFixed"} and args:
                return f"({args[0]} * 65536)"
            if name in {"malloc", "calloc", "realloc"}:
                if name == "calloc" and len(args) >= 2:
                    return f"buffer.create(({args[0]}) * ({args[1]}))"
                if name == "realloc" and len(args) >= 2:
                    return f"platform.system.realloc({args[0]}, {args[1]})"
                return f"buffer.create({args[0] if args else '0'})"
            if name in {"va_start", "__builtin_va_start", "__builtin_c23_va_start"}:
                # `va_start(ap, last)` binds the caller's packed variadic values
                # to the va_list object. The object is passed to v* functions,
                # where VAArgExpr advances its own cursor.
                if len(kids) >= 2:
                    target = self.va_list_target(kids[1])
                    state = "{ values = __c2luau_va, index = 0 }"
                    return f"(function() {self.store(target, state)}; return nil end)()"
                return "nil"
            if name in {"va_copy", "__builtin_va_copy", "__builtin_c23_va_copy"}:
                # va_copy creates an independent cursor over the same argument pack.
                if len(kids) >= 3:
                    target = self.va_list_target(kids[1])
                    source_node = strip_implicit(kids[2])
                    while source_node.get("kind") == "UnaryOperator" and source_node.get("opcode") == "&" and children(source_node):
                        source_node = strip_implicit(children(source_node)[0])
                    source = self.expr(source_node)
                    copied = "{ values = __c2luau_source.values, index = __c2luau_source.index }"
                    return f"(function() local __c2luau_source = {source}; {self.store(target, copied)}; return nil end)()"
                return "nil"
            if name in {"free", "Z_Free", "va_end", "__builtin_va_end", "__builtin_c23_va_end"}:
                return "nil"
            fn = self.expr(kids[0])
            if name in {"abs", "labs"}:
                return "math.abs(" + (args[0] if args else "0") + ")"
            if name in {"sqrt", "sqrtf"}:
                return "math.sqrt(" + (args[0] if args else "0") + ")"
            if name in {"sin", "sinf"}:
                return "math.sin(" + (args[0] if args else "0") + ")"
            if name in {"cos", "cosf"}:
                return "math.cos(" + (args[0] if args else "0") + ")"
            if name in LIBC:
                return f"platform.libc.{name}({', '.join(args)})"
            if name in {"memset", "memcpy", "memcmp", "memmove"}:
                return f"platform.system.{name}({', '.join(args)})"
            if name not in self.defined_functions and name.startswith(EXTERNAL_PLATFORM_PREFIXES):
                return f"platform.compat[{luau_string(name)}]({', '.join(args)})"
            if name in self.unit_function_names:
                # This module emits the implementation before runtime calls can
                # execute. Use it directly: the shared trampoline is only needed
                # for calls crossing translation-unit/module boundaries.
                return f"shared.__impl_{clean_name(name)}({', '.join(args)})"
            if name in self.known_functions and name not in self.static_names:
                return f"shared.{clean_field(name)}({', '.join(args)})"
            return f"{fn}({', '.join(args)})"
        if k in {"UnaryExprOrTypeTraitExpr"}:
            name = node.get("name")
            if name == "sizeof":
                arg_type = node.get("argType", {})
                t = arg_type.get("desugaredQualType") or arg_type.get("qualType", "")
                if not t and kids:
                    operand = strip_implicit(kids[0]).get("type", {})
                    t = operand.get("desugaredQualType") or operand.get("qualType", "")
                # Arrays are sized here: the runtime would read an array of pointers as one pointer.
                size = self._c_type_size(t) if t.rstrip().endswith("]") else None
                if size is not None:
                    return str(size)
                return f"platform.system.sizeof({luau_string(t)})"
            return self.error(node, f"unsupported unary type trait {name}")
        if k == "InitListExpr":
            raw_type = c_type(node).replace("const ", "").strip()
            is_array = "[" in raw_type and "]" in raw_type
            record_type = re.sub(r"\[[^]]*\]", "", raw_type).replace("struct ", "").replace("union ", "").strip()
            rec = self.records.get(record_type) if not is_array else None
            if rec and not rec.union:
                entries = []
                field_names = [x[0] for x in rec.fields]
                for i, child in enumerate(kids):
                    if child.get("kind") == "DesignatedInitExpr":
                        dkids = children(child)
                        field = next((z.get("name") for z in child.get("inner", []) if z.get("kind") == "FieldDecl"), None)
                        value_node = dkids[-1] if dkids else child
                        fname = field or (field_names[i] if i < len(field_names) else f"_field{i+1}")
                    else:
                        value_node = child
                        fname = field_names[i] if i < len(field_names) else f"_field{i+1}"
                    entries.append(f"{clean_field(fname)} = {self.init_value(value_node)}")
                return "{ " + ", ".join(entries) + " }"
            if rec and rec.union:
                if kids:
                    field = rec.fields[0][0]
                    return "{ " + clean_name(field) + " = " + self.expr(kids[0]) + " }"
                return "{}"
            values = [self.init_value(x) for x in kids]
            return "{" + ", ".join(values) + "}"
        if k == "CompoundLiteralExpr" and kids:
            return self.expr(kids[0])
        if k == "VAArgExpr":
            if kids:
                # The va_list expression may be a function parameter (for
                # example in vprintf), so read and advance that specific cursor
                # rather than a function-local global variadic index. Clang may
                # retain an explicit address-of around the list on some targets.
                va_node = strip_implicit(kids[0])
                while va_node.get("kind") == "UnaryOperator" and va_node.get("opcode") == "&" and children(va_node):
                    va_node = strip_implicit(children(va_node)[0])
                va_list = self.expr(va_node)
                return (
                    "(function() local __c2luau_ap = " + va_list + "; "
                    "__c2luau_ap.index += 1; "
                    "return __c2luau_ap.values[__c2luau_ap.index] end)()"
                )
            return "(function() __c2luau_va_index += 1; return __c2luau_va[__c2luau_va_index] end)()"
        if k == "GNUNullExpr":
            return "nil"
        if k == "ImplicitValueInitExpr":
            return "nil"
        if k in {"Expr", "ConstantExpr"} and kids:
            return self.expr(kids[0])
        return self.error(node, f"unsupported expression node {k}")

    def char_array(self, typ: str, literal: dict[str, Any]) -> str:
        text = self.expr(literal)
        size = byte_array_size(typ) or len(c_literal_bytes(literal.get("value", ""))) + 1
        return f"platform.libc.chars({size}, {text})"

    def va_list_target(self, node: dict[str, Any]) -> str:
        """Return the assignable target of a C va_list argument."""
        target = strip_implicit(node)
        # Some Clang targets expose the builtin's first argument as &ap;
        # va_list itself is represented by the cursor table in generated Luau.
        while target.get("kind") == "UnaryOperator" and target.get("opcode") == "&" and children(target):
            target = strip_implicit(children(target)[0])
        return self.lvalue(target)

    def init_value(self, node: dict[str, Any]) -> str:
        if node.get("kind") == "StringLiteral" and type_is_byte_array(c_type(node)):
            return self.char_array(c_type(node), node)
        return self.expr(node)

    def decl_stmt(self, node: dict[str, Any]) -> None:
        for d in children(node):
            kind = d.get("kind")
            if kind in {"RecordDecl", "TypedefDecl"} or self._is_attribute_node(d):
                # Type declarations and declaration attributes have no runtime
                # statement. Their type information is consumed by the metadata pass.
                continue
            if kind == "EnumDecl":
                previous = -1
                for item in children(d):
                    if item.get("kind") != "EnumConstantDecl" or not item.get("name"):
                        continue
                    value = None
                    for sub in children(item):
                        raw = sub.get("value")
                        if raw is not None:
                            try:
                                value = int(str(raw), 0)
                            except ValueError:
                                pass
                            break
                    if value is None:
                        value = previous + 1
                    previous = value
                    enum_name = item["name"]
                    self.locals.add(enum_name)
                    self.local_types[enum_name] = "int"
                    self.emit(f"local {clean_name(enum_name)} = {value}")
                continue
            if kind != "VarDecl":
                self.error(d, "non-variable declaration in local declaration statement")
                continue
            name = d.get("name", "_local")
            t = c_type(d)
            self.locals.add(name)
            self.local_types[name] = t
            init_nodes = [x for x in children(d) if not self._is_attribute_node(x)]
            init_node = init_nodes[-1] if init_nodes else None
            alloc_init = self.record_allocation(init_node, t) if init_node else None
            if type_is_byte_array(t) and init_node and init_node.get("kind") == "StringLiteral":
                alloc_init = self.char_array(t, init_node)
            if type_is_byte_array(t) and init_node and init_node.get("kind") == "InitListExpr":
                size = byte_array_size(t) or len(children(init_node))
                init = f"buffer.create({size})"
                self.emit(f"local {clean_name(name)} = {init}")
                offset = 0
                for item in children(init_node):
                    if item.get("kind") not in {"ImplicitValueInitExpr"} and not self._is_attribute_node(item):
                        self.emit(f"buffer.writeu8({clean_name(name)}, {offset}, {self.expr(item)})")
                    offset += 1
                continue
            init = alloc_init or (self.expr(init_node) if init_node else self.default_for_type(t))
            if name in self.boxed_locals:
                init = "{ value = " + init + " }"
            self.emit(f"local {clean_name(name)} = {init}")

    def default_for_type(self, t: str) -> str:
        base = re.sub(r"\b(const|volatile|struct|union)\b", "", t).replace("*", " ").strip()
        base = re.sub(r"\[[^]]*\]", "", base).strip()
        if base in self.record_names and not t.strip().endswith("*") and "[" not in t:
            return f"types.new_{base}()"
        return default_value(t)

    def collect_labels(self, node: dict[str, Any]) -> set[str]:
        out: set[str] = set()
        def visit(n: dict[str, Any]):
            if n.get("kind") == "LabelStmt" and n.get("name"):
                out.add(n["name"])
            for c in children(n): visit(c)
        visit(node)
        return out

    def collect_address_taken(self, node: dict[str, Any]) -> None:
        if node.get("kind") == "UnaryOperator" and node.get("opcode") == "&" and not node.get("c2luauOut"):
            kids = children(node)
            if kids:
                target = strip_implicit(kids[0])
                if target.get("kind") == "DeclRefExpr":
                    name = target.get("referencedDecl", {}).get("name")
                    if name: self.boxed_locals.add(name)
        for child in children(node): self.collect_address_taken(child)

    def stmt(self, node: dict[str, Any]) -> None:
        k = node.get("kind", "")
        if self.goto_enabled and k != "LabelStmt":
            self.emit("if __goto_label == nil then")
            with self.block():
                self._stmt_raw(node)
            self.emit("end")
            return
        self._stmt_raw(node)

    def _stmt_raw(self, node: dict[str, Any]) -> None:
        k = node.get("kind", "")
        op = node.get("opcode", "")
        kids = children(node)
        if k == "CompoundStmt":
            for x in kids: self.stmt(x)
        elif k == "DeclStmt":
            self.decl_stmt(node)
        elif k == "ReturnStmt" and self.out_returns:
            value = self.expr(kids[0]) if kids else "nil"
            self.emit(f"do return {value}, {', '.join(self.out_returns)} end")
        elif k == "ReturnStmt":
            if kids and self.current_return_type:
                value = self.record_allocation(kids[0], self.current_return_type) or self.expr(kids[0])
                self.emit("do return " + value + " end")
            else:
                self.emit("do return" + (" " + self.expr(kids[0]) if kids else "") + " end")
        elif k == "IfStmt":
            # Clang AST layout is [init?][condition][then][else?]. Use hasElse and hasInit flags.
            offset = 1 if node.get("hasInit") else 0
            if node.get("hasVar"):
                offset += 1
            cond = kids[offset] if len(kids) > offset else None
            then = kids[offset + 1] if len(kids) > offset + 1 else None
            other = kids[offset + 2] if len(kids) > offset + 2 else None
            self.emit("if " + self.truth(cond) + " then")
            with self.block():
                if then: self.stmt(then)
            if other:
                self.emit("else")
                with self.block(): self.stmt(other)
            self.emit("end")
        elif k in {"WhileStmt", "DoStmt"}:
            if k == "WhileStmt":
                cond = kids[0] if kids else None; body = kids[1] if len(kids) > 1 else None
                cond_text = self.truth(cond)
                if self.goto_enabled: cond_text = f"({cond_text}) and (__goto_label == nil)"
                self.emit("while " + cond_text + " do")
                with self.block():
                    self.loop_depth += 1
                    self.control_stack.append("loop")
                    self.loop_contexts.append(("while", None))
                    if body: self.stmt(body)
                    self.loop_contexts.pop()
                    self.control_stack.pop()
                    self.loop_depth -= 1
                self.emit("end")
            else:
                body = kids[0] if kids else None; cond = kids[1] if len(kids) > 1 else None
                self.emit("repeat")
                with self.block():
                    self.control_stack.append("loop")
                    self.loop_contexts.append(("do", None))
                    if body: self.stmt(body)
                    self.loop_contexts.pop()
                    self.control_stack.pop()
                until_text = "not " + self.truth(cond)  # C repeats while true
                if self.goto_enabled: until_text = f"({until_text}) or (__goto_label ~= nil)"
                self.emit("until " + until_text)
        elif k == "ForStmt":
            # Clang includes empty placeholder nodes in the 4-slot for statement tuple.
            slots = kids + [{"kind": "NullStmt"}] * (4 - len(kids))
            init, condvar, cond, inc = slots[:4]
            if init.get("kind") == "DeclStmt":
                self.decl_stmt(init)
            elif init.get("kind") != "NullStmt":
                self._emit_expression_statement(init)
            cond_text = self.truth(cond) if cond.get("kind") != "NullStmt" else "true"
            if self.goto_enabled: cond_text = f"({cond_text}) and (__goto_label == nil)"
            inc_text = self._expression_statement(inc) if inc.get("kind") != "NullStmt" else None
            self.emit("while " + cond_text + " do")
            with self.block():
                self.loop_depth += 1
                self.control_stack.append("loop")
                self.loop_contexts.append(("for", inc_text))
                body = slots[4] if len(slots) > 4 else None
                if body: self.stmt(body)
                self.loop_contexts.pop()
                self.control_stack.pop()
                if inc_text is not None: self.emit(inc_text)
                self.loop_depth -= 1
            self.emit("end")
        elif k == "SwitchStmt":
            self.switch_depth += 1
            if not kids:
                self.error(node, "switch has no condition")
            else:
                expr = self.expr(kids[0])
                self.emit("do")
                with self.block():
                    self.emit("local __switch_value = " + expr)
                    if len(kids) > 1:
                        self.control_stack.append("switch")
                        self.switch_cases(kids[1])
                        self.control_stack.pop()
                    self.emit("__switch_done = true")
                self.emit("end")
            self.switch_depth -= 1
        elif k in {"CaseStmt", "DefaultStmt"}:
            self.error(node, "case/default encountered outside switch lowering")
        elif k == "BreakStmt":
            if self.control_stack and self.control_stack[-1] == "switch":
                self.emit("__switch_done = true")
            elif self.control_stack and self.control_stack[-1] == "loop":
                self.emit("do break end")
            else:
                self.error(node, "break outside supported loop/switch")
        elif k == "ContinueStmt":
            if self.loop_contexts and self.loop_contexts[-1][0] == "for" and self.loop_contexts[-1][1]:
                self.emit(self.loop_contexts[-1][1])
            self.emit("do continue end")
        elif k == "NullStmt":
            pass
        elif k == "LabelStmt":
            label = node.get("name", "_unknown_label")
            self.emit(f"if __goto_label == {luau_string(label)} then __goto_label = nil end")
            if kids: self.stmt(kids[-1])
        elif k == "GotoStmt":
            target = node.get("targetLabelDecl", {}).get("name") or node.get("name") or "_unknown_label"
            self.emit(f"__goto_label = {luau_string(target)}")
        elif k == "IndirectGotoStmt":
            self.error(node, "computed goto is unsupported")
        elif k == "ParenExpr":
            if kids: self.stmt(kids[0])
        elif k in {"BinaryOperator", "CompoundAssignOperator"} and len(kids) >= 2 and op in {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}:
            lv = self.lvalue(kids[0]); rhs = self.expr(kids[1])
            left_node = strip_implicit(kids[0])
            left_type = c_type(kids[0])
            if op == "=":
                rhs = self.record_allocation(kids[1], left_type) or rhs
            if op == "=" and type_is_pointer(left_type) and is_null_pointer_value(kids[1]):
                rhs = "nil"
            if left_node.get("kind") == "ArraySubscriptExpr" and self.is_byte_subscript(left_node):
                b, idx = children(left_node)[:2]
                offset = self.expr(idx)
                if op != "=":
                    read = f"platform.system.ptr_readu8({self.expr(b)}, {offset})"
                    if op in {"&=", "|=", "^=", "<<=", ">>=", "&=", "|=", "^="}:
                        fn = {"&=": "band", "|=": "bor", "^=": "bxor", "<<=": "lshift", ">>=": "arshift"}[op]
                        rhs = f"bit32.{fn}({read}, {rhs})"
                    else:
                        rhs = f"({read} {op[:-1]} {rhs})"
                self.emit(f"platform.system.ptr_writeu8({self.expr(b)}, {offset}, {rhs})")
                return
            if left_node.get("kind") == "UnaryOperator" and left_node.get("opcode") == "*" and children(left_node):
                ptr_node = children(left_node)[0]
                ptr = self.expr(ptr_node)
                if type_is_byte_pointer(c_type(ptr_node)):
                    if op != "=":
                        read = f"platform.system.ptr_readu8({ptr}, 0)"
                        if op in {"&=", "|=", "^=", "<<=", ">>="}:
                            fn = {"&=": "band", "|=": "bor", "^=": "bxor", "<<=": "lshift", ">>=": "arshift"}[op]
                            rhs = f"bit32.{fn}({read}, {rhs})"
                        else:
                            rhs = f"({read} {op[:-1]} {rhs})"
                    self.emit(f"platform.system.ptr_writeu8({ptr}, 0, {rhs})")
                    return
                if op == "=":
                    self.emit(f"platform.system.assignDeref({ptr}, {rhs})")
                    return
            elif op in {"+=", "-="} and type_is_byte_pointer(left_type):
                delta = rhs if op == "+=" else f"(-{rhs})"
                rhs = f"platform.system.ptr_add({lv}, {delta})"
            elif op != "=":
                if op in {"&=", "|=", "^=", "<<=", ">>="}:
                    fn = {"&=": "band", "|=": "bor", "^=": "bxor", "<<=": "lshift", ">>=": "arshift"}[op]
                    if op == ">>=" and ("unsigned" in left_type or left_type.startswith(("UINT", "uint"))): fn = "rshift"
                    rhs = f"bit32.{fn}({lv}, {rhs})"
                else:
                    rhs = self.int_division(op[:-1], left_type, lv, rhs) or f"{lv} {op[:-1]} {rhs}"
            self.emit(self.store(lv, rhs))
        elif k in {"AttributedStmt", "CapturedStmt"} and kids:
            self.stmt(kids[-1])
        elif k == "IndirectFieldDecl" or self._is_attribute_node(node):
            pass
        elif k == "GCCAsmStmt":
            # Inline assembly has no general Luau equivalent. Only a source-level
            # empty asm template is a compiler barrier and has no runtime effect.
            source_data = self._source_text_for_node(node)
            tail = source_data[0][source_data[1]:] if source_data is not None else ""
            asm_match = re.match(
                r"\s*(?:__asm__|__asm|asm)(?:\s+(?:__volatile__|volatile))?\s*"
                r"\(\s*\"\"\s*(?:::[^)]*)?\)",
                tail,
            )
            if asm_match:
                pass
            else:
                self.error(node, "non-empty inline assembly has no Luau lowering")
        elif k in {"CallExpr", "UnaryOperator", "ConditionalOperator", "GenericSelectionExpr", "StmtExpr", "OffsetOfExpr", "PredefinedExpr", "CStyleCastExpr", "CXXStaticCastExpr", "CXXReinterpretCastExpr", "CXXConstCastExpr", "ArraySubscriptExpr", "MemberExpr", "DeclRefExpr", "IntegerLiteral", "FloatingLiteral", "CharacterLiteral", "StringLiteral", "VAArgExpr", "BinaryOperator", "CompoundAssignOperator", "CXXBoolLiteralExpr", "GNUNullExpr", "CXXNullPtrLiteralExpr", "ImplicitCastExpr", "ExprWithCleanups", "FullExpr", "ConstantExpr"}:
            # Discard pure C expressions (notably `(void)param`) and wrap
            # effectful value expressions so they remain legal Luau statements.
            self._emit_expression_statement(node)
        else:
            self.error(node, f"unsupported statement node {k}")

    def switch_cases(self, body: dict[str, Any]) -> None:
        """Lower ordered case groups while preserving C fallthrough and default selection.

        C permits case labels inside nested brace blocks within a switch. Flatten
        only those lexical CompoundStmt containers; do not descend through if/loop
        nodes, where doing so would change conditional execution.
        """
        def flatten_compounds(node: dict[str, Any]) -> list[dict[str, Any]]:
            if node.get("kind") == "CompoundStmt":
                flattened: list[dict[str, Any]] = []
                for child in children(node):
                    flattened.extend(flatten_compounds(child))
                return flattened
            return [node]

        pending = flatten_compounds(body)
        groups: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        while pending:
            item = pending.pop(0)
            kind = item.get("kind")
            if kind in {"CaseStmt", "DefaultStmt"}:
                labels: list[str | None] = []
                cursor = item
                while cursor.get("kind") in {"CaseStmt", "DefaultStmt"}:
                    ckids = children(cursor)
                    if cursor.get("kind") == "CaseStmt":
                        labels.append(self.expr(ckids[0]) if ckids else "0")
                    else:
                        labels.append(None)
                    if len(ckids) >= 2 and ckids[-1].get("kind") in {"CaseStmt", "DefaultStmt"}:
                        cursor = ckids[-1]
                    else:
                        body_node = ckids[-1] if ckids else None
                        break
                else:
                    body_node = None
                current = {"labels": labels, "body": []}
                groups.append(current)
                if body_node is not None:
                    # Braces immediately following a label are lexical containers,
                    # not a control-flow boundary for switch dispatch. Expand them
                    # so labels nested inside the block become sibling case groups.
                    pending[0:0] = flatten_compounds(body_node)
            elif current is not None:
                current["body"].append(item)
            else:
                self.stmt(item)

        self.emit("local __switch_entry = nil")
        default_entry = None
        for i, group in enumerate(groups, 1):
            cases = [x for x in group["labels"] if x is not None]
            if any(x is None for x in group["labels"]):
                default_entry = i
            if cases:
                cond = " or ".join(f"(__switch_value == {x})" for x in cases)
                self.emit(f"if __switch_entry == nil and ({cond}) then __switch_entry = {i} end")
        if default_entry is not None:
            self.emit(f"if __switch_entry == nil then __switch_entry = {default_entry} end")
        self.emit("local __switch_active = false")
        self.emit("local __switch_done = false")
        for i, group in enumerate(groups, 1):
            self.emit(f"if __switch_entry == {i} then __switch_active = true end")
            self.emit("if __switch_active and not __switch_done then")
            with self.block():
                self.control_stack.append("switch")
                for st in group["body"]:
                    self.emit("if not __switch_done then")
                    with self.block():
                        self.stmt(st)
                    self.emit("end")
                self.control_stack.pop()
            self.emit("end")

    def function(self, node: dict[str, Any]) -> None:
        name = node.get("name")
        if not name: return
        self.current_function = name
        self.current_return_type = c_type(node).split("(", 1)[0].strip()
        self.locals = set()
        self.local_types = {}
        self.boxed_locals = set()
        params = [x for x in children(node) if x.get("kind") == "ParmVarDecl"]
        body = next((x for x in children(node) if x.get("kind") == "CompoundStmt"), None)
        if not body: return
        phase_started = time.perf_counter()
        self.collect_address_taken(body)
        trace_detail(f"            {name}: address-taken scan {time.perf_counter() - phase_started:.2f}s")
        phase_started = time.perf_counter()
        labels = self.collect_labels(body)
        trace_detail(f"            {name}: label scan {time.perf_counter() - phase_started:.2f}s")
        self.goto_enabled = bool(labels)
        if self.source.name == "z_zone.c" and name in ZONE_OVERRIDES:
            # The prelude is emitted once, before the first replaced function.
            if ZONE_PRELUDE not in self.lines:
                self.emit(ZONE_PRELUDE)
            self.emit(f"shared.__impl_{name} = {ZONE_OVERRIDES[name]}")
            self.emit()
            return
        storage = node.get("storageClass", "")
        if name in {"FixedMul", "FixedDiv"}:
            helper = "fixedMul" if name == "FixedMul" else "fixedDiv"
            self.emit(f"shared.__impl_{name} = platform.system.{helper}")
            self.emit()
            return
        if storage == "static":
            self.static_names.add(name)
            target = self.static_target(name)
        else:
            target = "shared.__impl_" + clean_name(name)
        args: list[str] = []
        variadic = bool(node.get("variadic")) or "..." in c_type(node)
        for p in params:
            p_name = p.get("name") or f"_arg{len(args)+1}"
            args.append(clean_name(p_name))
            self.locals.add(p_name)
            self.local_types[p_name] = c_type(p)
        if variadic:
            args.append("...")
        if storage == "static":
            self.emit(f"{target} = function({', '.join(args)})")
        else:
            self.emit(f"{target} = function({', '.join(args)})")
        with self.block():
            if self.goto_enabled:
                self.emit("local __goto_label = nil")
            if variadic:
                self.emit("local __c2luau_va = table.pack(...)")
                self.emit("local __c2luau_va_index = 0")
            for p in params:
                pname = p.get("name") or ""
                if pname in self.boxed_locals:
                    self.emit(f"local {clean_name(pname)} = {{ value = {clean_name(pname)} }}")
            self.out_returns = [clean_name(x) for x in node.get("c2luauReturns", [])]
            body_started = time.perf_counter()
            trace_detail(f"            {name}: statement emission started")
            self.stmt(body)
            trace_detail(f"            {name}: statement emission completed in {time.perf_counter() - body_started:.2f}s")
            if self.out_returns:
                self.emit(f"do return nil, {', '.join(self.out_returns)} end")
            self.out_returns = []
        self.emit("end")
        self.emit()

    def global_decl(self, node: dict[str, Any]) -> None:
        name = node.get("name")
        if not name: return
        storage = node.get("storageClass", "")
        is_extern_only = storage == "extern" and not any(x.get("kind") not in {"FullComment", "AnnotateAttr"} for x in children(node))
        if is_extern_only: return
        if storage == "static":
            self.static_names.add(name)
            target = self.static_target(name)
        else:
            target = "shared." + clean_field(name)
        init_nodes = [x for x in children(node) if not self._is_attribute_node(x)]
        init_node = init_nodes[-1] if init_nodes else None
        typ = c_type(node)
        alloc_init = self.record_allocation(init_node, typ) if init_node else None
        if type_is_byte_array(typ) and init_node and init_node.get("kind") == "StringLiteral":
            alloc_init = self.char_array(typ, init_node)
        if type_is_byte_array(typ) and init_node and init_node.get("kind") == "InitListExpr":
            size = byte_array_size(typ) or len(children(init_node))
            self.emit(f"{target} = buffer.create({size})")
            offset = 0
            for item in children(init_node):
                if item.get("kind") != "ImplicitValueInitExpr":
                    self.emit(f"buffer.writeu8({target}, {offset}, {self.expr(item)})")
                offset += 1
            return
        if init_node:
            init = alloc_init or self.expr(init_node)
        else:
            init = self.default_for_type(typ)
        self.emit(f"{target} = {init}")

    def generate(self) -> tuple[str, list[str]]:
        self.emit("--!optimize 2")
        self.emit("-- Generated by tools/c2luau; source names retained from SRB2.")
        rel_parent = self.source.relative_to(self.root).parent
        depth = len(rel_parent.parts) + 1
        parent_expr = "script.Parent"
        for _ in range(depth - 1): parent_expr += ".Parent"
        self.emit(f"local shared = require({parent_expr}.shared_registry)")
        self.emit(f"local platform = require({parent_expr}.platform)")
        self.emit(f"local types = require({parent_expr}.types)")
        self.emit()
        # Walk top-level AST in lexical file scope order; included header prototypes are omitted.
        target_abs = self.source.resolve()
        # Clang omits repeated file fields for declarations in the main input;
        # the translation unit's source is therefore the initial file context.
        current_file = target_abs
        decls: list[dict[str, Any]] = []
        for n in children(self.ast):
            if n.get("kind") not in {"FunctionDecl", "VarDecl"}:
                continue
            explicit = node_file(n, target_abs)
            if explicit:
                candidate = Path(explicit)
                if not candidate.is_absolute(): candidate = (self.root / candidate).resolve()
                current_file = candidate
            has_body = n.get("kind") == "FunctionDecl" and any(x.get("kind") == "CompoundStmt" for x in children(n))
            in_project_header = bool(current_file and current_file != target_abs and (self.root / "src").resolve() in current_file.parents)
            if current_file == target_abs:
                if has_body:
                    decls.append(n)
                elif n.get("kind") == "VarDecl":
                    decls.append(n)
            elif in_project_header and has_body and n.get("storageClass") == "static":
                # Emit header-local static helpers in each translation unit that uses them.
                decls.append(n)
            elif current_file and current_file.suffix == ".c" and (self.root / "src").resolve() in current_file.parents:
                # Some SRB2 implementation files are intentionally included as
                # textual fragments (for example lookup tables and renderer code).
                # Their definitions belong to the including TU, not a second module.
                if n.get("kind") == "FunctionDecl" and has_body:
                    decls.append(n)
                elif n.get("kind") == "VarDecl":
                    decls.append(n)
        # Declare translation-unit-local functions before any body, including forward calls.
        funcs = [n for n in decls if n.get("kind") == "FunctionDecl"]
        self.unit_function_names = {
            n.get("name") for n in funcs
            if n.get("name") and n.get("storageClass") != "static"
        }
        static_funcs = [n.get("name") for n in funcs if n.get("storageClass") == "static" and n.get("name")]
        for name in static_funcs:
            self.static_names.add(name)
        all_statics = {n.get("name") for n in decls if n.get("storageClass") == "static" and n.get("name")}
        self.pack_statics = len(all_statics) > 150
        if self.pack_statics:
            self.emit("local __s = {}")
        else:
            for name in static_funcs:
                self.emit(f"local {clean_name(name)}")
        if static_funcs: self.emit()
        # Emit all globals before function definitions so C globals are available at load.
        globals_ = [n for n in decls if n.get("kind") == "VarDecl"]
        static_globals = [n.get("name") for n in globals_ if n.get("storageClass") == "static" and n.get("name")]
        for name in static_globals:
            self.static_names.add(name)
        for name in static_globals if not self.pack_statics else []:
            self.emit(f"local {clean_name(name)}")
        if static_globals:
            self.emit()
        # Assign function bodies before evaluating global initializers. C permits
        # file-scope objects to hold pointers to static functions defined later
        # in the translation unit (for example console variable callbacks).
        # Emitting those initializers first captured the still-nil local function
        # slot and caused a nil call when the callback was invoked at startup.
        trace_detail(f"        emitting {len(funcs)} functions and {len(globals_)} globals")
        for function_index, n in enumerate(funcs, 1):
            function_name = n.get("name") or f"<anonymous-{function_index}>"
            function_started = time.perf_counter()
            trace_detail(f"        [function {function_index}/{len(funcs)}] start {function_name}")
            self.function(n)
            trace_detail(f"        [function {function_index}/{len(funcs)}] done {function_name} in {time.perf_counter() - function_started:.2f}s")
        if funcs:
            self.emit()
        for global_index, n in enumerate(globals_, 1):
            global_name = n.get("name") or f"<anonymous-global-{global_index}>"
            global_started = time.perf_counter()
            trace_detail(f"        [global {global_index}/{len(globals_)}] start {global_name}")
            self.global_decl(n)
            trace_detail(f"        [global {global_index}/{len(globals_)}] done {global_name} in {time.perf_counter() - global_started:.2f}s")
        if globals_: self.emit()
        if self.errors:
            self.emit()
            self.emit("-- Translation diagnostics:")
            for e in self.errors:
                self.emit("-- " + e.replace("\n", " "))
        self.emit()
        self.emit("return true")
        return "\n".join(self.lines).rstrip() + "\n", self.errors


def collect_records_and_symbols(root: Path, asts: list[tuple[Path, dict[str, Any]]]) -> tuple[dict[str, Record], set[str], dict[str, str], set[str]]:
    records: dict[str, Record] = {}
    globals_: set[str] = set()
    global_types: dict[str, str] = {}
    funcs: set[str] = set()
    src_root = (root / "src").resolve()
    record_ids_by_source: dict[Path, dict[str, Record]] = {}
    for source, ast in asts:
        current_file: Path | None = source.resolve()
        record_ids: dict[str, Record] = {}
        for n in children(ast):
            explicit = node_file(n, source.resolve())
            if explicit:
                p = Path(explicit)
                if not p.is_absolute(): p = (root / p).resolve()
                current_file = p
            # Collect enum constants so identifiers survive as concrete Luau globals.
            if n.get("kind") == "EnumDecl" and current_file and (current_file == source.resolve() or src_root in current_file.parents):
                previous = -1
                for item in children(n):
                    if item.get("kind") != "EnumConstantDecl" or not item.get("name"):
                        continue
                    explicit_value = None
                    for sub in children(item):
                        if "value" in sub:
                            try: explicit_value = int(str(sub["value"]), 0)
                            except ValueError: pass
                            break
                    value = explicit_value if explicit_value is not None else previous + 1
                    previous = value
                    globals_.add(item["name"])
                    global_types[item["name"]] = "@enum:" + str(value)
            # Collect complete records/typedefs from project headers and source declarations.
            if n.get("kind") == "RecordDecl" and n.get("completeDefinition"):
                if current_file and (current_file == source.resolve() or src_root in current_file.parents):
                    tag = n.get("name")
                    fields = []
                    for f in children(n):
                        if f.get("kind") == "FieldDecl":
                            fname = f.get("name") or f"_field{len(fields)+1}"
                            fields.append((fname, c_type(f)))
                    if fields:
                        loc = n.get("loc", {})
                        rec = Record(tag or "", fields, n.get("tagUsed") == "union",
                                     str(current_file.relative_to(root).as_posix()), loc.get("line"), tag)
                        record_ids[n.get("id", "")] = rec
                        if tag:
                            records[tag] = rec
            is_included_c = bool(current_file and current_file != source.resolve()
                                 and current_file.suffix == ".c" and src_root in current_file.parents)
            if current_file == source.resolve() or is_included_c:
                if n.get("kind") == "FunctionDecl" and n.get("name") and n.get("storageClass") != "static" and any(x.get("kind") == "CompoundStmt" for x in children(n)):
                    funcs.add(n["name"])
                elif n.get("kind") == "VarDecl" and n.get("name"):
                    globals_.add(n["name"])
                    global_types[n["name"]] = c_type(n)
            # Include extern declarations visible via project headers in the registry.
            elif current_file and src_root in current_file.parents:
                if n.get("kind") == "VarDecl" and n.get("storageClass") == "extern" and n.get("name"):
                    globals_.add(n["name"])
                    global_types.setdefault(n["name"], c_type(n))
                elif n.get("kind") == "FunctionDecl" and n.get("name") and n.get("storageClass") != "static":
                    funcs.add(n["name"])
        record_ids_by_source[source.resolve()] = record_ids
    # Typedef aliases of named or anonymous records receive matching Luau types.
    aliases: list[tuple[str, str]] = []
    for source, ast in asts:
        current_file: Path | None = source.resolve()
        record_ids = record_ids_by_source.get(source.resolve(), {})
        for n in children(ast):
            explicit = node_file(n, source.resolve())
            if explicit:
                p = Path(explicit)
                if not p.is_absolute(): p = (root / p).resolve()
                current_file = p
            if n.get("kind") == "TypedefDecl" and n.get("name") and current_file and (current_file == source.resolve() or src_root in current_file.parents):
                t = c_type(n)
                owned = None
                for item in n.get("inner", []):
                    if isinstance(item, dict) and item.get("ownedTagDecl", {}).get("id"):
                        owned = item["ownedTagDecl"]["id"]
                        break
                if owned and owned in record_ids:
                    anonymous = record_ids[owned]
                    aliases.append((n["name"], anonymous.name))
                    if n["name"] not in records:
                        records[n["name"]] = Record(n["name"], anonymous.fields, anonymous.union,
                                                         anonymous.source_file, anonymous.source_line, anonymous.layout_tag)
                else:
                    m = re.search(r"\b(?:struct|union)\s+(\w+)", t)
                    if m and m.group(1) in records:
                        aliases.append((n["name"], m.group(1)))
    for alias, tag in aliases:
        if alias not in records:
            rec = records[tag]
            records[alias] = Record(alias, rec.fields, rec.union, rec.source_file, rec.source_line, rec.layout_tag or rec.name)
    return records, globals_, global_types, funcs


def write_types(out_root: Path, records: dict[str, Record]) -> None:
    lines = ["--!optimize 2", "-- Generated SRB2 C record types."]
    for rec in sorted(records.values(), key=lambda r: r.name):
        lines.append(f"export type {clean_name(rec.name)} = {{")
        for fname, typ in rec.fields:
            lines.append(f"    {clean_field(fname)}: {luau_type(typ)},")
        lines.append("}")
        lines.append("")
        lines.append(f"local function new_{rec.name}(): {clean_name(rec.name)}")
        lines.append("    return {")
        for fname, typ in rec.fields:
            lines.append(f"        {clean_field(fname)} = {default_value(typ)},")
        lines.append("    }")
        lines.append("end")
        lines.append(f"return table.freeze({{ new_{rec.name} = new_{rec.name} }})")
        lines.append("")
    # Expose constructors under module table to avoid multiple returns/require call ambiguity.
    if records:
        lines = ["--!optimize 2", "-- Generated SRB2 C record types."]
        for rec in sorted(records.values(), key=lambda r: r.name):
            lines.append(f"export type {clean_name(rec.name)} = {{")
            for fname, typ in rec.fields:
                lines.append(f"    {clean_field(fname)}: {luau_type(typ)},")
            lines.append("}")
            lines.append("")
        lines.append("local constructors = {}")
        for rec in sorted(records.values(), key=lambda r: r.name):
            lines.append(f"function constructors.new_{rec.name}(): {clean_name(rec.name)}")
            lines.append("    return {")
            for fname, typ in rec.fields:
                base = re.sub(r"\b(const|volatile|struct|union)\b", "", typ).replace("*", " ").strip()
                base = re.sub(r"\[[^]]*\]", "", base).strip()
                init = f"constructors.new_{base}()" if base in records and not typ.strip().endswith("*") and "[" not in typ else default_value(typ)
                lines.append(f"        {clean_field(fname)} = {init},")
            lines.append("    }")
            lines.append("end")
        lines.append("return table.freeze(constructors)")
    (out_root / "types.luau").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_registry(out_root: Path, names: set[str], types: dict[str, str]) -> None:
    lines = ["--!optimize 2", "-- Shared C translation-unit symbol registry.", "local shared = {}"]
    for n in sorted(names):
        if n.startswith("__"):
            continue
        if n == "m_randomstate":
            # This C global is a zero-initialized random-state struct. Its
            # three-word data array must exist before RandomState_Seed/Get32.
            lines.append("shared.m_randomstate = { data = {0, 0, 0}, counter = 0 }")
        elif n in types:
            if types[n].startswith("@enum:"):
                lines.append(f"shared.{clean_field(n)} = {types[n].split(':', 1)[1]}")
            else:
                lines.append(f"shared.{clean_field(n)} = {default_value(types[n])}")
        else:
            lines.append(f"shared.{clean_field(n)} = function(...) local f = shared.__impl_{clean_name(n)}; if f == nil then error({luau_string('C function not initialized: ' + n)}) end; return f(...) end")
            lines.append(f"shared.__impl_{clean_name(n)} = nil")
    lines.append("return shared")
    (out_root / "shared_registry.luau").write_text("\n".join(lines) + "\n", encoding="utf-8")


LIBC_LUAU = r'''--!optimize 2
-- The parts of the C library the engine uses. A C string is a Luau string,
-- a buffer, or a { buf, off } pointer into one.
local libc = {}

local function parts(p: any): (buffer, number)
    if type(p) == "string" then return buffer.fromstring(p .. "\0"), 0 end
    if typeof(p) == "buffer" then return p, 0 end
    if type(p) ~= "table" then
        error("C string expected, got " .. typeof(p) .. " " .. tostring(p) .. "\n" .. debug.traceback(), 2)
    end
    return p.buf, p.off
end
local function read(p: any): string
    if type(p) == "string" then return (string.match(p, "^%Z*")) end
    local b, o = parts(p)
    local e = o
    while e < buffer.len(b) and buffer.readu8(b, e) ~= 0 do e += 1 end
    return buffer.readstring(b, o, e - o)
end
libc.read = read
local function write(dest: any, text: string, limit: number?)
    assert(type(dest) ~= "string", "write into a string literal")
    local b, o = parts(dest)
    local n = math.min(#text, (limit or math.huge) - 1, buffer.len(b) - o - 1)
    if n < 0 then return end
    buffer.writestring(b, o, text, n)
    buffer.writeu8(b, o + n, 0)
end
function libc.chars(size: number, text: string): buffer
    local b = buffer.create(size)
    buffer.writestring(b, 0, text, math.min(#text, size))
    return b
end
function libc.truthy(v: any): boolean return v ~= nil and v ~= false and v ~= 0 end

function libc.strlen(s) return #read(s) end
local function compare(a: string, b: string): number
    return if a == b then 0 elseif a < b then -1 else 1
end
function libc.strcmp(a, b) return compare(read(a), read(b)) end
function libc.strncmp(a, b, n) return compare(string.sub(read(a), 1, n), string.sub(read(b), 1, n)) end
function libc.strcasecmp(a, b) return compare(string.lower(read(a)), string.lower(read(b))) end
function libc.strncasecmp(a, b, n)
    return compare(string.lower(string.sub(read(a), 1, n)), string.lower(string.sub(read(b), 1, n)))
end
libc.stricmp, libc.strnicmp = libc.strcasecmp, libc.strncasecmp
function libc.strcpy(d, s) write(d, read(s)); return d end
function libc.strncpy(d, s, n)
    local b, o = parts(d)
    local text = read(s)
    for i = 0, math.min(n, buffer.len(b) - o) - 1 do
        buffer.writeu8(b, o + i, string.byte(text, i + 1) or 0)
    end
    return d
end
function libc.strcat(d, s) write(d, read(d) .. read(s)); return d end
function libc.strncat(d, s, n) write(d, read(d) .. string.sub(read(s), 1, n)); return d end
-- Directory operations use the virtual path adapter; chdir is a compatibility no-op.
function libc.chdir(_path) return 0 end
function libc.getcwd(d, n) write(d, ".", n); return d end
function libc.strlcpy(d, s, n) local t = read(s); write(d, t, n); return #t end
function libc.strlcat(d, s, n)
    local head, tail = read(d), read(s)
    write(d, head .. tail, n)
    return #head + #tail
end
local function at(s: any, index: number)
    local b, o = parts(s)
    return { buf = b, off = o + index }
end
function libc.strchr(s, c)
    local text = read(s)
    local i = if c == 0 then #text + 1 else string.find(text, string.char(c % 256), 1, true)
    return i and at(s, i - 1)
end
function libc.strrchr(s, c)
    local text = read(s) .. "\0"
    for i = #text, 1, -1 do
        if string.byte(text, i) == c % 256 then return at(s, i - 1) end
    end
    return nil
end
function libc.strstr(s, needle)
    local i = string.find(read(s), read(needle), 1, true)
    return i and at(s, i - 1)
end
function libc.strdup(s) local t = read(s); return libc.chars(#t + 1, t) end

local token_rest: any = nil
function libc.strtok(s, delimiters)
    if s ~= nil then token_rest = at(s, 0) end
    if token_rest == nil then return nil end
    local b, o = token_rest.buf, token_rest.off
    local set = read(delimiters)
    local function delimiter(c) return string.find(set, string.char(c), 1, true) ~= nil end
    while buffer.readu8(b, o) ~= 0 and delimiter(buffer.readu8(b, o)) do o += 1 end
    if buffer.readu8(b, o) == 0 then token_rest = nil; return nil end
    local e = o
    while buffer.readu8(b, e) ~= 0 and not delimiter(buffer.readu8(b, e)) do e += 1 end
    if buffer.readu8(b, e) == 0 then
        token_rest = nil
    else
        buffer.writeu8(b, e, 0)
        token_rest = { buf = b, off = e + 1 }
    end
    return { buf = b, off = o }
end

local function format(fmt: any, ...): string
    local args, n, i = table.pack(...), 0, 0
    local function take() n += 1; return args[n] end
    return (string.gsub(read(fmt), "%%([-+ #0]*)([%d*]*)(%.?[%d*]*)[hlzjt]*([%a%%])", function(flags, width, precision, kind)
        if kind == "%" then return "%" end
        if width == "*" then width = tostring(take()) end
        if precision == ".*" then precision = "." .. tostring(take()) end
        local value = take()
        if kind == "s" then value = if value == nil then "(null)" else read(value)
        elseif kind == "c" then value = value % 256
        elseif kind == "u" or kind == "i" then kind = "d"
        elseif kind == "p" then return "0x0" end
        if kind == "d" or kind == "x" or kind == "X" then
            if type(value) == "boolean" then value = if value then 1 else 0 end
            value = math.modf(value)
        end
        return string.format("%" .. flags .. width .. precision .. kind, value)
    end))
end
function libc.sprintf(d, fmt, ...) local t = format(fmt, ...); write(d, t); return #t end
function libc.snprintf(d, n, fmt, ...)
    local t = format(fmt, ...)
    if n > 0 then write(d, t, n) end
    return #t
end
function libc.vsprintf(d, fmt, ap)
    local values = ap.values
    local first = (ap.index or 0) + 1
    local last = values.n or #values
    local t = format(fmt, table.unpack(values, first, last))
    ap.index = last
    write(d, t)
    return #t
end
-- Roblox has no C FILE* stream. Debug-file writes are therefore routed to
-- the output console instead of becoming unresolved bare function calls.
function libc.fputs(s, stream)
    local text = read(s)
    if type(stream) == "table" and stream.data then libc.fwrite(text, 1, #text, stream) else print(text) end
    return 0
end
function libc.fflush(stream)
    return 0
end
-- Roblox does not expose C FILE* streams or their buffering modes. Treat
-- setvbuf as a successful no-op; output functions already write immediately.
function libc.setvbuf(stream, bufferArg, mode, size): number
    return 0
end
-- Roblox has no C FILE* streams, so setbuf has the same no-op behavior.
function libc.setbuf(stream, bufferArg)
    return nil
end
-- Roblox has no process-wide C locale state. Use the portable C locale;
-- this keeps startup's setlocale(LC_ALL, "") call well-defined.
function libc.setlocale(category: number, locale: any): string
    return "C"
end

local function assign(ref: any, value: number)
    if ref.__c2luau_ref then ref.set(value) else ref.value = value end
end
function libc.sscanf(source, fmt, ...)
    local text, pattern, out = read(source), read(fmt), table.pack(...)
    local position, filled, i = 1, 0, 1
    while i <= #pattern do
        local c = string.sub(pattern, i, i)
        if c == "%" then
            local skip, width, kind, after = string.match(pattern, "^(%*?)(%d*)[hlz]*([%a])()", i + 1)
            assert(kind == "d" or kind == "i" or kind == "u" or kind == "s" or kind == "x", "unsupported sscanf format")
            position = string.match(text, "^%s*()", position)
            local class = if kind == "s" then "^%S+" elseif kind == "x" then "^%x+" else "^[-+]?%d+"
            local found = string.match(text, class, position)
            if not found then break end
            if width ~= "" then found = string.sub(found, 1, tonumber(width)) end
            position += #found
            if skip == "" then
                filled += 1
                if kind == "s" then write(out[filled], found) else assign(out[filled], tonumber(found, if kind == "x" then 16 else 10)) end
            end
            i = after
        elseif string.match(c, "%s") then
            position = string.match(text, "^%s*()", position)
            i += 1
        else
            if string.sub(text, position, position) ~= c then break end
            position += 1
            i += 1
        end
    end
    return filled
end
function libc.atoi(s) return tonumber(string.match(read(s), "^%s*([-+]?%d+)")) or 0 end
function libc.toupper(c) return if c >= 97 and c <= 122 then c - 32 else c end
function libc.tolower(c) return if c >= 65 and c <= 90 then c + 32 else c end
for name, class in { isspace = "%s", isdigit = "%d", isalpha = "%a", isalnum = "%w", isupper = "%u",
    islower = "%l", isprint = "[%g ]", ispunct = "%p" } do
    libc[name] = function(c)
        return if c >= 0 and c < 128 and string.match(string.char(c), class) then 1 else 0
    end
end

-- An in-memory file system. Put game data in libc.files[name] before opening it.
libc.files = {}
libc.directories = { [""] = true }
local function path(name)
    local raw = string.gsub(read(name), "\\", "/")
    local pieces = {}
    for part in string.gmatch(raw, "[^/]+") do
        if part == "" or part == "." then
            -- Ignore empty and current-directory components.
        elseif part == ".." then
            if #pieces > 0 then table.remove(pieces) end
        else
            table.insert(pieces, part)
        end
    end
    return table.concat(pieces, "/")
end

-- Game data: ReplicatedStorage.SRB2Assets (made by pack_assets.py), decoded piece by piece.
local CHUNK = 96 * 1024
local cache, order = {}, {}
local function asset(key: string): any
    if not game then return nil end
    local root = game:GetService("ReplicatedStorage"):WaitForChild("SRB2Assets", 10)
    if not root then return nil end
    local direct = root:FindFirstChild(key)
    if direct and direct:IsA("Folder") and direct:FindFirstChild("size") then return direct end
    local current: Instance? = root
    for part in string.gmatch(key, "[^/]+") do
        current = current and current:FindFirstChild(part) or nil
        if not current then return nil end
    end
    if current and current:IsA("Folder") and current:FindFirstChild("size") then return current end
    return nil
end
local function piece(folder: any, index: number): string
    local key = folder.Name .. ":" .. index
    local data = cache[key]
    if not data then
        local Encoding = game:GetService("EncodingService")
        local packed = Encoding:Base64Decode(buffer.fromstring(folder[tostring(index)].Value))
        data = buffer.tostring(Encoding:DecompressBuffer(packed, Enum.CompressionAlgorithm.Zstd))
        cache[key] = data
        table.insert(order, key)
        if #order > 32 then cache[table.remove(order, 1)] = nil end
    end
    return data
end
local function length(f): number return if f.asset then f.size else #f.data end
function libc.access(name, _mode)
    local key = path(name)
    return if libc.files[key] ~= nil or libc.directories[key] or asset(key) then 0 else -1
end
function libc.remove(name)
    local key = path(name)
    if not libc.files[key] then return -1 end
    libc.files[key] = nil
    return 0
end
function libc.rename(from, to)
    local key = path(from)
    if not libc.files[key] then return -1 end
    libc.files[path(to)], libc.files[key] = libc.files[key], nil
    return 0
end
function libc.fopen(name, mode)
    local key, how = path(name), read(mode)
    local first = string.sub(how, 1, 1)
    if first == "w" then libc.files[key] = "" elseif first == "a" then libc.files[key] = libc.files[key] or "" end
    if libc.files[key] == nil then
        local folder = first == "r" and asset(key)
        if folder then
            return { name = key, asset = folder, size = tonumber(folder.size.Value), pos = 0, eof = false }
        end
        return nil
    end
    return { name = key, data = libc.files[key], pos = 0, append = first == "a", eof = false }
end
function libc.fclose(_f) return 0 end
function libc.fseek(f, offset, whence)
    local base = if whence == 1 then f.pos elseif whence == 2 then length(f) else 0
    if base + offset < 0 then return -1 end
    f.pos, f.eof = base + offset, false
    return 0
end
function libc.ftell(f) return f.pos end
function libc.feof(f) return if f.eof then 1 else 0 end
function libc.ferror(_f) return 0 end
local function take(f, count): string
    local chunk
    if f.asset then
        local out, pos, stop = {}, f.pos, math.min(f.pos + count, f.size)
        while pos < stop do
            local index, start = pos // CHUNK + 1, pos % CHUNK
            local part = string.sub(piece(f.asset, index), start + 1, start + stop - pos)
            assert(#part > 0, "damaged asset " .. f.name)
            table.insert(out, part)
            pos += #part
        end
        chunk = table.concat(out)
    else
        chunk = string.sub(f.data, f.pos + 1, f.pos + count)
    end
    f.pos += #chunk
    if #chunk < count then f.eof = true end
    return chunk
end
function libc.fread(dest, size, count, f)
    if size == 0 then return 0 end
    local chunk = take(f, size * count)
    local b, o = parts(dest)
    buffer.writestring(b, o, chunk)
    return #chunk // size
end
local function put(f, text: string)
    if f.append then f.pos = #f.data end
    local gap = string.rep("\\0", math.max(f.pos - #f.data, 0))
    f.data = string.sub(f.data, 1, f.pos) .. gap .. text .. string.sub(f.data, f.pos + #text + 1)
    f.pos += #text
    libc.files[f.name] = f.data
end
function libc.fwrite(src, size, count, f)
    if type(src) == "string" then put(f, string.sub(src, 1, size * count))
    else
        local b, o = parts(src)
        put(f, buffer.readstring(b, o, size * count))
    end
    return count
end
function libc.fputc(c, f) put(f, string.char(c % 256)); return c end
function libc.fgetc(f)
    local c = take(f, 1)
    return if c == "" then -1 else string.byte(c)
end
function libc.fgets(dest, n, f)
    local stop = string.find(f.data, "\n", f.pos + 1, true) or #f.data
    local line = take(f, math.min(stop - f.pos, n - 1))
    if line == "" then f.eof = true; return nil end
    write(dest, line, n)
    return dest
end
function libc.fprintf(f, fmt, ...)
    local text = format(fmt, ...)
    if type(f) == "table" and f.data then put(f, text) else print(text) end
    return #text
end
function libc.strtol(s, endptr, base)
    local text = read(s)
    local start, sign = string.match(text, "^%s*()([-+]?)")
    local i = start + #sign
    if (base == 0 or base == 16) and string.match(text, "^0[xX]%x", i) then base, i = 16, i + 2
    elseif base == 0 then base = if string.sub(text, i, i) == "0" then 8 else 10 end
    local value, used = 0, 0
    while i <= #text do
        local digit = tonumber(string.sub(text, i, i), 36)
        if not digit or digit >= base then break end
        value, i, used = value * base + digit, i + 1, i
    end
    if endptr then
        local b, o = parts(s)
        assign(endptr, { buf = b, off = o + used })
    end
    return if sign == "-" then -value else value
end
-- Roblox virtual filesystem directory and metadata operations.
-- Directory contents come from ReplicatedStorage.SRB2Assets and libc.files.
local errnoRef = { value = 0 }
local function setErrno(value: number)
    errnoRef.value = value
end
function libc.__errno_location() return errnoRef end
local function pathStartsWith(value: string, prefix: string): boolean
    return string.sub(value, 1, #prefix) == prefix
end
local function isPackedAsset(node: Instance?): boolean
    return node ~= nil and node:IsA("Folder") and node:FindFirstChild("size") ~= nil
end
local function assetsRoot(): Instance?
    if not game then return nil end
    local ReplicatedStorage = game:GetService("ReplicatedStorage")
    return ReplicatedStorage:WaitForChild("SRB2Assets", 10)
end
local function nestedNode(root: Instance?, key: string): Instance?
    if not root then return nil end
    if key == "" then return root end
    local direct = root:FindFirstChild(key)
    if direct then return direct end
    local current: Instance? = root
    for part in string.gmatch(key, "[^/]+") do
        current = current and current:FindFirstChild(part) or nil
        if not current then return nil end
    end
    return current
end
local function entryType(node: Instance?, isVirtualDirectory: boolean): number
    if isVirtualDirectory then return 4 end -- DT_DIR
    if node and node:IsA("Folder") and not isPackedAsset(node) then return 4 end
    return 8 -- DT_REG
end
local function directoryEntries(key: string): {{ name: string, kind: number }}
    local found: {[string]: number} = {}
    local prefix = if key == "" then "" else key .. "/"
    local function add(name: string, kind: number)
        if name == "" or name == "." or name == ".." then return end
        local old = found[name]
        if old == nil or kind == 4 then found[name] = kind end
    end

    -- Include an actual nested folder tree, when the asset packer produced one.
    local root = assetsRoot()
    local folder = nestedNode(root, key)
    if folder and not isPackedAsset(folder) then
        for _, child in ipairs(folder:GetChildren()) do
            if child.Name ~= "size" and not tonumber(child.Name) then
                add(child.Name, entryType(child, false))
            end
        end
    end

    -- Also support a flat asset pack whose child names are relative paths.
    if root then
        for _, child in ipairs(root:GetChildren()) do
            local relative = path(child.Name)
            if pathStartsWith(relative, prefix) and #relative > #prefix then
                local tail = string.sub(relative, #prefix + 1)
                local name, remainder = string.match(tail, "^([^/]+)(/.*)?$")
                if name then
                    add(name, entryType(child, remainder ~= nil and remainder ~= ""))
                end
            end
        end
    end

    -- Include explicitly-created virtual directories.
    for dirname in pairs(libc.directories) do
        if pathStartsWith(dirname, prefix) and #dirname > #prefix then
            local tail = string.sub(dirname, #prefix + 1)
            local name = string.match(tail, "^([^/]+)")
            if name then add(name, 4) end
        end
    end

    -- Include files written into the in-memory overlay.
    for filename in pairs(libc.files) do
        local relative = path(filename)
        if pathStartsWith(relative, prefix) and #relative > #prefix then
            local tail = string.sub(relative, #prefix + 1)
            local name, remainder = string.match(tail, "^([^/]+)(/.*)?$")
            if name then add(name, if remainder and remainder ~= "" then 4 else 8) end
        end
    end

    local names = {}
    for name in pairs(found) do table.insert(names, name) end
    table.sort(names, function(a, b) return string.lower(a) < string.lower(b) end)
    local result = table.create(#names)
    for _, name in ipairs(names) do
        table.insert(result, { name = name, kind = found[name] })
    end
    return result
end
local function isDirectory(key: string): boolean
    if key == "" or libc.directories[key] then return true end
    local node = nestedNode(assetsRoot(), key)
    if node and node:IsA("Folder") and not isPackedAsset(node) then return true end
    return #directoryEntries(key) > 0
end
local function fileSize(key: string): number
    local memory = libc.files[key]
    if memory ~= nil then return #memory end
    local node = asset(key)
    return if node then (tonumber(node.size.Value) or 0) else 0
end
local function exists(key: string): (boolean, boolean)
    if libc.files[key] ~= nil or asset(key) ~= nil then return true, false end
    if isDirectory(key) then return true, true end
    return false, false
end

-- SRB2's I_mkdir creates the .srb2/addons tree. Roblox has no client disk
-- filesystem, so track directories in the virtual overlay and create parents.
function libc.mkdir(name, _mode)
    local key = path(name)
    if key == "" then setErrno(17); return -1 end -- EEXIST
    local current = ""
    for part in string.gmatch(key, "[^/]+") do
        current = if current == "" then part else current .. "/" .. part
        if libc.files[current] ~= nil or asset(current) ~= nil then
            setErrno(20); return -1 -- ENOTDIR
        end
        libc.directories[current] = true
    end
    setErrno(0)
    return 0
end
function libc.rmdir(name)
    local key = path(name)
    if key == "" then setErrno(22); return -1 end
    if not isDirectory(key) then setErrno(2); return -1 end
    if #directoryEntries(key) > 0 then setErrno(39); return -1 end -- ENOTEMPTY
    libc.directories[key] = nil
    setErrno(0)
    return 0
end

function libc.opendir(name)
    local key = path(name)
    if not isDirectory(key) then setErrno(20); return nil end -- ENOTDIR
    setErrno(0)
    return { path = key, entries = directoryEntries(key), index = 0, closed = false }
end
function libc.readdir(handle)
    if type(handle) ~= "table" or handle.closed then setErrno(9); return nil end
    handle.index += 1
    local entry = handle.entries[handle.index]
    if not entry then return nil end
    return { d_name = entry.name, d_type = entry.kind }
end
function libc.rewinddir(handle)
    if type(handle) ~= "table" or handle.closed then setErrno(9); return -1 end
    handle.index = 0
    return 0
end
function libc.closedir(handle)
    if type(handle) ~= "table" or handle.closed then setErrno(9); return -1 end
    handle.closed = true
    return 0
end
local function fillStat(key: string, out: any, isDir: boolean, size: number): number
    if out == nil then return 0 end
    local target = if type(out) == "table" and out.value ~= nil then out.value else out
    if type(target) ~= "table" then setErrno(22); return -1 end
    target.st_mode = if isDir then 0x4000 else 0x8000
    target.st_size = size
    target.st_dev = 1
    local inode = 5381
    for i = 1, #key do inode = (inode * 33 + string.byte(key, i)) % 2147483647 end
    target.st_ino = inode
    target.st_nlink = 1
    target.st_uid = 0
    target.st_gid = 0
    return 0
end
function libc.stat(name, out)
    local key = path(name)
    local present, isDir = exists(key)
    if not present then setErrno(2); return -1 end -- ENOENT
    setErrno(0)
    return fillStat(key, out, isDir, if isDir then 0 else fileSize(key))
end
function libc.lstat(name, out) return libc.stat(name, out) end
function libc.realpath(name, _resolved)
    local key = path(name)
    local present = exists(key)
    if not present then setErrno(2); return nil end
    setErrno(0)
    return if key == "" then "." else key
end
function libc.fileno(file) return file end
function libc.fstat(file, out)
    if type(file) ~= "table" or file.name == nil then setErrno(9); return -1 end
    setErrno(0)
    return fillStat(path(file.name), out, false, length(file))
end
function libc.strerror(code: number): string
    local messages = {
        [0] = "No error", [2] = "No such file or directory", [9] = "Bad file descriptor",
        [13] = "Permission denied", [20] = "Not a directory", [22] = "Invalid argument",
        [34] = "Numerical result out of range",
    }
    return messages[code] or ("System error " .. tostring(code))
end

return libc
'''


def write_platform(out_root: Path, records: dict[str, Record] | None = None, frontend: ClangFrontend | None = None) -> None:
    p = out_root / "platform"
    p.mkdir(parents=True, exist_ok=True)
    (p / "init.luau").write_text('''--!optimize 2
-- Roblox platform adapter root. Replace the marked adapters with project services.
return table.freeze({
    video = require(script.video),
    input = require(script.input),
    audio = require(script.audio),
    wad = require(script.wad),
    system = require(script.system),
    libc = require(script.libc),
    compat = require(script.compat),
})
''', encoding="utf-8")
    (p / "video.luau").write_text('''--!optimize 2
-- ROBLOX ADAPTER: SRB2 indexed 8-bit framebuffer -> EditableImage RGBA8.
local Video = {}
local sharedState: any = nil
local editableImage: EditableImage? = nil
local paletteBuffer: buffer? = nil
Video.width = 320
Video.height = 200
Video.screenCount = 5
function Video.createScreen(width: number?, height: number?): buffer
    local w = width or Video.width
    local h = height or Video.height
    return buffer.create(w * h)
end
function Video.configure(shared: any)
    sharedState = shared
end
function Video.bind(image: EditableImage, palette: buffer?)
    editableImage = image
    paletteBuffer = palette or paletteBuffer
end
function Video.setPalette(palette: any)
    if typeof(palette) == "buffer" then
        paletteBuffer = palette
        return
    end
    assert(type(palette) == "table", "Palette must be a buffer or 256-entry RGBA table")
    local out = buffer.create(256 * 4)
    for i = 1, 256 do
        local entry = palette[i]
        local color = if type(entry) == "table" then entry.s else nil
        if type(entry) == "table" and type(entry.rgba) == "number" then
            local rgba = entry.rgba
            local at = (i - 1) * 4
            buffer.writeu8(out, at, bit32.band(rgba, 255))
            buffer.writeu8(out, at + 1, bit32.band(bit32.rshift(rgba, 8), 255))
            buffer.writeu8(out, at + 2, bit32.band(bit32.rshift(rgba, 16), 255))
            buffer.writeu8(out, at + 3, bit32.band(bit32.rshift(rgba, 24), 255))
        elseif type(color) == "table" then
            local at = (i - 1) * 4
            buffer.writeu8(out, at, color.red or 0)
            buffer.writeu8(out, at + 1, color.green or 0)
            buffer.writeu8(out, at + 2, color.blue or 0)
            buffer.writeu8(out, at + 3, color.alpha or 255)
        else
            error("Palette entry " .. i .. " has no rgba or s color data")
        end
    end
    paletteBuffer = out
end
local function ptrParts(pointer: any)
    if typeof(pointer) == "buffer" then return pointer, 0 end
    if type(pointer) == "table" and typeof(pointer.buf) == "buffer" and type(pointer.off) == "number" then
        return pointer.buf, pointer.off
    end
    return nil, 0
end
function Video.attachScreens(shared: any, count: number?, width: number?, height: number?)
    local w = width or (shared.vid and shared.vid.width > 0 and shared.vid.width) or Video.width
    local h = height or (shared.vid and shared.vid.height > 0 and shared.vid.height) or Video.height
    local screenCount = count or Video.screenCount
    shared.screens = shared.screens or {}
    if shared.vid then
        local bpp = if shared.vid.bpp and shared.vid.bpp > 0 then shared.vid.bpp else 1
        shared.vid.width = if shared.vid.width and shared.vid.width > 0 then shared.vid.width else w
        shared.vid.height = if shared.vid.height and shared.vid.height > 0 then shared.vid.height else h
        shared.vid.bpp = bpp
        shared.vid.rowbytes = if shared.vid.rowbytes and shared.vid.rowbytes > 0 then shared.vid.rowbytes else w * bpp
        if shared.vid.buffer == nil then
            shared.vid.buffer = buffer.create(shared.vid.rowbytes * h * screenCount)
        end
    end
    for i = 1, screenCount do
        if typeof(shared.screens[i]) ~= "buffer" and type(shared.screens[i]) ~= "table" then
            shared.screens[i] = Video.createScreen(w, h)
        elseif typeof(shared.screens[i]) == "buffer" and buffer.len(shared.screens[i]) < w * h then
            shared.screens[i] = Video.createScreen(w, h)
        end
    end
end
function Video.blitRGBA(editableImage: EditableImage, pixels: buffer, width: number?, height: number?, sourceOffset: number?, stride: number?)
    local w = width or Video.width
    local h = height or Video.height
    local offset = sourceOffset or 0
    local rowStride = stride or (w * 4)
    local out = buffer.create(w * h * 4)
    for y = 0, h - 1 do
        buffer.copy(out, y * w * 4, pixels, offset + y * rowStride, w * 4)
    end
    editableImage:WritePixelsBuffer(Vector2.zero, Vector2.new(w, h), out)
end
function Video.present()
    if editableImage == nil or sharedState == nil then return end
    local pointer = sharedState.screens and sharedState.screens[1]
    local source, sourceOffset = ptrParts(pointer)
    if source == nil then return end
    local width = sharedState.vid and sharedState.vid.width or Video.width
    local height = sharedState.vid and sharedState.vid.height or Video.height
    local bpp = sharedState.vid and sharedState.vid.bpp or 1
    local stride = sharedState.vid and sharedState.vid.rowbytes or (width * bpp)
    if bpp == 1 and paletteBuffer ~= nil then
        Video.blitIndexed(editableImage, source, paletteBuffer, width, height, sourceOffset, stride)
    elseif bpp == 4 then
        Video.blitRGBA(editableImage, source, width, height, sourceOffset, stride)
    end
end
function Video.blitIndexed(editableImage: EditableImage, indices: buffer, palette: buffer, width: number?, height: number?, sourceOffset: number?, stride: number?)
    local w = width or Video.width
    local h = height or Video.height
    local offset = sourceOffset or 0
    local rowStride = stride or w
    local out = buffer.create(w * h * 4)
    for y = 0, h - 1 do
        for x = 0, w - 1 do
            local paletteOffset = buffer.readu8(indices, offset + y * rowStride + x) * 4
            local outOffset = (y * w + x) * 4
            buffer.writeu8(out, outOffset, buffer.readu8(palette, paletteOffset))
            buffer.writeu8(out, outOffset + 1, buffer.readu8(palette, paletteOffset + 1))
            buffer.writeu8(out, outOffset + 2, buffer.readu8(palette, paletteOffset + 2))
            buffer.writeu8(out, outOffset + 3, buffer.readu8(palette, paletteOffset + 3))
        end
    end
    editableImage:WritePixelsBuffer(Vector2.zero, Vector2.new(w, h), out)
end
return Video
''', encoding="utf-8")
    (p / "compat.luau").write_text('''--!optimize 2
-- ROBLOX COMPATIBILITY STUBS: replace/extend these at the Roblox integration boundary.
-- These functions prevent missing-module/function imports; they are not an SDL implementation.
local RunService = game:GetService("RunService")
local Compat = {}
local libc = require(script.Parent.libc)
local videoAdapter: any = nil
function Compat.bindVideo(adapter: any)
    videoAdapter = adapter
end
function Compat.I_FinishUpdate()
    if videoAdapter then videoAdapter.present() end
end
function Compat.I_SetPalette(palette: any)
    if videoAdapter then videoAdapter.setPalette(palette) end
end
function Compat.I_GetTime(): number return math.floor(os.clock() * 35) end
function Compat.I_GetTimeMS(): number return math.floor(os.clock() * 1000) end
function Compat.I_Sleep(milliseconds: number) task.wait(math.max(milliseconds, 0) / 1000) end
function Compat.I_WaitVBL(count: number?)
    for _ = 1, math.max(count or 1, 1) do RunService.Heartbeat:Wait() end
end
-- C printf-style output can receive C strings as buffers or pointer slices.
-- Convert only %s operands at this logging/error boundary; engine string and
-- buffer operations elsewhere remain native and allocation-free.
local function cString(value: any): string
    if value == nil then return "(null)" end
    if type(value) == "string" then return value end
    local b: buffer
    local offset: number
    if typeof(value) == "buffer" then
        b, offset = value, 0
    elseif type(value) == "table" and typeof(value.buf) == "buffer" then
        b, offset = value.buf, value.off or 0
    else
        return tostring(value)
    end
    local raw = buffer.tostring(b)
    local firstNul = string.find(raw, "\\0", offset + 1, true)
    return string.sub(raw, offset + 1, if firstNul then firstNul - 1 else #raw)
end
local function formatOutput(formatString: any, ...): string
    local fmt = if type(formatString) == "string" then formatString else cString(formatString)
    -- Keep non-string formatting on the native Luau fast path with no table pack.
    if not string.find(fmt, "%s", 1, true) then
        return string.format(fmt, ...)
    end
    local args = table.pack(...)
    local argumentIndex = 0
    for _, width, precision, kind in string.gmatch(fmt, "%%([-+ #0]*)([%d*]*)(%.?[%d*]*)[hlzjt]*([%a%%])") do
        if kind ~= "%" then
            if width == "*" then argumentIndex += 1 end
            if precision == ".*" then argumentIndex += 1 end
            argumentIndex += 1
            if kind == "s" then
                args[argumentIndex] = cString(args[argumentIndex])
            end
        end
    end
    return string.format(fmt, table.unpack(args, 1, args.n))
end
function Compat.I_Error(formatString: any, ...): never
    error(formatOutput(formatString, ...), 2)
end
function Compat.I_OutputMsg(formatString: any, ...)
    print(formatOutput(formatString, ...))
end
function Compat.I_StartSound(...): number return 0 end
function Compat.I_StopSound(...) end
function Compat.I_UpdateSound(...) end
function Compat.I_SetSfxVolume(...) end
function Compat.I_SetMusicVolume(...) end
function Compat.I_ShutdownSound(...) end
function Compat.SDL_Init(...): number return 0 end
function Compat.SDL_InitSubSystem(...): number return 0 end
function Compat.SDL_Quit(...) end
function Compat.SDL_QuitSubSystem(...) end
function Compat.SDL_GetTicks(): number return math.floor(os.clock() * 1000) end
function Compat.SDL_Delay(milliseconds: number) task.wait(math.max(milliseconds, 0) / 1000) end
function Compat.SDL_GetError(): string return "SDL is not available in the Roblox runtime" end
function Compat.SDL_PollEvent(...): number return 0 end
function Compat.SDL_ShowCursor(...): number return 0 end
function Compat.I_LocateWad(): string return "." end
-- SRB2's HOME is a virtual path, not a Roblox host filesystem location.
function Compat.I_GetEnv(name: any)
    if name == "HOME" then return "/SRB2Home" end
    return nil
end
function Compat.I_mkdir(name: any, mode: number?) return libc.mkdir(name, mode) end
function Compat.I_rmdir(name: any) return libc.rmdir(name) end
function Compat.I_GetUserName() return nil end
function Compat.I_ClipboardPaste() return nil end
function Compat.I_GetJoyName(_index: number): string return "" end
function Compat.I_GetSysName(): string return "Roblox" end
local function fallback(name: string)
    return function(...)
        if name == "I_Error" then error("SRB2 platform function I_Error invoked", 2) end
        if string.find(name, "GetError") then return "Platform API not implemented: " .. name end
        if string.find(name, "IsPlaying") or string.find(name, "SongPaused") then return 0 end
        return 0
    end
end
local function hasPrefix(value: string, prefix: string): boolean
    return string.sub(value, 1, #prefix) == prefix
end
setmetatable(Compat, {
    __index = function(self, key)
        -- Luau uses Lua patterns here; unlike regular expressions, patterns
        -- do not support `|` alternation. Check each supported prefix directly.
        if type(key) == "string" and (
            hasPrefix(key, "I_") or
            hasPrefix(key, "SDL_") or
            hasPrefix(key, "SDLNet_") or
            hasPrefix(key, "TTF_") or
            hasPrefix(key, "Mix_") or
            hasPrefix(key, "IMG_")
        ) then
            local value = fallback(key)
            rawset(self, key, value)
            return value
        end
        return nil
    end,
})
return Compat
''', encoding="utf-8")
    (p / "input.luau").write_text('''--!optimize 2
-- ROBLOX ADAPTER: map Roblox input into SRB2's D_PostEvent queue.
local UserInputService = game:GetService("UserInputService")
local Input = {}
local connections: { RBXScriptConnection } = {}
local pressed: { [number]: boolean } = {}

local function symbol(shared: any, name: string, fallback: number): number
    local value = shared[name]
    return if type(value) == "number" then value else fallback
end

local function keyCodeValue(shared: any, keyCode: Enum.KeyCode): number?
    local name = keyCode.Name
    if #name == 1 then
        local lower = string.lower(name)
        if string.match(lower, "^[a-z0-9]$") then
            return string.byte(lower)
        end
    end
    local direct = {
        Space = { "KEY_SPACE", 32 },
        Return = { "KEY_ENTER", 13 },
        Enter = { "KEY_ENTER", 13 },
        Escape = { "KEY_ESCAPE", 27 },
        Tab = { "KEY_TAB", 9 },
        Backspace = { "KEY_BACKSPACE", 127 },
        Left = { "KEY_LEFTARROW", 0xAC },
        Up = { "KEY_UPARROW", 0xAD },
        Right = { "KEY_RIGHTARROW", 0xAE },
        Down = { "KEY_DOWNARROW", 0xAF },
        LeftShift = { "KEY_RSHIFT", 0xB6 },
        RightShift = { "KEY_RSHIFT", 0xB6 },
        LeftControl = { "KEY_RCTRL", 0x9D },
        RightControl = { "KEY_RCTRL", 0x9D },
        LeftAlt = { "KEY_RALT", 0xB8 },
        RightAlt = { "KEY_RALT", 0xB8 },
        Equals = { "KEY_EQUALS", 0x3D },
        Minus = { "KEY_MINUS", 0x2D },
        F1 = { "KEY_F1", 0xBB }, F2 = { "KEY_F2", 0xBC },
        F3 = { "KEY_F3", 0xBD }, F4 = { "KEY_F4", 0xBE },
        F5 = { "KEY_F5", 0xBF }, F6 = { "KEY_F6", 0xC0 },
        F7 = { "KEY_F7", 0xC1 }, F8 = { "KEY_F8", 0xC2 },
        F9 = { "KEY_F9", 0xC3 }, F10 = { "KEY_F10", 0xC4 },
        F11 = { "KEY_F11", 0xD7 }, F12 = { "KEY_F12", 0xD8 },
    }
    local entry = direct[name]
    if entry then return symbol(shared, entry[1], entry[2]) end
    local digits = { One = "1", Two = "2", Three = "3", Four = "4", Five = "5", Six = "6", Seven = "7", Eight = "8", Nine = "9", Zero = "0" }
    if digits[name] then return string.byte(digits[name]) end
    return nil
end

local function disconnectAll()
    for _, connection in ipairs(connections) do
        connection:Disconnect()
    end
    table.clear(connections)
end

function Input.bind(shared: any)
    disconnectAll()
    table.clear(pressed)
    local postEvent = shared.D_PostEvent
    if type(postEvent) ~= "function" then
        warn("[SRB2] D_PostEvent is unavailable; keyboard input cannot be forwarded")
        return
    end

    local keyDownType = symbol(shared, "ev_keydown", 0)
    local keyUpType = symbol(shared, "ev_keyup", 1)
    local function postKey(key: number, isDown: boolean)
        if isDown then
            if pressed[key] then return end
            pressed[key] = true
        else
            if not pressed[key] then return end
            pressed[key] = nil
        end
        -- `key` is used by current SRB2 event_t; data1 is also populated for
        -- source revisions that still use the older Doom-compatible field.
        postEvent({
            type = if isDown then keyDownType else keyUpType,
            key = key,
            repeated = false,
            data1 = key,
            data2 = 0,
            data3 = 0,
        })
    end

    local mouseKeyBase = shared.KEY_MOUSE1
    table.insert(connections, UserInputService.InputBegan:Connect(function(input, gameProcessed)
        if gameProcessed then return end
        if input.UserInputType == Enum.UserInputType.Keyboard then
            local key = keyCodeValue(shared, input.KeyCode)
            if key then postKey(key, true) end
        elseif type(mouseKeyBase) == "number" and input.UserInputType == Enum.UserInputType.MouseButton1 then
            postKey(mouseKeyBase, true)
        elseif type(mouseKeyBase) == "number" and input.UserInputType == Enum.UserInputType.MouseButton2 then
            postKey(mouseKeyBase + 1, true)
        elseif type(mouseKeyBase) == "number" and input.UserInputType == Enum.UserInputType.MouseButton3 then
            postKey(mouseKeyBase + 2, true)
        end
    end))

    table.insert(connections, UserInputService.InputEnded:Connect(function(input)
        if input.UserInputType == Enum.UserInputType.Keyboard then
            local key = keyCodeValue(shared, input.KeyCode)
            if key then postKey(key, false) end
        elseif type(mouseKeyBase) == "number" and input.UserInputType == Enum.UserInputType.MouseButton1 then
            postKey(mouseKeyBase, false)
        elseif type(mouseKeyBase) == "number" and input.UserInputType == Enum.UserInputType.MouseButton2 then
            postKey(mouseKeyBase + 1, false)
        elseif type(mouseKeyBase) == "number" and input.UserInputType == Enum.UserInputType.MouseButton3 then
            postKey(mouseKeyBase + 2, false)
        end
    end))

    table.insert(connections, UserInputService.WindowFocusReleased:Connect(function()
        for key in pairs(pressed) do
            postKey(key, false)
        end
    end))
end

function Input.isKeyDown(keyCode: Enum.KeyCode): boolean
    return UserInputService:IsKeyDown(keyCode)
end
function Input.getMousePosition(): Vector2
    return UserInputService:GetMouseLocation()
end
function Input.isMouseButtonDown(button: Enum.UserInputType): boolean
    return UserInputService:IsMouseButtonPressed(button)
end
return Input
''', encoding="utf-8")
    (p / "audio.luau").write_text('''--!optimize 2
-- ROBLOX ADAPTER: connect decoded game sounds to SoundService or pooled Sound instances.
local SoundService = game:GetService("SoundService")
local Audio = {}
function Audio.play(sound: Sound) sound:Play() end
function Audio.stop(sound: Sound) sound:Stop() end
function Audio.setVolume(sound: Sound, volume: number) sound.Volume = math.clamp(volume, 0, 10) / 10 end
function Audio.create(soundId: string, parent: Instance?): Sound
    local sound = Instance.new("Sound")
    sound.SoundId = soundId
    sound.Parent = parent or SoundService
    return sound
end
return Audio
''', encoding="utf-8")
    (p / "wad.luau").write_text('''--!optimize 2
-- ROBLOX ADAPTER: WAD buffers come from an approved asset/content delivery path.
local Wad = {}
export type Lump = { offset: number, size: number, name: string }
export type Archive = { data: buffer, lumps: { [string]: Lump } }
function Wad.readU8(data: buffer, offset: number): number return buffer.readu8(data, offset) end
function Wad.readU16(data: buffer, offset: number): number return buffer.readu16(data, offset) end
function Wad.readU32(data: buffer, offset: number): number return buffer.readu32(data, offset) end
function Wad.slice(data: buffer, offset: number, length: number): buffer
    local out = buffer.create(length)
    buffer.copy(out, 0, data, offset, length)
    return out
end
function Wad.open(data: buffer): Archive
    local magic = buffer.readstring(data, 0, 4)
    assert(magic == "IWAD" or magic == "PWAD", "Invalid WAD header")
    local count = buffer.readu32(data, 4)
    local directory = buffer.readu32(data, 8)
    assert(directory + count * 16 <= buffer.len(data), "WAD directory outside buffer")
    local lumps: { [string]: Lump } = {}
    for i = 0, count - 1 do
        local at = directory + i * 16
        local offset = buffer.readu32(data, at)
        local size = buffer.readu32(data, at + 4)
        local rawName = buffer.readstring(data, at + 8, 8)
        local name = string.gsub(rawName, "%z.*$", "")
        assert(offset + size <= buffer.len(data), "WAD lump outside buffer: " .. name)
        lumps[string.upper(name)] = { offset = offset, size = size, name = name }
    end
    return { data = data, lumps = lumps }
end
function Wad.readLump(archive: Archive, name: string): buffer
    local lump = archive.lumps[string.upper(name)]
    assert(lump ~= nil, "Missing WAD lump: " .. name)
    return Wad.slice(archive.data, lump.offset, lump.size)
end
return Wad
''', encoding="utf-8")
    (p / "system.luau").write_text('''--!optimize 2
-- ROBLOX ADAPTER: deterministic runtime helpers and explicit size registry.
local RunService = game:GetService("RunService")
local System = {}
local sizes = { char = 1, ["unsigned char"] = 1, short = 2, int = 4, long = 4, float = 4, double = 8 }
function System.clock(): number return os.clock() end
function System.getTimeMS(): number return math.floor(os.clock() * 1000) end
function System.getTicks(): number return math.floor(os.clock() * 35) end
function System.sleep(milliseconds: number) task.wait(math.max(milliseconds, 0) / 1000) end
function System.waitTick() RunService.Heartbeat:Wait() end
function System.sizeof(cType: string): number
    local normalized = string.gsub(cType, "^const%s+", "")
    local size = sizes[normalized] or sizes[string.gsub(normalized, "%s+", "")]
    if size == nil and string.match(normalized, "^enum [%w_]+$") then return 4 end
    if size ~= nil then return size end
    if string.find(normalized, "%*") then return 8 end
    local base, dimensions = string.match(normalized, "^(.-)%s*(%b[])%s*$")
    if base and dimensions then
        local count = tonumber(string.match(dimensions, "%d+"))
        if count then return System.sizeof(base) * count end
    end
    local file, line = string.match(normalized, "%(unnamed.- at (.-):(%d+):%d+%)$")
    if file then
        repeat
            local replaced
            file, replaced = string.gsub(file, "[^/]+/%.%./", "", 1)
        until replaced == 0
        local anonymous = sizes["@" .. file .. ":" .. line]
        if anonymous then return anonymous end
    end
    error("sizeof is not registered for C type: " .. cType)
end
local literals: {[string]: buffer} = {}
local function ptrParts(ptr: any): (buffer, number)
    if typeof(ptr) == "buffer" then return ptr, 0 end
    if type(ptr) == "string" then
        local b = literals[ptr]
        if not b then b = buffer.fromstring(ptr .. "\\0"); literals[ptr] = b end
        return b, 0
    end
    if type(ptr) == "table" and typeof(ptr.buf) == "buffer" then
        local offset = if type(ptr.off) == "number" then ptr.off else 0
        return ptr.buf, offset
    end
    local trace = ""
    if debug and type(debug.traceback) == "function" then
        trace = "\n" .. debug.traceback("C pointer call stack:", 2)
    end
    error("expected a buffer-backed C pointer; got " .. typeof(ptr) .. trace, 0)
end
local function tablePointerParts(ptr: any)
    if type(ptr) ~= "table" or ptr.__c2luau_ref then return nil, nil end
    if type(ptr.__c2luau_array) == "table" then
        local index = if type(ptr.__c2luau_index) == "number" then ptr.__c2luau_index else 0
        return ptr.__c2luau_array, index
    end
    if ptr.buf == nil and ptr.value == nil then return ptr, 0 end
    return nil, nil
end
function System.list_alloc(...) return {} end
function System.list_realloc(list, _size) return list or {} end
function System.realloc(ptr: any, size: number): buffer
    local new = buffer.create(size)
    if ptr then
        local b, o = ptrParts(ptr)
        buffer.copy(new, 0, b, o, math.min(size, buffer.len(b) - o))
    end
    return new
end
function System.ptr_compare(a: any, b: any, op: string): boolean
    -- C null pointers are valid operands for equality/inequality checks.
    -- They are not buffer-backed values and must not be sent through ptrParts.
    if a == nil or b == nil then
        if op == "eq" then return a == b end
        if op == "ne" then return a ~= b end
        error("relational comparison involving a null C pointer")
    end
    local aa, ao = tablePointerParts(a)
    local ba, bo = tablePointerParts(b)
    if aa ~= nil or ba ~= nil then
        if aa ~= ba then
            if op == "eq" then return false end
            if op == "ne" then return true end
            error("relational comparison of unrelated C pointers")
        end
    else
        local ab, aoff = ptrParts(a); local bb, boff = ptrParts(b)
        if ab ~= bb then
            if op == "eq" then return false end
            if op == "ne" then return true end
            error("relational comparison of unrelated C pointers")
        end
        ao, bo = aoff, boff
    end
    if op == "eq" then return ao == bo end
    if op == "ne" then return ao ~= bo end
    if op == "lt" then return ao < bo end
    if op == "le" then return ao <= bo end
    if op == "gt" then return ao > bo end
    if op == "ge" then return ao >= bo end
    error("unknown pointer comparison operator: " .. op)
end
function System.ptr_add(ptr: any, offset: number): any
    -- Preserve NULL for the common C expression NULL + 0. Any non-zero
    -- arithmetic on NULL remains an explicit error rather than inventing storage.
    if ptr == nil then
        if offset == 0 then return nil end
        error("pointer arithmetic on a null C pointer")
    end
    local array, index = tablePointerParts(ptr)
    if array ~= nil then
        return { __c2luau_array = array, __c2luau_index = index + offset }
    end
    if type(ptr) == "table" and ptr.__c2luau_ref then
        assert(offset == 0, "pointer arithmetic beyond a scalar reference is unsupported")
        return ptr
    end
    local b, o = ptrParts(ptr)
    return { buf = b, off = o + offset }
end
function System.ptr_diff(a: any, b: any): number
    local aa, ai = tablePointerParts(a)
    local ba, bi = tablePointerParts(b)
    if aa ~= nil or ba ~= nil then
        if aa == nil or ba == nil or aa ~= ba then
            error("C pointer subtraction across different array storage")
        end
        return ai - bi
    end
    local ab, ao = ptrParts(a); local bb, bo = ptrParts(b)
    if ab ~= bb then error("C pointer subtraction across different buffers") end
    return ao - bo
end
function System.record_ptr_add(array: {any}, offset: number): any
    return array[offset + 1]
end
function System.record_ptr_diff(pointer: any, array: any): number
    if typeof(array) == "table" then
        local index = table.find(array, pointer)
        if index ~= nil then return index - 1 end
    end
    error("record pointer subtraction requires a pointer into the same C array")
end
function System.ptr_readu8(ptr: any, offset: number): number
    local array, index = tablePointerParts(ptr)
    if array ~= nil then
        local value = array[index + offset + 1]
        return if type(value) == "number" then bit32.band(value, 255) else 0
    end
    local b, o = ptrParts(ptr)
    return buffer.readu8(b, o + offset)
end
function System.ptr_writeu8(ptr: any, offset: number, value: number)
    local array, index = tablePointerParts(ptr)
    if array ~= nil then
        array[index + offset + 1] = bit32.band(value, 255)
        return
    end
    local b, o = ptrParts(ptr)
    buffer.writeu8(b, o + offset, value)
end
local function scalarIsUnsigned(cType: string): boolean
    local t = string.gsub(cType, "^const%s+", "")
    return string.find(t, "unsigned", 1, true) ~= nil
        or string.match(t, "^uint%d+_t$") ~= nil
        or string.match(t, "^UINT%d+$") ~= nil
        or t == "_Bool" or t == "bool"
end
function System.ptr_read_scalar(ptr: any, index: number, cType: string): number
    if type(ptr) == "table" and ptr.__c2luau_ref then
        assert(index == 0, "offset read through scalar reference is unsupported")
        return ptr.get()
    end
    if type(ptr) == "table" and ptr.__c2luau_array then
        local value = ptr.__c2luau_array[ptr.__c2luau_index + index + 1]
        return value or 0
    end
    if type(ptr) == "table" and ptr.buf == nil and typeof(ptr) ~= "buffer" then
        local value = ptr[index + 1]
        return value or 0
    end
    local b, o = ptrParts(ptr)
    local size = System.sizeof(cType)
    local at = o + index * size
    local unsigned = scalarIsUnsigned(cType)
    if cType == "float" then return buffer.readf32(b, at) end
    if cType == "double" then return buffer.readf64(b, at) end
    if size == 1 then return if unsigned then buffer.readu8(b, at) else buffer.readi8(b, at) end
    if size == 2 then return if unsigned then buffer.readu16(b, at) else buffer.readi16(b, at) end
    if size == 4 then return if unsigned then buffer.readu32(b, at) else buffer.readi32(b, at) end
    if size == 8 then
        local low = buffer.readu32(b, at)
        local high = buffer.readu32(b, at + 4)
        if not unsigned and high >= 2147483648 then high -= 4294967296 end
        return high * 4294967296 + low
    end
    error("unsupported scalar pointer width for " .. cType)
end
function System.ptr_write_scalar(ptr: any, index: number, cType: string, value: number)
    if type(ptr) == "table" and ptr.__c2luau_ref then
        assert(index == 0, "offset write through scalar reference is unsupported")
        ptr.set(value)
        return value
    end
    if type(ptr) == "table" and ptr.__c2luau_array then
        ptr.__c2luau_array[ptr.__c2luau_index + index + 1] = value
        return value
    end
    if type(ptr) == "table" and ptr.buf == nil and typeof(ptr) ~= "buffer" then
        ptr[index + 1] = value
        return value
    end
    local b, o = ptrParts(ptr)
    local size = System.sizeof(cType)
    local at = o + index * size
    local unsigned = scalarIsUnsigned(cType)
    if cType == "float" then buffer.writef32(b, at, value); return value end
    if cType == "double" then buffer.writef64(b, at, value); return value end
    if size == 1 then
        if unsigned then buffer.writeu8(b, at, value) else buffer.writei8(b, at, value) end
    elseif size == 2 then
        if unsigned then buffer.writeu16(b, at, value) else buffer.writei16(b, at, value) end
    elseif size == 4 then
        if unsigned then buffer.writeu32(b, at, value) else buffer.writei32(b, at, value) end
    elseif size == 8 then
        -- Luau numbers exactly represent ordinary engine offsets/counters; split
        -- the 64-bit C integer into little-endian 32-bit words.
        local high = math.floor(value / 4294967296)
        local low = value - high * 4294967296
        buffer.writeu32(b, at, low % 4294967296)
        buffer.writeu32(b, at + 4, high % 4294967296)
    else
        error("unsupported scalar pointer width for " .. cType)
    end
    return value
end
function System.ptr_element(ptr: any, index: number, cType: string): any
    if typeof(ptr) == "buffer" or (type(ptr) == "table" and ptr.buf ~= nil) or type(ptr) == "string" then
        local b, o = ptrParts(ptr)
        return { buf = b, off = o + index * System.sizeof(cType) }
    end
    if type(ptr) == "table" and ptr.__c2luau_array then
        return { __c2luau_array = ptr.__c2luau_array, __c2luau_index = ptr.__c2luau_index + index }
    end
    return { __c2luau_array = ptr, __c2luau_index = index }
end
function System.deref(ptr: any): any
    if typeof(ptr) == "table" and ptr.__c2luau_ref then return ptr.get() end
    return ptr.value
end
function System.assignDeref(ptr: any, value: any): any
    if typeof(ptr) == "table" and ptr.__c2luau_ref then ptr.set(value) else ptr.value = value end
    return value
end
function System.memset(data: any, value: number, length: number)
    if typeof(data) == "table" and data.buf == nil then
        for key in pairs(data) do data[key] = value end
        return data
    end
    local b, o = ptrParts(data)
    for i = 0, length - 1 do buffer.writeu8(b, o + i, bit32.band(value, 255)) end
    return data
end
function System.memcpy(dst: any, src: any, length: number)
    if typeof(dst) == "table" and typeof(src) == "table" and dst.buf == nil and src.buf == nil then
        for key, value in pairs(src) do dst[key] = value end
        return dst
    end
    local db, doff = ptrParts(dst); local sb, soff = ptrParts(src)
    buffer.copy(db, doff, sb, soff, length)
    return dst
end
function System.memcmp(a: any, b: any, length: number): number
    local ab, ao = ptrParts(a); local bb, bo = ptrParts(b)
    for i = 0, length - 1 do
        local av, bv = buffer.readu8(ab, ao + i), buffer.readu8(bb, bo + i)
        if av ~= bv then return av - bv end
    end
    return 0
end
function System.memmove(dst: any, src: any, length: number)
    local db, doff = ptrParts(dst); local sb, soff = ptrParts(src)
    if db == sb and doff > soff and doff < soff + length then
        for i = length - 1, 0, -1 do
            buffer.writeu8(db, doff + i, buffer.readu8(sb, soff + i))
        end
    else
        for i = 0, length - 1 do
            buffer.writeu8(db, doff + i, buffer.readu8(sb, soff + i))
        end
    end
    return dst
end
function System.fixedDiv(a: number, b: number): number
    if b == 0 then return if a < 0 then -2147483648 else 2147483647 end
    local quotient = (a * 65536) / b
    return if quotient < 0 then math.ceil(quotient) else math.floor(quotient)
end
function System.fixedMul(a: number, b: number): number
    local ua, ub = bit32.band(a, 0xffffffff), bit32.band(b, 0xffffffff)
    local a0, a1 = bit32.band(ua, 0xffff), bit32.rshift(ua, 16)
    local b0, b1 = bit32.band(ub, 0xffff), bit32.rshift(ub, 16)
    local low = a0 * b0
    local high = math.floor(low / 65536) + a1 * b0 + a0 * b1 + (a1 * b1 * 65536)
    high = bit32.band(high, 0xffffffff)
    return if high >= 0x80000000 then high - 0x100000000 else high
end
return System
''', encoding="utf-8")
    # Use Clang's target ABI layout for record sizes so C sizeof expressions
    # have a deterministic value in the Luau runtime adapter.
    size_map = {
        "char": 1, "signed char": 1, "unsigned char": 1,
        "short": 2, "unsigned short": 2, "int": 4, "unsigned int": 4,
        "long": 8, "unsigned long": 8, "long long": 8, "unsigned long long": 8,
        "float": 4, "double": 8, "long double": 16, "void *": 8,
        "char *": 8, "const char *": 8, "UINT8": 1, "INT8": 1,
        "UINT16": 2, "INT16": 2, "UINT32": 4, "INT32": 4,
        "UINT64": 8, "INT64": 8, "fixed_t": 4, "ufixed_t": 4,
        "angle_t": 4, "size_t": 8, "ssize_t": 8,
    }
    if records and frontend:
        for name, rec in records.items():
            size = frontend.record_sizes_by_tag.get(rec.layout_tag or name)
            if size is None and rec.source_file and rec.source_line is not None:
                size = frontend.record_sizes_by_loc.get((rec.source_file, rec.source_line))
            if size is None and rec.source_line is not None:
                # Clang sometimes omits header filenames in JSON loc records; resolve a
                # unique line match from its layout dump as a conservative fallback.
                candidates = {v for (_, line), v in frontend.record_sizes_by_loc.items() if line == rec.source_line}
                if len(candidates) == 1:
                    size = next(iter(candidates))
            if size is not None:
                size_map[name] = size
                size_map[("union " if rec.union else "struct ") + name] = size
    if frontend:
        # Anonymous structs and unions are only identified by where they are declared.
        for (file, line), size in frontend.record_sizes_by_loc.items():
            size_map[f"@{file}:{line}"] = size
    for bits in (8, 16, 32, 64):
        size_map[f"int{bits}_t"] = size_map[f"uint{bits}_t"] = bits // 8
    size_map.update({"bool": 1, "_Bool": 1, "signed char": 1,
                     "INT8": 1, "UINT8": 1, "INT16": 2, "UINT16": 2,
                     "INT32": 4, "UINT32": 4, "INT64": 8, "UINT64": 8,
                     "pthread_mutex_t": 40, "pthread_cond_t": 48})
    if frontend:
        for tag, size in frontend.record_sizes_by_tag.items():
            for name in (tag, "struct " + tag, "union " + tag):
                size_map.setdefault(name, size)
    size_entries = ", ".join(f"[{luau_string(name)}] = {size}" for name, size in sorted(size_map.items()))
    (p / "libc.luau").write_text(LIBC_LUAU, encoding="utf-8")
    system_path = p / "system.luau"
    system_text = system_path.read_text(encoding="utf-8")
    system_text = re.sub(r"local sizes = \{[^\n]*\}", "local sizes = {" + size_entries + "}", system_text, count=1)
    system_path.write_text(system_text, encoding="utf-8")
    (p / "README.md").write_text('''# Roblox platform adapters

These adapters are dependency-free Luau modules (other than Roblox APIs) and
are intentionally explicit integration points. Replace the marked methods
with the game's EditableImage, input, SoundService, and asset/WAD services.

`video.blitIndexed` converts palette indices to RGBA8 and writes an
`EditableImage`; `video.present` accepts either a direct screen `buffer` or the
`{ buf, off }` byte-pointer representation emitted by the compiler. `video.attachScreens`
initializes the software framebuffer storage expected by the legacy renderer.
For a four-byte RGBA surface, `video.present` copies rows directly; for an
8-bit indexed surface, it uses the palette installed by `I_SetPalette`.

Bind an `EditableImage` from the Roblox client before the first frame:

```lua
local root = require(path.to.luau_out.init)
local platform = require(path.to.luau_out.platform)
platform.video.bind(editableImage)
```

`wad.open` parses a WAD header and directory from a native Luau `buffer`.
`input`, `audio`, and `system` are Roblox-facing adapters.

`compat` supplies marked fallback functions for unavailable `I_*`, SDL, and
related C platform APIs. It exists to keep generated imports resolvable; it is
not a full SDL or audio/video backend. Replace these fallbacks with the project
runtime's concrete event, audio, timing, asset-loading, and lifecycle integrations.
''', encoding="utf-8")


def find_included_c_fragments(root: Path, scan_sources: list[Path], include_dirs: list[str]) -> set[Path]:
    """Return .c files textually included by another C file in the source tree."""
    root = root.resolve()
    search_dirs = [root / "src", root / "src" / "netcode", root]
    search_dirs.extend((root / p).resolve() for p in include_dirs)
    included: set[Path] = set()
    include_re = re.compile(r'^\s*#\s*include\s*["<]([^">]+\.c)[">]', re.MULTILINE)
    for owner in scan_sources:
        try:
            text = owner.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for name in include_re.findall(text):
            candidate = Path(name)
            probes = ([owner.parent / candidate] if not candidate.is_absolute() else [candidate])
            if not candidate.is_absolute():
                probes.extend(directory / candidate for directory in search_dirs)
            for probe in probes:
                try:
                    resolved = probe.resolve()
                except OSError:
                    continue
                if resolved.is_file() and resolved.suffix == ".c":
                    included.add(resolved)
                    break
    return included



@dataclasses.dataclass
class RobloxInstance:
    """Small in-memory tree used to serialize a Roblox XML model (.rbxmx)."""
    name: str
    class_name: str = "Folder"
    source: str | None = None
    children: dict[str, "RobloxInstance"] = dataclasses.field(default_factory=dict)


def _roblox_startup_local_script(model_name: str) -> str:
    """Client launcher: display, video/input adapters, then SRB2 init/loop."""
    return r'''--!strict
-- SRB2 Roblox launcher: create the on-screen framebuffer before engine startup.
local Players = game:GetService("Players")
local AssetService = game:GetService("AssetService")

local packageRoot = script.Parent
local platformRoot = packageRoot:WaitForChild("platform")
local video = require(platformRoot:WaitForChild("video"))

-- This GUI only hosts pixels produced by SRB2's software renderer.
local player = Players.LocalPlayer
assert(player ~= nil, "SRB2 display must be started by a LocalScript")
local playerGui = player:WaitForChild("PlayerGui")
local oldGui = playerGui:FindFirstChild("SRB2Display")
if oldGui then oldGui:Destroy() end

local screenGui = Instance.new("ScreenGui")
screenGui.Name = "SRB2Display"
screenGui.ResetOnSpawn = false
screenGui.IgnoreGuiInset = true
screenGui.DisplayOrder = 10000
screenGui.ZIndexBehavior = Enum.ZIndexBehavior.Sibling
screenGui.Parent = playerGui

local imageLabel = Instance.new("ImageLabel")
imageLabel.Name = "SRB2Framebuffer"
imageLabel.BackgroundTransparency = 0
imageLabel.BackgroundColor3 = Color3.new(0, 0, 0)
imageLabel.BorderSizePixel = 0
imageLabel.Size = UDim2.fromScale(1, 1)
imageLabel.Position = UDim2.fromScale(0, 0)
imageLabel.ImageColor3 = Color3.new(1, 1, 1)
imageLabel.ImageTransparency = 0
imageLabel.ScaleType = Enum.ScaleType.Fit
imageLabel.ResampleMode = Enum.ResamplerMode.Pixelated
imageLabel.ZIndex = 1
imageLabel.Parent = screenGui

local editableImage: EditableImage? = nil
local imageCreated, imageOrError = pcall(function()
    local image = AssetService:CreateEditableImage({
        Size = Vector2.new(video.width, video.height),
    })
    assert(image ~= nil, "CreateEditableImage returned nil (client editable-image memory budget may be exhausted)")
    imageLabel.ImageContent = Content.fromObject(image)

    return image
end)

if imageCreated then
    editableImage = imageOrError :: EditableImage
    video.bind(editableImage)
    print(string.format("[SRB2] EditableImage surface created (%dx%d)", video.width, video.height))
    video.onPresented = function(info)
        print(string.format(
            "[SRB2] First framebuffer upload: %dx%d, bpp=%d, paletteReady=%s, non-black pixels=%d/%d (upload alone does not confirm visible game artwork)",
            info.width, info.height, info.bpp, tostring(info.paletteReady), info.nonBlackPixels, info.pixelCount
        ))
    end
    video.onVisiblePixels = function(info)
        print(string.format(
            "[SRB2] SRB2 framebuffer contains non-black pixels: %d/%d",
            info.nonBlackPixels, info.pixelCount
        ))
    end
else
    error("[SRB2] EditableImage creation/display failed: " .. tostring(imageOrError), 0)
end

local initModule = packageRoot:WaitForChild("init")
assert(initModule:IsA("ModuleScript"), "SRB2Luau.init must be a ModuleScript")

local okRequire, sharedOrError = pcall(require, initModule)
if not okRequire then
    error("[SRB2] Module bootstrap failed: " .. tostring(sharedOrError), 0)
end

local shared = sharedOrError
assert(type(shared) == "table", "SRB2 bootstrap did not return its shared registry")

-- Roblox presents SRB2's indexed software framebuffer; select that real renderer.
assert(type(shared.render_soft) == "number", "SRB2 software renderer constant is unavailable")
shared.rendermode = shared.render_soft
print("[SRB2] Roblox software renderer selected")

-- Functions the translation left unimplemented.
local system = require(platformRoot:WaitForChild("system"))

local function changeCase(convert)
    return function(text)
        local i = 0
        while true do
            local c = system.ptr_readu8(text, i)
            if c == 0 then return text end
            system.ptr_writeu8(text, i, string.byte(convert(string.char(c))))
            i += 1
        end
    end
end
shared.__impl_strupr = changeCase(string.upper)
shared.__impl_strlwr = changeCase(string.lower)

-- Plain integer division in place of libdivide: "magic" holds the divisor.
shared.__impl_libdivide_u32_gen = function(d)
    return { magic = d % 4294967296, more = 0 }
end
shared.__impl_libdivide_u32_do = function(numer, denom)
    return (numer % 4294967296) // denom.value.magic
end

-- A single fixed video mode.
local modeName = string.format("%dx%d", video.width, video.height)
shared.__impl_VID_PrepareModeList = function() end
shared.__impl_VID_CheckRenderer = function() return shared.render_soft end
shared.__impl_VID_NumModes = function() return 1 end
shared.__impl_VID_GetModeName = function(_mode) return modeName end
shared.__impl_VID_GetModeForSize = function(_w, _h) return 0 end
shared.__impl_VID_SetMode = function(mode)
    local vid = shared.vid
    vid.modenum, vid.recalc = mode, 1
    vid.width, vid.height, vid.bpp, vid.rowbytes = video.width, video.height, 1, video.width
    shared.rendermode = shared.render_soft
    video.attachScreens(shared)
    return 1
end

local main = shared.D_SRB2Main
if type(main) ~= "function" then
    error("[SRB2] D_SRB2Main was not exported. Check that src/d_main.c was translated.", 0)
end

-- The generated engine queues input through D_PostEvent. Bind Roblox's real
-- input events before startup so the first menu/title-screen tic can receive them.
local inputAdapter = require(platformRoot:WaitForChild("input"))
inputAdapter.bind(shared)

-- D_SRB2Main performs engine initialization; D_SRB2Loop owns the frame loop.
task.spawn(function()
    local okMain, mainError = xpcall(main, function(err)
        if debug and type(debug.traceback) == "function" then
            return debug.traceback(tostring(err), 2)
        end
        return tostring(err)
    end)
    if not okMain then
        warn("[SRB2] Engine initialization failed: " .. tostring(mainError))
        return
    end

    local gameLoop = shared.D_SRB2Loop
    if type(gameLoop) ~= "function" then
        warn("[SRB2] D_SRB2Main returned, but D_SRB2Loop was not exported.")
        return
    end

    local okLoop, loopError = xpcall(gameLoop, function(err)
        if debug and type(debug.traceback) == "function" then
            return debug.traceback(tostring(err), 2)
        end
        return tostring(err)
    end)
    if not okLoop then
        warn("[SRB2] Game loop stopped with an error: " .. tostring(loopError))
    end
end)
'''


def write_rbxmx(
    out_root: Path,
    destination: Path,
    model_name: str,
    startup_script_name: str = "StartSRB2",
    include_startup_script: bool = True,
) -> tuple[Path, int]:
    """Bundle generated Luau files as a Studio-importable Roblox XML model.

    Directory nodes with an init.luau become ModuleScripts whose children are
    the other modules in that directory. This is important for `require()`:
    the generated `platform` module is a ModuleScript with video/system/etc.
    children, while `src` remains a Folder.
    """
    root_node = RobloxInstance(model_name, "Model")
    module_count = 0
    luau_files = sorted(p for p in out_root.rglob("*.luau") if p.is_file())
    if not luau_files:
        raise TranslationError(f"No generated .luau modules found under {out_root}")

    for module_path in luau_files:
        try:
            relative = module_path.relative_to(out_root)
        except ValueError:
            continue
        parts = relative.parts
        if not parts:
            continue
        current = root_node
        for folder_name in parts[:-1]:
            child = current.children.get(folder_name)
            if child is None:
                child = RobloxInstance(folder_name, "Folder")
                current.children[folder_name] = child
            current = child

        filename = parts[-1]
        module_name = Path(filename).stem
        source = module_path.read_text(encoding="utf-8")
        if module_name == "init" and current is not root_node:
            # Directory init modules are promoted to the directory's own
            # ModuleScript, preserving child modules beneath it.
            current.class_name = "ModuleScript"
            current.source = source
        else:
            child = current.children.get(module_name)
            if child is None:
                child = RobloxInstance(module_name, "ModuleScript")
                current.children[module_name] = child
            if child.source is not None:
                raise TranslationError(
                    f"Duplicate Roblox ModuleScript source for {relative.as_posix()}"
                )
            child.class_name = "ModuleScript"
            child.source = source
        module_count += 1

    if include_startup_script:
        if startup_script_name in root_node.children:
            raise TranslationError(f"Startup LocalScript name collides with generated module: {startup_script_name}")
        root_node.children[startup_script_name] = RobloxInstance(
            startup_script_name,
            "LocalScript",
            source=_roblox_startup_local_script(model_name),
        )

    # ModuleScripts may contain child instances in Roblox, which is how the
    # generated package's `require(script.Parent.platform)` API is represented.
    print(f"    RBXMX: loaded {module_count} Luau modules; serializing Roblox instance tree", file=sys.stderr, flush=True)
    referent = 0
    def emit_instance(parent: ET.Element, instance: RobloxInstance) -> None:
        nonlocal referent
        referent += 1
        element = ET.SubElement(parent, "Item", {
            "class": instance.class_name,
            "referent": f"RBX{referent}",
        })
        properties = ET.SubElement(element, "Properties")
        name = ET.SubElement(properties, "string", {"name": "Name"})
        name.text = instance.name
        archivable = ET.SubElement(properties, "bool", {"name": "Archivable"})
        archivable.text = "true"
        if instance.class_name in {"ModuleScript", "LocalScript", "Script"}:
            source_property = ET.SubElement(properties, "ProtectedString", {"name": "Source"})
            source_property.text = instance.source or ""
        for child_name in sorted(instance.children):
            emit_instance(element, instance.children[child_name])

    document = ET.Element("roblox", {"version": "4"})
    xml_started = time.perf_counter()
    emit_instance(document, root_node)
    print(f"    RBXMX: instance tree built in {time.perf_counter() - xml_started:.2f}s; indenting XML", file=sys.stderr, flush=True)
    indent_started = time.perf_counter()
    ET.indent(document, space="  ")
    print(f"    RBXMX: XML indentation completed in {time.perf_counter() - indent_started:.2f}s; writing file", file=sys.stderr, flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(document)
    write_started = time.perf_counter()
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    print(f"    RBXMX: file write completed in {time.perf_counter() - write_started:.2f}s", file=sys.stderr, flush=True)
    return destination, module_count

def main() -> int:
    import gc
    gc.disable()  # AST trees hold no cycles; collection passes only slow json loading
    ap = argparse.ArgumentParser(description="Translate SRB2 C translation units to readable Luau using Clang AST.")
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="SRB2 repository root")
    ap.add_argument("--source-dir", type=Path, default=Path("src"), help="Source directory to scan")
    ap.add_argument("--out", type=Path, default=Path("luau_out"), help="Luau output root")
    ap.add_argument("--files", nargs="*", help="Specific C files (relative to root)")
    ap.add_argument("--exclude-dir", action="append", default=[], help="Skip a directory name or path when recursively scanning sources")
    ap.add_argument("--clang", default=os.environ.get("CLANG", "clang"))
    ap.add_argument("--define", action="append", default=["UNIXCOMMON", "LINUX", "LINUX64", "HAVE_ZLIB", "HAVE_PNG", "_LARGEFILE64_SOURCE", "NOMD5"], help="Preprocessor definition (repeatable)")
    ap.add_argument("--include", action="append", default=[], help="Additional include directory relative to root")
    ap.add_argument("--clang-arg", action="append", default=[], help="Extra clang argument (repeatable)")
    ap.add_argument("--compile-commands", type=Path, help="CMake compile_commands.json (auto-detected when present)")
    ap.add_argument("--include-fragments", action="store_true", help="Also translate .c files textually included by another C file")
    ap.add_argument("--strict", action="store_true", help="Fail on any AST construct not lowered by the backend")
    ap.add_argument("--continue-on-parse-error", action="store_true", help="Record and continue after Clang errors")
    ap.add_argument("--no-platform", action="store_true", help="Do not emit Roblox platform adapters")
    ap.add_argument("--model-name", default="SRB2Luau", help="Name of the Roblox Model created in the .rbxmx export")
    ap.add_argument("--rbxmx-out", type=Path, help="Roblox XML model output path (default: <out>/SRB2Luau.rbxmx)")
    ap.add_argument("--no-rbxmx", action="store_true", help="Disable the default Roblox .rbxmx model export")
    ap.add_argument("--no-startup-local-script", action="store_true", help="Do not include the generated client game launcher")
    ap.add_argument("--startup-script-name", default="StartSRB2", help="Name of the generated Roblox LocalScript")
    ap.add_argument("--trace-functions", action="store_true", help="Write detailed per-function timings and stall stack dumps to <out>/c2luau-function-trace.log")
    args = ap.parse_args()

    root = args.root.resolve()
    out_root = args.out if args.out.is_absolute() else root / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    global _DETAIL_TRACE
    if args.trace_functions:
        trace_path = out_root / "c2luau-function-trace.log"
        _DETAIL_TRACE = trace_path.open("w", encoding="utf-8", buffering=1)
        print(f"Detailed function trace: {trace_path}", file=sys.stderr, flush=True)
    src_dir = args.source_dir if args.source_dir.is_absolute() else root / args.source_dir
    if args.files:
        sources = [((root / f).resolve() if not Path(f).is_absolute() else Path(f).resolve()) for f in args.files]
    else:
        excluded = set(args.exclude_dir)
        sources = sorted(p.resolve() for p in src_dir.rglob("*.c") if p.is_file() and not any(part in excluded or str(Path(*p.relative_to(src_dir).parts[:i+1])) in excluded for i, part in enumerate(p.relative_to(src_dir).parts[:-1])))
    discovered_source_count = len(sources)
    source_fragments_excluded: list[str] = []
    if not args.include_fragments:
        # When --files selects a subset, still scan the whole source directory to
        # discover fragments included by a parent TU outside that subset.
        scan_sources = sources if not args.files else sorted(p.resolve() for p in src_dir.rglob("*.c") if p.is_file())
        included_fragments = find_included_c_fragments(root, scan_sources, args.include)
        source_fragments_excluded = sorted(p.relative_to(root).as_posix() for p in sources if p.resolve() in included_fragments)
        if source_fragments_excluded:
            sources = [p for p in sources if p.resolve() not in included_fragments]
            print(f"Excluded {len(source_fragments_excluded)} text-included .c fragments from standalone translation", file=sys.stderr)
    if not sources:
        ap.error(f"No C translation units found under {src_dir}")

    frontend = ClangFrontend(root, args.clang, args.clang_arg, args.define, args.include, args.compile_commands)
    if frontend.compile_commands_path:
        print(f"Using compilation database: {frontend.compile_commands_path.relative_to(root) if frontend.compile_commands_path.is_relative_to(root) else frontend.compile_commands_path}", file=sys.stderr)
    parse_failures: list[dict[str, str]] = []
    ast_cache_temp = tempfile.TemporaryDirectory(prefix="c2luau-ast-cache-")
    ast_cache_root = Path(ast_cache_temp.name)
    ast_cache_paths: dict[Path, Path] = {}
    metadata_started = time.perf_counter()
    records: dict[str, Record] = {}
    globals_: set[str] = set()
    global_types: dict[str, str] = {}
    funcs: set[str] = set()
    defined_functions: set[str] = set()
    parsed_sources: list[Path] = []
    out_params = OutParams()
    # Metadata pass is per-translation-unit to keep peak memory bounded on SRB2 headers.
    for i, source in enumerate(sources, 1):
        try:
            file_started = time.perf_counter()
            print(f"[{i}/{len(sources)}] Clang metadata {source.relative_to(root)}", file=sys.stderr)
            cache_path = ast_cache_root / f"{i:05d}.json"
            ast = frontend.parse(source, ast_cache_path=cache_path)
            recs, globs, gtypes, functions = collect_records_and_symbols(root, [(source, ast)])
            for top_level in children(ast):
                if top_level.get("kind") == "FunctionDecl" and top_level.get("name") and top_level.get("storageClass") != "static" and any(x.get("kind") == "CompoundStmt" for x in children(top_level)):
                    defined_functions.add(top_level["name"])
            for record_name, record in recs.items():
                # Preserve the first complete AST location for ABI-size lookup; later
                # translation units may see the same typedef through a different include path.
                records.setdefault(record_name, record)
            globals_.update(globs); global_types.update(gtypes); funcs.update(functions)
            parsed_sources.append(source)
            ast_cache_paths[source.resolve()] = cache_path
            out_params.collect(ast, source.relative_to(root).as_posix())
            del ast
            print(f"    metadata complete in {time.perf_counter() - file_started:.2f}s", file=sys.stderr)
        except TranslationError as e:
            parse_failures.append({"source": str(source.relative_to(root)), "error": str(e)})
            print(str(e), file=sys.stderr)
            if not args.continue_on_parse_error:
                raise

    print(f"Metadata pass complete in {time.perf_counter() - metadata_started:.1f}s", file=sys.stderr)

    # Attach target-ABI field offsets and sizes collected from Clang's record-layout
    # dump. This enables compile-time offsetof lowering without guessing C packing.
    for record in records.values():
        tag = record.layout_tag or record.name
        if tag in frontend.record_sizes_by_tag:
            record.size_bytes = frontend.record_sizes_by_tag[tag]
        if tag in frontend.record_field_offsets_by_tag:
            record.field_offsets = dict(frontend.record_field_offsets_by_tag[tag])
        if not record.field_offsets and record.source_file and record.source_line is not None:
            key = (record.source_file, record.source_line)
            record.field_offsets = dict(frontend.record_field_offsets_by_loc.get(key, {}))
            if record.size_bytes is None:
                record.size_bytes = frontend.record_sizes_by_loc.get(key)

    # Once all declarations are known, emit per-unit bodies in a second bounded-memory pass.
    # Function identifiers share the registry too, so declarations and calls cross files.
    all_symbols = globals_ | funcs
    write_registry(out_root, all_symbols, global_types)
    write_types(out_root, records)
    if not args.no_platform:
        write_platform(out_root, records, frontend)

    diagnostics: list[dict[str, Any]] = []
    emit_started = time.perf_counter()
    for i, source in enumerate(parsed_sources, 1):
        file_started = time.perf_counter()
        rel = source.relative_to(root)
        cache_path = ast_cache_paths[source.resolve()]
        print(f"[{i}/{len(parsed_sources)}] starting {rel}", file=sys.stderr, flush=True)
        phase_started = time.perf_counter()
        with cache_path.open("r", encoding="utf-8") as cached_ast:
            ast = json.load(cached_ast)
        print(f"    AST loaded ({cache_path.stat().st_size / (1024 * 1024):.1f} MiB) in {time.perf_counter() - phase_started:.2f}s", file=sys.stderr, flush=True)
        out = out_root / rel.with_suffix(".luau")
        out.parent.mkdir(parents=True, exist_ok=True)
        phase_started = time.perf_counter()
        out_params.rewrite(ast, rel.as_posix())
        print(f"    out-parameter pass in {time.perf_counter() - phase_started:.2f}s", file=sys.stderr, flush=True)
        phase_started = time.perf_counter()
        unit = CToLuau(root, ast, source, out_root, all_symbols, global_types, funcs, records, args.strict, defined_functions)
        print(f"    translator indexing in {time.perf_counter() - phase_started:.2f}s", file=sys.stderr, flush=True)
        phase_started = time.perf_counter()
        # Detailed per-function traces and periodic Python stack dumps are opt-in
        # and go to a dedicated file, never the build runner's captured stderr.
        if _DETAIL_TRACE is not None:
            trace_detail(f"\n=== {rel.as_posix()} Luau emission ===")
            faulthandler.dump_traceback_later(15, repeat=True, file=_DETAIL_TRACE)
        try:
            text, errors = unit.generate()
        finally:
            if _DETAIL_TRACE is not None:
                faulthandler.cancel_dump_traceback_later()
        print(f"    Luau emission in {time.perf_counter() - phase_started:.2f}s ({len(text) / (1024 * 1024):.1f} MiB output)", file=sys.stderr, flush=True)
        phase_started = time.perf_counter()
        out.write_text(text, encoding="utf-8")
        diagnostics.append({"source": str(source.relative_to(root)), "output": str(out.relative_to(out_root)), "unsupported_nodes": len(errors), "diagnostics": errors})
        print(f"    output write in {time.perf_counter() - phase_started:.2f}s", file=sys.stderr, flush=True)
        print(f"[{i}/{len(parsed_sources)}] wrote {out.relative_to(out_root)} ({len(errors)} diagnostics) in {time.perf_counter() - file_started:.2f}s", file=sys.stderr, flush=True)
        del ast, unit, text

    print(f"Emission pass complete in {time.perf_counter() - emit_started:.1f}s; total translation time {time.perf_counter() - metadata_started:.1f}s", file=sys.stderr)

    report = {
        "compiler": "c2luau-clang-ast",
        "clang": args.clang,
        "sources_discovered": discovered_source_count,
        "sources_requested": len(sources),
        "sources_translated": len(parsed_sources),
        "source_fragments_excluded": source_fragments_excluded,
        "parse_failures": parse_failures,
        "out_parameters": {k: out_params.indexes(k) for k in sorted(out_params.candidates) if out_params.indexes(k)},
        "unsupported_count": sum(x["unsupported_nodes"] for x in diagnostics),
        "unsupported_by_kind": {},
        "curl_header_mode": frontend.curl_header_mode,
        "units": diagnostics,
        "notes": [
            "Clang handles preprocessing, macros, includes, conditional compilation, and C parsing.",
            "When available, compile_commands.json supplies the actual target's include paths and feature definitions.",
            "Textually included .c implementation fragments are folded into their including translation unit, not translated twice.",
            "If libcurl development headers are unavailable or stale, d_netfil.c is retried with a parser-only declaration shim; this does not implement libcurl at runtime.",
            "GNU statement expressions with local declarations and a value-producing final expression lower to scoped Luau closures; escaping control flow remains unsupported.",
            "offsetof uses Clang target record-layout offsets for supported member designators.",
            "This backend is an AST translator, not a byte-for-byte C runtime; unsupported AST nodes are annotated and listed.",
            "C union active-member aliasing, general non-byte pointer arithmetic, static local storage duration, and arbitrary computed goto require dedicated runtime lowering.",
            "Unimplemented OS-specific I_*/SDL_* symbols route to marked platform compatibility stubs; those stubs are integration points, not a complete SDL implementation.",
        ],
    }
    unsupported_by_kind: dict[str, int] = {}
    for unit_report in diagnostics:
        for diagnostic in unit_report["diagnostics"]:
            match = re.search(r"\[([^\]]+)\]$", diagnostic)
            kind = match.group(1) if match else "Unknown"
            unsupported_by_kind[kind] = unsupported_by_kind.get(kind, 0) + 1
    report["unsupported_by_kind"] = dict(sorted(unsupported_by_kind.items(), key=lambda item: (-item[1], item[0])))

    # Deterministic entry point: require every emitted translation unit before returning globals.
    # m_menu.c builds static menu-item tables at module load and stores pointers to
    # cv_cam_savedist/cv_cam_saveheight. Those arrays are defined with initializers
    # in p_user.c, so p_user must run before m_menu (C would initialize both before main).
    init_sources = list(parsed_sources)
    menu_source = next((p for p in init_sources if p.stem == "m_menu"), None)
    user_source = next((p for p in init_sources if p.stem == "p_user"), None)
    if menu_source is not None and user_source is not None:
        init_sources.remove(menu_source)
        init_sources.insert(init_sources.index(user_source) + 1, menu_source)

    init_lines = ["--!optimize 2", "-- Generated SRB2 module bootstrap.", "local shared = require(script.Parent.shared_registry)"]
    for source in init_sources:
        parts = list(source.relative_to(root).with_suffix("").parts)
        ref = "script.Parent" + "".join("." + clean_name(part) if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", part) else "[" + luau_string(part) + "]" for part in parts)
        if source.stem == "m_menu":
            init_lines.append("-- m_menu captures camera cvar arrays initialized by p_user; keep this after p_user.")
        init_lines.append("require(" + ref + ")")
    init_lines.append("local platform = require(script.Parent.platform)")
    init_lines.append("platform.video.attachScreens(shared)")
    init_lines.append("platform.video.configure(shared)")
    init_lines.append("platform.compat.bindVideo(platform.video)")
    init_lines.append("return shared")
    (out_root / "init.luau").write_text("\n".join(init_lines) + "\n", encoding="utf-8")

    model_path: Path | None = None
    model_modules = 0
    if not args.no_rbxmx:
        if args.rbxmx_out is None:
            model_path = out_root / f"{args.model_name}.rbxmx"
        else:
            model_path = args.rbxmx_out if args.rbxmx_out.is_absolute() else (root / args.rbxmx_out)
        include_startup_script = not args.no_startup_local_script
        rbxmx_started = time.perf_counter()
        print(f"Building Roblox XML model from generated modules under {out_root}...", file=sys.stderr, flush=True)
        model_path, model_modules = write_rbxmx(
            out_root,
            model_path,
            args.model_name,
            args.startup_script_name,
            include_startup_script,
        )
        print(f"Roblox XML model completed in {time.perf_counter() - rbxmx_started:.1f}s", file=sys.stderr, flush=True)
        report["roblox_model"] = {
            "format": "rbxmx",
            "path": str(model_path),
            "model_name": args.model_name,
            "module_scripts": model_modules,
            "local_scripts": 1 if include_startup_script else 0,
            "startup_local_script": args.startup_script_name if include_startup_script else None,
            "import_hint": "In Roblox Studio, use File > Insert from File, then move the model under StarterPlayer > StarterPlayerScripts.",
            "require_example": f"local shared = require(script.Parent.init)",
            "startup_entrypoints": ["D_SRB2Main", "D_SRB2Loop"] if include_startup_script else [],
        }
        import_instructions = (
            f"# Roblox Studio import\n\n"
            f"1. In Studio, choose **File → Insert from File…** and select `{model_path.name}`.\n"
            f"2. Move the entire `{args.model_name}` Model into **StarterPlayer → StarterPlayerScripts**.\n"
            f"3. Its generated `{args.startup_script_name if include_startup_script else 'init'}` LocalScript will load `init`, call `D_SRB2Main`, and then enter `D_SRB2Loop`.\n\n"
            "The generated platform adapters contain explicit compatibility stubs. Automatic startup wires the translated engine entry points, but it does not make the port fully playable by itself: WAD/assets, input, rendering, audio, filesystem, and other native platform integrations still need Roblox implementations. See `translation-report.json` for translator diagnostics.\n"
        )
        (out_root / "ROBLOX_IMPORT.md").write_text(import_instructions, encoding="utf-8")

    (out_root / "translation-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Translated {len(parsed_sources)}/{len(sources)} files; unsupported AST nodes: {report['unsupported_count']}; parse failures: {len(parse_failures)}", file=sys.stderr)
    if model_path is not None:
        startup_suffix = " + 1 LocalScript" if not args.no_startup_local_script else ""
        print(f"Created Roblox model: {model_path} ({model_modules} ModuleScripts{startup_suffix})", file=sys.stderr)
    if parse_failures and not args.continue_on_parse_error:
        return 2
    if args.strict and report["unsupported_count"]:
        return 3
    return 0


# ---- Semantics and native-Luau fixes ----
base = sys.modules[__name__]
C = base.CToLuau
children, c_type, strip = base.children, base.c_type, base.strip_implicit

INTS = {"char": (8, True), "signed char": (8, True), "unsigned char": (8, False),
        "short": (16, True), "unsigned short": (16, False),
        "int": (32, True), "unsigned int": (32, False)}
ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}
BITS = {"&": "band", "|": "bor", "^": "bxor", "<<": "lshift", ">>": "arshift"}


def info(t):
    return INTS.get(re.sub(r"\b(const|volatile)\b", "", t).strip())


def wrap(text, t):
    """Reduce a Luau number to the range of the C integer type t."""
    i = info(t)
    if not i:
        return text
    bits, signed = i
    mask = (1 << bits) - 1
    half = 1 << (bits - 1)
    lit = re.fullmatch(r"\(?(-?\d+)\)?", text)
    if lit and (-half if signed else 0) <= int(lit.group(1)) < (half if signed else mask + 1):
        return text
    if signed:
        add = f"bit32.band(({text}) + {half}" + (")" if bits == 32 else f", {mask})")
        return f"({add} - {half})"
    return f"bit32.band({text})" if bits == 32 else f"bit32.band({text}, {mask})"


def multiply(l, r, t):
    small = any(re.fullmatch(r"\d+", x) and int(x) < (1 << 20) for x in (l, r))
    return f"({l} * {r})" if small or not info(t) else f"platform.system.imul({l}, {r})"


def is_update(node):
    k, op = node.get("kind"), node.get("opcode")
    return (k in {"BinaryOperator", "CompoundAssignOperator"} and op in ASSIGN) or (
        k == "UnaryOperator" and op in {"++", "--"})


_expr, _lvalue, _truth = C.expr, C.lvalue, C.truth
_exprstmt, _stmt_raw = C._expression_statement, C._stmt_raw
_decl, _function, _generate = C.decl_stmt, C.function, C.generate


def static_ref(self, node):
    if node.get("kind") == "DeclRefExpr":
        return getattr(self, "st_map", {}).get(node.get("referencedDecl", {}).get("id"))
    return None


def number_array(t):
    """Length of a one-dimensional array of numbers, else None."""
    m = re.fullmatch(r"(.+?)\s*\[(\d+)\]", t.strip())
    if m and (info(m.group(1)) or m.group(1) in {"float", "double"}) and info(m.group(1)) != (8, False) \
            and "char" not in m.group(1):
        return int(m.group(2))
    return None


_default_for_type = C.default_for_type


def record_array(self, t):
    """(element type, length) of a one-dimensional array of structs, else None."""
    m = re.fullmatch(r"(.+?)\s*\[(\d+)\]", t.strip())
    if not m or "*" in m.group(1) or "(" in m.group(1):
        return None
    name = re.sub(r"\b(const|volatile|struct|union)\b", "", m.group(1)).strip()
    return (name, int(m.group(2))) if name in self.record_names else None


def fill_records(name, n, items):
    """C zero-fills every element the initializer leaves out."""
    body = "".join(f"t[{i}] = {v}; " for i, v in items)
    return (f"(function() local t = table.create({n}); {body}"
            f"for i = 1, {n} do if t[i] == nil then t[i] = types.new_{name}() end end; return t end)()")


def default_for_type(self, t):
    n = number_array(t)
    if n:
        return f"table.create({n}, 0)"
    r = record_array(self, t)
    return fill_records(*r, []) if r else _default_for_type(self, t)


C.default_for_type = default_for_type


# C's bool is the number 0 or 1 everywhere, so that arithmetic on it works.
_default_value, _luau_type = base.default_value, base.luau_type


def default_value(t):
    text = _default_value(t)
    return "0" if text == "false" else text


def luau_type(t, **kwargs):
    text = _luau_type(t, **kwargs)
    return "number" if text == "boolean" else text


base.default_value, base.luau_type = default_value, luau_type


def lvalue(self, node):
    return static_ref(self, node) or _lvalue(self, node)


def hoist(self, node, pre):
    """Copy an lvalue, moving each side-effecting operand into a temporary."""
    kids = []
    for kid in children(node):
        if not self._expression_has_side_effects(kid):
            kids.append(kid)
        elif strip(kid).get("kind") in {"MemberExpr", "ArraySubscriptExpr"}:
            kids.append(hoist(self, kid, pre))
        else:
            self.temps += 1
            name = f"__t{self.temps}"
            pre.append(f"local {name} = {self.expr(kid)}")
            kids.append({"kind": "DeclRefExpr", "type": kid.get("type", {}),
                         "referencedDecl": {"name": name, "kind": "VarDecl"}})
            self.locals.add(name)
    return {**node, "inner": kids}


def lower_update(self, node):
    """Return (statements, lvalue, old-value name or None)."""
    kids = children(node)
    left = kids[0]
    lt = c_type(left)
    op = node["opcode"]
    unary = op in {"++", "--"}
    if unary:
        op = op[0] + "="
    pre = []
    if self._expression_has_side_effects(left):
        left = hoist(self, left, pre)
    lv = self.lvalue(left)
    r = "1" if unary else self.expr(kids[1])
    stmts, old = pre, None
    if unary and node.get("isPostfix"):
        old = "__old"
        stmts.append(f"local __old = {lv}")
    if op == "=":
        r = self.record_allocation(kids[1], lt) or r
        if base.type_is_pointer(lt) and base.is_null_pointer_value(kids[1]):
            r = "nil"
        stmts.append(self.store(lv, r))
        return stmts, lv, old
    o = op[:-1]
    ct = node.get("computeResultType", {})
    ct = ct.get("desugaredQualType") or ct.get("qualType") or lt
    if base.type_is_pointer(lt):
        delta = r if o == "+" else f"(-{r})"
        helper = "ptr_add" if base.type_is_byte_pointer(lt) else "record_ptr_add"
        rhs = f"platform.system.{helper}({lv}, {delta})"
    else:
        if o in BITS:
            fn = BITS[o]
            if o == ">>" and info(ct) and not info(ct)[1]:
                fn = "rshift"
            rhs = f"bit32.{fn}({lv}, {r})"
        elif o == "*":
            rhs = multiply(lv, r, ct)
        else:
            rhs = self.int_division(o, ct, lv, r) or f"({lv} {o} {r})"
        if info(lt) and re.search(r"float|double", ct):
            rhs = f"(math.modf({rhs}))"
        plain = not info(lt) and rhs == f"({lv} {o} {r})"
        if plain and re.fullmatch(r"[\w.]+", lv):
            stmts.append(f"{lv} {o}= {r}")  # native Luau compound assignment
            return stmts, lv, old
        rhs = wrap(rhs, lt)
    stmts.append(self.store(lv, rhs))
    return stmts, lv, old


def expr(self, node):
    if not node:
        return "nil"
    mapped = static_ref(self, node)
    if mapped:
        return mapped
    if is_update(node):
        stmts, lv, old = lower_update(self, node)
        return f"(function() {'; '.join(stmts)}; return {old or lv} end)()"
    k, op, kids, t = node.get("kind"), node.get("opcode"), children(node), c_type(node)
    n = number_array(t) if k == "InitListExpr" else None
    if n:
        # C zero-fills whatever the initializer leaves out.
        items = [x for x in node.get("array_filler", [])[1:]] or kids
        values = [self.expr(x) for x in items if x.get("kind") != "ImplicitValueInitExpr"]
        if len(values) == len(items) and len(values) == n:
            return "{" + ", ".join(values) + "}"
        fill = [f"t[{i}] = {self.expr(x)}" for i, x in enumerate(items, 1)
                if x.get("kind") != "ImplicitValueInitExpr"]
        return f"(function() local t = table.create({n}, 0); {'; '.join(fill)}; return t end)()"
    r = record_array(self, t) if k == "InitListExpr" else None
    if r:
        # With array_filler, Clang stores the elements there instead of in "inner".
        items = node.get("array_filler", [])[1:] or kids
        return fill_records(*r, [(i, self.init_value(x)) for i, x in enumerate(items, 1)
                                 if x.get("kind") != "ImplicitValueInitExpr"])
    if k == "BinaryOperator" and op == "*" and info(t):
        return wrap(multiply(self.expr(kids[0]), self.expr(kids[1]), t), t)
    if k == "CXXBoolLiteralExpr":
        return "1" if node.get("value") else "0"
    text = _expr(self, node)
    cast = node.get("castKind")
    if cast and cast.endswith("ToBoolean") and kids:
        test = "~= nil" if cast == "PointerToBoolean" else "~= 0"
        return self.as_int(node, f"(({text}) {test})")
    if cast == "IntegralCast" and kids:
        src, dst = info(c_type(kids[0])), info(t)
        fits = src and dst and (src == dst or (src[0] < dst[0] and (dst[1] or not src[1])))
        return text if fits else wrap(text, t)
    if cast == "FloatingToIntegral":
        return wrap(f"(math.modf({text}))", t)
    if (k == "BinaryOperator" and op in {"+", "-", *BITS}) or (
            k == "UnaryOperator" and op in {"-", "~"}):
        return wrap(text, t)
    return text


def truth(self, node):
    text = _truth(self, node)
    m = re.fullmatch(r"platform\.libc\.truthy\((.*)\)", text, re.S)
    if m and node:
        t = c_type(strip(node))
        if info(t) or t in {"float", "double"}:
            return f"(({m.group(1)}) ~= 0)"
    return text


def expression_statement(self, node):
    if node:
        inner = strip(node)
        if is_update(inner):
            stmts, _, old = lower_update(self, inner)
            if old:
                stmts = [x for x in stmts if not x.startswith("local __old =")]
            text = "; ".join(stmts)
            return f"do {text} end" if len(stmts) > 1 or text.startswith(("(", "local")) else text
    return _exprstmt(self, node)


def do_continue(self):
    if self.control_stack and self.control_stack[-1] == "switch":
        self.emit("__switch_continue = true")
        self.emit("do break end")
        self.continue_used[-1] = True
        return
    if self.loop_contexts and self.loop_contexts[-1][0] == "for" and self.loop_contexts[-1][1]:
        self.emit(self.loop_contexts[-1][1])
    self.emit("do continue end")


def stmt_raw(self, node):
    k, kids = node.get("kind"), children(node)
    if is_update(node):
        self.emit(expression_statement(self, node))
    elif self.goto_enabled and k in {"IfStmt", "WhileStmt", "ForStmt", "DoStmt"}:
        goto_branch(self, node)
    elif k == "BreakStmt":
        self.emit("do break end")
    elif k == "ContinueStmt":
        do_continue(self)
    elif k == "SwitchStmt" and len(kids) >= 2:
        value = self.expr(kids[-2])
        self.emit("do")
        with self.block():
            self.emit("local __switch_value = " + value)
            self.emit("local __switch_continue = false")
            self.control_stack.append("switch")
            self.continue_used.append(False)
            self.emit("repeat")
            with self.block():
                self.switch_cases(kids[-1])
            self.emit("until true")
            used = self.continue_used.pop()
            self.control_stack.pop()
            if used:
                self.emit("if __switch_continue then")
                with self.block():
                    do_continue(self)
                self.emit("end")
        self.emit("end")
    else:
        _stmt_raw(self, node)


def switch_cases(self, body):
    """Fallthrough as ordered blocks inside `repeat ... until true`."""
    def flat(n):
        if n.get("kind") == "CompoundStmt":
            return [x for c in children(n) for x in flat(c)]
        return [n]
    pending, groups = flat(body), []
    while pending:
        item = pending.pop(0)
        if item.get("kind") in {"CaseStmt", "DefaultStmt"}:
            ck = children(item)
            label = self.expr(ck[0]) if item["kind"] == "CaseStmt" else None
            inner = ck[-1] if ck else None
            if inner and inner.get("kind") in {"CaseStmt", "DefaultStmt"}:
                groups.append(([label], []))
            else:
                groups.append(([label], []))
            if inner:
                pending[0:0] = flat(inner)
        elif groups:
            groups[-1][1].append(item)
        else:
            self.stmt(item)
    self.emit("local __switch_entry = nil")
    default = None
    for i, (labels, _) in enumerate(groups, 1):
        if labels[0] is None:
            default = i
        else:
            self.emit(f"if __switch_entry == nil and __switch_value == {labels[0]} then __switch_entry = {i} end")
    if default:
        self.emit(f"if __switch_entry == nil then __switch_entry = {default} end")
    for i, (_, stmts) in enumerate(groups, 1):
        inside = pending_in({"inner": stmts}) if self.goto_enabled else ""
        if inside:
            self.emit(f"if {inside} then __switch_entry = {i} end")
    for i, (_, stmts) in enumerate(groups, 1):
        if stmts:
            self.emit(f"if __switch_entry and __switch_entry <= {i} then")
            with self.block():
                for s in stmts:
                    self.stmt(s)
            self.emit("end")


def decl_stmt(self, node):
    keep = [d for d in children(node)
            if not (d.get("kind") == "VarDecl" and d.get("storageClass") == "static")]
    _decl(self, {**node, "inner": keep})


def labels(n):
    return sorted({x.get("name") for x in walk(n or {}) if x.get("kind") == "LabelStmt"})


def pending_in(n):
    return " or ".join(f"__goto_label == {base.luau_string(x)}" for x in labels(n))


def enter(n, normal="__goto_label == nil"):
    inside = pending_in(n)
    return f"({normal}) or {inside}" if inside else normal


def stmt(self, node):
    if not self.goto_enabled or node.get("kind") == "LabelStmt":
        self._stmt_raw(node)
        return
    if node is self.fn_body:
        names = sorted({base.clean_name(d["name"]) for d in walk(node)
                        if d.get("kind") in {"VarDecl", "EnumConstantDecl"} and d.get("name")
                        and d.get("storageClass") not in {"static", "extern"}})
        if names:
            self.emit("local " + ", ".join(names))
        self.emit("while true do")
        with self.block():
            self._stmt_raw(node)
            self.emit("if __goto_label == nil then break end")
        self.emit("end")
        return
    self.emit(f"if {enter(node)} then")
    with self.block():
        if node.get("kind") == "DeclStmt":
            # Declared at the top of the function, so only assign here.
            start = len(self.lines)
            self._stmt_raw(node)
            self.lines[start:] = [re.sub(r"^(\s*)local (?!__)(\w+ =)", r"\1\2", x) for x in self.lines[start:]]
        else:
            self._stmt_raw(node)
    self.emit("end")


def goto_branch(self, node):
    """if/while/for/do inside a function that uses goto."""
    k, kids = node["kind"], children(node)
    if k == "IfStmt":
        o = int(bool(node.get("hasInit"))) + int(bool(node.get("hasVar")))
        cond, then = kids[o], kids[o + 1]
        other = kids[o + 2] if len(kids) > o + 2 else None
        self.emit(f"if {enter(then, f'__goto_label == nil and ({self.truth(cond)})')} then")
        with self.block():
            self.stmt(then)
        if other:
            self.emit(f"elseif {enter(other)} then")
            with self.block():
                self.stmt(other)
        self.emit("end")
        return
    inc = None
    if k == "ForStmt":
        slots = kids + [{"kind": "NullStmt"}] * (5 - len(kids))
        init, _, cond, step, body = slots[:5]
        if init.get("kind") != "NullStmt":
            self.emit("if __goto_label == nil then")
            with self.block():
                if init.get("kind") == "DeclStmt":
                    start = len(self.lines)
                    self.decl_stmt(init)
                    self.lines[start:] = [re.sub(r"^(\s*)local (?!__)(\w+ =)", r"\1\2", x) for x in self.lines[start:]]
                else:
                    self._emit_expression_statement(init)
            self.emit("end")
        if step.get("kind") != "NullStmt":
            text = self._expression_statement(step)
            inc = f"if __goto_label == nil then {text} end" if text else None
    elif k == "WhileStmt":
        cond, body = kids[0], kids[1]
    else:
        body, cond = kids[0], kids[1]
    test = "true" if cond.get("kind") == "NullStmt" else self.truth(cond)
    self.emit("repeat" if k == "DoStmt" else f"while {enter(body, f'__goto_label == nil and ({test})')} do")
    with self.block():
        self.control_stack.append("loop")
        self.loop_contexts.append(("for" if inc else "loop", inc))
        self.stmt(body)
        self.loop_contexts.pop()
        self.control_stack.pop()
        if inc:
            self.emit(inc)
    if k == "DoStmt":
        inside = pending_in(body)
        leave = f"__goto_label ~= nil and not ({inside})" if inside else "__goto_label ~= nil"
        self.emit(f"until (__goto_label == nil and not ({test})) or ({leave})")
    else:
        self.emit("end")


def walk(n):
    yield n
    for c in children(n):
        yield from walk(c)


def function(self, node):
    body = next((x for x in children(node) if x.get("kind") == "CompoundStmt"), None)
    if body:
        nodes = list(walk(body))
        # Static locals live once at module scope.
        for d in nodes:
            if d.get("kind") == "VarDecl" and d.get("storageClass") == "static":
                self.st_count += 1
                key = f"{base.clean_name(d.get('name', 'v'))}_{self.st_count}"
                tmp = "__init_" + key
                saved = set(self.locals), set(self.boxed_locals)
                self.boxed_locals = set()
                self.emit("do")
                with self.block():
                    _decl(self, {"kind": "DeclStmt", "inner": [{**d, "name": tmp, "storageClass": ""}]})
                    self.emit(f"__st.{key} = {tmp}")
                self.emit("end")
                self.locals, self.boxed_locals = saved
                self.st_map[d["id"]] = "__st." + key
        # Clang's JSON links goto to label by id, not by name.
        names = {n.get("declId"): n.get("name") for n in nodes if n.get("kind") == "LabelStmt"}
        for n in nodes:
            if n.get("kind") == "GotoStmt":
                n["name"] = names.get(n.get("targetLabelDeclId"), "_unknown_label")
        self.fn_body = body
    _function(self, node)


def generate(self):
    self.st_map, self.st_count, self.continue_used = {}, 0, []
    self.temps, self.fn_body = 0, None
    text, errors = _generate(self)
    if self.st_count:
        text = re.sub(r"(local types = require\([^\n]*\n)", r"\1local __st = {}\n", text, count=1)
    return text, errors


C.expr, C.lvalue, C.truth, C.stmt = expr, lvalue, truth, stmt
C._expression_statement, C._stmt_raw = expression_statement, stmt_raw
C.switch_cases, C.decl_stmt, C.function, C.generate = switch_cases, decl_stmt, function, generate

RUNTIME = """function System.imul(a: number, b: number): number
    local ua, ub = bit32.band(a), bit32.band(b)
    local al = ua % 65536
    return bit32.band(al * ub + ((ua - al) / 65536) * (ub % 65536) * 65536)
end
function System.fixedDiv(a: number, b: number): number
    if math.abs(a) // 16384 >= math.abs(b) then
        return if (a < 0) ~= (b < 0) then -2147483648 else 2147483647
    end
    return (math.modf(a * 65536 / b))
end
"""
_write_platform = base.write_platform


def write_platform(out_root, *args, **kwargs):
    _write_platform(out_root, *args, **kwargs)
    path = out_root / "platform" / "system.luau"
    text, n = re.subn(r"function System\.fixedDiv\(.*?\nend\n", lambda m: RUNTIME,
                      path.read_text(encoding="utf-8"), count=1, flags=re.S)
    if n != 1:
        raise base.TranslationError("could not patch System.fixedDiv")
    # Address-taken scalar locals are represented as { value = scalar }.
    # C pointers to those locals must dereference .value at element zero.
    read_old = """    if type(ptr) == \"table\" and ptr.__c2luau_ref then\n        assert(index == 0, \"offset read through scalar reference is unsupported\")\n        return ptr.get()\n    end\n"""
    read_new = read_old + """    if type(ptr) == \"table\" and ptr.value ~= nil then\n        assert(index == 0, \"offset read through boxed scalar is unsupported\")\n        return ptr.value\n    end\n"""
    write_old = """    if type(ptr) == \"table\" and ptr.__c2luau_ref then\n        assert(index == 0, \"offset write through scalar reference is unsupported\")\n        ptr.set(value)\n        return value\n    end\n"""
    write_new = write_old + """    if type(ptr) == \"table\" and ptr.value ~= nil then\n        assert(index == 0, \"offset write through boxed scalar is unsupported\")\n        ptr.value = value\n        return value\n    end\n"""
    if read_old not in text or write_old not in text:
        raise base.TranslationError("could not patch scalar pointer boxed-local handling")
    text = text.replace(read_old, read_new, 1).replace(write_old, write_new, 1)
    path.write_text(text, encoding="utf-8")


base.write_platform = write_platform

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TranslationError as e:
        print(e, file=sys.stderr)
        raise SystemExit(2)
