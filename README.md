# SRB2 C-to-Luau compiler

`c2luau.py` translates C translation units to Luau using Clang's preprocessor
and JSON AST. Clang resolves SRB2 headers, conditional compilation, macros,
typedefs, and C syntax; the Python backend then performs the code generation.
It uses only Python's standard library and an installed Clang executable.

## Requirements

- Python 3.10 or newer
- Clang/LLVM with JSON AST dumping support
- The SRB2 checkout, including its `src/` headers

No Python packages are required. The GitHub Actions workflow installs Clang,
LLVM, Python, and the system headers used by the Linux preprocessing target.

## Run

From the repository root:

```sh
python3 tools/c2luau/c2luau.py \
  --root . \
  --source-dir src \
  --out luau_out \
  --exclude-dir android \
  --exclude-dir win32 \
  --exclude-dir sdl \
  --exclude-dir dedicated \
  --exclude-dir dummy \
  --exclude-dir hardware \
  --continue-on-parse-error
```

To compile a focused set of files:

```sh
python3 tools/c2luau/c2luau.py --root . \
  --files src/m_fixed.c src/p_mobj.c src/v_video.c \
  --out luau_out
```

`--strict` makes any unsupported AST node a build error. Without it, the
compiler adds `C2LUAU_UNSUPPORTED` comments and lists each diagnostic in
`translation-report.json`; inspect this report before treating the output as a
runnable game build.

## Output layout

- `luau_out/src/...`: generated modules mirror the C source paths.
- `luau_out/types.luau`: exported record types and ordered constructors.
- `luau_out/shared_registry.luau`: shared globals and function trampolines for
  cross-translation-unit references.
- `luau_out/platform/`: Roblox video, input, audio, WAD, timing/memory, and
  compatibility modules.
- `luau_out/init.luau`: deterministic module bootstrap.
- `luau_out/translation-report.json`: per-file diagnostics and parse status.

## Current lowering model

- C records become Luau tables with stable field order, exported record types,
  and `new_<record>()` constructors. C field names are preserved (with bracket
  syntax for Luau reserved-word fields).
- C `UINT8*`, `uint8_t*`, `unsigned char*`, and byte-array data use Roblox
  `buffer` objects and `buffer.readu8`/`buffer.writeu8` helpers.
- `FixedMul`, `FixedDiv`, `FixedInt`, common C bitwise operators, string
  literals, enums, common `switch` fallthrough, address-taken locals, and
  function references have dedicated lowering paths.
- The symbol registry allows generated modules to call C functions and access
  globals regardless of module load order.

## Important semantic limits

This is a substantial source-to-source compiler backend, but it is not yet a
complete implementation of the C abstract machine and should not be described
as a drop-in executable SRB2 port without additional runtime validation.

- C unions are represented as table fields; overlapping storage and active
  member aliasing are not implemented.
- General pointer semantics remain partial. Byte-buffer pointers are handled,
  while arbitrary typed pointer arithmetic, pointer-to-pointer cases, and
  memory-layout-dependent aliasing need more work.
- Address-taken automatic scalar locals are boxed; C `static` local storage
  duration is not yet fully lowered.
- Dynamic allocation is mapped to native Luau buffers for raw data and to
  constructors for known aggregate allocations. General arrays of allocated
  structs and allocator zones are not yet modeled.
- Host ABI `sizeof` values describe the Clang target layout, not Luau table
  memory. They are only sizing metadata for compatibility helpers.
- The generated `platform/compat.luau` contains marked fallback functions for
  unavailable `I_*`, SDL, and related platform APIs. Those fallbacks keep the
  generated module references resolvable, but they do not implement a complete
  SDL event loop, production sound mixer, or all OS lifecycle behaviors.
- A clean Clang parse and zero unsupported-AST diagnostics do not prove runtime
  equivalence. Generated modules still need execution tests inside Roblox and
  review of each source file's report.

The Roblox adapter modules are intentionally explicit integration points. In
particular, the game must supply WAD buffers through an approved asset-loading
path, connect sound IDs/assets to `SoundService`, bind input to SRB2's event
model, and call the video blit path with the correct palette and `EditableImage`.
