#!/usr/bin/env python3
"""Fixes layered over c2luau without editing it.

Usage: python3 c2luau_fixed.py path/to/c2luau.py [the usual c2luau arguments]
"""
import importlib.util
import re
import sys
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit(__doc__)
_path = Path(sys.argv.pop(1)).resolve()
_spec = importlib.util.spec_from_file_location("c2luau_base", _path)
base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)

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


def lvalue(self, node):
    return static_ref(self, node) or _lvalue(self, node)


def lower_update(self, node):
    """Return (statements, lvalue, old-value name or None)."""
    kids = children(node)
    left = kids[0]
    lt = c_type(left)
    op = node["opcode"]
    unary = op in {"++", "--"}
    if unary:
        op = op[0] + "="
    if self._expression_has_side_effects(left):
        self.error(node, "assignment target has side effects and may be evaluated twice")
    lv = self.lvalue(left)
    r = "1" if unary else self.expr(kids[1])
    stmts, old = [], None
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
    if k == "BinaryOperator" and op == "*" and info(t):
        return wrap(multiply(self.expr(kids[0]), self.expr(kids[1]), t), t)
    text = _expr(self, node)
    cast = node.get("castKind")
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
                stmts = stmts[1:]  # postfix value is unused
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


_stmt = C.stmt


def stmt(self, node):
    # A C local stays visible after a label, so never bury it in a goto guard.
    if self.goto_enabled and node.get("kind") == "DeclStmt":
        if any(self._expression_has_side_effects(d) for d in children(node)):
            self.error(node, "initializer with side effects in a goto function would run while skipping")
        self._stmt_raw(node)
        return
    _stmt(self, node)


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
        top = set()
        for s in children(body):
            while s.get("kind") == "LabelStmt":
                top.add(s.get("declId"))
                s = children(s)[-1] if children(s) else {}
        seen = set()
        for n in nodes:
            if n.get("kind") == "LabelStmt":
                seen.add(n.get("declId"))
            elif n.get("kind") == "GotoStmt":
                target = n.get("targetLabelDeclId")
                n["name"] = names.get(target, "_unknown_label")
                if target in seen:
                    self.error(n, "backward goto is unsupported; port this function by hand")
                elif target not in top:
                    self.error(n, "goto into a nested block is unsupported; port this function by hand")
    _function(self, node)


def generate(self):
    self.st_map, self.st_count, self.continue_used = {}, 0, []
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
    path.write_text(text, encoding="utf-8")


base.write_platform = write_platform

if __name__ == "__main__":
    try:
        raise SystemExit(base.main())
    except base.TranslationError as e:
        print(e, file=sys.stderr)
        raise SystemExit(2)
