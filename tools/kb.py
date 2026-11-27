#!/usr/bin/env python
"""OrchardScout knowledge graph: code structure and hand-written notes in one queryable graph.

    python tools/kb.py build [--check] [--quiet]   regenerate the generated files (below)
    python tools/kb.py show <id>                    one node: summary, links out, links in
    python tools/kb.py search <words...>            nodes whose id, title or text contain all words

Nodes
  <module>        orchardscout/<module>.py   kind "module" (summary: first docstring paragraph)
  script:<name>   scripts/<name>.py          kind "script"
  test:<name>     tests/<name>.py            kind "test"
  <slug>          every "## Heading" in the note files in docs/knowledge (kind: the file)

Edges
  imports         code -> module, from static imports
  link            note -> node, from [[id]] in the note: [[vo]], [[row-lattice]], [[script:x]]
  mentions        note -> code, from `name.py` in backticks

Generated (do not edit by hand): docs/knowledge/graph.json, CODEMAP.md, INDEX.md, graph.html
(graph.html from tools/kb_graph_template.html).
Standard library only, so it runs before the project venv exists.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "docs" / "knowledge"
NOTE_FILES = {
    "STATUS.md": "status",
    "concepts.md": "concept",
    "decisions.md": "decision",
    "experiments.md": "experiment",
    "failures.md": "failure",
}
CODE_DIRS = (
    ("orchardscout", "module", ""),
    ("orchardscout/link", "module", ""),
    ("scripts", "script", "script:"),
    ("tests", "test", "test:"),
)
CODE_KINDS = {"module", "script", "test"}
LINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
MENTION_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_/]*)\.py`")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def gh_anchor(text: str) -> str:
    """GitHub's anchor for a heading."""
    s = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return s.replace(" ", "-")


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def first_paragraph(doc: str | None, limit: int = 240) -> str:
    if not doc:
        return ""
    para = " ".join(doc.strip().split("\n\n")[0].split())
    return para if len(para) <= limit else para[: limit - 1].rstrip() + "…"


def parse_code(path: Path, package: set[str]) -> tuple[str, list[str], list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    summary = first_paragraph(ast.get_docstring(tree))
    api = []
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
            api.append(n.name)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_"):
            if n.name != "main":
                api.append(n.name + "()")
    imports: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if not (n.level >= 1 or mod == "orchardscout" or mod.startswith("orchardscout.")):
                continue
            base = "" if mod in ("", "orchardscout") else mod.split(".")[-1]
            if base:
                if base in package:
                    imports.add(base)
            else:
                imports.update(a.name for a in n.names if a.name in package)
        elif isinstance(n, ast.Import):
            for a in n.names:
                parts = a.name.split(".")
                if parts[0] == "orchardscout" and len(parts) > 1 and parts[1] in package:
                    imports.add(parts[1])
    return summary, api, sorted(imports)


def parse_notes() -> list[dict]:
    sections: list[dict] = []
    for fname, kind in NOTE_FILES.items():
        p = KB / fname
        if not p.exists():
            continue
        cur: dict | None = None
        in_fence = False
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
            m = None if in_fence else HEADING_RE.match(line)
            if m and len(m.group(1)) <= 2:
                if cur:
                    sections.append(cur)
                cur = None
                if len(m.group(1)) == 2:
                    title = m.group(2)
                    cur = {"id": slug(title), "kind": kind, "title": title, "file": rel(p),
                           "line": i, "anchor": gh_anchor(title), "text": []}
                continue
            if cur is not None:
                cur["text"].append(line)
        if cur:
            sections.append(cur)
    for s in sections:
        s["text"] = "\n".join(s["text"]).strip()
        lines = [ln.strip() for ln in s["text"].splitlines()]
        while lines and not lines[0]:
            lines.pop(0)
        para = lines[:1]
        for ln in lines[1:]:  # continuation lines of the first item, up to a blank or new item
            if not ln or re.match(r"^([-*]|\d+\.)\s", ln):
                break
            para.append(ln)
        first = re.sub(r"^([-*]|\d+\.)\s+", "", " ".join(para))
        s["summary"] = first if len(first) <= 200 else first[:199].rstrip() + "…"
    return sections


def resolve(target: str, nodes: dict) -> str | None:
    t = target.strip()
    if t.endswith(".py"):
        t = t[:-3]
    if "/" in t:
        t = t.split("/")[-1]
    for cand in (t, slug(t), "script:" + t, "test:" + t):
        if cand in nodes:
            return cand
    return None


def build_graph() -> tuple[dict, list[dict], list[str]]:
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    problems: list[str] = []
    package = {p.stem for d in ("orchardscout", "orchardscout/link")
               for p in (ROOT / d).glob("*.py") if p.stem != "__init__"}
    for d, kind, prefix in CODE_DIRS:
        for p in sorted((ROOT / d).glob("*.py")):
            if p.stem == "__init__" or (kind == "test" and not p.stem.startswith("test_")):
                continue
            try:
                summary, api, imps = parse_code(p, package)
            except SyntaxError as e:
                summary, api, imps = f"(syntax error: {e.msg}, line {e.lineno})", [], []
                problems.append(f"{rel(p)}: syntax error")
            nid = prefix + p.stem
            nodes[nid] = {"id": nid, "kind": kind, "title": p.name, "file": rel(p), "line": 1,
                          "summary": summary, "api": api}
            for m in imps:
                if not (kind == "module" and m == p.stem):
                    edges.append({"src": nid, "dst": m, "kind": "imports"})
    sections = parse_notes()
    for s in sections:
        if s["id"] in nodes:
            problems.append(f"{s['file']}:{s['line']} duplicate id '{s['id']}' "
                            f"(also {nodes[s['id']]['file']}); rename the heading")
            continue
        nodes[s["id"]] = {k: s[k] for k in ("id", "kind", "title", "file", "line", "anchor",
                                            "summary", "text")}
    for s in sections:
        seen: set[tuple[str, str]] = set()
        for target in LINK_RE.findall(s["text"]):
            t = resolve(target, nodes)
            if t is None:
                problems.append(f"{s['file']}:{s['line']} [[{target}]] matches no node")
            elif t != s["id"] and (t, "link") not in seen:
                edges.append({"src": s["id"], "dst": t, "kind": "link"})
                seen.add((t, "link"))
        for name in MENTION_RE.findall(s["text"]):
            t = resolve(name, nodes)
            if t and nodes[t]["kind"] in CODE_KINDS and (t, "link") not in seen \
                    and (t, "mentions") not in seen:
                edges.append({"src": s["id"], "dst": t, "kind": "mentions"})
                seen.add((t, "mentions"))
    edges.sort(key=lambda e: (e["src"], e["kind"], e["dst"]))
    return nodes, edges, problems


def esc(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render_codemap(nodes: dict, edges: list[dict]) -> str:
    mods = sorted((n for n in nodes.values() if n["kind"] == "module"), key=lambda n: n["id"])
    imp_by: dict[str, list[str]] = {}
    imps: dict[str, list[str]] = {}
    tests: dict[str, list[str]] = {}
    for e in edges:
        if e["kind"] != "imports":
            continue
        imps.setdefault(e["src"], []).append(e["dst"])
        if nodes[e["src"]]["kind"] == "test":
            tests.setdefault(e["dst"], []).append(e["src"].removeprefix("test:"))
        else:
            imp_by.setdefault(e["dst"], []).append(e["src"])
    out = ["# Code map", "",
           "<!-- Generated by `python tools/kb.py build`. Do not edit by hand. -->", "",
           "Module dependencies inside the `orchardscout` package (arrow: imports).", "",
           "```mermaid", "graph LR"]
    for e in edges:
        if e["kind"] == "imports" and nodes[e["src"]]["kind"] == "module":
            out.append(f"  {e['src']} --> {e['dst']}")
    out += ["```", "", "## Modules", "",
            "| Module | What it does | Public API | Imports | Imported by | Tests |",
            "|---|---|---|---|---|---|"]
    for n in mods:
        i = n["id"]
        api = esc(", ".join(n["api"]))
        out.append(f"| `{n['title']}` | {esc(n['summary'])} | {api} | "
                   f"{', '.join(sorted(imps.get(i, [])))} | "
                   f"{', '.join(sorted(imp_by.get(i, [])))} | "
                   f"{', '.join(sorted(tests.get(i, [])))} |")
    out += ["", "## Scripts", "", "| Script | What it does | Uses |", "|---|---|---|"]
    for n in sorted((n for n in nodes.values() if n["kind"] == "script"), key=lambda n: n["id"]):
        out.append(f"| `scripts/{n['title']}` | {esc(n['summary'])} | "
                   f"{', '.join(sorted(imps.get(n['id'], [])))} |")
    return "\n".join(out) + "\n"


def render_index(nodes: dict, edges: list[dict], problems: list[str]) -> str:
    out_l: dict[str, list[str]] = {}
    in_l: dict[str, list[str]] = {}
    for e in edges:
        if e["kind"] in ("link", "mentions"):
            out_l.setdefault(e["src"], []).append(e["dst"])
            in_l.setdefault(e["dst"], []).append(e["src"])
    notes = [n for n in nodes.values() if n["kind"] not in CODE_KINDS]
    code = [n for n in nodes.values() if n["kind"] in CODE_KINDS]
    out = ["# Knowledge index", "",
           "<!-- Generated by `python tools/kb.py build`. Do not edit by hand. -->", "",
           f"{len(notes)} notes, {len(code)} code nodes, {len(edges)} edges, "
           f"{len(problems)} problems. Query: `python tools/kb.py show <id>` or "
           "`python tools/kb.py search <words>`. Visual: open `graph.html`.", ""]
    for fname, kind in NOTE_FILES.items():
        group = [n for n in notes if n["kind"] == kind]
        if not group:
            continue
        out += [f"## {fname}", ""]
        for n in sorted(group, key=lambda n: n["line"]):
            target = Path(n["file"]).name
            links = ", ".join(f"`{x}`" for x in out_l.get(n["id"], []))
            back = ", ".join(f"`{x}`" for x in sorted(set(in_l.get(n["id"], []))))
            line = f"- [{n['title']}]({target}#{n['anchor']}) `{n['id']}`"
            if links:
                line += f" → {links}"
            if back:
                line += f" ← {back}"
            out.append(line)
        out.append("")
    out += ["## Code referenced by notes", ""]
    for n in sorted(code, key=lambda n: n["id"]):
        back = sorted(set(in_l.get(n["id"], [])))
        if back:
            out.append(f"- `{n['id']}` ← {', '.join(f'`{x}`' for x in back)}")
    if problems:
        out += ["", "## Problems", ""] + [f"- {p}" for p in problems]
    return "\n".join(out) + "\n"


HTML_TEMPLATE = Path(__file__).with_name("kb_graph_template.html")


def write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def cmd_build(args: list[str]) -> int:
    nodes, edges, problems = build_graph()
    KB.mkdir(parents=True, exist_ok=True)
    data = {"nodes": sorted(nodes.values(), key=lambda n: n["id"]), "edges": edges}
    graph_json = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    written = [name for name, text in (
        ("graph.json", graph_json),
        ("CODEMAP.md", render_codemap(nodes, edges)),
        ("INDEX.md", render_index(nodes, edges, problems)),
        ("graph.html", HTML_TEMPLATE.read_text(encoding="utf-8").replace(
            "__DATA__", json.dumps(data, ensure_ascii=False))),
    ) if write_if_changed(KB / name, text)]
    kinds: dict[str, int] = {}
    for n in nodes.values():
        kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1
    counts = ", ".join(f"{v} {k}" for k, v in sorted(kinds.items()))
    print(f"knowledge graph: {counts}; {len(edges)} edges; {len(problems)} problems"
          + (f"; updated {', '.join(written)}" if written else ""))
    if problems and "--quiet" not in args:
        print("\n".join("  " + p for p in problems))
    elif problems:
        print("  first problem: " + problems[0] + "  (run: python tools/kb.py build)")
    return 1 if problems and "--check" in args else 0


def cmd_show(args: list[str]) -> int:
    if not args:
        print("usage: kb.py show <id>")
        return 2
    nodes, edges, _ = build_graph()
    nid = resolve(args[0], nodes)
    if nid is None:
        hits = [k for k in nodes if args[0].lower() in k.lower()]
        similar = f"; similar: {', '.join(sorted(hits)[:12])}" if hits else ""
        print(f"no node '{args[0]}'{similar}")
        return 1
    n = nodes[nid]
    print(f"{n['id']}  [{n['kind']}]  {n['title']}  ({n['file']}:{n['line']})")
    if n.get("summary"):
        print(f"  {n['summary']}")
    if n.get("api"):
        print(f"  API: {', '.join(n['api'])}")
    for label, sel, other in (("out", "src", "dst"), ("in", "dst", "src")):
        rows = [f"{e['kind']}: {e[other]}" for e in edges if e[sel] == nid]
        if rows:
            print(f"  links {label}: " + "; ".join(rows))
    if n.get("text"):
        lines = n["text"].splitlines()
        print("\n" + "\n".join(lines[:60]) + ("\n…" if len(lines) > 60 else ""))
    return 0


def cmd_search(args: list[str]) -> int:
    words = [w.lower() for w in args]
    if not words:
        print("usage: kb.py search <words...>")
        return 2
    nodes, _, _ = build_graph()
    hits = []
    for n in nodes.values():
        hay = " ".join(str(n.get(k, "")) for k in ("id", "title", "summary", "text", "api")).lower()
        if all(w in hay for w in words):
            score = sum(hay.count(w) for w in words) + 5 * sum(w in n["id"] for w in words)
            hits.append((score, n))
    for _, n in sorted(hits, key=lambda h: -h[0])[:15]:
        print(f"{n['id']:<40} [{n['kind']}] {n.get('summary', '')[:110]}")
    if not hits:
        print("no matches")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cmd, *args = sys.argv[1:] or ["build"]
    handlers = {"build": cmd_build, "show": cmd_show, "search": cmd_search}
    if cmd not in handlers:
        print(__doc__)
        return 2
    return handlers[cmd](args)


if __name__ == "__main__":
    sys.exit(main())
