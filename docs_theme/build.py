"""Build a bilingual reference without importing torch or any optional extras."""

import ast
import json
import re
from pathlib import Path

from markdown import markdown
from mkdocs.exceptions import PluginError
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

HERE = Path(__file__).parent
ROOT = HERE.parent
SOURCE = ROOT / "src" / "grayai"
GUIDES = {
    "getting_started/install.md": ("快速开始", "Getting started"),
    "user_guide/components.md": ("组件示例", "Component recipes"),
}


def read(path):
    return path.read_text(encoding="utf-8")


def signature(node, *, constructor=None):
    if node is None:
        return f"{constructor}()"
    args = re.sub(r"^self(?:, )?", "", ast.unparse(node.args))
    result = f"{constructor or node.name}({args})"
    if node.returns and not constructor:
        result += " -> " + ast.unparse(node.returns)
    return result


def describe(node, definitions):
    if isinstance(node, ast.FunctionDef):
        return {"sig": signature(node), "methods": []}

    def methods(cls):
        for base in cls.bases:
            if ast.unparse(base) in definitions:
                yield from methods(definitions[ast.unparse(base)])
        for member in cls.body:
            if isinstance(member, ast.FunctionDef):
                yield member.name, member

    members = dict(methods(node))
    return {
        "sig": signature(members.get("__init__"), constructor=node.name),
        "methods": [
            signature(method)
            for name, method in members.items()
            if not name.startswith("_") or name in {"__getitem__", "__len__", "__call__"}
        ],
    }


def exports(domain):
    directory = SOURCE / domain
    init = ast.parse(read(directory / "__init__.py"))
    names = next(
        ast.literal_eval(stmt.value)
        for stmt in init.body
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "__all__"
    )
    directives = re.findall(
        r"^::: grayai\." + domain + r"\.(\w+)$", read(ROOT / "docs" / "api" / f"{domain}.md"), re.M
    )
    if sorted(names) != sorted(directives):
        raise PluginError(
            f"{domain} directives disagree with __all__: {set(names) ^ set(directives)}"
        )
    definitions = {}
    for path in directory.glob("*.py"):
        for node in ast.parse(read(path)).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                definitions[node.name] = node
    return names, definitions


def catalog():
    modules = {}
    for line in read(HERE / "catalog.txt").splitlines():
        if line.startswith("["):
            key, text = line[1:].split("] ")
            zh, en, short_zh, short_en, icon = text.split("|")
            entries = {}
            modules[key] = dict(
                key=key, title=[zh, en], summary=[short_zh, short_en], icon=icon, entries=entries
            )
        else:
            name, zh, en = line.split("|")
            if name in entries or not zh.strip() or not en.strip():
                raise PluginError(f"Duplicate or incomplete translation for {key}.{name}")
            entries[name] = dict(name=name, text=[zh, en])

    domains = {p.parent.name for p in SOURCE.glob("*/__init__.py")}
    if domains != modules.keys():
        raise PluginError(f"Check translated modules: {domains ^ modules.keys()}")

    for key, module in modules.items():
        names, definitions = exports(key)
        entries = module["entries"]
        if key == "inference":
            # The inference namespace also exposes two I/O loaders.
            _, io_defs = exports("io")
            for name in ("load_checkpoint", "load_weights"):
                entries[name] = modules["io"]["entries"][name].copy()
                definitions[name] = io_defs[name]
        if set(names) != entries.keys():
            raise PluginError(f"Check translations for {key}: {set(names) ^ entries.keys()}")
        for name, entry in entries.items():
            entry.update(describe(definitions[name], definitions))
            entry["kind"] = "class" if isinstance(definitions[name], ast.ClassDef) else "def"
            entry["id"] = f"grayai.{key}.{name}"
    return modules


def search_rows(modules):
    for key, module in modules.items():
        path = f"api/{key}/index.html"
        yield [path, f"grayai.{key}", *module["title"], " ".join(module["summary"])]
        for entry in module["entries"].values():
            methods = " ".join(m.partition("(")[0] for m in entry["methods"])
            yield [path + "#" + entry["id"], entry["id"], *entry["text"], methods]
    for path, titles in GUIDES.items():
        yield [path[:-3] + "/index.html", "", *titles, ""]


def python_code(code):
    return highlight(code, PythonLexer(), HtmlFormatter(nowrap=True)).strip()


def on_env(env, config, files):
    modules = catalog()
    version = re.search(r'^version = "([^"]+)"', read(ROOT / "pyproject.toml"), re.M)[1]
    env.globals.update(
        modules=modules,
        version=version,
        guides=GUIDES,
        api_count=sum(len(m["entries"]) for m in modules.values()),
    )
    env.filters["python_code"] = python_code
    # A local script also works when browsers block fetch() on file URLs.
    path = Path(config.site_dir) / "assets" / "reference-index.js"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        "const referenceIndex = "
        + json.dumps(list(search_rows(modules)), ensure_ascii=False)
        + ";\n",
        encoding="utf-8",
    )
    return env


def on_page_context(context, page, config, nav):
    path = page.file.src_uri
    context["root"] = "../" * page.file.dest_uri.count("/")
    context["domain"] = Path(path).stem if path.startswith("api/") else None
    if path in GUIDES:
        content = read(HERE / "zh" / Path(path).name)
        context["translated"] = markdown(content, extensions=["tables", "fenced_code", "attr_list"])
    return context
