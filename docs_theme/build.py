"""Build a bilingual reference without importing torch or any optional extras."""

import ast
import json
import os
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
REPO = "https://github.com/GrayMedicalComputingLaboratory/Gray"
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


def parameter_docs():
    docs = {}
    for line in read(HERE / "parameters.txt").splitlines():
        if not line.strip():
            continue
        keys, zh, en = line.split("|")
        for key in keys.split():
            if key in docs or not zh.strip() or not en.strip():
                raise PluginError(f"Duplicate or incomplete parameter: {key}")
            docs[key] = (zh, en)
    return docs


def parameters(node, docs):
    if node is None:
        return []
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    pairs = list(zip(positional, defaults, strict=True))
    if args.vararg:
        pairs.append((args.vararg, None))
    pairs.extend(zip(args.kwonlyargs, args.kw_defaults, strict=True))
    if args.kwarg:
        pairs.append((args.kwarg, None))
    rows = []
    for arg, default in pairs:
        if arg.arg == "self":
            continue
        key = f"{node.doc_key}.{arg.arg}"
        description = docs.get(key)
        if not description:
            raise PluginError(f"Missing bilingual parameter description for {key}")
        prefix = "**" if arg is args.kwarg else "*" if arg is args.vararg else ""
        rows.append(
            dict(
                name=prefix + arg.arg,
                annotation=ast.unparse(arg.annotation) if arg.annotation else "",
                default=ast.unparse(default) if default is not None else None,
                variadic=bool(prefix),
                text=description,
            )
        )
    return rows


def output_translations():
    outputs = {}
    for line in read(HERE / "outputs.zh.txt").splitlines():
        keys, description = line.split("|")
        for key in keys.split():
            if key in outputs or not description.strip():
                raise PluginError(f"Duplicate or empty output translation for {key}")
            outputs[key] = description
    return outputs


def describe(node, definitions, docs, outputs):
    if isinstance(node, ast.FunctionDef):
        doc = ast.get_docstring(node) or ""
        section = "Yields" if "Yields:\n" in doc else "Returns"
        result = doc.partition(section + ":\n")[2].split("\n\n")[0]
        if not result.strip() or node.doc_key not in outputs:
            raise PluginError(f"Missing bilingual output for {node.doc_key}")
        return dict(
            sig=signature(node),
            source=node.source,
            params=parameters(node, docs),
            output=(outputs[node.doc_key], " ".join(result.split())),
            yields=section == "Yields",
            methods=[],
        )

    def methods(cls):
        for base in cls.bases:
            if ast.unparse(base) in definitions:
                yield from methods(definitions[ast.unparse(base)])
        for member in cls.body:
            if isinstance(member, ast.FunctionDef):
                yield member.name, member

    members = dict(methods(node))
    constructor = members.get("__init__")
    return {
        "sig": signature(constructor, constructor=node.name),
        "source": node.source,
        "params": parameters(constructor, docs),
        "methods": [
            describe(method, definitions, docs, outputs)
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
    page = read(ROOT / "docs" / "api" / f"{domain}.md")
    sections = re.split(r"^::: grayai\." + domain + r"\.(\w+)$", page, flags=re.M)
    directives = sections[1::2]
    if sorted(names) != sorted(directives):
        raise PluginError(
            f"{domain} directives disagree with __all__: {set(names) ^ set(directives)}"
        )
    examples = {}
    for name, section in zip(directives, sections[2::2], strict=True):
        blocks = re.findall(r"^```python\n(.+?)\n```$", section, re.M | re.S)
        if len(blocks) != 1:
            raise PluginError(f"Expected one Python example for grayai.{domain}.{name}")
        compile(blocks[0], f"grayai.{domain}.{name} example", "exec")
        examples[name] = blocks[0]
    imports = {
        alias.asname or alias.name: (stmt.module, alias.name)
        for stmt in init.body
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 1
        for alias in stmt.names
    }
    definitions = {}
    revision = os.environ.get("GITHUB_SHA") or "main"
    for path in directory.glob("*.py"):
        url = f"{REPO}/blob/{revision}/{path.relative_to(ROOT).as_posix()}"
        for node in ast.parse(read(path)).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                if path.stem != "__init__" and imports.get(node.name) != (path.stem, node.name):
                    continue
                node.source = f"{url}#L{node.lineno}"
                node.doc_key = node.name
                if isinstance(node, ast.ClassDef):
                    for method in node.body:
                        if isinstance(method, ast.FunctionDef):
                            method.source = f"{url}#L{method.lineno}"
                            method.doc_key = (
                                node.name
                                if method.name == "__init__"
                                else f"{node.name}.{method.name}"
                            )
                definitions[node.name] = node
    missing = set(names) - definitions.keys()
    if missing:
        raise PluginError(f"Missing public definitions in grayai.{domain}: {sorted(missing)}")
    return examples, definitions


def catalog():
    docs = parameter_docs()
    outputs = output_translations()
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
        examples, definitions = exports(key)
        entries = module["entries"]
        if examples.keys() != entries.keys():
            raise PluginError(f"Check translations for {key}: {examples.keys() ^ entries.keys()}")
        for name, example in examples.items():
            entry = entries[name]
            entry["example"] = example
            entry.update(describe(definitions[name], definitions, docs, outputs))
            entry["kind"] = "class" if isinstance(definitions[name], ast.ClassDef) else "def"
            entry["id"] = f"grayai.{key}.{name}"
    return modules


def search_rows(modules):
    for key, module in modules.items():
        path = f"api/{key}/index.html"
        yield [path, f"grayai.{key}", *module["title"], " ".join(module["summary"])]
        for entry in module["entries"].values():
            methods = " ".join(m["sig"].partition("(")[0] for m in entry["methods"])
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
        revision=os.environ.get("GITHUB_SHA", version),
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
    if path in GUIDES or path == "architecture/grayai-specification.md":
        content = read(HERE / "zh" / Path(path).name)
        context["translated"] = markdown(
            content,
            extensions=["tables", "fenced_code", "attr_list", "codehilite"],
            extension_configs={"codehilite": {"guess_lang": False}},
        )
    return context
