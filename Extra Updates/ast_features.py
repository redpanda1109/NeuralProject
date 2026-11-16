"""
AST-BASED STRUCTURAL FEATURES (Tree-sitter) - feature 3 of the extended ablation study.
Supports exactly the SEVEN Delulu languages (`DELULU_LANGUAGES`, the lower-case codes of the dataset's
`language` column): python, go, rust, csharp, java, cpp, typescript. There is no JavaScript in Delulu, so
no JavaScript grammar is used. TypeScript has its own grammar (tree_sitter_typescript.language_typescript).

What this file does
-------------------
For every example (language, prompt, completion, suffix) it
  1. rebuilds the code   prompt + completion + suffix   and parses it with the Tree-sitter grammar
     of the example's language,
  2. walks the syntax tree once and collects structural facts about the part of the tree that
     belongs to the COMPLETION (calls, attribute accesses, imports, identifiers, ...),
  3. compares those facts with the surrounding code (a small symbol table built from everything
     OUTSIDE the completion), and
  4. turns everything into ONE fixed-length vector (`FEATURE_NAMES`). The vector has the same
     dimension and order for every language.

Different grammars use different node names (Python `call`, Go/Rust/C++/TypeScript `call_expression`,
Java `method_invocation`, C# `invocation_expression`, ...). All of those names live in ONE place,
`LANGUAGE_SPECS`: each language lists its own node types and binding rules, and the extraction code
below maps them into the shared feature schema. Nothing outside LANGUAGE_SPECS assumes a node name.

Two kinds of features - keep them apart when you explain the results
-------------------------------------------------------------------
  * SYNTACTIC / STRUCTURAL (read directly from the tree): parse quality, counts of identifiers,
    variable / parameter / function / class declarations, calls, arguments, attribute accesses, imports.
  * HEURISTIC SEMANTIC CHECKS (approximate!): "unresolved identifier", "name never seen in the context",
    "argument count differs from the definition found in the context", "import of an unknown module".
    They are cheap name-matching rules on top of the tree. They are NOT a compiler or type checker:
    they miss errors (names from other files, library members) and give false alarms. The neural model
    learns how much to trust each of them. No AST feature can detect every semantic hallucination.

Missing features (never a fake zero)
------------------------------------
If a feature cannot be extracted reliably in a language it is stored as NaN (not 0) and the model gets
an explicit indicator `missing_<feature>` (see MASKED_FEATURES / LANGUAGE_SPECS[...]["unavailable"]):
  * keyword-argument features: only Python has `name=value` arguments in the supported syntax;
  * "unresolved" identifier/call features: unreliable for C++ (symbols come from #include'd headers)
    and C# (implicit types, global usings);
  * C++ import names and new-module imports: an #include does not name the symbols it provides.
After standardisation a missing value becomes 0 (= the training mean) and its indicator becomes 1.
The same NaN fallback is used for the structural features of an example whose parser is missing or
crashes (status `parser_unavailable` / `extraction_error`); the example is never dropped.

Incomplete code
---------------
Completions are often fragments, so the rebuilt file can contain syntax errors. Tree-sitter is error
tolerant: it still returns a tree with ERROR nodes. We record `parse_ok` (no error anywhere),
`completion_parse_error` (an error node touches the completion) and the error count; the features of a
partly broken tree are still extracted (status `parse_errors`).

No label leakage
----------------
Features use ONLY prompt, the candidate completion and suffix - the same inputs the model sees at
inference. The golden completion is never read when the features of a hallucinated candidate are built
(and vice versa). `hallucination_type`, `error_message` and the other leaky columns are never touched.

Cache
-----
Raw features are cached per split in `<cache_dir>/ast_features_<split>.csv` with the pair id, completion
type, language, grammar and a hash of the example text. The cache is reused only if the extractor
(a hash of THIS file), the feature schema, the grammar versions and every example hash still match;
otherwise it is recomputed. Standardisation statistics are fitted on the TRAINING split only.
"""

import builtins
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

AST_EXTRACTOR_VERSION = "2.2-seven-dataset-languages"

# Windows around the completion that are parsed. The longest prompt in Delulu has 22,650
# characters and the longest suffix 32,759, so these caps almost never cut anything.
MAX_PROMPT_CHARS = 25000   # keep the END of the prompt
MAX_SUFFIX_CHARS = 12000   # keep the START of the suffix

# ---------------------------------------------------------------------------
# The common feature schema (order matters: it is the column order of every matrix)
# ---------------------------------------------------------------------------
PARSE_FEATURES = [
    "parser_available",        # 1 = a grammar exists for this language and loaded correctly
    "lang_python", "lang_go", "lang_rust", "lang_csharp", "lang_java", "lang_cpp", "lang_typescript",
    "parse_ok",                # 1 = the rebuilt file parsed without any syntax-error node (parser success indicator)
    "completion_parse_error",  # 1 = an error/missing node touches the completion
    "log_error_nodes",         # log(1 + number of error/missing nodes in the whole file)
]
STRUCTURE_FEATURES = [        # syntactic counts for the part of the tree that is the completion
    "log_identifier_refs",     # identifier occurrences that REFER to something
    "log_distinct_refs",       # distinct names among them
    "log_variable_decls",      # variables declared / assigned in the completion
    "log_parameter_decls",     # parameters declared in the completion
    "log_function_defs",       # functions / methods / constructors defined
    "log_class_defs",          # classes, structs, interfaces, enums, traits, Go type declarations
    "log_calls",               # function / method / constructor calls (and Rust macro calls)
    "log_method_calls",        # calls of the form obj.name(...)
    "log_attribute_accesses",  # obj.name / pkg.Name / Type::name
    "log_call_arguments",      # arguments passed in those calls
    "log_keyword_args",        # name=value arguments (Python only; missing elsewhere)
    "log_imports",             # import / use / using / #include statements (and require() calls)
    "log_import_names",        # names bound by those imports
    "log_ast_nodes",           # syntax-tree nodes lying completely inside the completion
    "log_tree_depth",          # depth span of those nodes
]
HEURISTIC_FEATURES = [        # approximate name-matching checks against the surrounding code
    "log_unresolved_identifiers",  # referenced names not declared/imported/built-in anywhere in the context
    "frac_unresolved_identifiers",
    "log_unseen_identifiers",      # referenced names that never occur ANYWHERE in the context
    "frac_unseen_identifiers",
    "log_unresolved_calls",        # f(...) where f is not declared/imported/built-in
    "log_unseen_attribute_names",  # obj.name where `name` never occurs in the context
    "log_unseen_kwarg_names",      # f(name=...) where `name` never occurs in the context
    "log_arg_count_mismatch",      # call with a different number of arguments than the definition found in the context
    "log_invalid_kwargs",          # keyword argument that is not a parameter of the definition found in the context
    "log_new_module_imports",      # imported module that is neither imported elsewhere in the file nor standard library
]
FEATURE_NAMES = PARSE_FEATURES + STRUCTURE_FEATURES + HEURISTIC_FEATURES

# Features that are NaN ("missing") in some languages get an extra 0/1 indicator in the model input.
MASKED_FEATURES = ["log_keyword_args", "log_unseen_kwarg_names", "log_invalid_kwargs",
                   "log_unresolved_identifiers", "frac_unresolved_identifiers", "log_unresolved_calls",
                   "log_import_names", "log_new_module_imports"]
MODEL_FEATURE_NAMES = FEATURE_NAMES + ["missing_" + name for name in MASKED_FEATURES]
AST_DIM = len(MODEL_FEATURE_NAMES)     # size of the vector the network receives
_MASK_COLUMNS = [FEATURE_NAMES.index(name) for name in MASKED_FEATURES]

_KWARG_FEATURES = {"log_keyword_args", "log_unseen_kwarg_names", "log_invalid_kwargs"}
_UNRESOLVED_FEATURES = {"log_unresolved_identifiers", "frac_unresolved_identifiers", "log_unresolved_calls"}

# ---------------------------------------------------------------------------
# Built-in names per language (so that `len`, `println`, `String`, ... are not "unresolved")
# ---------------------------------------------------------------------------
PY_BUILTINS = set(dir(builtins)) | {"self", "cls", "__file__", "__name__", "__doc__", "__all__"}
TS_BUILTINS = {
    "console", "window", "document", "Math", "JSON", "Object", "Array", "String", "Number", "Boolean",
    "Promise", "Date", "Error", "TypeError", "RangeError", "SyntaxError", "Map", "Set", "WeakMap",
    "WeakSet", "Symbol", "RegExp", "BigInt", "Intl", "Function", "Reflect", "Proxy", "parseInt",
    "parseFloat", "isNaN", "isFinite", "setTimeout", "setInterval", "clearTimeout", "clearInterval",
    "require", "module", "exports", "process", "Buffer", "global", "globalThis", "undefined", "NaN",
    "Infinity", "fetch", "URL", "URLSearchParams", "arguments", "encodeURIComponent",
    "decodeURIComponent", "encodeURI", "decodeURI", "__dirname", "__filename", "localStorage",
    "sessionStorage", "navigator", "performance", "Uint8Array", "Int32Array", "Float64Array",
    "ArrayBuffer", "queueMicrotask", "structuredClone", "atob", "btoa", "Record", "Partial",
    "Readonly", "Required", "Pick", "Omit", "Awaited", "alert", "crypto", "TextEncoder", "TextDecoder",
}
GO_BUILTINS = {
    "len", "cap", "make", "new", "append", "copy", "delete", "close", "panic", "recover", "print",
    "println", "nil", "true", "false", "iota", "string", "int", "int8", "int16", "int32", "int64", "uint",
    "uint8", "uint16", "uint32", "uint64", "float32", "float64", "bool", "byte", "rune", "error", "any",
    "complex", "real", "imag", "min", "max", "clear", "_",
}
RUST_BUILTINS = {
    "Some", "None", "Ok", "Err", "Vec", "String", "Box", "Option", "Result", "println", "print", "eprintln",
    "eprint", "format", "vec", "panic", "assert", "assert_eq", "assert_ne", "debug_assert", "write",
    "writeln", "todo", "unimplemented", "unreachable", "drop", "Default", "Clone", "From", "Into",
    "Iterator", "ToString", "self", "Self", "super", "crate", "std", "core", "alloc", "main", "matches",
    "dbg", "env", "include_str", "concat", "stringify", "line", "file", "cfg", "derive", "_",
}
JAVA_BUILTINS = {
    "String", "System", "Math", "Integer", "Long", "Double", "Float", "Boolean", "Character", "Byte",
    "Short", "Object", "Exception", "RuntimeException", "IllegalArgumentException",
    "IllegalStateException", "NullPointerException", "Thread", "StringBuilder", "Class", "Iterable",
    "Comparable", "Runnable", "Number", "Override", "Deprecated", "FunctionalInterface", "Error",
    "Throwable", "Void", "Enum", "Record", "Process", "Runtime", "SuppressWarnings",
}
CSHARP_BUILTINS = {
    "Console", "Math", "String", "Convert", "Exception", "ArgumentException", "ArgumentNullException",
    "InvalidOperationException", "Task", "Environment", "DateTime", "Guid", "Enum", "Object", "Array",
    "Int32", "Boolean", "Double", "nameof", "Debug", "Attribute", "Nullable",
}
CPP_BUILTINS = {
    "std", "cout", "cin", "cerr", "endl", "printf", "scanf", "malloc", "free", "main", "size_t", "NULL",
    "nullptr", "string", "vector", "map", "set", "move", "forward", "make_pair", "make_unique", "make_shared",
}
NODE_BUILTIN_MODULES = {
    "fs", "path", "http", "https", "os", "util", "events", "crypto", "stream", "url", "child_process",
    "assert", "zlib", "buffer", "process", "net", "dns", "readline", "querystring", "timers", "tty",
    "vm", "worker_threads", "cluster", "module", "perf_hooks", "string_decoder",
}

# ---------------------------------------------------------------------------
# Language specifications - the ONLY place that knows Tree-sitter node-type names.
#   binding_rules: (parent node types, field of the parent that must hold the identifier
#                   (None = any child, "@first" = first named child), role). Roles:
#                   def_name / param / assign (declare a name), attr (the `name` of obj.name),
#                   call_name (Java: name of a method call; attr if it has a receiver, else a reference).
#   wrapper_types: list/pattern nodes that wrap the identifier (Go `a, b := ...`, C++ `int *p`, Rust `mut x`):
#                  the rule is then checked on the wrapper's parent.
#   leaf_roles: node types whose role is fixed by the type itself (property = field/member name).
# ---------------------------------------------------------------------------
_COMMON = {"wrapper_types": set(), "scoped_types": set(), "splat_types": set(), "unchecked_call_types": set(),
           "def_name_style": "field", "method_object_field": None, "leaf_roles": {},
           "unavailable": set(_KWARG_FEATURES)}

LANGUAGE_SPECS = {
    "python": {**_COMMON,
        "package": "tree-sitter-python", "grammar": ("tree_sitter_python", "language"),
        "identifier_types": {"identifier"},
        "attribute_types": {"attribute"}, "attribute_field": "attribute",
        "call_types": {"call"}, "callee_fields": ("function",),
        "def_types": {"function_definition"}, "class_types": {"class_definition"},
        "import_types": {"import_statement", "import_from_statement"}, "import_style": "python",
        "splat_types": {"list_splat", "dictionary_splat"},
        "binding_rules": [
            ({"function_definition", "class_definition"}, "name", "def_name"),
            ({"parameters", "lambda_parameters", "list_splat_pattern", "dictionary_splat_pattern",
              "typed_parameter"}, None, "param"),
            ({"default_parameter", "typed_default_parameter"}, "name", "param"),
            ({"assignment", "augmented_assignment"}, "left", "assign"),
            ({"pattern_list", "tuple_pattern", "list_pattern", "as_pattern_target"}, None, "assign"),
            ({"for_statement", "for_in_clause"}, "left", "assign"),
            ({"named_expression"}, "name", "assign"),
        ],
        "builtins": PY_BUILTINS, "unavailable": set()},        # Python has every feature
    "typescript": {**_COMMON,
        "package": "tree-sitter-typescript", "grammar": ("tree_sitter_typescript", "language_typescript"),
        "identifier_types": {"identifier", "shorthand_property_identifier",
                             "shorthand_property_identifier_pattern", "property_identifier", "type_identifier"},
        "leaf_roles": {"property_identifier": "property", "type_identifier": "type",
                       "shorthand_property_identifier_pattern": "assign"},
        "attribute_types": {"member_expression"}, "attribute_field": "property",
        "call_types": {"call_expression", "new_expression"}, "callee_fields": ("function", "constructor"),
        "def_types": {"function_declaration", "generator_function_declaration", "function_expression",
                      "function", "method_definition"},
        "class_types": {"class_declaration", "abstract_class_declaration", "class", "interface_declaration",
                        "enum_declaration"},
        "import_types": {"import_statement"}, "import_style": "js",
        "splat_types": {"spread_element"},
        "binding_rules": [
            ({"function_declaration", "generator_function_declaration", "class_declaration",
              "abstract_class_declaration", "function_expression", "function", "class"}, "name", "def_name"),
            ({"formal_parameters", "rest_pattern"}, None, "param"),
            ({"required_parameter", "optional_parameter"}, "pattern", "param"),
            ({"assignment_pattern"}, "left", "param"),
            ({"arrow_function"}, "parameter", "param"),
            ({"catch_clause"}, "parameter", "param"),
            ({"variable_declarator"}, "name", "assign"),
            ({"array_pattern", "object_pattern"}, None, "assign"),
            ({"assignment_expression", "augmented_assignment_expression"}, "left", "assign"),
            ({"for_in_statement"}, "left", "assign"),
        ],
        "builtins": TS_BUILTINS},
    "go": {**_COMMON,
        "package": "tree-sitter-go", "grammar": ("tree_sitter_go", "language"),
        "identifier_types": {"identifier", "field_identifier", "type_identifier", "package_identifier"},
        "leaf_roles": {"field_identifier": "property", "type_identifier": "type", "package_identifier": "type"},
        "attribute_types": {"selector_expression"}, "attribute_field": "field",      # pkg.Name / obj.Field
        "call_types": {"call_expression"}, "callee_fields": ("function",),
        "def_types": {"function_declaration", "method_declaration"},
        "class_types": {"type_spec"},                                                  # type Foo struct / interface / ...
        "import_types": {"import_spec"}, "import_style": "go",
        "splat_types": {"variadic_argument"},
        "wrapper_types": {"expression_list"},                                          # a, b := ...
        "binding_rules": [
            ({"function_declaration"}, "name", "def_name"),
            ({"parameter_declaration", "variadic_parameter_declaration"}, None, "param"),
            ({"var_spec", "const_spec"}, None, "assign"),
            ({"short_var_declaration", "range_clause", "assignment_statement"}, "left", "assign"),
        ],
        "builtins": GO_BUILTINS},
    "rust": {**_COMMON,
        "package": "tree-sitter-rust", "grammar": ("tree_sitter_rust", "language"),
        "identifier_types": {"identifier", "field_identifier", "type_identifier", "shorthand_field_identifier"},
        "leaf_roles": {"field_identifier": "property", "type_identifier": "type",
                       "shorthand_field_identifier": "other"},
        "attribute_types": {"field_expression"}, "attribute_field": "field",           # value.field
        "scoped_types": {"scoped_identifier"},                                         # Type::name
        "call_types": {"call_expression", "macro_invocation"}, "callee_fields": ("function", "macro"),
        "unchecked_call_types": {"macro_invocation"},                                  # macro arguments are not checked
        "def_types": {"function_item"}, "class_types": {"struct_item", "enum_item", "trait_item"},
        "import_types": {"use_declaration"}, "import_style": "rust",
        "wrapper_types": {"tuple_pattern", "tuple_struct_pattern", "slice_pattern", "reference_pattern",
                          "mut_pattern"},
        "binding_rules": [
            ({"function_item"}, "name", "def_name"),
            ({"parameter"}, "pattern", "param"),
            ({"closure_parameters"}, None, "param"),
            ({"let_declaration", "let_condition", "for_expression"}, "pattern", "assign"),
        ],
        "builtins": RUST_BUILTINS},
    "java": {**_COMMON,
        "package": "tree-sitter-java", "grammar": ("tree_sitter_java", "language"),
        "identifier_types": {"identifier", "type_identifier"},
        "leaf_roles": {"type_identifier": "type"},
        "attribute_types": {"field_access"}, "attribute_field": "field",
        "call_types": {"method_invocation", "object_creation_expression"}, "callee_fields": ("name", "type"),
        "method_object_field": "object",                                               # obj.method(...) vs method(...)
        "def_types": {"method_declaration", "constructor_declaration"},
        "class_types": {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"},
        "import_types": {"import_declaration"}, "import_style": "java",
        "binding_rules": [
            ({"method_declaration", "constructor_declaration", "class_declaration", "interface_declaration",
              "enum_declaration", "record_declaration"}, "name", "def_name"),
            ({"formal_parameter", "catch_formal_parameter"}, "name", "param"),
            ({"inferred_parameters"}, None, "param"),
            ({"lambda_expression"}, "parameters", "param"),
            ({"variable_declarator", "enhanced_for_statement"}, "name", "assign"),
            ({"method_invocation"}, "name", "call_name"),
        ],
        "builtins": JAVA_BUILTINS},
    "csharp": {**_COMMON,
        "package": "tree-sitter-c-sharp", "grammar": ("tree_sitter_c_sharp", "language"),
        "identifier_types": {"identifier"},
        "attribute_types": {"member_access_expression"}, "attribute_field": "name",
        "call_types": {"invocation_expression", "object_creation_expression"}, "callee_fields": ("function", "type"),
        "def_types": {"method_declaration", "constructor_declaration", "local_function_statement"},
        "class_types": {"class_declaration", "struct_declaration", "interface_declaration", "record_declaration",
                        "enum_declaration"},
        "import_types": {"using_directive"}, "import_style": "csharp",
        "binding_rules": [
            ({"method_declaration", "constructor_declaration", "local_function_statement", "class_declaration",
              "struct_declaration", "interface_declaration", "record_declaration", "enum_declaration"},
             "name", "def_name"),
            ({"parameter"}, "name", "param"),
            ({"variable_declarator"}, "name", "assign"),
            ({"variable_declarator"}, "@first", "assign"),                             # older grammars: no `name` field
            ({"foreach_statement"}, "left", "assign"),
            ({"catch_declaration"}, "name", "param"),
        ],
        "builtins": CSHARP_BUILTINS,
        "unavailable": _KWARG_FEATURES | _UNRESOLVED_FEATURES},
    "cpp": {**_COMMON,
        "package": "tree-sitter-cpp", "grammar": ("tree_sitter_cpp", "language"),
        "identifier_types": {"identifier", "field_identifier", "type_identifier", "namespace_identifier"},
        "leaf_roles": {"field_identifier": "property", "type_identifier": "type", "namespace_identifier": "type"},
        "attribute_types": {"field_expression"}, "attribute_field": "field",
        "scoped_types": {"qualified_identifier"},                                       # std::sort
        "call_types": {"call_expression", "new_expression"}, "callee_fields": ("function", "type"),
        "def_types": {"function_definition"}, "def_name_style": "declarator",
        "class_types": {"class_specifier", "struct_specifier", "enum_specifier", "union_specifier"},
        "import_types": {"preproc_include"}, "import_style": "cpp",
        "splat_types": {"parameter_pack_expansion"},
        "wrapper_types": {"pointer_declarator", "reference_declarator", "array_declarator",
                          "parenthesized_declarator"},
        "binding_rules": [
            ({"parameter_declaration", "optional_parameter_declaration", "variadic_parameter_declaration"},
             "declarator", "param"),
            ({"init_declarator", "declaration", "for_range_loop", "field_declaration"}, "declarator", "assign"),
            ({"function_declarator"}, "declarator", "def_name"),
        ],
        "builtins": CPP_BUILTINS,
        "unavailable": _KWARG_FEATURES | _UNRESOLVED_FEATURES | {"log_import_names", "log_new_module_imports"}},
}
# Languages that use the JavaScript-style parameter / import / require() rules below. Only TypeScript is in
# Delulu. Adding a language later = one entry in LANGUAGE_SPECS + a `lang_<name>` column in PARSE_FEATURES
# (e.g. JavaScript could reuse the TypeScript entry with the tree-sitter-javascript grammar and be added here).
JS_LIKE = ("typescript",)

# The seven languages of the Delulu dataset (checked against the data in run_ablations.verify_data).
# Every per-language table and statistic uses exactly this list and this order.
DELULU_LANGUAGES = ["python", "typescript", "go", "rust", "java", "csharp", "cpp"]
assert set(DELULU_LANGUAGES) == set(LANGUAGE_SPECS), "every dataset language needs exactly one specification"
assert all(f"lang_{language}" in PARSE_FEATURES for language in DELULU_LANGUAGES)

_PARSERS = {}          # language -> Tree-sitter Parser (or None)
_PARSER_ERRORS = {}    # language -> why it could not be built
_FIRST_EXTRACTION_ERROR = {}  # language -> first unexpected exception (for the warning message)


def get_parser(language):
    """Build (once) the Tree-sitter parser of a language. None if unsupported or not installed."""
    if language in _PARSERS:
        return _PARSERS[language]
    parser, spec = None, LANGUAGE_SPECS.get(language)
    if spec is not None:
        try:
            import importlib
            from tree_sitter import Language, Parser
            module_name, function_name = spec["grammar"]
            grammar = getattr(importlib.import_module(module_name), function_name)()
            try:
                ts_language = Language(grammar)             # tree-sitter >= 0.23
            except TypeError:
                ts_language = Language(grammar, language)   # tree-sitter 0.22
            try:
                parser = Parser(ts_language)                # tree-sitter >= 0.23
            except TypeError:
                parser = Parser()
                parser.set_language(ts_language)
        except Exception as error:  # missing package, ABI mismatch, ...
            _PARSER_ERRORS[language] = f"{type(error).__name__}: {error}"
            print(f"[ast_features] WARNING: no parser for '{language}' ({_PARSER_ERRORS[language]}). "
                  f"Install: pip install {spec['package']}")
            parser = None
    _PARSERS[language] = parser
    return parser


def parser_versions():
    """{language: 'package==version'} of the grammars (stored in the cache info; a change invalidates the cache)."""
    from importlib import metadata
    versions = {}
    for language, spec in LANGUAGE_SPECS.items():
        try:
            versions[language] = f"{spec['package']}=={metadata.version(spec['package'])}"
        except Exception:
            versions[language] = f"{spec['package']}==not installed"
    try:
        versions["tree-sitter"] = f"tree-sitter=={metadata.version('tree-sitter')}"
    except Exception:
        versions["tree-sitter"] = "tree-sitter==not installed"
    return versions


# ---------------------------------------------------------------------------
# Small tree helpers
# ---------------------------------------------------------------------------
def _same(a, b):
    """Two nodes are the same node if they cover the same bytes."""
    return a.start_byte == b.start_byte and a.end_byte == b.end_byte


def _is_missing(node):
    flag = getattr(node, "is_missing", False)
    return flag() if callable(flag) else bool(flag)


def _children_by_field(node, field):
    """All children stored under a field (Go `a, b int` has two `name` children)."""
    try:
        return list(node.children_by_field_name(field))
    except AttributeError:
        child = node.child_by_field_name(field)
        return [child] if child is not None else []


def _function_declarator(def_node):
    """C++: function_definition -> (pointer/reference declarators) -> function_declarator."""
    declarator = def_node.child_by_field_name("declarator")
    while declarator is not None and declarator.type != "function_declarator":
        declarator = declarator.child_by_field_name("declarator")
    return declarator


def _def_name_node(node, spec):
    """The node holding the name of a function/class definition (None if anonymous)."""
    if node.type in spec["def_types"] and spec["def_name_style"] == "declarator":
        declarator = _function_declarator(node)
        name = declarator.child_by_field_name("declarator") if declarator is not None else None
        if name is not None and name.type in spec["scoped_types"]:      # Foo::bar -> bar
            inner = name.child_by_field_name("name")
            name = inner if inner is not None else name
        return name
    return node.child_by_field_name("name")


def _identifier_role(node, parent, grand, spec, in_import):
    """
    What is this identifier doing?
      import   : part of an import statement                    (binds a name)
      attr     : the `name` in `obj.name` / `Type::name`
      kwarg    : the `name` in `f(name=value)`
      def_name / param / assign : it DECLARES the name
      ref      : anything else = it REFERS to a name
    """
    if in_import:
        return "import"
    if parent is None:
        return "ref"
    ptype = parent.type
    if ptype in spec["attribute_types"]:
        name_node = parent.child_by_field_name(spec["attribute_field"])
        return "attr" if name_node is not None and _same(name_node, node) else "ref"
    if ptype in spec["scoped_types"]:
        name_node = parent.child_by_field_name("name")
        if name_node is not None and _same(name_node, node):
            return "attr"
    if ptype == "keyword_argument":
        name_node = parent.child_by_field_name("name")
        return "kwarg" if name_node is not None and _same(name_node, node) else "ref"
    rule_node, rule_parent = node, parent
    if ptype in spec["wrapper_types"] and grand is not None:     # identifier inside a list/pattern/declarator
        rule_node, rule_parent = parent, grand
    for parent_types, field, role in spec["binding_rules"]:
        if rule_parent.type not in parent_types:
            continue
        if field is None:
            matched = rule_node is node                          # only direct children
        elif field == "@first":
            named = rule_parent.named_children
            matched = bool(named) and _same(named[0], rule_node)
        else:
            field_node = rule_parent.child_by_field_name(field)
            matched = field_node is not None and _same(field_node, rule_node)
        if matched:
            if role == "call_name":     # Java: obj.method() -> attribute name, method() -> a reference
                return "attr" if rule_parent.child_by_field_name("object") is not None else "ref"
            return role
    return "ref"


def _declarator_name(node, text):
    """C++: unwrap pointer/reference declarators down to the identifier of a parameter."""
    while node is not None and node.type in ("pointer_declarator", "reference_declarator", "array_declarator",
                                              "parenthesized_declarator"):
        node = node.child_by_field_name("declarator")
    return text(node) if node is not None and node.type == "identifier" else ""


def _param_info(child, language, text):
    """[(kind, name), ...] of one parameter node. kind: required / optional / var_pos / var_kw ([] = ignore)."""
    t = child.type
    if language == "python":
        if t == "identifier":
            return [("required", text(child))]
        if t == "typed_parameter":
            first = child.named_children[0] if child.named_children else None
            if first is not None and first.type == "list_splat_pattern":
                return [("var_pos", "")]
            if first is not None and first.type == "dictionary_splat_pattern":
                return [("var_kw", "")]
            return [("required", text(first) if first is not None else "")]
        if t in ("default_parameter", "typed_default_parameter"):
            name_node = child.child_by_field_name("name")
            return [("optional", text(name_node) if name_node is not None else "")]
        if t == "list_splat_pattern":
            return [("var_pos", "")]
        if t == "dictionary_splat_pattern":
            return [("var_kw", "")]
        return []                                    # "*", "/" separators, comments
    if language in JS_LIKE:
        if t == "identifier":
            return [("required", text(child))]
        if t in ("required_parameter", "optional_parameter"):
            pattern = child.child_by_field_name("pattern")
            if pattern is not None and pattern.type == "rest_pattern":
                return [("var_pos", "")]
            name = text(pattern) if pattern is not None and pattern.type == "identifier" else ""
            optional = t == "optional_parameter" or child.child_by_field_name("value") is not None
            return [("optional" if optional else "required", name)]
        if t == "assignment_pattern":
            left = child.child_by_field_name("left")
            return [("optional", text(left) if left is not None else "")]
        if t == "rest_pattern":
            return [("var_pos", "")]
        if t in ("object_pattern", "array_pattern"):
            return [("required", "")]
        return []
    if language == "go":
        if t == "parameter_declaration":            # `a, b int` declares two parameters
            names = _children_by_field(child, "name")
            return [("required", text(n)) for n in names] or [("required", "")]
        if t == "variadic_parameter_declaration":
            return [("var_pos", "")]
        return []
    if language == "rust":
        if t == "parameter":
            pattern = child.child_by_field_name("pattern")
            return [("required", text(pattern) if pattern is not None and pattern.type == "identifier" else "")]
        if t == "variadic_parameter":
            return [("var_pos", "")]
        return []                                    # self_parameter: not passed by the caller
    if language == "java":
        if t == "formal_parameter":
            name_node = child.child_by_field_name("name")
            return [("required", text(name_node) if name_node is not None else "")]
        if t == "spread_parameter":
            return [("var_pos", "")]
        return []
    if language == "csharp":
        if t == "parameter":
            name_node = child.child_by_field_name("name")
            name = text(name_node) if name_node is not None else ""
            if text(child).lstrip().startswith("params "):
                return [("var_pos", name)]
            has_default = (child.child_by_field_name("default") is not None
                           or any(c.type == "equals_value_clause" for c in child.children))
            return [("optional" if has_default else "required", name)]
        return []
    if language == "cpp":
        if t == "parameter_declaration":
            declarator = child.child_by_field_name("declarator")
            if declarator is None and text(child).strip() == "void":     # f(void)
                return []
            return [("required", _declarator_name(declarator, text))]
        if t == "optional_parameter_declaration":
            return [("optional", _declarator_name(child.child_by_field_name("declarator"), text))]
        if t == "variadic_parameter_declaration":
            return [("var_pos", "")]
        return []
    return []


def _signature(def_node, spec, language, text):
    """Parameter names and the allowed number of arguments of a function definition."""
    if spec["def_name_style"] == "declarator":
        declarator = _function_declarator(def_node)
        params = declarator.child_by_field_name("parameters") if declarator is not None else None
    else:
        params = def_node.child_by_field_name("parameters")
    signature = {"names": [], "min": 0, "max": 0, "var_kw": False}
    if params is None:
        return signature
    required = optional = 0
    var_pos = var_kw = False
    first = True
    for child in params.named_children:
        for kind, name in _param_info(child, language, text):
            if language == "python" and first and kind == "required" and name in ("self", "cls"):
                first = False
                continue                      # the implicit receiver is not passed by the caller
            first = False
            if name:
                signature["names"].append(name)
            if kind == "required":
                required += 1
            elif kind == "optional":
                optional += 1
            elif kind == "var_pos":
                var_pos = True
            elif kind == "var_kw":
                var_kw = True
    signature.update(min=required, max=None if var_pos else required + optional, var_kw=var_kw)
    return signature


def _import_info(node, spec, text):
    """(module names mentioned by one import node, names bound by the path itself (Go only))."""
    style, modules, bound = spec["import_style"], [], set()
    if style == "python":
        if node.type == "import_statement":
            for child in node.named_children:
                if child.type == "dotted_name":
                    modules.append(text(child))
                elif child.type == "aliased_import":
                    name_node = child.child_by_field_name("name")
                    if name_node is not None:
                        modules.append(text(name_node))
        else:  # import_from_statement
            module_node = node.child_by_field_name("module_name")
            if module_node is not None:
                modules.append(text(module_node))
    elif style == "js":
        source = node.child_by_field_name("source")
        if source is not None:
            modules.append(text(source).strip("'\"` "))
    elif style == "go":                           # import alias "net/http"  -> binds `alias` (or `http`)
        path = node.child_by_field_name("path")
        if path is not None:
            module = text(path).strip("\"` ")
            modules.append(module)
            alias = node.child_by_field_name("name")
            bound.add(text(alias) if alias is not None else module.split("/")[-1])
    elif style == "rust":                         # use std::collections::HashMap;
        argument = node.child_by_field_name("argument")
        if argument is not None:
            modules.append(text(argument))
    elif style == "java":                         # import java.util.List;
        for child in node.named_children:
            if child.type in ("scoped_identifier", "identifier"):
                modules.append(text(child))
                break
    elif style == "csharp":                       # using System.Collections.Generic;
        names = [c for c in node.named_children if c.type in ("qualified_name", "identifier")]
        if names:
            modules.append(text(names[-1]))
    elif style == "cpp":                          # #include <vector>  /  #include "local.h"
        path = node.child_by_field_name("path")
        if path is not None:
            raw = text(path)
            modules.append(raw.strip("<>") if path.type == "system_lib_string" else "./" + raw.strip("\" "))
    return modules, bound


def _module_root(module, language):
    """'os.path' -> 'os';  '@scope/pkg/sub' -> '@scope/pkg';  './x', 'crate::a', '"local.h"' -> '.' (relative)."""
    if module.startswith("."):
        return "."
    if language in ("python", "java", "csharp"):
        return module.split(".")[0]
    if language == "rust":
        root = module.split("::")[0]
        return "." if root in ("crate", "self", "super") else root
    if language in ("go", "cpp"):
        return module.split("/")[0]
    if module.startswith("node:"):
        module = module[5:]
    parts = module.split("/")
    return "/".join(parts[:2]) if module.startswith("@") else parts[0]


def _is_builtin_module(root, language):
    """Is this module part of the language's standard library? (heuristic per language)"""
    if language == "python":
        return root in getattr(sys, "stdlib_module_names", frozenset())
    if language in JS_LIKE:
        return root in NODE_BUILTIN_MODULES
    if language == "go":
        return "." not in root                    # standard packages have no dot ("fmt", "net/http")
    if language == "rust":
        return root in ("std", "core", "alloc")
    if language == "java":
        return root in ("java", "javax", "jdk")
    if language == "csharp":
        return root in ("System", "Microsoft")
    return True                                   # C++: angle-bracket includes are treated as standard


def _callee_info(callee, spec, text):
    """('bare' | 'method' | 'other', name, anchor node). The anchor is the token that names the callee."""
    if callee.type == "identifier":
        return "bare", text(callee), callee
    if callee.type in spec["attribute_types"]:
        name_node = callee.child_by_field_name(spec["attribute_field"])
        if name_node is not None:
            return "method", text(name_node), name_node
    if callee.type in spec["scoped_types"]:
        name_node = callee.child_by_field_name("name")
        if name_node is not None:
            return "other", text(name_node), name_node
    return "other", "", callee


def _argument_info(args, spec, text):
    """(number of arguments, keyword-argument names, has *args/**kwargs/spread)."""
    if args is None:
        return 0, [], False
    if args.type not in ("argument_list", "arguments"):
        return 1, [], False               # Python: a lone generator expression f(x for x in y)
    count, keywords, splat = 0, [], False
    for child in args.named_children:
        if child.type == "comment":
            continue
        count += 1
        if child.type in spec["splat_types"]:
            splat = True
        if child.type == "keyword_argument":
            name_node = child.child_by_field_name("name")
            if name_node is not None:
                keywords.append(text(name_node))
    return count, keywords, splat


# ---------------------------------------------------------------------------
# One example -> feature dictionary
# ---------------------------------------------------------------------------
def _analyse(parser, language, prompt, completion, suffix):
    spec = LANGUAGE_SPECS[language]
    prompt, suffix = prompt[-MAX_PROMPT_CHARS:], suffix[:MAX_SUFFIX_CHARS]
    # The completion occupies the byte range [c_start, c_end) of the rebuilt file.
    c_start = len(prompt.encode("utf-8"))
    c_end = c_start + len(completion.encode("utf-8"))
    source = (prompt + completion + suffix).encode("utf-8")
    tree = parser.parse(source)

    def text(node):
        return source[node.start_byte:node.end_byte].decode("utf-8", "ignore")

    def touches_completion(node):
        return node.start_byte < c_end and node.end_byte > c_start

    # --- what the surrounding code (everything outside the completion) contains ---
    ctx_declared, ctx_idents, ctx_modules, signatures = set(), set(), [], {}
    # --- what the completion contains ---
    local_declared, import_names = set(), set()
    assign_names, param_names = [], []
    refs, attrs, kwarg_names, calls, comp_modules = [], [], [], [], []
    n_errors, comp_error, n_nodes, n_function_defs, n_class_defs = 0, False, 0, 0, 0
    depth_min, depth_max = 10 ** 9, -1

    stack = [(tree.root_node, None, None, 0, False)]   # (node, parent, grandparent, depth, inside an import)
    while stack:
        node, parent, grand, depth, in_import = stack.pop()
        t = node.type
        touches = touches_completion(node)

        if t == "ERROR" or _is_missing(node):
            n_errors += 1
            comp_error = comp_error or touches
        if node.start_byte >= c_start and node.end_byte <= c_end:
            n_nodes += 1
            depth_min, depth_max = min(depth_min, depth), max(depth_max, depth)

        # ---- identifiers ----
        if t in spec["identifier_types"]:
            name = text(node)
            role = spec["leaf_roles"].get(t)
            if role == "property":                       # field / member name: attribute access or just a key
                is_attr = False
                if parent is not None and parent.type in spec["attribute_types"]:
                    name_node = parent.child_by_field_name(spec["attribute_field"])
                    is_attr = name_node is not None and _same(name_node, node)
                role = "attr" if is_attr else "other"
            elif role is None:
                role = _identifier_role(node, parent, grand, spec, in_import)
            if not touches:
                ctx_idents.add(name)
                if role in ("def_name", "param", "assign", "import"):
                    ctx_declared.add(name)
            elif role == "ref":
                refs.append(name)
            elif role == "assign":
                local_declared.add(name)
                assign_names.append(name)
            elif role == "param":
                local_declared.add(name)
                param_names.append(name)
            elif role == "def_name":
                local_declared.add(name)
            elif role == "attr":
                attrs.append(name)
            elif role == "kwarg":
                kwarg_names.append(name)
            elif role == "import":
                import_names.add(name)

        # ---- function / class definitions ----
        is_function, is_class = t in spec["def_types"], t in spec["class_types"]
        if is_function or is_class:
            name_node = _def_name_node(node, spec)
            if name_node is not None:
                name = text(name_node)
                if touches_completion(name_node):
                    n_function_defs += is_function
                    n_class_defs += is_class
                    local_declared.add(name)
                else:
                    ctx_declared.add(name)
                    if is_function:
                        # two definitions with the same name -> ambiguous -> None (never checked)
                        signatures[name] = None if name in signatures else _signature(node, spec, language, text)

        # ---- imports ----
        if t in spec["import_types"]:
            modules, bound = _import_info(node, spec, text)
            (comp_modules if touches else ctx_modules).extend(modules)
            (import_names if touches else ctx_declared).update(bound)

        # ---- calls ----
        if t in spec["call_types"]:
            callee = None
            for field in spec["callee_fields"]:
                callee = node.child_by_field_name(field)
                if callee is not None:
                    break
            if callee is not None:
                kind, name, anchor = _callee_info(callee, spec, text)
                receiver_field = spec["method_object_field"]
                if kind == "bare" and receiver_field and node.child_by_field_name(receiver_field) is not None:
                    kind = "method"
                args = node.child_by_field_name("arguments")
                if language in JS_LIKE and kind == "bare" and name == "require" and args is not None:
                    strings = [c for c in args.named_children if c.type == "string"]
                    if strings:   # CommonJS require("module") behaves like an import
                        (comp_modules if touches_completion(anchor) else ctx_modules).append(
                            text(strings[0]).strip("'\"` "))
                if touches_completion(anchor):
                    n_args, keywords, splat = _argument_info(args, spec, text)
                    calls.append((kind, name, n_args, keywords, splat or t in spec["unchecked_call_types"]))

        for child in node.children:
            stack.append((child, node, parent, depth + 1, in_import or t in spec["import_types"]))

    # ------------------------------------------------------------------
    # Heuristic semantic checks: compare the completion with its context
    # ------------------------------------------------------------------
    known_builtins = spec["builtins"]
    ctx_roots = {_module_root(m, language) for m in ctx_modules}
    distinct_refs = set(refs)
    unresolved = {n for n in distinct_refs
                  if n not in ctx_declared and n not in local_declared and n not in known_builtins}
    unseen = {n for n in distinct_refs
              if n not in ctx_idents and n not in local_declared and n not in known_builtins}
    unresolved_calls = arg_mismatch = invalid_kwargs = 0
    for kind, name, n_args, keywords, splat in calls:
        if kind != "bare":
            continue
        if name not in ctx_declared and name not in local_declared and name not in known_builtins:
            unresolved_calls += 1
        signature = signatures.get(name)
        if signature is not None and not splat:
            if n_args < signature["min"] or (signature["max"] is not None and n_args > signature["max"]):
                arg_mismatch += 1
            if not signature["var_kw"]:
                invalid_kwargs += sum(1 for k in keywords if k not in signature["names"])
    new_modules = 0
    for module in comp_modules:
        root = _module_root(module, language)
        if root != "." and root not in ctx_roots and not _is_builtin_module(root, language):
            new_modules += 1

    log = math.log1p
    n_refs = max(len(distinct_refs), 1)
    values = {
        "parse_ok": float(n_errors == 0),
        "completion_parse_error": float(comp_error),
        "log_error_nodes": log(n_errors),
        "log_identifier_refs": log(len(refs)),
        "log_distinct_refs": log(len(distinct_refs)),
        "log_variable_decls": log(len(assign_names)),
        "log_parameter_decls": log(len(param_names)),
        "log_function_defs": log(n_function_defs),
        "log_class_defs": log(n_class_defs),
        "log_calls": log(len(calls)),
        "log_method_calls": log(sum(1 for c in calls if c[0] == "method")),
        "log_attribute_accesses": log(len(attrs)),
        "log_call_arguments": log(sum(c[2] for c in calls)),
        "log_keyword_args": log(len(kwarg_names)),
        "log_imports": log(len(comp_modules)),
        "log_import_names": log(len(import_names)),
        "log_ast_nodes": log(n_nodes),
        "log_tree_depth": log(max(depth_max - depth_min, 0) if n_nodes else 0),
        "log_unresolved_identifiers": log(len(unresolved)),
        "frac_unresolved_identifiers": len(unresolved) / n_refs,
        "log_unseen_identifiers": log(len(unseen)),
        "frac_unseen_identifiers": len(unseen) / n_refs,
        "log_unresolved_calls": log(unresolved_calls),
        "log_unseen_attribute_names": log(len({a for a in attrs if a not in ctx_idents})),
        "log_unseen_kwarg_names": log(len({k for k in kwarg_names if k not in ctx_idents})),
        "log_arg_count_mismatch": log(arg_mismatch),
        "log_invalid_kwargs": log(invalid_kwargs),
        "log_new_module_imports": log(new_modules),
    }
    for name in spec["unavailable"]:      # not extractable reliably in this language -> missing, not 0
        values[name] = float("nan")
    return values


def extract_features(language, prompt, completion, suffix):
    """
    Fixed-length raw vector (len(FEATURE_NAMES), NaN = missing) for ONE example.
    Returns (vector, status) with status one of
      ok | parse_errors | unsupported_language | parser_unavailable | extraction_error
    `parse_errors` still has valid features (the tree is partly broken). For the other three statuses the
    structural and heuristic features are all NaN (missing) while parser_available / parse_ok = 0.
    """
    language = str(language).lower()
    values = dict.fromkeys(FEATURE_NAMES, float("nan"))
    for name in PARSE_FEATURES:
        values[name] = 0.0
    if language not in LANGUAGE_SPECS:
        return _to_vector(values), "unsupported_language"
    values["lang_" + language] = 1.0
    parser = get_parser(language)
    if parser is None:
        return _to_vector(values), "parser_unavailable"
    values["parser_available"] = 1.0
    try:
        values.update(_analyse(parser, language, str(prompt), str(completion), str(suffix)))
    except Exception as error:  # one odd example must not stop the whole run
        _FIRST_EXTRACTION_ERROR.setdefault(language, f"{type(error).__name__}: {error}")
        for name in STRUCTURE_FEATURES + HEURISTIC_FEATURES:
            values[name] = float("nan")
        for name in ("parse_ok", "completion_parse_error", "log_error_nodes"):
            values[name] = 0.0
        return _to_vector(values), "extraction_error"
    return _to_vector(values), ("ok" if values["parse_ok"] else "parse_errors")


def _to_vector(values):
    return np.array([values[name] for name in FEATURE_NAMES], dtype=np.float32)


# ---------------------------------------------------------------------------
# Whole splits: compute once, cache (validated), report statistics
# ---------------------------------------------------------------------------
META_COLUMNS = ["pair_id", "completion_type", "language", "parser", "example_hash", "status"]
CACHE_INFO_FILE = "ast_cache_info.json"


def _source_hash():
    """Hash of this file: any change of the extractor invalidates the cache."""
    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:12]


def _example_hash(language, prompt, completion, suffix):
    """Identifies the exact text of an example, so a cached vector is never reused for a different one."""
    text = "\x00".join([str(language), str(prompt), str(completion), str(suffix)])
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def _cache_info():
    return {"extractor_version": AST_EXTRACTOR_VERSION, "source_hash": _source_hash(),
            "feature_names": FEATURE_NAMES, "masked_features": MASKED_FEATURES,
            "max_prompt_chars": MAX_PROMPT_CHARS, "max_suffix_chars": MAX_SUFFIX_CHARS,
            "parser_versions": parser_versions()}


def _say(message, log_file):
    print(message)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(message + "\n")


def get_ast_features(splits, cache_dir, force=False, log_file=None):
    """
    splits: dict split_name -> binary DataFrame (pair_id, completion_type, language, prompt, completion,
            suffix). Returns dict split_name -> DataFrame(META_COLUMNS + FEATURE_NAMES), one row per example,
    in the input order, raw values (NaN = missing). Cached in cache_dir/ast_features_<split>.csv.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    info_path, info = cache_dir / CACHE_INFO_FILE, _cache_info()
    cache_valid = False
    if not force and info_path.exists():
        try:
            saved = json.loads(info_path.read_text(encoding="utf-8"))
            cache_valid = saved == info
            if not cache_valid:
                changed = [k for k in info if saved.get(k) != info[k]]
                _say(f"[ast] cache is outdated (changed: {changed}) - recomputing all splits", log_file)
        except Exception:
            cache_valid = False

    tables, recomputed = {}, False
    for split, df in splits.items():
        path = cache_dir / f"ast_features_{split}.csv"
        hashes = [_example_hash(r.language, r.prompt, r.completion, r.suffix) for r in df.itertuples(index=False)]
        if cache_valid and path.exists():
            cached = pd.read_csv(path, dtype={"pair_id": str, "example_hash": str, "completion_type": str})
            if (list(cached.columns) == META_COLUMNS + FEATURE_NAMES and len(cached) == len(df)
                    and cached["pair_id"].tolist() == df["pair_id"].tolist()
                    and cached["completion_type"].tolist() == df["completion_type"].tolist()
                    and cached["example_hash"].tolist() == hashes):
                _say(f"  [ast] {split}: valid cache ({path.name})", log_file)
                tables[split] = cached
                continue
            _say(f"  [ast] {split}: cache does not match the current examples - recomputing", log_file)
        rows = []
        for i, (row, example_hash) in enumerate(zip(df.itertuples(index=False), hashes), start=1):
            vector, status = extract_features(row.language, row.prompt, row.completion, row.suffix)
            spec = LANGUAGE_SPECS.get(str(row.language).lower())
            rows.append([row.pair_id, row.completion_type, row.language, spec["grammar"][0] if spec else "none",
                         example_hash, status] + vector.tolist())
            if i % 500 == 0 or i == len(df):
                _say(f"  [ast] {split}: {i}/{len(df)} examples parsed", log_file)
        tables[split] = pd.DataFrame(rows, columns=META_COLUMNS + FEATURE_NAMES)
        tables[split].to_csv(path, index=False)
        recomputed = True
    if recomputed or not cache_valid:
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    stats = parse_statistics(tables)
    stats.to_csv(cache_dir / "ast_parse_stats.csv", index=False)
    _check_parsers_work(stats, log_file)
    return tables


def parse_statistics(tables):
    """Per split and language: status counts, success / failure rates and feature coverage (nothing is hidden)."""
    frames = [t.assign(split=split) for split, t in tables.items()]
    all_rows = pd.concat(frames)
    rows = []
    for (split, language), group in all_rows.groupby(["split", "language"]):
        counts = group["status"].value_counts()
        total = len(group)
        ok, errors = int(counts.get("ok", 0)), int(counts.get("parse_errors", 0))
        rows.append({
            "split": split, "language": language, "total": total, "ok": ok, "parse_errors": errors,
            "unsupported_language": int(counts.get("unsupported_language", 0)),
            "parser_unavailable": int(counts.get("parser_unavailable", 0)),
            "extraction_error": int(counts.get("extraction_error", 0)),
            "success_rate": ok / total,                        # parsed without any syntax error
            "parsed_rate": (ok + errors) / total,              # tree built and features extracted (also partly broken ones)
            "failure_rate": 1 - (ok + errors) / total,         # fallback vector used
            # share of examples where an ERROR/missing node touches the completion (incomplete / unsupported syntax)
            "pct_completion_parse_error": float(group["completion_parse_error"].mean()),
            # coverage: NaN (= not extracted) is NOT counted as a zero count, so these are shares of ALL examples
            "pct_with_identifier_refs": float((group["log_identifier_refs"] > 0).mean()),
            "pct_with_calls": float((group["log_calls"] > 0).mean()),
            "pct_structural_features_missing": float(group["log_ast_nodes"].isna().mean()),
        })
    return pd.DataFrame(rows)


def load_cached_table(cache_dir, split):
    """
    The cached raw-feature table of one split, or None if it does not exist or the cache is outdated
    (different extractor, schema or grammar versions). Used by the reports to look up the parse status of
    each test example by (pair_id, completion_type); never used to build model inputs.
    """
    cache_dir = Path(cache_dir)
    info_path, path = cache_dir / CACHE_INFO_FILE, cache_dir / f"ast_features_{split}.csv"
    if not info_path.exists() or not path.exists():
        return None
    try:
        if json.loads(info_path.read_text(encoding="utf-8")) != _cache_info():
            return None
    except Exception:
        return None
    return pd.read_csv(path, dtype={"pair_id": str, "example_hash": str, "completion_type": str})


def _check_parsers_work(stats, log_file=None):
    """Warn per language about problems; fail loudly only if NO grammar works at all."""
    supported = stats[stats["language"].isin(LANGUAGE_SPECS)]
    if supported.empty:
        _say("[ast] WARNING: none of the languages in this data has a Tree-sitter specification.", log_file)
        return
    total = int(supported["total"].sum())
    if int(supported["parser_unavailable"].sum()) == total:
        raise RuntimeError("No Tree-sitter grammar could be loaded. Install them with:\n  pip install -q tree-sitter "
                           + " ".join(spec["package"] for spec in LANGUAGE_SPECS.values())
                           + "\nDetails: " + str(_PARSER_ERRORS))
    if int(supported["extraction_error"].sum()) > 0.5 * total:
        raise RuntimeError(f"More than half of all examples crashed the extractor (systematic bug). "
                           f"First errors: {_FIRST_EXTRACTION_ERROR}")
    for language, group in supported.groupby("language"):
        n, unavailable, errors = int(group["total"].sum()), int(group["parser_unavailable"].sum()), int(group["extraction_error"].sum())
        if unavailable:
            _say(f"[ast] WARNING: the '{language}' grammar could not be loaded - {unavailable}/{n} examples use the "
                 f"fallback vector. Reason: {_PARSER_ERRORS.get(language)}", log_file)
        if errors:
            _say(f"[ast] WARNING: {errors}/{n} '{language}' examples hit an extraction error and use the fallback "
                 f"vector. First error: {_FIRST_EXTRACTION_ERROR.get(language)}", log_file)
        parsed = n - unavailable - errors
        weights = group["total"].to_numpy()
        coverage = float((group["pct_with_identifier_refs"].to_numpy() * weights).sum() / max(weights.sum(), 1))
        if parsed >= 20 and coverage < 0.5:
            _say(f"[ast] WARNING: only {coverage:.0%} of the '{language}' examples contain a recognised identifier "
                 f"reference - the node-type mapping of this language may not match the installed grammar version "
                 f"(LANGUAGE_SPECS['{language}']).", log_file)


def feature_matrix(table):
    """DataFrame from get_ast_features -> float32 matrix (n_examples, len(FEATURE_NAMES)), NaN = missing."""
    return table[FEATURE_NAMES].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------------------
# Standardisation (fit on TRAIN only) and the model input
# ---------------------------------------------------------------------------
def fit_scaler(train_matrix):
    """Mean/std of every feature over the TRAINING split, ignoring missing (NaN) values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # a column that is missing everywhere gives a harmless warning
        mean, std = np.nanmean(train_matrix, axis=0), np.nanstd(train_matrix, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    std = np.where(np.isnan(std) | (std < 1e-6), 1.0, std)        # constant column: leave unscaled
    return {"mean": mean.tolist(), "std": std.tolist(), "feature_names": FEATURE_NAMES,
            "fitted_on": "training split only (NaN ignored)"}


def apply_scaler(matrix, scaler, clip=5.0):
    """
    (x - mean) / std, clipped to +-clip. A missing value becomes 0 (= the training mean) and the model
    additionally receives the 0/1 indicators `missing_<feature>`: output shape (n, AST_DIM).
    """
    missing = np.isnan(matrix)
    scaled = (matrix - np.asarray(scaler["mean"], dtype=np.float32)) / np.asarray(scaler["std"], dtype=np.float32)
    scaled[missing] = 0.0
    scaled = np.clip(scaled, -clip, clip)
    indicators = missing[:, _MASK_COLUMNS].astype(np.float32)
    return np.concatenate([scaled, indicators], axis=1).astype(np.float32)


def save_scaler(scaler, path):
    Path(path).write_text(json.dumps(scaler, indent=2), encoding="utf-8")
