# -*- coding: utf-8 -*-
# ==============================================================================
# File: scan_i18n.py
# Path: i18n\scan_i18n.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.4 (Python 3.12+ ast.Constant Safe Scanner)
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
import ast
import glob
import json
import os
from collections import OrderedDict


def extract_i18n_strings(node):
    i18n_strings = []
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "i18n"
    ):
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                i18n_strings.append(arg.value)

    for child_node in ast.iter_child_nodes(node):
        i18n_strings.extend(extract_i18n_strings(child_node))

    return i18n_strings


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    skip_parts = {"runtime", ".git", "venv", ".venv", "miniconda", "AI_Agent_Commands_And_Archive"}
    strings = []
    for filename in glob.iglob(os.path.join(repo_root, "**", "*.py"), recursive=True):
        rel = os.path.relpath(filename, repo_root)
        if any(part in skip_parts for part in rel.split(os.sep)):
            continue
        with open(filename, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
        if "I18nAuto" in code:
            tree = ast.parse(code)
            i18n_strings = extract_i18n_strings(tree)
            print(rel, len(i18n_strings))
            strings.extend(i18n_strings)
    code_keys = set(strings)

    print()
    print("Total unique:", len(code_keys))

    standard_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locale", "zh_CN.json")
    with open(standard_file, "r", encoding="utf-8") as f:
        standard_data = json.load(f, object_pairs_hook=OrderedDict)
    standard_keys = set(standard_data.keys())

    unused_keys = standard_keys - code_keys
    print("Unused keys:", len(unused_keys))
    for unused_key in sorted(unused_keys):
        print("\t", unused_key)

    missing_keys = code_keys - standard_keys
    print("Missing keys:", len(missing_keys))
    for missing_key in sorted(missing_keys):
        print("\t", missing_key)

    code_keys_dict = OrderedDict()
    for s in strings:
        code_keys_dict[s] = s

    with open(standard_file, "w", encoding="utf-8") as f:
        json.dump(code_keys_dict, f, ensure_ascii=False, indent=4, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
