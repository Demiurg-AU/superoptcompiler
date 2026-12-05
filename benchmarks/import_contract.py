"""Restricted straight-line integer import, not a general LLVM parser.

Imported functions are standalone, default-ABI, defined-input bitvector
experiments. No function/return/parameter semantic attributes are erased.
"""
import re

def check_header(header, attributes, width):
    if header != f"i{width}":
        raise ValueError("UNSUPPORTED_FUNCTION_HEADER")
    if attributes.strip():
        raise ValueError("UNSUPPORTED_FUNCTION_ATTRIBUTES")

def strip_comments(text):
    # LLVM quoted strings may contain semicolons. Preserve those strings.
    return re.sub(r'"(?:\\.|[^"\\])*"|;[^\n]*',
                  lambda m: m.group() if m.group().startswith('"') else "", text)
