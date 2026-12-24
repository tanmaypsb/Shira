"""Tree-sitter boundaries shared by Python approval and chunking."""

from collections.abc import Iterator

from tree_sitter import Language, Node, Parser
import tree_sitter_python


def parse_python(text: str) -> Node:
    tree = Parser(Language(tree_sitter_python.language())).parse(text.encode("utf-8"))
    if tree.root_node.has_error:
        raise ValueError("Cannot chunk malformed Python")
    return tree.root_node


def definitions(container: Node) -> Iterator[tuple[str, Node, Node]]:
    for node in container.named_children:
        definition = node.child_by_field_name("definition") if node.type == "decorated_definition" else node
        if definition and definition.type in {"function_definition", "class_definition"}:
            name = definition.child_by_field_name("name").text.decode("utf-8")
            yield name, node, definition


def line_bounds(node: Node) -> tuple[int, int]:
    return node.start_point.row + 1, node.end_point.row + bool(node.end_point.column)


def symbol_ranges(text: str, symbols: tuple[str, ...]) -> list[tuple[int, int, str]]:
    """Resolve qualified definitions, including decorators, without guessing duplicates."""
    selected = []

    def walk(container: Node, prefix: str):
        for name, node, definition in definitions(container):
            qualified = prefix + name
            if qualified in symbols:
                selected.append((*line_bounds(node), qualified))
            walk(definition.child_by_field_name("body"), qualified + ".")

    walk(parse_python(text), "")
    if len(selected) != len(symbols) or {name for _, _, name in selected} != set(symbols):
        raise ValueError("Missing or ambiguous approved symbol")
    if any(left[1] >= right[0] for left, right in zip(selected, selected[1:])):
        raise ValueError("Overlapping approved symbols")
    return selected
