"""用白名单解释四则运算。绝不把模型提供的表达式当作 Python 代码执行。"""

import ast
import operator
import re
from decimal import Context, Decimal, DecimalException, localcontext

from . import ToolRejected

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(expression: str) -> str:
    """允许十进制数、括号、正负号和 + - * /。结果按 28 位有效数字计算。"""
    source = expression.strip()
    if not re.fullmatch(r"[0-9.()+*/ \-]{1,120}", source):
        raise ToolRejected("只允许四则运算，表达式最长 120 字符")

    def visit(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # 从原字符串取数，避免先转浮点再转 Decimal 引入舍入误差。
            literal = ast.get_source_segment(source, node)
            if literal is None:
                raise ToolRejected("找不到数值原文")
            value = Decimal(literal)
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            operand = visit(node.operand)
            value = -operand if isinstance(node.op, ast.USub) else operand
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            value = BINARY[type(node.op)](visit(node.left), visit(node.right))
        else:
            raise ToolRejected("不支持这种运算")
        if not value.is_finite() or value.copy_abs() > Decimal("1e30"):
            raise ToolRejected("数值过大")
        return value

    try:
        tree = ast.parse(source, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ToolRejected("表达式过于复杂")
        with localcontext(Context(prec=28)):
            result = visit(tree.body)
            return format(result.normalize(), "f") if result else "0"
    except (SyntaxError, DecimalException, ZeroDivisionError) as exc:
        raise ToolRejected("算式有误或除数为零") from exc
