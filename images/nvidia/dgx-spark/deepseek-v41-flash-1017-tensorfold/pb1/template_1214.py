"""Mark template controls and assistant grounding spans for the 1214 encoder."""
import hashlib
from pathlib import Path
import sys

BASE = "4669c39b5ca71ca4722c52c750883bacfc8f1e2542ef40bddccd8684158e28c8"


def derive(source):
    if hashlib.sha256(source).hexdigest() != BASE:
        raise ValueError("review the upstream direct-output template")
    lines = source.decode().splitlines(keepends=True)
    for i in range(23, 32):
        name, value = lines[i].split(" = ")
        lines[i] = name + " = c ~ " + value.replace(" -%}", " ~ c -%}")
    lines[23] = ('{%- set c = pb_control if pb_control is defined else "" -%}\n'
                 '{%- set g = pb_ground if pb_ground is defined else "" -%}\n' + lines[23])
    for line, expr in [(183, '(m.reasoning_content if m.reasoning_content else "")'),
                       (185, 'm.parts[0].t'), (193, ' k '),
                       (193, '(v if v is string else (v | tojson))'), (196, 'fn.arguments')]:
        if lines[line - 1].count(expr) != 1:
            raise ValueError(expr)
        lines[line - 1] = lines[line - 1].replace(expr, ' g ~ ' + expr.strip() + ' ~ g ')
    return ("{#- ds41f-1214 -#}\n" + "".join(lines)).encode()


if __name__ == "__main__":
    Path(sys.argv[2]).write_bytes(derive(Path(sys.argv[1]).read_bytes()))
