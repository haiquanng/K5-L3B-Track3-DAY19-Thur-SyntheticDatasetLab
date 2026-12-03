"""Independent exhaustive search over pairs of rational numbers.

This module neither imports nor calls the verifier. It is never a generator
backend: reference expressions establish solvability only.
"""

from fractions import Fraction


def solve(numbers: tuple[int, ...], target: int) -> str | None:
    failed = set()

    def search(items):
        key = tuple(sorted(value for value, _ in items))
        if key in failed:
            return None
        if len(items) == 1:
            return items[0][1] if items[0][0] == target else None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, ea = items[i]
                b, eb = items[j]
                rest = [item for k, item in enumerate(items) if k not in (i, j)]
                candidates = [(a + b, f"({ea}+{eb})"), (a * b, f"({ea}*{eb})"),
                              (a - b, f"({ea}-{eb})"), (b - a, f"({eb}-{ea})")]
                if b:
                    candidates.append((a / b, f"({ea}/{eb})"))
                if a:
                    candidates.append((b / a, f"({eb}/{ea})"))
                for candidate in candidates:
                    result = search(rest + [candidate])
                    if result is not None:
                        return result
        failed.add(key)
        return None

    return search([(Fraction(n), str(n)) for n in numbers])
