"""Research tooling package.

Keep package import side-effect free so callers can import the surviving
paper-trading modules without pulling in deleted research subpackages.
"""

__all__: list[str] = []
