"""Gamma-only LDA workflows and Track C multiscale embedding drivers.

Native inputs use Hartree and Bohr.
ASE is optional: import ``baandi.ase`` only when using an ASE calculator.
"""
try:
    from ._baandi import Options, Result, Session

    _HAS_NATIVE = True
except ImportError:
    _HAS_NATIVE = False

from .qmmm import (
    DftCesDriver,
    LinkAtom,
    SubtractiveQMMM,
    build_core_subsystem,
    project_subtractive_forces,
    read_cube_grid,
    write_cube_grid,
)

__all__ = [
    "DftCesDriver",
    "LinkAtom",
    "SubtractiveQMMM",
    "build_core_subsystem",
    "project_subtractive_forces",
    "read_cube_grid",
    "write_cube_grid",
]
if _HAS_NATIVE:
    __all__ = ["Options", "Result", "Session", *__all__]
