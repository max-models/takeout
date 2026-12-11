"""``import takeout`` loads xarray only when a function needs it."""

import subprocess
import sys

import pytest

from takeout._lazy import lazy_module


def test_importing_takeout_does_not_load_xarray() -> None:
    code = (
        "import sys, takeout\n"
        "assert 'xarray.core' not in sys.modules and 'pandas' not in sys.modules\n"
        "takeout.FieldMap, takeout.read, takeout.beam_markers\n"
        "assert 'xarray.core' not in sys.modules\n"
        "import numpy as np\n"
        "data = takeout.beam_markers(np.zeros((3, 2)), np.ones((3, 2)), np.ones(2), "
        "mass=1.0)\n"
        "assert 'xarray.core' in sys.modules, 'loaded on first use'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_the_spoke_analysis_does_not_load_xarray() -> None:
    code = (
        "import sys\n"
        "import takeout.analysis.spokes as spokes\n"
        "assert 'xarray.core' not in sys.modules\n"
        "spokes.detect_spoke\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_lazy_module_loads_on_first_use() -> None:
    sys.modules.pop("colorsys", None)
    module = lazy_module("colorsys")
    assert module is sys.modules["colorsys"]
    assert module.rgb_to_hsv(1.0, 0.0, 0.0) == (0.0, 1.0, 1.0)
    assert lazy_module("colorsys") is module
    with pytest.raises(ModuleNotFoundError):
        lazy_module("no_such_module_anywhere")
