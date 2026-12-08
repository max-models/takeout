"""Beam markers: the layout, the placement of a beamline and netCDF files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from takeout import (
    BEAM_MARKERS_FORMAT,
    FieldMap,
    FormatError,
    Placement,
    beam_markers,
    check_beam_markers,
    kinetic_energy,
    read_beam_markers,
    validate_beam_markers,
    write_beam_markers,
)

DEUTERON = 3.3435837768e-27


def _markers(num: int = 7, **kwargs) -> xr.Dataset:
    rng = np.random.default_rng(3)
    position = rng.normal(0.0, 0.02, (3, num))
    velocity = np.vstack([np.full(num, 9.8e6), rng.normal(0.0, 5e4, (2, num))])
    state = np.array(["-", "0", "+"])[np.arange(num) % 3]
    return beam_markers(
        position,
        velocity,
        rng.uniform(1e15, 2e15, num),
        mass=DEUTERON,
        state=state,
        **kwargs,
    )


def test_the_builder_follows_the_layout() -> None:
    data = _markers(beamlet=np.arange(7) // 2, source="test")
    assert validate_beam_markers(data) == []
    assert data.attrs["Conventions"] == BEAM_MARKERS_FORMAT
    assert data.attrs["frame"] == "beamline" and data.attrs["source"] == "test"
    assert data["position"].dims == ("component", "marker")
    assert list(data["beamlet"].values) == [0, 0, 1, 1, 2, 2, 3]
    energy = 0.5 * DEUTERON * (data["velocity"].values ** 2).sum(axis=0)
    np.testing.assert_allclose(data["power"], data["weight"] * energy, rtol=1e-14)


def test_the_relativistic_energy_joins_the_classical_one_at_low_speed() -> None:
    slow = np.array([[3.0e3], [0.0], [4.0e3]])
    assert kinetic_energy(2.0, slow, relativistic=True) == pytest.approx(
        kinetic_energy(2.0, slow), rel=1e-9
    )
    fast = np.array([[0.6 * 299792458.0], [0.0], [0.0]])
    # gamma = 1.25: (gamma - 1) m c^2
    assert kinetic_energy(2.0, fast, relativistic=True)[0] == pytest.approx(
        0.25 * 2.0 * 299792458.0**2, rel=1e-12
    )
    data = _markers(relativistic=True)
    assert data.attrs["kinetics"] == "relativistic"
    assert validate_beam_markers(data) == []


def test_a_placement_is_a_rigid_motion_and_inverts() -> None:
    placement = Placement([5.0, -2.0, 0.3], [-3.0, 4.0, 0.0], axis_point=7.0)
    rotation = placement.rotation
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-15)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    # the beam axis goes to the direction, the vertical stays vertical
    np.testing.assert_allclose(rotation[:, 0], [-0.6, 0.8, 0.0])
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(
        placement.points_to_machine([[7.0], [0.0], [0.0]])[:, 0], [5.0, -2.0, 0.3]
    )
    points = np.random.default_rng(1).normal(size=(3, 9))
    np.testing.assert_allclose(
        placement.points_to_beamline(placement.points_to_machine(points)),
        points,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        placement.vectors_to_beamline(placement.vectors_to_machine(points)),
        points,
        atol=1e-14,
    )
    back = Placement.from_attrs(placement.attrs())
    np.testing.assert_allclose(back.rotation, rotation)
    assert back.axis_point == 7.0
    assert back == placement and back != Placement([0, 0, 0], [1, 0, 0])
    assert back != "a placement"


def test_a_placement_checks_its_vectors() -> None:
    with pytest.raises(ValueError, match="up must not be along"):
        Placement([0, 0, 0], [0, 0, 2.0])
    with pytest.raises(ValueError, match="must not vanish"):
        Placement([0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError, match="three components"):
        Placement([0, 0], [1, 0, 0])
    with pytest.raises(FormatError, match="placement_up"):
        Placement.from_attrs({"placement_origin": [0, 0, 0]})


def test_placed_markers_are_in_the_machine_frame_and_keep_their_power() -> None:
    placement = Placement([6.0, 1.0, 0.0], [-1.0, 0.2, 0.05], up=[0.1, 0.0, 1.0])
    local, placed = _markers(), _markers(placement=placement)
    assert placed.attrs["frame"] == "machine"
    assert validate_beam_markers(placed) == []
    np.testing.assert_allclose(placed["power"], local["power"], rtol=1e-12)
    back = Placement.from_attrs(placed.attrs)
    np.testing.assert_allclose(
        back.points_to_beamline(placed["position"].values),
        local["position"].values,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        back.vectors_to_beamline(placed["velocity"].values),
        local["velocity"].values,
        rtol=1e-12,
        atol=1e-6,
    )


def test_a_machine_field_is_sampled_along_the_beamline() -> None:
    placement = Placement([3.0, 0.0, 0.0], [0.0, 1.0, 0.0], axis_point=1.0)

    def vertical_field(points: np.ndarray) -> np.ndarray:
        # B_z falling with the machine's x, plus a field along the beam (machine y)
        return np.stack(
            [0.0 * points[:, 0], 0.2 + 0.0 * points[:, 0], 0.1 * points[:, 0]], axis=1
        )

    field = placement.field_in_beamline(vertical_field)
    points = np.array([[1.0, 0.0, 0.0], [2.0, 0.5, 0.0]])
    # beamline y is machine -x here: the second point sits at machine x = 2.5
    np.testing.assert_allclose(field(points), [[0.2, 0.0, 0.3], [0.2, 0.0, 0.25]])
    field_map = FieldMap.from_function(
        field,
        {"x": np.linspace(0.0, 2.0, 5), "y": np.linspace(-1.0, 1.0, 5)},
        source="test: machine field along the beamline",
    )
    np.testing.assert_allclose(
        field_map.magnetic_field(points), [[0.2, 0.0, 0.3], [0.2, 0.0, 0.25]]
    )


def test_markers_round_trip_through_netcdf(tmp_path: Path) -> None:
    placement = Placement([6.0, 1.0, 0.0], [-1.0, 0.2, 0.0])
    data = _markers(beamlet=np.arange(7), placement=placement, source="test")
    path = write_beam_markers(data, tmp_path / "port.nc")
    back = read_beam_markers(path)
    # netCDF3 as well: scipy's engine has no unicode strings
    nc3 = write_beam_markers(data, tmp_path / "port3.nc", engine="scipy")
    xr.testing.assert_identical(read_beam_markers(nc3, engine="scipy"), back)
    assert validate_beam_markers(back) == []
    for name in ("position", "velocity", "weight", "power", "beamlet"):
        np.testing.assert_array_equal(back[name], data[name])
    assert list(back["state"].values) == list(data["state"].values)
    assert back.attrs["states"] == ["-", "0", "+"]
    np.testing.assert_allclose(
        Placement.from_attrs(back.attrs).rotation, placement.rotation
    )
    # one state name comes back from netCDF as a string, not a list
    single = beam_markers(
        np.zeros((3, 2)), np.ones((3, 2)), 1.0, mass=1.0, states=["0"]
    )
    assert read_beam_markers(write_beam_markers(single, tmp_path / "single.nc")).attrs[
        "states"
    ] == ["0"]


def test_the_validator_names_every_problem(tmp_path: Path) -> None:
    good = _markers(beamlet=np.arange(7))
    with pytest.raises(FormatError, match="Conventions"):
        check_beam_markers(good.assign_attrs(Conventions="other"))
    wrong_mass = good.assign_attrs(mass=2.0 * 1.66053906660e-27)
    assert any(
        "power: not weight times" in p for p in validate_beam_markers(wrong_mass)
    )
    cases = {
        "frame": good.assign_attrs(frame="tokamak"),
        "kinetics": good.assign_attrs(kinetics="fast"),
        "attribute mass": good.assign_attrs(mass=-1.0),
        "states is missing": xr.Dataset(
            good.data_vars,
            good.coords,
            {k: v for k, v in good.attrs.items() if k != "states"},
        ),
        "need the placement": good.assign_attrs(frame="machine"),
        "carry no placement": good.assign_attrs(placement_axis_point=0.0),
        "component must be": good.assign_coords(component=["a", "b", "c"]),
        "weight: missing": good.drop_vars("weight"),
        "position: dims": good.assign(
            position=good["position"].transpose("marker", "component")
        ),
        "velocity: units": good.assign(
            velocity=good["velocity"].assign_attrs(units="km/s")
        ),
        "are not among the states": good.assign(state=("marker", np.full(7, "2+"))),
        "weight: negative": good.assign(weight=-good["weight"]),
        "power: not finite": good.assign(power=good["power"] * np.nan),
        "beamlet: dtype": good.assign(
            beamlet=good["beamlet"].astype(float).assign_attrs(units="1")
        ),
    }
    for message, data in cases.items():
        problems = validate_beam_markers(data)
        assert any(message in problem for problem in problems), (message, problems)
    with pytest.raises(FormatError, match="weight: negative"):
        write_beam_markers(cases["weight: negative"], tmp_path / "bad.nc")
