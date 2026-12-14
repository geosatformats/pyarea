"""The subpoint of the geostationary navigations, and the grid reprojection for the ones that are not GVAR."""
import numpy as np
import pytest

from pyarea.navigation.area_navigation import reproject_area2geos, subpoint_longitude
from tests import test_abin_nav, test_geos_nav, test_msat_nav, test_msgt_nav


@pytest.mark.parametrize("make_nav, lon", [
    (test_abin_nav.make_nav, test_abin_nav.SUBPOINT),
    (test_geos_nav.make_nav, test_geos_nav.SUBPOINT),
    (test_msat_nav.make_nav, test_msat_nav.SUBLON_EAST),
    (test_msgt_nav.make_nav, test_msgt_nav.SUBLON_EAST)], ids=["ABIN", "GEOS", "MSAT", "MSGT"])
def test_the_subpoint_is_on_the_equator_at_the_longitude_of_the_block(make_nav, lon):
    for order in (">", "<"):
        nav = make_nav(order)
        assert nav.getSubpoint() == (0.0, pytest.approx(lon))
        assert subpoint_longitude(nav) == pytest.approx(lon)


def test_gvar_keeps_its_reference_point_in_subpoint():
    class Gvar:
        navtype = "GVAR"
        subpoint = [0.1, -75.2]

        def getSubpoint(self):
            return 0.0, -75.0

    assert subpoint_longitude(Gvar()) == -75.2


def test_a_navigation_without_a_subpoint_is_an_error():
    class NoSubpoint:
        navtype = "LALO"

        def getSubpoint(self):
            return np.nan, np.nan

    with pytest.raises(ValueError, match="out_ssp"):
        subpoint_longitude(NoSubpoint())


class FakeAbinImage:
    """What reproject_area2geos needs from a file:.navigation, .data and .close(). The window starts at the subpoint.
    """

    def __init__(self, lines=120, elements=120):
        self.navigation = test_abin_nav.make_nav(bres=1, loff=0.0, coff=0.0)
        self.data = np.full((1, lines, elements), 7.0, dtype=np.float32)

    def close(self):
        pass


def test_an_abin_image_can_be_reprojected_without_giving_the_subpoint():
    grid, (geotransform, proj4) = reproject_area2geos(FakeAbinImage(), out_resolution=8000, return_gdalinfo=True)
    assert "lon_0=-75" in proj4.replace(" ", "")
    assert (grid == 7.0).sum() > 100
