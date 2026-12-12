"""reproject_area2geos: the chunked reprojection gives the same grid as the one-piece reprojection."""
import numpy as np
import pytest

from pyarea.navigation.area_navigation import chunk_intersects, image_footprint, reproject_area2geos
from tests.test_gvar_nav import load, make_nav


class FakeImage:
    """What reproject_area2geos needs from a file: .navigation, .data and .close().

    A window of ``lines`` x ``elements`` file pixels of the recorded GOES-13 band 4 image, from file pixel
    (``first_line``, ``first_element``); by default the whole 2704 x 5208 image.
    """

    def __init__(self, rec, lines=None, elements=None, first_line=0, first_element=0):
        lines = lines or rec["image_lines"]
        elements = elements or rec["image_elements"]
        rec = dict(rec, line_ul=rec["line_ul"] + first_line * rec["line_res"],
                   element_ul=rec["element_ul"] + first_element * rec["element_res"])
        self.navigation = make_nav(rec)
        line, elem = np.mgrid[0:lines, 0:elements]
        self.data = ((line // 20 + elem // 20) % 250 + 1).astype(np.float32)[None]

    def close(self):  # reproject_area2geos closes what it is given
        pass


@pytest.mark.parametrize("use_proj_navigation", [True, False], ids=["proj4", "hrit"])
@pytest.mark.parametrize("window", [(None, None), (900, 1300), (300, 400), (60, 80)],
                         ids=["whole", "900x1300", "300x400", "60x80"])
def test_chunked_reprojection_matches_the_one_piece_reprojection(window, use_proj_navigation):
    """Also for windows far smaller than a chunk, which no corner of a chunk falls in."""
    image = FakeImage(load("goes13_gvar_nav.json"), *window, first_line=1200, first_element=2400)
    kwargs = {"out_resolution": 8000, "use_proj_navigation": use_proj_navigation}
    whole = reproject_area2geos(image, **kwargs)
    chunked = reproject_area2geos(image, reproject_in_chunks=True, **kwargs)
    assert (whole != 0).any()
    np.testing.assert_array_equal(chunked, whole)


def test_chunk_intersects_is_a_box_overlap():
    footprint = (100.0, 200.0, 300.0, 400.0)
    assert chunk_intersects(footprint, 150, 160, 350, 360)  # inside
    assert chunk_intersects(footprint, 0, 1000, 0, 1000)  # around
    assert chunk_intersects(footprint, 190, 250, 390, 450)  # a corner
    assert not chunk_intersects(footprint, 0, 99, 300, 400)
    assert not chunk_intersects(footprint, 100, 200, 401 + 10, 500)
    assert not chunk_intersects(None, 0, 10, 0, 10)


def test_footprint_of_an_image_off_the_earth_is_none():
    class Space:
        @staticmethod
        def toLatLon2(lines, cols):
            return np.full((len(lines), len(cols[0])), np.nan), np.full((len(lines), len(cols[0])), np.nan)

    assert image_footprint(Space(), (10, 10), 0.0, (0, 1, 0, 0, 0, -1)) is None
