import numpy as np

from pyarea.navigation import hrit_navigation as hnav
from pyarea.navigation import proj4_navigation as pnav


def subpoint_longitude(navigation):
    """Longitude (degrees east) of the subpoint of the navigation of a geostationary image.

    GVAR navigations keep their reference point in ``subpoint``; the other navigations give it by ``getSubpoint()``.
    """
    subpoint = getattr(navigation, "subpoint", None)
    if subpoint is not None and np.isfinite(subpoint[1]):
        return subpoint[1]
    lon = navigation.getSubpoint()[1]
    if not np.isfinite(lon):
        raise ValueError(f"The navigation {navigation.navtype!r} has no subpoint longitude, give it as out_ssp")
    return lon


def image_footprint(navigation, shape, lon0, gt, samples=65):
    """Box of the output grid that the image covers: (top, bottom, left, right) in output lines and columns.

    The image is navigated at ``samples`` x ``samples`` points, edges included, and the points are placed on the
    output grid (geostationary, sub-satellite longitude ``lon0``, GDAL geotransform ``gt``). The box is padded by
    the distance between neighbouring points, so a chunk of the output that the image touches is never outside it.
    Returns None when no point of the image is on the earth.

    :param navigation: the navigation of the AreaFile (needs ``toLatLon2``)
    :param shape: (lines, elements) of the image data
    """
    anl, anc = shape
    lines = np.linspace(0, anl - 1, min(samples, anl))
    elems = np.linspace(0, anc - 1, min(samples, anc))
    lats, lons = navigation.toLatLon2(lines=lines[:, None], cols=elems[None, :])
    lats, lons = np.broadcast_arrays(lats, lons)
    valid = np.isfinite(lats) & np.isfinite(lons)
    if not valid.any():
        return None
    Y, X = pnav.ll2YX(lat=lats[valid], lon=lons[valid], ssp=lon0)
    xmin, xres, _, ymax, __, yres = gt
    out_l = (np.asarray(Y) - ymax) / yres
    out_c = (np.asarray(X) - xmin) / xres
    valid = np.isfinite(out_l) & np.isfinite(out_c)
    if not valid.any():
        return None
    out_l, out_c = out_l[valid], out_c[valid]
    pad = 3 + np.ceil(max(np.ptp(out_l), np.ptp(out_c)) / (max(len(lines), len(elems)) - 1 or 1))
    return out_l.min() - pad, out_l.max() + pad, out_c.min() - pad, out_c.max() + pad


def chunk_intersects(footprint, start_line, end_line, start_col, end_col):
    """True if the chunk [start_line, end_line) x [start_col, end_col) of the output grid overlaps the footprint."""
    if footprint is None:
        return False
    top, bottom, left, right = footprint
    return start_line <= bottom and end_line >= top and start_col <= right and end_col >= left


def reproject_area2geos(af=None, out_resolution=2000, out_ssp=None, use_proj_navigation=False, reproject_in_chunks=False, return_gdalinfo=False):
    """
    Reproject an McIDAS pyarea file featuring GVAR navigation to geostationary projection
    :param in_area_file: pyarea file obj from pyarea lib
    :param out_resolution: int, the resoution of the geostationary reprojected data (meters)
    :param out_ssp: number (usually float), the SSP of the output geostationary file, if not supplied it is taken and rounded from the Area file
    :param use_proj_navigation: bool, if true, proj4 based navigation will be used
    :param reproject_in_chunks: bool, if true a ckunk based approach will be employed to avoid memory issues
    :param return_gdalinfo, bool, if true then geotransform nad projection string are returned as a tuple
    :return: 2D numpy array representing the reprojected data

    Notes:
        The reprojection  is performed  by creating  index grids on Y and X axis in geostationary
        projection and then reprojecting these grids to lat/lon index grids. These can be done using proj4 or HRIT based navigation
        The geographical index grids are then transformed into GVAR index grids (Area file coordinates not Image coordinates)
        For a detailed account consult https://www.ssec.wisc.edu/mcidas/doc/learn_guide/2015/sat-1.html
        The pyarea file index grids are the used to fetch the pixels from input pyarea file and reproject
        using nearest neighbour to geostationary projection

    """
    try:



        navigation = af.navigation  # GVAR
        data = af.data.squeeze()
        # imshow(data)
        # show()
        anl, anc = data.shape  # dimensions of input pyarea file data
        # the dimensions of the dataset
        offset = hnav.compute_offset(out_resolution)
        scale_fact = hnav.compute_scale_factor(out_resolution)

        nl = nc = 2 * offset  # the output image has same size in each dimension
        # allocate output
        out_geos_data = np.zeros((nl, nc), dtype=data.dtype)


        # SS longitude
        lon0 = subpoint_longitude(navigation) if out_ssp is None else out_ssp
        lon0 = int(round(lon0))
        # compute GeoTranform
        half_width = offset * out_resolution
        geotr = -half_width, out_resolution, 0, half_width, 0, -out_resolution
        nsegs = 5 # split the full diska space into 5X5
        edges = np.linspace(0, nl, nsegs + 1).astype(int)  # whole pixels, the last segment takes the remainder
        footprint = image_footprint(navigation, (anl, anc), lon0, geotr) if reproject_in_chunks else None

        if use_proj_navigation:
            if not reproject_in_chunks:
                l, c = np.mgrid[0:nl, 0:nc]
                lats, lons = pnav.lc2ll(l=l, c=c, ssp=lon0, gt=geotr)

            else:
                for i in range(nsegs):
                    sl, el = edges[i], edges[i + 1]
                    for j in range(nsegs):
                        sc, ec = edges[j], edges[j + 1]
                        if chunk_intersects(footprint, sl, el, sc, ec):
                            l, c = np.mgrid[sl:el, sc:ec]
                            lats, lons = pnav.lc2ll(l=l, c=c, ssp=lon0, gt=geotr)
                            navigation = af.navigation  # GVAR
                            area_l, area_c = navigation.toLinEle2(lats=lats, lons=lons) # toLineEle2 is fatser than toLineEle
                            # mask the invalid indices
                            lmask = (area_l >= 0) & (area_l < anl)
                            cmask = (area_c >= 0) & (area_c < anc)
                            m = lmask & cmask
                            # reproject
                            marea_l = np.floor(area_l[m]).astype(np.int32)
                            marea_c = np.floor(area_c[m]).astype(np.int32)
                            out_geos_data[sl:el, sc:ec][m] = data[marea_l, marea_c]

                if return_gdalinfo:
                    proj4_str = '+proj=geos +a=6378169.0 +b=6356583.8 +h=35785831.0 +lon_0=%.2f +units=m' % lon0
                    gdal_info = geotr, proj4_str
                    return out_geos_data, gdal_info
                return out_geos_data

        else:  # HRIT based reprojection
            if not reproject_in_chunks:
                lats, lons = hnav.lc2ll(c=np.arange(1, nl + 1), l=np.arange(1, nc + 1), lon0=lon0, cfac=scale_fact,
                                        lfac=scale_fact, coff=offset, loff=offset)
            else:
                for i in range(nsegs):
                    sl, el = edges[i], edges[i + 1]
                    for j in range(nsegs):
                        sc, ec = edges[j], edges[j + 1]
                        if chunk_intersects(footprint, sl, el, sc, ec):
                            l, c = np.ogrid[sl + 1:el + 1, sc + 1:ec + 1]
                            lats, lons = hnav.lc2ll(c=c.squeeze(), l=l.squeeze(), lon0=lon0, cfac=scale_fact,
                                                    lfac=scale_fact, coff=offset, loff=offset)
                            navigation = af.navigation  # GVAR
                            area_l, area_c = navigation.toLinEle2(lats=lats, lons=lons)
                            # mask the invalid indices
                            lmask = (area_l >= 0) & (area_l < anl)
                            cmask = (area_c >= 0) & (area_c < anc)
                            m = lmask & cmask
                            # reproject
                            marea_l = np.floor(area_l[m]).astype(np.int32)
                            marea_c = np.floor(area_c[m]).astype(np.int32)
                            out_geos_data[sl:el, sc:ec][m] = data[marea_l, marea_c]

                if return_gdalinfo:
                    proj4_str = '+proj=geos +a=6378169.0 +b=6356583.8 +h=35785831.0 +lon_0=%.2f +units=m' % lon0
                    gdal_info = geotr, proj4_str
                    return out_geos_data, gdal_info
                return out_geos_data


        # continue as now we have the lats and lons and the code is the same
        area_l, area_c = navigation.toLinEle2(lats=lats, lons=lons)



        # mask the invalid indices
        lmask = (area_l >= 0) & (area_l < anl)
        cmask = (area_c >= 0) & (area_c < anc)

        m = lmask & cmask

        # reproject
        marea_l = np.floor(area_l[m]).astype(np.int32)
        marea_c = np.floor(area_c[m]).astype(np.int32)

        out_geos_data[m] = data[marea_l, marea_c]
        if return_gdalinfo:
            proj4_str = '+proj=geos +a=6378169.0 +b=6356583.8 +h=35785831.0 +lon_0=%.2f +units=m' % lon0
            gdal_info = geotr, proj4_str
            return out_geos_data, gdal_info
        return out_geos_data
    finally:
        af.close() # the close functin does nothing in case the pyarea file is not opened form a file, perhaps it should clear the memory. However python  does not guarantee that "del" operator does the job of dealocationg when invoked
