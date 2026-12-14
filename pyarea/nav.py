__author__ = 'jano'
import collections
import datetime
import logging
import math
import struct

import numba
import numpy as np
from numpy import nan

from pyarea import utils

_njit = numba.njit

logger = logging.getLogger('nav')

class AreaNav():


    # The codes below are the four characters of the first nav word, as in VisAD's AREAnav (the short ones are padded)

    # Code value in AREA files used to designate DMSP navigation
    DMSP = 'DMRP'

    # Code value in AREA files used to designate GMSX (GMS) navigation
    GMSX = 'GMSX'

    # Code value in AREA files used to designate GOES (GOES D-H) navigation
    GOES = 'GOES'

    # Code value in AREA files used to designate GEOS navigation
    GEOS = 'GEOS'

    # Code value in AREA files used to designate GVAR (GOES I-M) navigation
    GVAR = 'GVAR'

    # Code value in AREA files used to designate MOLL (Mollweide) navigation
    MOLL = 'MOLL'

    # Code value in AREA files used to designate MSAT (Meteosat) navigation
    MSAT = 'MSAT'

    # Code value in AREA files used to designate MSGT  navigation
    MSGT = 'MSGT'

    # Code value in AREA files used to designate MSG navigation
    MSG  = 'MSG '

    # Code value in AREA files used to designate POES (TIROS) navigation
    POES =  'TIRO'

    # Code value in AREA files used to designate RADR (radar) navigation
    RADR = 'RADR'

    # Code value in AREA files used to designate RECT (rectilinear) navigation
    RECT =  'RECT'

    # Code value in AREA files used to designate PS (polar stereographic) navigation
    PS = 'PS  '

    # Code value in AREA files used to designate MERC (mercator) navigation
    MERC = 'MERC'

    # Code value in AREA files used to designate TANC (tangent cone) navigation
    TANC =  'TANC'

    # Code value in AREA files used to designate SIN (sinusoidal cone) navigation
    SIN =  'SIN '

    # Code value in AREA files used to designate LAMB (lambert conformal)navigation
    LAMB = 'LAMB'

    # Code value in AREA files used to designate Lat/Lon
    LALO = 'LALO'

    # Code value in AREA files used to designate KALP
    KALP = 'KALP'

    # Code value in AREA files used to designate ABIS
    ABIS = 'ABIS'

    #ABI GOES R
    ABIN = 'ABIN'

    # Code value for specifying Latitude/Longitude transformations
    LL = 123

    # Code value for specifying Cartesian (X/Y) transformations
    XY = 234

    # "Line" index in line/element array
    indexLine=1
    # "Element" index in line/element array
    indexEle=0
    # "Latitude" index in latitude/longitude array
    indexLat=0
    # "Longitude" index in latitude/longitude array
    indexLon=1

    isLineFlipped = False
    lineOffset = 0.0

    # the following are ancillary info set by the set/get
    # public methods Res, Mag, and Start
    resLine = 1.
    resElement = 1
    magLine = 1.
    magElement = 1.
    startLine = 0
    startElement = 0.
    startImageLine = 0.
    startImageElement = 0.
    ##COMMON attrs added by jano purposefully
    PI = math.pi
    DEG = 180. / PI
    RAD = PI / 180.  # degrees to radians conversion pi/180
    STTYPE = 0  # word position of satellite type

    # VisAD builds these with the static AREAnav.makeAreaNav, which switches on the first nav word.
    # Here AreaNav(navblock=..., byte_order=..., int_format=...) picks the subclass named <nav type>Nav in the same way.
    def __new__(cls, *args, **kwargs):
        if 'navblock' not in kwargs:
            raise RuntimeError('Can not create {} instance without a navigation block'.format( cls.__name__))
        if 'byte_order' not in kwargs:
            raise RuntimeError(f'Can not create {cls.__name__} instance without knowing byte_order. '
                               'Please supply "byte_order" argument.')
        if 'int_format' not in kwargs:
            raise RuntimeError(f'Can not create {cls.__name__} instance without knowing format. '
                               'Please supply "int_format" argument.')

        navblock= kwargs.get('navblock')


        byte_order= kwargs.get('byte_order')
        int_format= kwargs.get('int_format')
        navtype = struct.unpack(f'{byte_order}4s', struct.pack(f'{byte_order}{int_format}', navblock[0]))[0]
        navtype = navtype.decode(errors='replace')

        #evaluate dynamically, does have the advantage of being self updateable
        # a concrete subclass is built directly (its __init__ validates the block);
        # only AreaNav itself has to find the right subclass from the nav type
        nav_classes = cls.get_subclasses() if cls is AreaNav else [cls]



        # dynamically create the new class
        for klass in nav_classes:
            if cls is not AreaNav or klass.__name__ == navtype.strip() + 'Nav':
                inst = object.__new__(klass)
                inst.navtype = navtype
                inst.byte_order = byte_order
                inst.int_format = int_format
                return inst

        # VisAD's makeAreaNav throws a McIDASException here
        supported = sorted(klass.__name__[:-len('Nav')] for klass in nav_classes)
        raise NotImplementedError(f'Navigation for {navtype!r} data is not implemented. '
                                  f'Supported: {", ".join(supported)}')

    def toLatLon(self, linele=None):
        raise RuntimeError('Abstract method. Should be implemented by subclasses')

    def toLinEle(self, latlon=None):
        raise RuntimeError('Abstract method. Should be implemented by subclasses')

    def areaCoordtoImageCoord(self, linele=None, newvals=None):
        """AREAnav.areaCoordToImageCoord: ``[[elements], [lines]]`` of the AREA (file) to the image, NaN stays NaN."""
        n = len(linele[0])
        if newvals is None:
            newvals = [[nan] * n, [nan] * n]

        for i in range(n):
            line, elem = linele[self.indexLine][i], linele[self.indexEle][i]
            if line == line:
                if self.isLineFlipped:  # account for flipped coordinates
                    line = self.lineOffset - line
                newvals[self.indexLine][i] = (self.startImageLine
                                              + (self.resLine * (line - self.startLine)) / self.magLine)
            if elem == elem:
                newvals[self.indexEle][i] = (self.startImageElement
                                             + (self.resElement * (elem - self.startElement)) / self.magElement)
        return newvals

    def imageCoordToAreaCoord(self, linele=None, newvals=None):
        """AREAnav.imageCoordToAreaCoord: the inverse of :meth:`areaCoordtoImageCoord`."""
        n = len(linele[0])
        if newvals is None:
            newvals = [[nan] * n, [nan] * n]

        for i in range(n):
            line, elem = linele[self.indexLine][i], linele[self.indexEle][i]
            if line == line:
                area_line = self.startLine + (self.magLine * (line - self.startImageLine)) / self.resLine
                if self.isLineFlipped:  # account for flipped coordinates
                    area_line = self.lineOffset - area_line
                newvals[self.indexLine][i] = area_line
            if elem == elem:
                newvals[self.indexEle][i] = (self.startElement
                                             + (self.magElement * (elem - self.startImageElement)) / self.resElement)
        return newvals

    def canApproximateWithSpline(self):
        return True

    def setFlipLineCoordinates(self, line):
        """Treat the lines as counted from the bottom: ``line`` is the offset, as AREAnav.setFlipLineCoordinates."""
        self.isLineFlipped = True
        self.lineOffset = float(line)

    def isFlippedLineCoordinates(self):
        return self.isLineFlipped

    def getLineOffset(self):
        return float(self.lineOffset)

    def getSubpoint(self):
        """``(lat, lon)`` of the subpoint, NaN for navigations that have none, as AREAnav.getSubpoint."""
        return nan, nan

    def __str__(self):
        return self.navtype

    def setImageStart(self, start_line, start_elem):
        self.startImageLine = float(start_line)
        self.startImageElement = float(start_elem)

    def setStart(self, start_line, start_elem):
        self.startLine = start_line
        self.startElement = start_elem
    def setRes(self, resLine, resElement):
        self.resLine = resLine
        self.resElement = resElement
    def setMag(self, magLine, magElement):
        self.magLine = magLine
        self.magElement = magElement

    def _area_to_image(self, line, elem):
        """AREA (file) coordinates to GVAR image coordinates."""
        if self.isLineFlipped:
            line = self.lineOffset - line
        return (self.startImageLine + self.resLine * (line - self.startLine) / self.magLine,
                self.startImageElement + self.resElement * (elem - self.startElement) / self.magElement)

    def _image_to_area(self, line, elem):
        """GVAR image coordinates to AREA (file) coordinates."""
        line = self.startLine + self.magLine * (line - self.startImageLine) / self.resLine
        if self.isLineFlipped:
            line = self.lineOffset - line
        return line, self.startElement + self.magElement * (elem - self.startImageElement) / self.resElement

    @classmethod
    def get_subclasses(cls):

        subs = set(cls.__subclasses__())
        return subs.union(*(i.get_subclasses() for i in subs))



_GvarParams = collections.namedtuple(
    "_GvarParams",
    "instr ff doff elvmax elvln scnpx scnmax pma rma "
    "b00 b01 b02 b10 b11 b12 b20 b21 b22 xs0 xs1 xs2 aebe2c aebe3c aebe4c q3 east",
)


@_njit
def _gvar_to_latlon(rl, rp, p):
    """Image line/pixel (flat float arrays, GVAR image coordinates) to geodetic lat/lon in degrees.

    This is the GVAR "lpoint" computation of the Operations Ground Equipment interface document, ported from the
    McIDAS ``nvxgvar`` code. NaN in, or a line of sight that misses the Earth, gives NaN.
    """
    n = rl.size
    lat = np.full(n, np.nan)
    lon = np.full(n, np.nan)
    for i in range(n):
        line = rl[i]
        pixel = rp[i]
        if not (np.isfinite(line) and np.isfinite(pixel)):
            continue
        # the sounder routines take the sounder resolution into account, so pretend the image is at resolution 1
        if p.instr == 2:
            line = (line + 9.0) / 10.0
            pixel = (pixel + 9.0) / 10.0
        # elevation and scan angles of the line and pixel
        if p.instr == 1:
            alpha0 = p.elvmax - (line - 4.5) * p.elvln
        else:
            alpha0 = p.elvmax - (line - 2.5) * p.elvln
        zeta0 = (pixel - 1.0) * p.scnpx - p.scnmax
        # second order origin offset correction
        alpha = alpha0 - alpha0 * zeta0 * p.doff
        zeta = zeta0 + 0.5 * alpha0 * alpha0 * p.doff
        # trigonometric functions of the angles, corrected for the roll and pitch misalignments
        ca = math.cos(alpha)
        sa = math.sin(alpha)
        cz = math.cos(zeta)
        da = alpha - p.pma * sa * (p.ff / cz + math.tan(zeta)) - p.rma * (1.0 - ca / cz)
        dz = zeta + p.ff * p.rma * sa
        cz = math.cos(dz)
        # pointing vector in instrument coordinates, then in earth fixed coordinates
        g0 = math.sin(dz)
        g1 = -cz * math.sin(da)
        g2 = cz * math.cos(da)
        e0 = p.b00 * g0 + p.b01 * g1 + p.b02 * g2
        e1 = p.b10 * g0 + p.b11 * g1 + p.b12 * g2
        e2 = p.b20 * g0 + p.b21 * g1 + p.b22 * g2
        # intersect the pointing vector with the earth surface (a quadratic equation)
        q1 = e0 * e0 + e1 * e1 + p.aebe2c * e2 * e2
        q2 = p.xs0 * e0 + p.xs1 * e1 + p.aebe2c * p.xs2 * e2
        d = q2 * q2 - q1 * p.q3
        if abs(d) < 1e-9:
            d = 0.0
        if d < 0.0:  # points off the earth
            continue
        d = math.sqrt(d)
        h = -(q2 + d) / q1
        u0 = p.xs0 + h * e0
        u1 = p.xs1 + h * e1
        u2 = p.xs2 + h * e2
        # sine of the geocentric latitude, then the geodetic latitude and the longitude
        d1 = u2 / math.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
        lat[i] = math.atan(p.aebe2c * d1 / math.sqrt(1.0 - d1 * d1)) * 57.29577951308232
        lon[i] = math.atan2(u1, u0) * 57.29577951308232 * p.east
    return lat, lon


@_njit
def _gvar_to_image(lat, lon, p):
    """Geodetic lat/lon in degrees (flat float arrays) to image line/pixel (GVAR image coordinates).

    The inverse of :func:`_gvar_to_latlon` (the "gpoint" routine). NaN where the point is not visible from the
    satellite, or where lat or lon is NaN.
    """
    n = lat.size
    line = np.full(n, np.nan)
    pixel = np.full(n, np.nan)
    for i in range(n):
        if not (abs(lat[i]) <= 90.0 and np.isfinite(lon[i])):
            continue
        rlat = lat[i] * 0.017453292519943295
        rlon = lon[i] * 0.017453292519943295 * p.east
        # sine of the geodetic latitude and of the geocentric latitude
        sing = math.sin(rlat)
        w1 = p.aebe4c * sing * sing
        slat = ((0.375 * w1 - 0.5) * w1 + 1.0) * sing / p.aebe2c
        # local earth radius at the point, and its cartesian coordinates
        w2 = slat * slat
        w1 = p.aebe3c * w2
        w1 = (0.375 * w1 - 0.5) * w1 + 1.0
        u2 = slat * w1
        w2 = w1 * math.sqrt(1.0 - w2)
        u0 = w2 * math.cos(rlon)
        u1 = w2 * math.sin(rlon)
        # pointing vector from the instrument to the point
        f0 = u0 - p.xs0
        f1 = u1 - p.xs1
        f2 = u2 - p.xs2
        w2 = u0 * f0 + u1 * f1 + u2 * f2 * p.aebe2c
        if not w2 <= 0.0:  # not visible
            continue
        # the pointing vector in instrument coordinates
        t0 = p.b00 * f0 + p.b10 * f1 + p.b20 * f2
        t1 = p.b01 * f0 + p.b11 * f1 + p.b21 * f2
        t2 = p.b02 * f0 + p.b12 * f1 + p.b22 * f2
        # scan and elevation angles, corrected for the roll and pitch misalignments
        gam = math.atan(t0 / math.sqrt(t1 * t1 + t2 * t2))
        alf = -math.atan(t1 / t2)
        w1 = math.sin(alf)
        w2 = math.cos(gam)
        alpha1 = alf + p.rma * (1.0 - math.cos(alf) / w2) + p.pma * w1 * (p.doff / w2 + math.tan(gam))
        gam = gam - p.ff * p.rma * w1
        alf = alpha1 + alpha1 * gam * p.doff
        gam = gam - 0.5 * alpha1 * alpha1 * p.doff
        # fractional line and pixel numbers
        tmplin = (p.elvmax - alf) / p.elvln
        tmplin = tmplin + 4.5 if p.instr == 1 else tmplin + 2.5
        tmpele = (p.scnmax + gam) / p.scnpx + 1.0
        # sounder navigation returns resolution 10 values
        if p.instr == 2:
            tmplin = tmplin * 10.0 - 9.0
            tmpele = tmpele * 10.0 - 9.0
        line[i] = tmplin
        pixel[i] = tmpele
    return line, pixel


class GVARNav(AreaNav):

    isEastPositive = True


    NOMORB=42164.365 # nominal radial distance of instrument (km)
    AE=6378.137 # earth equatorial radius (km)
    FER=1.-(6356.7533/AE) # earth flattening coeff = 1-(be/ae)
    AEBE2= 1./(1-FER)**2
    AEBE3= AEBE2-1.
    AEBE4=((1.-FER)**4.)-1.

    xs = [nan]  * 3 # normalized s/c position in ecef coordinates
    #bt= [[nan for i in range(3)], [nan for i in range(3)], [nan for i in range(3)] ]
    bt = np.empty((3,3))
    bt[:] = np.nan
    #print bt
    # ecef to instrument coordinates transformation
    q3 = nan # used in subrtn lpoint
    pitch = roll = yaw = nan # pitch,roll,yaw angles of instrument (rad)
    pma = nan # pitch misalignment of instrument (rad)
    rma = nan # roll misalignment of instrument (rad)

    incmax = [6136, 2805] # number of increments per cycle

    elvmax = [0.220896, 0.22089375] # bounds in elevation (radians)
    scnmax= [0.24544,0.2454375] # bounds in scan angle (radians)
    elvinc = [8.e-6, 17.5e-6] # change in elevation angle per increment (rad)
    scninc = [16.e-6, 35.e-6] # change in scan angle per increment (radians)
    elvln = [28.e-6, 280.e-6] # elevation angle per detector line (radians)
    scnpx = [16.e-6, 280.e-6 ]# scan angle per pixel (radians)
    nsnom = [.220896, .22089375] # north-south center of instrument (=4.5 x incmax x elvinc)

    ewnom = [.24544, .2454375] # east-west center of instrument (=2.5 x incmax x sncinc)

    STTYPE = 0 # position of instrument type
    IDNTFR = 1
    IMCACT = 2 # position of imc active flag
    IYFLIP = 3 # position of yaw flip enabled flag
    REFLON = 5 # position of reference longitude
    REFDIS = 6 # position of reference distance from nominal
    REFLAT = 7 # position of reference latitude
    REFYAW = 8 # position of reference yaw
    RATROL = 9 # position of reference attitude roll
    RATPTC = 10 # position of reference attitude pitch
    RATYAW = 11 # position of reference attitude yaw
    ETIME  = 12 # position of epoch time
    EDTIME = 14 # location of delta from epoch time
    IMCROL = 15 # location of image motion compensation roll
    IMCPTC = 16 # location of image motion compensation pitch
    IMCYAW = 17 # location of image motion compensation yaw

    # ldr1-13: location of longitude delta from reference parameters
    LDR1   = 18
    LDR2   = 19
    LDR3   = 20
    LDR4   = 21
    LDR5   = 22
    LDR6   = 23
    LDR7   = 24
    LDR8   = 25
    LDR9   = 26
    LDR10  = 27
    LDR11  = 28
    LDR12  = 29
    LDR13  = 30

    # rddr1-11: location of radial distance delta from reference parameters
    RDDR1  = 31
    RDDR2  = 32
    RDDR3  = 33
    RDDR4  = 34
    RDDR5  = 35
    RDDR6  = 36
    RDDR7  = 37
    RDDR8  = 38
    RDDR9  = 39
    RDDR10 = 40
    RDDR11 = 41

    # dgl1-9: location of geocentric latitude delta parameters
    DGL1   = 42
    DGL2   = 43
    DGL3   = 44
    DGL4   = 45
    DGL5   = 46
    DGL6   = 47
    DGL7   = 48
    DGL8   = 49
    DGL9   = 50

    # doy1-9: location of orbit yaw delta parameters
    DOY1   = 51
    DOY2   = 52
    DOY3   = 53
    DOY4   = 54
    DOY5   = 55
    DOY6   = 56
    DOY7   = 57
    DOY8   = 58
    DOY9   = 59

    EXPTIM = 61 # exponential start time from epoch
    RAAWDS = 62 # location of start of roll attitude angle words
    PAAWDS = 129 # location of start of pitch attitude angle words
    YAAWDS = 184 # location of start of yaw attitude angle words
    RMAWDS = 257 # location of start of roll misalignment angle words
    PMAWDS = 312 # location of start of pitch misalignment angle words

    IMGDAY = 367 # position of image day value  (yyddd)
    IMGTM  = 368 # position of image time value (hhmmss)
    IMGSND = 369 # location of imager/sounder instrument flag
    ISTIM = 226

    # the following four words were added 5-26-94 to comply w/ the new elug...
    # numbering started at 380 because these same parameters are used
    # in the nav message sent from the ingestor to evx, and we had to
    # start somewhere after the 378 nav parameters

    IOFNC = 379
    IOFEC = 380
    IOFNI = 381
    IOFEI = 382

    MXCDSZ=5*128 # maximum directory block entry size

    OASIZE = 336 # size of gvar orbit and attitude set
    PCOEFS = 117 # start of pitch coefficients
    RMACFS = 227 # start of rma coefficients
    CUTOF1 = 115 # first dividing poin o&a set (128 word sets)
    CUTOF2 = 225 # second dividing poin o&a set (128 word sets)

    IMCFLG = 7 #  bit # in sscan for imc active flag
    FLPFLG = 15 #  bit # in sscan for yaw flip enabled flat
    iflip = None # value of FLPFLG

    # now some variables that are shared among the methods...

    aec = ts = dr = lam = dlat = dyaw = phi = psi = imc = nan
    aebe2c = aebe3c = aebe4c = ferc = nan
    instr = itype = None
    sublat = sublon = nan
    rlat = rlon = gam = alf = nan
    subpoint = [nan] * 2

    RELLST = (  ( 4,  10), ( 13,  63), ( 65,  94),
                 ( 98, 100), (103, 105), (108, 110), (113, 115),
                 (116, 118), (120, 149), (153, 155), (158, 160),
                 (163, 165), (168, 170), (171, 173), (175, 204),
                 (208, 210), (213, 215), (218, 220), (223, 225),
                 (226, 228), (230, 259), (263, 265), (268, 270),
                 (273, 275), (278, 283), (285, 314), (318, 320),
                 (323, 325), (328, 330), (333, 335))

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        """
            doc
        """

        #python is not java but i declare this so I do not lose the track of instance vars

        te  = u = sinu = cosu = nan
        sinoi = cosoi = slat = asc = sinasc = cosasc = nan
        syaw = w = sw = cw = s2w = c2w = nan
        sw1 = cw1 = sw3 = cw3 = nan
        secs = wa = nan
        imgtim = epoch = r = nan
        #b = [[nan for i in range(3)], [nan for i in range(3)], [nan for i in range(3)] ]
        b = np.empty((3,3))
        b[:] = np.nan
        year = day = hour = minuts = nan
        rparms = [nan] * self.MXCDSZ
        # rellst two dimensional array of location of float in o&a set

        # these are filled in below; every instance needs its own, not the lists and array shared through the class
        self.xs = [nan] * 3
        self.bt = np.full((3, 3), nan)
        self.subpoint = [nan] * 2
        self.elvmax = list(GVARNav.elvmax)
        self.scnmax = list(GVARNav.scnmax)

        # initialize the earth radius constants
        self.aec = self.AE
        self.ferc = self.FER
        self.aebe2c = self.AEBE2
        self.aebe3c = float(self.AEBE3)
        self.aebe4c = float(self.AEBE4)


        navtype = struct.unpack(f'{self.byte_order}4s',
                                struct.pack(f'{self.byte_order}{self.int_format}', navblock[self.STTYPE]))[0]
        navtype = navtype.decode()

        if  navtype != self.GVAR:
            raise Exception(f'Invalid navigation type {navtype}')


        self.itype = 1
        #convert to float, no Gould bullshit like in C, just int to float, same order of course

        for i in range(self.MXCDSZ):
            rparms[i] = struct.unpack(f'{self.byte_order}f',
                                      struct.pack(f'{self.byte_order}{self.int_format}', navblock[i]))[0]



        #divide floats as per OGE
        for i, e in enumerate(self.RELLST):
            li, ui = e
            offset = 1
            if li > self.CUTOF1:
                offset = 13
            if li > self.CUTOF2:
                offset = 31
            for j in range(li, ui + 1):  # RELLST bounds are inclusive, as in VisAD

                if (j ==  13 or j == 60 or (j - 7) % 55 == 0) and j != 7:
                    rparms[j+offset] = navblock[j+offset] / 100.
                else:
                    rparms[j + offset] = navblock[j + offset] / 10000000.

        self.instr = navblock[self.IMGSND]




        # ----------------------------------------------------------
        # new code from kath kelly for sounder nav - 10/27/??
        # because change to elug -- nadir postion is avabile in
        # signal and should be used to compute values instead
        # of making them hardwired...


        self.nadnsc = navblock[self.IOFNC]
        self.nadnsi = navblock[self.IOFNI]
        self.nadewc = navblock[self.IOFEC]
        self.nadewi = navblock[self.IOFEI]

        if self.nadnsc != 0 and self.nadnsi != 0 and self.nadewc != 0 and self.nadewi != 0:
            if self.instr == 1:
                self.elvmax[0] = (self.nadnsc* self.incmax[0]+self.nadnsi)*self.elvinc[0]
            else:
                self.elvmax[1]=( (9-self.nadnsc)*self.incmax[1]-self.nadnsi)*self.elvinc[1]
            self.scnmax[self.instr-1] = (self.nadewc*self.incmax[self.instr-1]+self.nadewi)*self.scninc[self.instr-1]


        # end of new code from kathy kelly
        # ----------------------------------------------------------
        #compute image time and epoch

        #java and c code uses this computation to get to epoch time in minutes
        #this could nevertheless be a source of rounding error
        #but hey, python has all this figured out through timedelta

        year = 1900 + navblock[self.IMGDAY] // 1000
        day = navblock[self.IMGDAY] - navblock[self.IMGDAY] // 1000 * 1000
        # VisAD: rparms[IMGTM] = (float) iparms[IMGTM] / 1000.f, then integer arithmetic on its integer part
        rparms[self.IMGTM] = np.float32(navblock[self.IMGTM]) / np.float32(1000.)
        hhmmss = int(rparms[self.IMGTM])
        hour = hhmmss // 10000
        minuts = hhmmss // 100 - hour * 100
        secs = float(rparms[self.IMGTM] - np.float32(100 * minuts) - np.float32(10000 * hour))





        j = day + 1461 * (year + 4799) // 4 - 3 * ((year + 4899) // 100) // 4 - 2465022

        imgtim = float( j * 1440. + hour * 60. + minuts + (secs / 60.))


        # the epoch is decoded below, in minutes since 1950-01-01 like imgtim. imgtim follows VisAD (a float
        # holding hhmmss.mmm, as the word counts milliseconds); decoding the day and time words with
        # utils.yyyddd_hhmmss2datetime would differ by up to 0.016 s from that float.
        jan_1_1950 = datetime.datetime(1950, 1, 1)
        bcdtime = utils.bcd_words_to_datetime(navblock[self.ETIME], navblock[self.ETIME+1])



        diff1 = bcdtime - jan_1_1950
        epoch = diff1.total_seconds()/60.  # orbit and attitude epoch, minutes since 1950-01-01


        self.imc = 0 if ( (navblock[self.IMCACT] & (1 << self.IMCFLG)) != 0 ) else  1
        self.iflip = -1 if ( (navblock[self.IYFLIP] & (1 << self.FLPFLG)) != 0) else 1
        #print self.imc, self.iflip, imgtim
        # print self.imc
        # print self.iflip

        # assign reference values to the subsatellite longitude and
        # latitude, the radial distance and the orbit yaw.
        self.lam = rparms[self.REFLON]

        self.dr = rparms[self.REFDIS]

        self.phi = rparms[self.REFLAT]

        self.psi = rparms[self.REFYAW]


        self.subpoint[0] = rparms[self.REFLAT] / self.RAD
        self.subpoint[1] = rparms[self.REFLON] / self.RAD


        # assign reference values to the attitudes and misalignments
        self.roll = rparms[self.RATROL]
        self.pitch = rparms[self.RATPTC]
        self.yaw = rparms[self.RATYAW]


        self.rma = 0.
        self.pma = 0.
        # if imc is off, compute changes in the instrument orbit
        if self.imc != 0:
            # set reference radial distance, latitude and orbit yaw to zero
            self.dr = 0.
            self.phi = 0.
            self.psi = 0.

            # compute time since epoch (in minutes)
            self.ts = imgtim - epoch
            # computes orbit angle and the related trigonometric functions.
            # earth rotational rate=.729115e-4 (RAD/s)
            w = 0.729115e-4 * 60.0 * self.ts
            sw = math.sin(w)
            cw = math.cos(w)
            sw1 = math.sin(0.927 * w)
            cw1 = math.cos(0.927 * w)
            s2w = math.sin(2. * w)
            c2w = math.cos(2. * w)
            sw3 = math.sin(1.9268 * w)
            cw3 = math.cos(1.9268 * w)

            # computes change in the imc longitude from the reference
            self.lam = self.lam + rparms[self.LDR1] + (rparms[self.LDR2] + rparms[self.LDR3] * w) * w \
                        + (rparms[self.LDR10] * sw1 + rparms[self.LDR11] * cw1 + rparms[self.LDR4] * sw \
                        + rparms[self.LDR5] * cw + rparms[self.LDR6] * s2w + rparms[self.LDR7] * c2w \
                        + rparms[self.LDR8] * sw3 + rparms[self.LDR9] * cw3
                        + w * (rparms[self.LDR12] * sw + rparms[self.LDR13] * cw)) * 2.

            # computes change in radial distance from the reference (km)
            self.dr = self.dr + rparms[self.RDDR1] + rparms[self.RDDR2] * cw + rparms[self.RDDR3] * sw \
                        + rparms[self.RDDR4] * c2w + rparms[self.RDDR5] * s2w + rparms[self.RDDR6]*cw3 \
                        + rparms[self.RDDR7] * sw3 + rparms[self.RDDR8] * cw1 \
                        + rparms[self.RDDR9] * sw1 + w * (rparms[self.RDDR10] * cw + rparms[self.RDDR11] * sw)
            # computes the sine of the change in the geocentric latitude
            self.dlat = rparms[self.DGL1] + rparms[self.DGL2] * cw + rparms[self.DGL3] * sw \
                        + rparms[self.DGL4] * c2w + rparms[self.DGL5] * s2w + w * (rparms[self.DGL6] * cw \
                        + rparms[self.DGL7] * sw) + rparms[self.DGL8] * cw1 + rparms[self.DGL9] * sw1

            # computes geocentric latitude by using an expansion for arcsine
            self.phi = self.phi + self.dlat * (1. + self.dlat * self.dlat / 6.)

            # computes sine of the change in the orbit yaw
            self.dyaw = rparms[self.DOY1] + rparms[self.DOY2] * sw + rparms[self.DOY3] * cw \
                        + rparms[self.DOY4] * s2w + rparms[self.DOY5] * c2w \
                        + w * (rparms[self.DOY6] * sw + rparms[self.DOY7] * cw) \
                        + rparms[self.DOY8] * sw1 + rparms[self.DOY9] * cw1
            # computes the orbit yaw by using an expansion for arcsine.
            self.psi = self.psi + self.dyaw * (1. + self.dyaw * self.dyaw / 6.)

            # calculation of changes in the instrument orbit ends here

        # conversion of the imc longitude and orbit yaw to the subinstrument
        # longitude and the orbit inclination (ref: goes-pcc-tm-2473, inputs
        # required for earth location and gridding by sps, june 6, 1988)
        slat = math.sin(self.phi)
        syaw = math.sin(self.psi)
        sinoi = slat * slat + syaw * syaw
        cosoi = math.sqrt(1. - sinoi)
        sinoi = math.sqrt(sinoi)

        if slat == 0.0 and syaw == 0.0:
            u = 0.0
        else:
            u = math.atan2(slat, syaw)
        sinu = math.sin(u)
        cosu = math.cos(u)

        # computes longitude of the ascending node
        asc = self.lam - u
        sinasc = math.sin(asc)
        cosasc = math.cos(asc)

        # computes the subinstrument geographic latitude
        self.sublat = math.atan(self.aebe2c * math.tan(self.phi))

        # computes the subinstrument longitude
        self.sublon = asc + math.atan2(cosoi * sinu, cosu)

        # computes the spacecraft to earth fixed coordinates transformation
        # matrix:
        #     (vector in ecef coordinates) = b * (vector in s/c coordinates)

        b[0][1] = -sinasc * sinoi
        b[1][1] = cosasc * sinoi
        b[2][1] = -cosoi
        b[0][2] = -cosasc * cosu + sinasc * sinu * cosoi
        b[1][2] = -sinasc * cosu - cosasc * sinu * cosoi
        b[2][2] = -slat
        b[0][0] = -cosasc * sinu - sinasc * cosu * cosoi
        b[1][0] = -sinasc * sinu + cosasc * cosu * cosoi
        b[2][0] = cosu * sinoi

        # computes the normalized spacecraft position vector in earth fixed
        # coordinates - xs.
        r = (self.NOMORB + self.dr) / self.aec
        self.xs[0] = -b[0][2] * r
        self.xs[1] = -b[1][2] * r
        self.xs[2] = -b[2][2] * r

        # precomputes q3 (used in lpoint funciton (now in navToLatLon() )

        self.q3 = self.xs[0] * self.xs[0] + self.xs[1] * self.xs[1] + self.aebe2c * self.xs[2] * self.xs[2] - 1.0

        # computes the attitudes and misalignments if imc is off
        if self.imc != 0:
            # the solar orbit angle
            wa = rparms[61-1] * self.ts
            # the difference between the current time, ts, and the exponential time, iparms(62); both times are
            # since epoch
            te = self.ts - rparms[self.EXPTIM]
            # roll, pitch and yaw, with their misalignments
            self.roll = self.roll + self.gatt(self.RAAWDS, rparms, navblock, wa, te)
            self.pitch = self.pitch + self.gatt(self.PAAWDS, rparms, navblock, wa, te)
            self.yaw = self.yaw + self.gatt(self.YAAWDS, rparms, navblock, wa, te)
            self.rma = float(self.gatt(self.RMAWDS, rparms, navblock, wa, te))
            self.pma = float(self.gatt(self.PMAWDS, rparms, navblock, wa, te))
            # the earth sensor compensation, if needed
            self.roll = self.roll + rparms[self.IMCROL]
            self.pitch = self.pitch + rparms[self.IMCPTC]
            self.yaw = self.yaw + rparms[self.IMCYAW]
            # end if (imc...)
        #this needs to be fixed, those params are passed for no reason as they are instance
        self.inst2e(self.roll, self.pitch, self.yaw, b, self.bt)



    def gatt(self, k, floatblock, intblock, wa, te):
        """
            k =  starting position of a parameter subset in the real o&a set
            floatblock(mxcdxz) = input o&a parameter set
            intblock(mxcdxz) = input o&a parameter set
            double wa = input solar orbit angle in radians
            double te = input exponential time delay from epoch (minutes)
        """
        # local variables

        #ir, jr = mr = att

        # constant component
        att = floatblock[k + 2]

        #  computes the exponential term
        if te >= 0:
            att = att + floatblock[k] * math.exp(-te / floatblock[k + 1])


        # extracts the number of sinusoids
        ir = float(intblock[k + 3])
        i = int(ir)

        # calculation of sinusoids

        for j in range(1, i + 1):
            att = att + floatblock[k + 2 * j + 2] * math.cos(wa * float(j) + floatblock[k + 2 * j + 3])


        # pointer to the number of monomial sinusoids
        k = k + 34

        # extarct number of monomial sinusoids
        ir = float(intblock[k])
        kkk = int(intblock[k])


        # computes monomial sinusoids

        for term in range(1, kkk+1):

            ll = k + 5 * term  # order of sinusoid
            jr = float(intblock[ll - 4])

            # order of monomial sinusoid
            mr = float(intblock[ll - 3])
            att = att + (floatblock[ll - 2] * math.pow((wa - floatblock[ll]), mr)
                         * math.cos(jr * wa + floatblock[ll - 1]))


        return att

    def inst2e(self, r, p, y, a, at):
        """
         r =  roll angle in radians
         p = pitch angle in radians
         y = yaw angle in radians
         a(3,3) = spacecraft to ecef coordinates transformation matrix
         at(3,3)= instrument to ecef coordinates transformation matrix
        """
        #rpy = [[nan for i in range(3)], [nan for i in range(3)], [nan for i in range(3)]]
        rpy = np.empty((3,3))
        rpy[:] = np.nan

        # we compute instrument to body coordinates transformation
        # matrix by using a small angle approximation of trigonometric
        # funktions of the roll, pitch and yaw.
        rpy[0][0] = 1. - 0.5 * (p * p + y * y)
        rpy[0][1] = -y
        rpy[0][2] = p
        rpy[1][0] = y + p * r
        rpy[1][1] = 1. - 0.5 * (y * y + r * r)
        rpy[1][2] = -r
        rpy[2][0] = -p + r * y
        rpy[2][1] = r + p * y
        rpy[2][2] = 1. - 0.5 * (p * p + r * r)

        # multiplication of matrices a and rpy


        for i in range(3):
            for j in range(3):
                at[i][j] = a[i][0] * rpy[0][j] + a[i][1] * rpy[1][j] +a[i][2] * rpy[2][j]


    def _kernel_params(self):
        """The scalar constants the numba kernels need, for the instrument (imager or sounder) of this file."""
        k = self.instr - 1
        bt, xs = self.bt, self.xs
        return _GvarParams(
            instr=int(self.instr),
            ff=float(-self.iflip) if self.instr == 2 else float(self.iflip),
            doff=float(self.scnmax[k] - self.ewnom[k]),
            elvmax=float(self.elvmax[k]), elvln=float(self.elvln[k]),
            scnpx=float(self.scnpx[k]), scnmax=float(self.scnmax[k]),
            pma=float(self.pma), rma=float(self.rma),
            b00=float(bt[0][0]), b01=float(bt[0][1]), b02=float(bt[0][2]),
            b10=float(bt[1][0]), b11=float(bt[1][1]), b12=float(bt[1][2]),
            b20=float(bt[2][0]), b21=float(bt[2][1]), b22=float(bt[2][2]),
            xs0=float(xs[0]), xs1=float(xs[1]), xs2=float(xs[2]),
            aebe2c=float(self.aebe2c), aebe3c=float(self.aebe3c), aebe4c=float(self.aebe4c),
            q3=float(self.q3), east=1.0 if self.isEastPositive else -1.0,
        )

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        East longitude is positive. NaN where the line of sight misses the Earth, or the input is NaN.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        lat, lon = _gvar_to_latlon(np.ascontiguousarray(image_line).ravel(), np.ascontiguousarray(image_elem).ravel(),
                                   self._kernel_params())
        return lat.reshape(line.shape), lon.reshape(line.shape)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates. NaN where the point is not visible from the satellite.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        image_line, image_elem = _gvar_to_image(np.ascontiguousarray(lat).ravel(), np.ascontiguousarray(lon).ravel(),
                                                self._kernel_params())
        line, elem = self._image_to_area(image_line, image_elem)
        return line.reshape(lat.shape), elem.reshape(lat.shape)

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        return [lat, lon]

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def toLatLon2(self, lines=None, cols=None):
        """Array version of :meth:`toLatLon`: ``lines`` and ``cols`` (broadcast together) to ``(lat, lon)``."""
        return self.to_latlon(lines, cols)

    def toLinEle2(self, lats=None, lons=None):
        """Array version of :meth:`toLinEle`: ``lats`` and ``lons`` to ``(lines, cols)``, NaN where not visible."""
        return self.to_lin_ele(lats, lons)

    def getSubpoint(self):

        return self.sublat * self.DEG, self.sublon * self.DEG


def _float_bits(words):
    """Reinterpret 32-bit integer words (already decoded from the file's byte order) as floats, like intBitsToFloat."""
    return np.asarray(words, dtype=np.int64).astype(np.uint32).view(np.float32)


@_njit
def _value_to_grid(sx, sy, vx, vy, length_x, length_y, pos):
    """``Gridded2DSet.valueToGrid`` (VisAD) in float32: the grid coordinates of the points (vx, vy).

    ``sx`` and ``sy`` are the x and y of the ``length_x`` x ``length_y`` grid points, x running fastest; ``pos`` is the
    orientation of the grid. The grid box of the previous point is the first guess, and so is the choice of triangle.
    """
    n = vx.shape[0]
    grid_x = np.full(n, np.nan, dtype=np.float32)
    grid_y = np.full(n, np.nan, dtype=np.float32)
    gx = (length_x - 1) // 2
    gy = (length_y - 1) // 2
    lowertri = True
    one = np.float32(1.0)
    for i in range(n):
        if i != 0 and grid_x[i - 1] != grid_x[i - 1]:  # the last point had no solution: start in the middle again
            gx = (length_x - 1) // 2
            gy = (length_y - 1) // 2
        for _ in range(2 * (length_x + length_y)):
            k0 = gy * length_x + gx
            k1 = k0 + 1
            k2 = (gy + 1) * length_x + gx
            k3 = k2 + 1
            v0x, v0y, v1x, v1y = sx[k0], sy[k0], sx[k1], sy[k1]
            v2x, v2y, v3x, v3y = sx[k2], sy[k2], sx[k3], sy[k3]
            px, py = vx[i], vy[i]
            # the diagonal D-B and the distances P-B and P-D are used in both triangles
            bdx, bdy = v2x - v1x, v2y - v1y
            bpx, bpy = px - v1x, py - v1y
            dpx, dpy = px - v2x, py - v2y
            ogx, ogy = gx, gy
            if lowertri:
                abx, aby = v1x - v0x, v1y - v0y
                dax, day = v0x - v2x, v0y - v2y
                apx, apy = px - v0x, py - v0y
                tval1 = abx * apy - aby * apx
                tval2 = bdx * bpy - bdy * bpx
                tval3 = dax * dpy - day * dpx
                test1 = (tval1 == 0) or ((tval1 > 0) == pos)
                test2 = (tval2 == 0) or ((tval2 > 0) == pos)
                test3 = (tval3 == 0) or ((tval3 > 0) == pos)
                if not test1 and not test2:  # up and right
                    gx += 1
                    gy -= 1
                elif not test2 and not test3:  # down and left
                    gx -= 1
                    gy += 1
                elif not test1 and not test3:  # up and left
                    gx -= 1
                    gy -= 1
                elif not test1:  # up
                    gy -= 1
                elif not test3:  # left
                    gx -= 1
                gx = min(max(gx, 0), length_x - 2)
                gy = min(max(gy, 0), length_y - 2)
                if gx == ogx and gy == ogy and test2:  # the right triangle: solve with the reverse interpolation
                    grid_x[i] = (((px - v0x) * (v2y - v0y) + (v0y - py) * (v2x - v0x))
                                 / ((v1x - v0x) * (v2y - v0y) + (v0y - v1y) * (v2x - v0x)) + np.float32(gx))
                    grid_y[i] = (((px - v0x) * (v1y - v0y) + (v0y - py) * (v1x - v0x))
                                 / ((v2x - v0x) * (v1y - v0y) + (v0y - v2y) * (v1x - v0x)) + np.float32(gy))
                    break
                lowertri = False
            else:
                bcx, bcy = v3x - v1x, v3y - v1y
                cdx, cdy = v2x - v3x, v2y - v3y
                cpx, cpy = px - v3x, py - v3y
                tval1 = bcx * bpy - bcy * bpx
                tval2 = cdx * cpy - cdy * cpx
                tval3 = bdx * dpy - bdy * dpx
                test1 = (tval1 == 0) or ((tval1 > 0) == pos)
                test2 = (tval2 == 0) or ((tval2 > 0) == pos)
                test3 = (tval3 == 0) or ((tval3 < 0) == pos)
                if not test1 and not test3:  # up and right
                    gx += 1
                    gy -= 1
                elif not test2 and not test3:  # down and left
                    gx -= 1
                    gy += 1
                elif not test1 and not test2:  # down and right
                    gx += 1
                    gy += 1
                elif not test1:  # right
                    gx += 1
                elif not test2:  # down
                    gy += 1
                gx = min(max(gx, 0), length_x - 2)
                gy = min(max(gy, 0), length_y - 2)
                if gx == ogx and gy == ogy and test3:
                    grid_x[i] = (((v3x - px) * (v1y - v3y) + (py - v3y) * (v1x - v3x))
                                 / ((v2x - v3x) * (v1y - v3y) - (v2y - v3y) * (v1x - v3x)) + np.float32(gx)) + one
                    grid_y[i] = (((v2y - v3y) * (v3x - px) + (v2x - v3x) * (py - v3y))
                                 / ((v1x - v3x) * (v2y - v3y) - (v2x - v3x) * (v1y - v3y)) + np.float32(gy)) + one
                    break
                lowertri = True
        if (grid_x[i] >= length_x - 0.5 or grid_y[i] >= length_y - 0.5
                or grid_x[i] <= -0.5 or grid_y[i] <= -0.5):
            grid_x[i] = np.nan
            grid_y[i] = np.nan
    return grid_x, grid_y


class LALONav(AreaNav):
    """Navigation from tables of latitude and longitude, nav type LALO (Kalpana-1 and others).

    Port of ``edu.wisc.ssec.mcidas.LALOnav`` (``laloutil.c`` of McIDAS-X). The nav block describes a grid of
    ``rows`` x ``cols`` tie points, one every ``latres`` image lines and ``lonres`` image elements from the image
    position ``ulline``/``ulelem``, and the aux block holds the float32 latitude and longitude of each of them. Words of
    the nav block (counted from 1): 66 and 67 the number of rows and columns, 68-71 the minimum and maximum latitude
    and longitude (floats), 72 and 73 the line and element spacing, 74 and 75 the table position inside the image
    (unused), 76 and 77 the image line and element of the first tie point, 78 the size of the aux block, 79 and 80
    the byte offsets of the latitude and longitude tables within the aux block.

    ``to_latlon`` interpolates between the four surrounding tie points like the Java, which truncates the line and
    element to a whole number of image pixels first. Tie points with a latitude or longitude outside -90 to 90 and
    -180 to 360 are missing (stored as 0, 0), and so is any pixel next to one. ``to_lin_ele`` is
    ``Gridded2DSet.valueToGrid`` of VisAD, which interpolates linearly on the two triangles of each grid box (not
    bilinearly as ``to_latlon`` does), so the two directions differ slightly between the tie points.
    """

    labels = {1: 'LALO', 66: 'rows', 67: 'columns', 68: 'minimum latitude', 69: 'minimum longitude',
              70: 'maximum latitude', 71: 'maximum longitude', 72: 'line spacing', 73: 'element spacing',
              76: 'image line of the first tie point', 77: 'image element of the first tie point',
              78: 'size of the aux block', 79: 'byte offset of the latitudes', 80: 'byte offset of the longitudes'}

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        if self.navtype.strip() != self.LALO:
            raise ValueError(f'Invalid navigation type: {self.navtype!r}')
        if len(navblock) < 80:
            raise ValueError(f'The LALO navigation block has {len(navblock)} words, 80 are needed.')
        if auxblock is None or len(auxblock) == 0:
            raise ValueError('LALO navigation needs the aux block of the file, which holds the latitudes '
                             'and longitudes.')
        self.rows, self.cols = int(navblock[65]), int(navblock[66])
        bounds = _float_bits(navblock[67:71])
        self.minlat, self.minlon, self.maxlat, self.maxlon = (float(v) for v in bounds)
        self.latres, self.lonres = int(navblock[71]), int(navblock[72])
        self.latpoint, self.lonpoint = int(navblock[73]), int(navblock[74])
        self.ulline, self.ulelem = int(navblock[75]), int(navblock[76])
        self.aux_size, self.lat_aux_offset, self.lon_aux_offset = (int(v) for v in navblock[77:80])
        if self.rows < 1 or self.cols < 1:
            raise ValueError(f'The LALO navigation block has {self.rows} rows and {self.cols} columns.')
        if self.latres < 1 or self.lonres < 1:
            raise ValueError(f'The LALO tie point spacing is {self.latres} lines by {self.lonres} elements.')
        self.lrlin = self.ulline + (self.rows - 1) * self.latres
        self.lrele = self.ulelem + (self.cols - 1) * self.lonres

        self.numPoints = self.rows * self.cols
        begin_lat, begin_lon = self.lat_aux_offset // 4, self.lon_aux_offset // 4
        if min(begin_lat, begin_lon) < 0 or max(begin_lat, begin_lon) + self.numPoints > len(auxblock):
            raise ValueError(f'The LALO tables ({self.numPoints} values at words {begin_lat} and {begin_lon}) '
                             f'do not fit in the aux block of {len(auxblock)} words.')
        # the tables are floats in the byte order the aux block was written in, which for a McFETCH file need not be
        # the order of the rest of the file (a little-endian Kalpana-1 file has big-endian tables): take the order that
        # gives the most usable tie points
        best = None
        for swap in (False, True):
            words = np.asarray(auxblock, dtype=np.int64).astype(np.uint32)
            aux = (words.byteswap() if swap else words).view(np.float32)
            lat = aux[begin_lat:begin_lat + self.numPoints]
            lon = aux[begin_lon:begin_lon + self.numPoints]
            with np.errstate(invalid='ignore'):
                usable = int(((lat >= -90.0) & (lat <= 90.0) & (lon >= -180.0) & (lon <= 360.0)
                              & ~((lat == 0.0) & (lon == 0.0))).sum())
            if best is None or usable > best[0]:
                best = (usable, lat, lon)
        self.latData, self.lonData = best[1].copy(), best[2].copy()
        with np.errstate(invalid='ignore'):
            bad = (self.latData < -90.0) | (self.latData > 90.0) | (self.lonData < -180.0) | (self.lonData > 360.0)
        self.latData[bad] = 0.0  # LAT_MISSING and LON_MISSING of the Java
        self.lonData[bad] = 0.0
        self._samples = None

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        NaN outside the table, where a neighbouring tie point is missing, and where the input is NaN.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        rlin, rele = image_line.ravel(), image_elem.ravel()
        lat = np.full(rlin.shape, np.nan)
        lon = np.full(rlin.shape, np.nan)
        with np.errstate(invalid='ignore'):
            inside = ((rlin >= self.ulline) & (rlin <= self.lrlin) & (rele >= self.ulelem) & (rele <= self.lrele))
        if inside.any():
            # the Java truncates to whole image pixels (int) before it takes the cell and the fractions
            dline = np.trunc(rlin[inside]).astype(np.int64) - self.ulline
            delem = np.trunc(rele[inside]).astype(np.int64) - self.ulelem
            row, col = dline // self.latres, delem // self.lonres
            tl = row * self.cols + col
            tr, bl = tl + 1, tl + self.cols
            br = bl + 1
            last_row = row >= self.rows - 1
            bl = np.where(last_row, tl, bl)
            br = np.where(last_row, bl + 1, br)
            last_col = col >= self.cols - 1
            tr = np.where(last_col, tl, tr)
            br = np.where(last_col, bl, br)

            frac_row = (dline % self.latres).astype(np.float32) / np.float32(self.latres)
            frac_col = (delem % self.lonres).astype(np.float32) / np.float32(self.lonres)
            missing = np.zeros(tl.shape, dtype=bool)
            values = []
            for table in (self.latData, self.lonData):
                values.append([table[i] for i in (tl, tr, bl, br)])
            for corner in range(4):
                missing |= (values[0][corner] == 0.0) & (values[1][corner] == 0.0)
            out = []
            for tl_v, tr_v, bl_v, br_v in values:
                ax, bx, cx = tr_v - tl_v, bl_v - tl_v, (tl_v + br_v) - (bl_v + tr_v)
                out.append(ax * frac_col + bx * frac_row + cx * frac_row * frac_col + tl_v)
            lat[inside] = np.where(missing, np.nan, out[0])
            lon[inside] = np.where(missing, np.nan, out[1])
        return lat.reshape(line.shape), lon.reshape(line.shape)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates, NaN where VisAD finds no grid box for the point (outside the table,
        or next to a missing tie point). Like the Java this is ``Gridded2DSet.valueToGrid`` in float32: a walk over
        the grid triangles that starts in the middle of the table and carries on from the box of the previous point.
        A longitude is compared with the table as it is (0 to 360 tables need 0 to 360 longitudes).
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        if self.rows < 2 or self.cols < 2:  # VisAD refuses, and the Java returns null
            grid_x = grid_y = np.full(lat.size, np.nan, dtype=np.float32)
        else:
            if self._samples is None:
                with np.errstate(invalid='ignore'):
                    missing = (self.latData == 0.0) & (self.lonData == 0.0)
                self._samples = (np.where(missing, np.float32(np.nan), self.lonData).astype(np.float32),
                                 np.where(missing, np.float32(np.nan), self.latData).astype(np.float32))
            sample_x, sample_y = self._samples
            with np.errstate(invalid='ignore'):
                # the orientation of the grid, from its first box (Gridded2DSet.Pos)
                xpos = ((sample_x[1] - sample_x[0]) * (sample_y[self.cols + 1] - sample_y[1])
                        - (sample_y[1] - sample_y[0]) * (sample_x[self.cols + 1] - sample_x[1]))
            grid_x, grid_y = _value_to_grid(sample_x, sample_y, np.ascontiguousarray(lon.ravel(), dtype=np.float32),
                                            np.ascontiguousarray(lat.ravel(), dtype=np.float32), self.cols, self.rows,
                                            bool(xpos > 0))
        line = self.ulline + self.latres * grid_y.astype(float)
        elem = self.ulelem + self.lonres * grid_x.astype(float)
        line, elem = self._image_to_area(line, elem)
        return line.reshape(lat.shape), elem.reshape(lat.shape)

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        out = [None, None]
        out[self.indexLat], out[self.indexLon] = lat, lon
        return out

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def toLatLon2(self, lines=None, cols=None):
        """Array version of :meth:`toLatLon`: ``lines`` and ``cols`` (broadcast together) to ``(lat, lon)``."""
        return self.to_latlon(lines, cols)

    def toLinEle2(self, lats=None, lons=None):
        """Array version of :meth:`toLinEle`: ``lats`` and ``lons`` to ``(lines, cols)``, NaN where not found."""
        return self.to_lin_ele(lats, lons)


_EQUATORIAL_RADIUS_KM = 6378.137


def _icon1(yymmdd):
    """YYMMDD -> YYDDD (year/day-of-year), per nvxgoes ICON1."""
    num = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    year = (yymmdd // 10000) % 100
    month = (yymmdd // 100) % 100
    day = yymmdd % 100
    if month < 1 or month > 12:
        month = 1
    julday = day + num[month - 1]
    if year % 4 == 0 and month > 2:
        julday += 1
    return 1000 * year + julday


# Scalar constants handed to _to_latlon_kernel() as one immutable bundle
# (numba treats a namedtuple of floats as a plain struct), instead of a
# ~45-argument call. Built by GOESNav._kernel_params().
_KernelParams = collections.namedtuple(
    "_KernelParams",
    [
        # scan / image geometry
        "numsen", "tmpscl", "pictim", "piclin", "radlin", "radele",
        "picele", "gamma", "gamdot",
        # spin-axis rotation matrix (b..) and attitude matrix (rotm..)
        "b11", "b12", "b13", "b21", "b22", "b23", "b31", "b32", "b33",
        "rotm11", "rotm13", "rotm21", "rotm23", "rotm31", "rotm33",
        # earth model and earth-rotation terms
        "bsq_over_asq", "asq", "bsq", "emega", "xref", "rdpdg",
        # Kepler orbit (see GOESNav._satvec_init())
        "tdife", "xmmc", "oeccen", "srome2", "epsiln",
        "px", "py", "pz", "qx", "qy", "qz",
    ],
)


def _anomaly_hours(semima, oeccen, xmeana):
    """Return the time in hours that the orbit takes to reach the mean anomaly ``xmeana`` (degrees)."""
    re = 6378.388
    gracon = 0.07436574
    axmmc = gracon * (np.sqrt(re / semima)) ** 3
    xmanom = (np.pi / 180.0) * xmeana
    return (xmanom - oeccen * np.sin(xmanom)) / (60.0 * axmmc)


def _day_rollover(time):
    """Wrap a time in hours into [0, 24) and return it with the whole-day shift that was applied."""
    if time > 48.0:
        return time - 48.0, 2
    if time > 24.0:
        return time - 24.0, 1
    if time < -24.0:
        return time + 48.0, -2
    if time < 0.0:
        return time + 24.0, -1
    return time, 0


def _add_days(ietimy, iday):
    """Shift a YYDDD epoch by ``iday`` days, following nvxgoes' year rollover."""
    jyear = (ietimy // 1000) % 100 + 1000
    jday = ietimy % 1000 + iday
    if jday < 1:
        jyear -= 1
        jday += utils.leapyear(jyear)
    elif jday > utils.leapyear(jyear):
        jday += utils.leapyear(jyear)
        jyear += 1
    return 1000 * (jyear % 100) + jday


def _epoch(ietimy, ietimh, anomaly_hours):
    """Move the orbit epoch (YYDDD, HHMMSS) back to perigee, ``anomaly_hours`` earlier."""
    time, iday = _day_rollover(utils.mcPI2F(ietimh) - anomaly_hours)
    if iday != 0:
        ietimy = _add_days(ietimy, iday)
    return ietimy, utils.mcF2PI(time)


def _validate_nav_words(iarr):
    """Raise ValueError if the nav block lacks usable orbit, pointing or spin parameters."""
    problems = (
        ((iarr[6:12] <= 0).all(),
         "Invalid orbital parameters (all <= 0) -- this file's nav block has no real orbital elements."),
        (iarr[4] == 0, "Invalid orbit type"),
        (not iarr[12:15].any(), "Invalid ascension/declination parameters"),
        (iarr[15] == 0, "Invalid spin period"),
    )
    for failed, message in problems:
        if failed:
            raise ValueError(message)


def _has_beta_scan_times(iss):
    """Tell whether satellite source ``iss`` records the first/last scan line times in its nav block."""
    return iss > 25 or iss == 12


@_njit
def _kepler_position(samtim, p):
    """Return the satellite position (satx, saty, satz) at time ``samtim``.

    Kepler's equation is solved by fixed-point iteration (see GOESNav._satvec()).
    """
    xmanom = p.xmmc * (p.tdife + samtim * 60.0)
    ecanm1 = xmanom
    ecanom = ecanm1
    for _ in range(20):
        ecanom = xmanom + p.oeccen * math.sin(ecanm1)
        if abs(ecanom - ecanm1) < p.epsiln:
            break
        ecanm1 = ecanom
    xomega = math.cos(ecanom) - p.oeccen
    yomega = p.srome2 * math.sin(ecanom)
    return (
        xomega * p.px + yomega * p.qx,
        xomega * p.py + yomega * p.qy,
        xomega * p.pz + yomega * p.qz,
    )


@_njit
def _scan_line_state(parlin, p):
    """Return everything that depends only on the scan-line group ``parlin``.

    That is the sample time, the satellite position, the attitude rotation
    angle and the cos/sin of the earth-rotation angle.
    """
    samtim = p.tmpscl * parlin + p.pictim
    sat = _kepler_position(samtim, p)
    xcor = p.b11 * sat[0] + p.b12 * sat[1] + p.b13 * sat[2]
    ycor = p.b21 * sat[0] + p.b22 * sat[1] + p.b23 * sat[2]
    rot = math.atan2(ycor, xcor) + math.pi
    angle = p.emega * samtim + p.xref
    return samtim, sat, rot, math.cos(angle), math.sin(angle)


@_njit
def _line_of_sight(ylin, yele, p):
    """Return the line-of-sight vector (elo, emo, eno) for the scan angles ``ylin`` / ``yele``."""
    coslin, sinlin = math.cos(ylin), math.sin(ylin)
    sinele, cosele = math.sin(yele), math.cos(yele)

    eli = p.rotm11 * coslin - p.rotm13 * sinlin
    emi = p.rotm21 * coslin - p.rotm23 * sinlin
    eni = p.rotm31 * coslin - p.rotm33 * sinlin
    temp = eli
    eli = cosele * eli + sinele * emi
    emi = -sinele * temp + cosele * emi

    return (
        p.b11 * eli + p.b21 * emi + p.b31 * eni,
        p.b12 * eli + p.b22 * emi + p.b32 * eni,
        p.b13 * eli + p.b23 * emi + p.b33 * eni,
    )


@_njit
def _intersect_earth(sat, los, p):
    """Intersect a line of sight with the earth ellipsoid.

    Returns ``(hit, point)``; ``hit`` is False (and ``point`` meaningless)
    where the line of sight misses the earth.
    """
    satx, saty, satz = sat
    elo, emo, eno = los
    onemsq = 1.0 - p.bsq_over_asq
    aq = p.bsq_over_asq + onemsq * eno * eno
    bq = 2.0 * ((elo * satx + emo * saty) * p.bsq_over_asq + eno * satz)
    cq = (satx * satx + saty * saty) * p.bsq_over_asq + satz * satz - p.bsq
    rad = bq * bq - 4.0 * aq * cq
    if rad < 1.0:
        return False, (0.0, 0.0, 0.0)
    s = -(bq + math.sqrt(rad)) / (2.0 * aq)
    return True, (satx + elo * s, saty + emo * s, satz + eno * s)


@_njit
def _geodetic_latlon(point, ct, st, p):
    """Rotate an earth-surface point into the earth-fixed frame and return (lat, lon), East positive."""
    x, y, z = point
    x1 = ct * x + st * y
    y1 = -st * x + ct * y
    if x1 == 0.0 and y1 == 0.0:
        return np.nan, np.nan
    a = math.atan(z / math.sqrt(x1 * x1 + y1 * y1))
    lat = math.atan2(p.asq * math.sin(a), p.bsq * math.cos(a)) / p.rdpdg
    lon = math.atan2(y1, x1) / p.rdpdg
    return lat, lon


@_njit
def _to_latlon_kernel(xlin, xele, p):
    """Convert flattened line/element image coordinates to (lat, lon) in degrees.

    Longitude is East positive.

    The satellite position and the quantities derived only from it
    (earth-rotation angle, attitude rotation) depend on the scan-line
    group (`parlin`) alone, so they are recomputed only when `parlin`
    changes from one pixel to the next. For a (line, element) grid
    flattened in C order -- lines varying slowest -- that is once per
    line group instead of once per pixel; any other ordering is still
    correct, just without the saving.
    """
    n = xlin.shape[0]
    lat = np.empty(n, dtype=np.float64)
    lon = np.empty(n, dtype=np.float64)

    have_line = False
    last_parlin = 0.0
    samtim = rot = ct = st = 0.0
    sat = (0.0, 0.0, 0.0)

    for i in range(n):
        parlin = (np.rint(xlin[i]) - 1.0) // p.numsen + 1.0
        if (not have_line) or parlin != last_parlin:
            have_line = True
            last_parlin = parlin
            samtim, sat, rot, ct, st = _scan_line_state(parlin, p)

        ylin = (xlin[i] - p.piclin) * p.radlin
        yele = (xele[i] - p.picele + p.gamma + p.gamdot * samtim) * p.radele - rot
        hit, point = _intersect_earth(sat, _line_of_sight(ylin, yele, p), p)
        if hit:
            lat[i], lon[i] = _geodetic_latlon(point, ct, st, p)
        else:
            lat[i] = np.nan
            lon[i] = np.nan
    return lat, lon



class GOESNav(AreaNav):
    """Navigation for pre-GVAR SMS/GOES-1..7 VISSR/VAS AREA files (nav type "GOES").

    Port of edu.wisc.ssec.mcidas.GOESnav (itself a port of the McIDAS-X
    nvxgoes codicil), with the per-pixel earth location compiled by numba
    when it is installed. The image-coordinate setup is the usual AreaNav
    one: call :meth:`setImageStart`, :meth:`setRes`, :meth:`setStart` and
    :meth:`setMag` (``AreaFile.navigation`` does this for you).

    ``toLatLon``/``toLinEle`` take and return ``[[elements], [lines]]`` /
    ``[[lats], [lons]]`` lists like the other navigation classes;
    :meth:`to_latlon` and :meth:`to_lin_ele` are the array versions.
    """

    isEastPositive = True

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        """Set up the navigation from the nav block words.

        Requires a nav block with real, populated orbital elements.

        Args:
            navblock: Raw nav-block words as signed 32-bit ints (0-based;
                ``navblock[0]`` is the 4 ASCII bytes ``GOES``).
            auxblock: Unused, kept for the AreaNav interface.
            **kwargs: ``byte_order`` ('>' or '<') and ``int_format`` as
                passed by :class:`AreaNav`, which also reads the nav type
                (``GOES``) from the first word.

        Raises:
            ValueError: the nav type is not ``GOES``.
        """
        if self.navtype.strip() != self.GOES:
            raise ValueError(f'Invalid navigation type: {self.navtype!r}')
        iarr = np.asarray(navblock, dtype=np.int64)
        _validate_nav_words(iarr)

        self.navday = int(iarr[1]) % 100000
        self._set_constants()
        self._set_orbit(iarr)
        self._set_scan_geometry(iarr)
        self._set_attitude(iarr)
        self._set_spin_axis(iarr)
        self._set_timing(iarr)
        self._satvec_init()

    def _set_constants(self):
        """Set the earth model and earth-rotation constants."""
        self.emega = 0.26251617
        self.ab = 40546851.22
        self.asq = 40683833.48
        self.bsq = 40410330.18
        self.r = 6371.221
        self.rdpdg = 1.745329252e-02
        self.bsq_over_asq = self.bsq / self.asq
        self.rsq = self.r ** 2

    def _set_orbit(self, iarr):
        """Set the Kepler orbital elements and the orbit epoch from the nav block."""
        ietimy = _icon1(int(iarr[4]))
        ietimh = 100 * (int(iarr[5]) // 100) + round(0.6 * (int(iarr[5]) % 100))
        self.semima = iarr[6] / 100.0
        self.oeccen = iarr[7] / 1000000.0
        self.orbinc = iarr[8] / 1000.0
        xmeana = iarr[9] / 1000.0
        self.perhel = iarr[10] / 1000.0
        self.asnode = iarr[11] / 1000.0
        self.ietimy, self.ietimh = _epoch(ietimy, ietimh, _anomaly_hours(self.semima, self.oeccen, xmeana))

    def _set_scan_geometry(self, iarr):
        """Set the spin-scan geometry: picture center, spin rate and angles per line/element."""
        piclin = float(iarr[14])
        if iarr[14] >= 1000000:
            piclin = piclin / 10000.0
        self.piclin = piclin

        spinra = iarr[15] / 1000.0
        if spinra < 300.0:
            spinra = 60000.0 / spinra
        self.tmpscl = spinra / 3600000.0

        deglin = utils.mcPI2F(int(iarr[16]))
        lintot = int(iarr[17])
        degele = utils.mcPI2F(int(iarr[18]))
        ieltot = int(iarr[19])
        self.numsen = max((lintot // 100000) % 100, 1)
        totlin = self.numsen * (lintot % 100000)
        self.radlin = self.rdpdg * deglin / (totlin - 1.0)
        self.radele = self.rdpdg * degele / (ieltot - 1.0)
        self.picele = (1.0 + ieltot) / 2.0

    def _set_attitude(self, iarr):
        """Set the attitude rotation matrix from pitch, yaw, roll and skew."""
        cpitch = self.rdpdg * utils.mcPI2F(int(iarr[20]))
        cyaw = self.rdpdg * utils.mcPI2F(int(iarr[21]))
        croll = self.rdpdg * utils.mcPI2F(int(iarr[22]))
        skew = 0.0 if utils.is_mcmissing(iarr[28]) else iarr[28] / 100000.0

        pskew = np.arctan2(skew, self.radlin / self.radele)
        stp, ctp = np.sin(cpitch), np.cos(cpitch)
        sty, cty = np.sin(cyaw - pskew), np.cos(cyaw - pskew)
        str_, ctr = np.sin(croll), np.cos(croll)
        self.rotm11 = ctr * ctp
        self.rotm13 = sty * str_ * ctp + cty * stp
        self.rotm21 = -str_
        self.rotm23 = sty * ctr
        self.rotm31 = -ctr * stp
        self.rotm33 = cty * ctp - sty * str_ * stp
        self.rfact = self.rotm31 ** 2 + self.rotm33 ** 2
        self.roasin = np.arctan2(self.rotm31, self.rotm33)

    def _set_spin_axis(self, iarr):
        """Set the spin-axis rotation matrix from the declination and right ascension."""
        dec = utils.mcPI2F(int(iarr[12])) * self.rdpdg
        sindec, cosdec = np.sin(dec), np.cos(dec)
        ras = utils.mcPI2F(int(iarr[13])) * self.rdpdg
        sinras, cosras = np.sin(ras), np.cos(ras)
        self.b11 = -sinras
        self.b12 = cosras
        self.b13 = 0.0
        self.b21 = -sindec * cosras
        self.b22 = -sindec * sinras
        self.b23 = cosdec
        self.b31 = cosdec * cosras
        self.b32 = cosdec * sinras
        self.b33 = sindec

    def _set_timing(self, iarr):
        """Set the earth-rotation reference, the picture time and the scan line times."""
        # navday has a two digit year; as in the year counted from 1900 that timdif takes, 00 to 29 mean 2000 to 2029
        navday = self.navday + 100000 if self.navday // 1000 < 30 else self.navday
        raha = utils.timdif(74001, 0, navday, 0) * 1.00273791 / 4.0 + 100.26467
        self.xref = (raha % 360.0) * self.rdpdg
        self.pictim = utils.mcPI2F(int(iarr[2]))
        self.gamma = float(iarr[38]) / 100.0
        self.gamdot = float(iarr[39]) / 100.0
        self._set_scan_times(iarr)

    def _set_scan_times(self, iarr):
        """Set the first/last scan line numbers and times."""
        if iarr[30] > 0 and _has_beta_scan_times(int(iarr[1]) // 100000):
            self.scan1 = float(iarr[30])
            self.time1 = utils.mcPI2F(int(iarr[31]))
            self.scan2 = float(iarr[34])
            self.time2 = utils.mcPI2F(int(iarr[35]))
        else:
            self.scan1 = 1.0
            self.time1 = self.pictim
            self.scan2 = float(int(iarr[17]) % 100000)
            self.time2 = self.time1 + self.scan2 * self.tmpscl

    def _satvec_init(self):
        """Precompute the orbital-plane basis vectors used by _satvec().

        Only called for the normal Kepler-propagated constructor.
        """
        rdpdg = np.pi / 180.0
        re = 6378.388
        gracon = 0.07436574

        o = rdpdg * self.orbinc
        p = rdpdg * self.perhel
        a = rdpdg * self.asnode
        so, co = np.sin(o), np.cos(o)
        sp, cp = np.sin(p) * self.semima, np.cos(p) * self.semima
        sa, ca = np.sin(a), np.cos(a)
        self._px = cp * ca - sp * sa * co
        self._py = cp * sa + sp * ca * co
        self._pz = sp * so
        self._qx = -sp * ca - cp * sa * co
        self._qy = -sp * sa + cp * ca * co
        self._qz = cp * so
        self._srome2 = np.sqrt(1.0 - self.oeccen) * np.sqrt(1.0 + self.oeccen)
        self._xmmc = gracon * re * np.sqrt(re / self.semima) / self.semima

        iey = (self.ietimy // 1000) % 100
        ied = self.ietimy % 1000
        iefac = (iey - 1) // 4 + 1
        de = 365 * (iey - 1) + iefac + ied - 1
        te = 1440.0 * de + 60.0 * utils.mcPI2F(self.ietimh)

        inavy = (self.navday // 1000) % 100
        inavd = self.navday % 1000
        infac = (inavy - 1) // 4 + 1
        dnav = 365 * (inavy - 1) + infac + inavd - 1

        self._tdife = dnav * 1440.0 - te
        self._epsiln = 1.0e-8

    def _satvec(self, samtim):
        """Return the satellite position (x, y, z) at time ``samtim``.

        ``samtim`` may be a numpy array; the result is ECI-ish arrays
        (Earth-center-to-satellite, in the pre-earth-rotation frame that
        to_latlon()/get_subpoint() then rotate by (emega*samtim+xref)).

        Kepler's-equation solve from real orbital elements (fixed-point
        iteration, matching the Java's plain loop).
        """
        samtim = np.asarray(samtim, dtype=np.float64)

        timsam = samtim * 60.0
        diftim = self._tdife + timsam
        xmanom = self._xmmc * diftim
        ecanm1 = xmanom.copy()
        ecanom = ecanm1
        for _ in range(20):
            ecanom = xmanom + self.oeccen * np.sin(ecanm1)
            if np.all(np.abs(ecanom - ecanm1) < self._epsiln):
                ecanm1 = ecanom
                break
            ecanm1 = ecanom
        xomega = np.cos(ecanom) - self.oeccen
        yomega = self._srome2 * np.sin(ecanom)
        x = xomega * self._px + yomega * self._qx
        y = xomega * self._py + yomega * self._qy
        z = xomega * self._pz + yomega * self._qz
        return x, y, z

    def _nxyzll(self, x, y, z):
        """Convert earth-fixed x, y, z to geodetic (lat, lon) in degrees, with lon positive West."""
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.arctan(z / np.sqrt(x * x + y * y))
            lat = np.arctan2(self.asq * np.sin(a), self.bsq * np.cos(a)) / self.rdpdg
            lon = -np.arctan2(y, x) / self.rdpdg
        bad = (x == 0.0) & (y == 0.0)
        lat = np.where(bad, np.nan, lat)
        lon = np.where(bad, np.nan, lon)
        return lat, lon

    def _area_to_image(self, line, elem):
        """AREAnav.areaCoordToImageCoord, unflipped case."""
        img_line = self.startImageLine + (self.resLine * (line - self.startLine)) / self.magLine
        img_elem = self.startImageElement + (self.resElement * (elem - self.startElement)) / self.magElement
        return img_line, img_elem

    def _image_to_area(self, line, elem):
        """AREAnav.imageCoordToAreaCoord, unflipped case."""
        area_line = self.startLine + (self.magLine * (line - self.startImageLine)) / self.resLine
        area_elem = self.startElement + (self.magElement * (elem - self.startImageElement)) / self.resElement
        return area_line, area_elem

    def _kernel_params(self):
        """Bundle the scalar constants _to_latlon_kernel() needs."""
        return _KernelParams(
            numsen=float(self.numsen), tmpscl=float(self.tmpscl),
            pictim=float(self.pictim), piclin=float(self.piclin),
            radlin=float(self.radlin), radele=float(self.radele),
            picele=float(self.picele), gamma=float(self.gamma),
            gamdot=float(self.gamdot),
            b11=float(self.b11), b12=float(self.b12), b13=float(self.b13),
            b21=float(self.b21), b22=float(self.b22), b23=float(self.b23),
            b31=float(self.b31), b32=float(self.b32), b33=float(self.b33),
            rotm11=float(self.rotm11), rotm13=float(self.rotm13),
            rotm21=float(self.rotm21), rotm23=float(self.rotm23),
            rotm31=float(self.rotm31), rotm33=float(self.rotm33),
            bsq_over_asq=float(self.bsq_over_asq), asq=float(self.asq),
            bsq=float(self.bsq), emega=float(self.emega),
            xref=float(self.xref), rdpdg=float(self.rdpdg),
            tdife=float(self._tdife), xmmc=float(self._xmmc),
            oeccen=float(self.oeccen), srome2=float(self._srome2),
            epsiln=float(self._epsiln),
            px=float(self._px), py=float(self._py), pz=float(self._pz),
            qx=float(self._qx), qy=float(self._qy), qz=float(self._qz),
        )

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates) to (lat, lon) in degrees.

        East positive / North positive. NaN where the line of sight misses
        the earth ellipsoid. Accepts any broadcastable pair of arrays and
        returns arrays of the broadcast shape.
        """
        line, elem = np.broadcast_arrays(
            np.asarray(line, dtype=np.float64),
            np.asarray(elem, dtype=np.float64),
        )
        shape = line.shape
        xlin, xele = self._area_to_image(line, elem)
        lat, lon = _to_latlon_kernel(
            np.ascontiguousarray(xlin).ravel(),
            np.ascontiguousarray(xele).ravel(),
            self._kernel_params(),
        )
        return lat.reshape(shape), lon.reshape(shape)

    def get_subpoint(self):
        """Return the satellite nadir (lat, lon) in degrees, east positive.

        Evaluated at time `time1` (nominal image start time, or first-beta
        scan time for VAS-era files). Used by get_nadir_sampling() to center
        the uniform-sampling grid, and a cheap cross-check of the orbital
        solution.
        """
        samtim = self.time1
        satx, saty, satz = self._satvec(np.asarray(samtim))
        ct = np.cos(self.emega * samtim + self.xref)
        st = np.sin(self.emega * samtim + self.xref)
        x1 = ct * satx + st * saty
        y1 = -st * satx + ct * saty
        lat, lon = self._nxyzll(x1, y1, satz)
        return float(lat), float(-lon)  # East positive

    def get_nadir_sampling(self):
        """Return the sub-satellite point, altitude and nadir pixel spacing.

        The spacing is that of the AREA grid this object was built for.

        Returns a dict with ``sub_lon`` / ``sub_lat`` (degrees, east/north
        positive), ``altitude`` (metres above the equatorial radius, at
        the nominal image time) and ``line_step`` / ``elem_step`` (metres
        between neighbouring AREA lines / elements at nadir). The steps
        come from the scan angle per full-resolution line/element
        (``radlin`` / ``radele``) scaled by the AREA directory's
        line/element resolution factors.
        """
        sub_lat, sub_lon = self.get_subpoint()
        satx, saty, satz = self._satvec(np.asarray(self.time1))
        altitude_m = (float(np.sqrt(satx ** 2 + saty ** 2 + satz ** 2)) - _EQUATORIAL_RADIUS_KM) * 1000.0
        return {
            "sub_lon": sub_lon,
            "sub_lat": sub_lat,
            "altitude": altitude_m,
            "line_step": altitude_m * self.radlin * self.resLine / self.magLine,
            "elem_step": altitude_m * self.radele * self.resElement / self.magElement,
        }

    def getSubpoint(self):
        """Return the satellite nadir ``(lat, lon)`` in degrees (AreaNav naming)."""
        return self.get_subpoint()

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(np.asarray(linele[self.indexLine], dtype=float),
                                  np.asarray(linele[self.indexEle], dtype=float))
        return [lat, lon]

    def _nllxyz(self, lat, lon):
        """Lat/lon in degrees (north and west positive) to earth-centred x, y, z in km (Daly, 1978)."""
        ylat1 = np.arctan2(self.bsq * np.sin(self.rdpdg * lat), self.asq * np.cos(self.rdpdg * lat))
        ylon = -self.rdpdg * lon
        snlt, cslt = np.sin(ylat1), np.cos(ylat1)
        tnlt = (snlt / cslt) ** 2
        r = self.ab * np.sqrt((1.0 + tnlt) / (self.bsq + self.asq * tnlt))
        return r * cslt * np.cos(ylon), r * cslt * np.sin(ylon), r * snlt

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon (degrees, east and north positive) to ``(line, element)`` file coordinates.

        The line is always returned; the element is NaN where the point
        is not visible from the satellite, as in the Java original.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64))
        valid = np.abs(lat) <= 90.0
        x1, y1, z = self._nllxyz(np.where(valid, lat, 0.0), -np.where(valid, lon, 0.0))

        samtim = self.time1
        oldlin = None
        for i in range(2):
            xsat, ysat, zsat = self._satvec(samtim)
            xht = np.sqrt(xsat ** 2 + ysat ** 2 + zsat ** 2)
            ct, st = np.cos(self.emega * samtim + self.xref), np.sin(self.emega * samtim + self.xref)
            x = ct * x1 - st * y1
            y = st * x1 + ct * y1
            vcste1, vcste2, vcste3 = x - xsat, y - ysat, z - zsat
            vcses3 = self.b31 * vcste1 + self.b32 * vcste2 + self.b33 * vcste3
            znorm = np.sqrt(vcste1 ** 2 + vcste2 ** 2 + vcste3 ** 2)
            x3 = vcses3 / znorm
            umv = np.arctan2(x3, np.sqrt(self.rfact - x3 ** 2)) - self.roasin
            xlin = self.piclin - umv / self.radlin
            if i == 0:
                samtim = self.time2
                oldlin = xlin

        scnnum = ((oldlin + xlin) / 2.0 - 1.0) / self.numsen
        scnfrc = (scnnum - self.scan1) / (self.scan2 - self.scan1)
        xlin = oldlin + scnfrc * (xlin - oldlin)
        samtim = self.time1 + self.tmpscl * (scnnum - self.scan1)
        xsat, ysat, zsat = self._satvec(samtim)
        cosa = x * xsat + y * ysat + z * zsat
        ctst = 0.0001 * self.r * xht + self.rsq

        xsats1 = self.b11 * xsat + self.b12 * ysat + self.b13 * zsat
        ysats2 = self.b21 * xsat + self.b22 * ysat + self.b23 * zsat
        ct, st = np.cos(self.emega * samtim + self.xref), np.sin(self.emega * samtim + self.xref)
        x = ct * x1 - st * y1
        y = st * x1 + ct * y1
        vcste1, vcste2, vcste3 = x - xsat, y - ysat, z - zsat
        vcses1 = self.b11 * vcste1 + self.b12 * vcste2 + self.b13 * vcste3
        vcses2 = self.b21 * vcste1 + self.b22 * vcste2 + self.b23 * vcste3
        vcses3 = self.b31 * vcste1 + self.b32 * vcste2 + self.b33 * vcste3
        xnorm = np.sqrt(vcste1 ** 2 + vcste2 ** 2 + vcste3 ** 2 - vcses3 ** 2)
        ynorm = np.sqrt(xsats1 ** 2 + ysats2 ** 2)
        znorm = np.sqrt(vcste1 ** 2 + vcste2 ** 2 + vcste3 ** 2)
        x3 = vcses3 / znorm
        umv = np.arctan2(x3, np.sqrt(self.rfact - x3 ** 2)) - self.roasin
        u = self.rotm11 * np.cos(umv) + self.rotm13 * np.sin(umv)
        v = self.rotm21 * np.cos(umv) + self.rotm23 * np.sin(umv)
        with np.errstate(invalid="ignore", divide="ignore"):
            xele = self.picele + np.arcsin((xsats1 * vcses2 - ysats2 * vcses1) / (xnorm * ynorm)) / self.radele
        xele = xele + np.arctan2(v, u) / self.radele - self.gamma - self.gamdot * samtim

        xlin = np.where(valid, xlin, np.nan)
        xele = np.where(valid & (cosa >= ctst), xele, np.nan)
        return self._image_to_area(xlin, xele)

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` file coordinates."""
        line, elem = self.to_lin_ele(np.asarray(latlon[self.indexLat], dtype=float),
                                     np.asarray(latlon[self.indexLon], dtype=float))
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out


class RECTNav(AreaNav):
    """Navigation for rectangular (equirectangular, "plate carree") latitude/longitude AREA files, nav type RECT.

    Port of ``edu.wisc.ssec.mcidas.RECTnav``. Image line and element are linear in latitude and longitude.
    """

    labels = {1: 'test',
              2: 'a particular image row number',
              3: 'latitude corresponding to word 2, degrees x10000',
              4: 'a particular image column number',
              5: 'longitude corresponding to word 4, degrees x10000',
              6: 'latitude degrees/image line, degrees x10000',
              7: 'longitude degrees/image line, degrees x10000',
              8: 'radius of the planet, meters',
              9: 'eccentricity of the planet, x1000000',
              10: 'coordinate type, >= 0 planetodetic, < 0 planetocentric',
              11: 'longitude convention, >= 0 west positive, < 0 west negative'
              }

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        inavblock = navblock
        self.itype = 2
        self.iwest = 1 if inavblock[10] >= 0 else -1

        self.xrow = inavblock[1]
        self.xcol = inavblock[3]
        # words 12 to 15 are the powers of ten the values above are scaled by; 0 means the default, 4
        self.zslat = inavblock[2] / 10. ** (inavblock[11] or 4)
        self.zslon = inavblock[4] / 10. ** (inavblock[12] or 4)
        self.zdlat = float(inavblock[5]) / 10. ** (inavblock[13] or 4)
        self.zdlon = float(inavblock[6]) / 10. ** (inavblock[14] or 4)
        if self.xcol == 1:
            self.zslon = self.zslon - 180.0 * self.iwest

    def to_latlon(self, line, elem, lon_circular=True):
        """Convert line/element (file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        NaN where the latitude is outside +-90, or the longitude is more than 180 degrees from the reference
        longitude. With ``lon_circular`` longitudes are wrapped into -180 to 180.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        xldif = self.xrow - image_line
        if self.xcol == 1:
            xlon = self.zslon + 180 * self.iwest - self.iwest * (image_elem - self.xcol) * self.zdlon
        else:
            xlon = self.zslon + self.iwest * (self.xcol - image_elem) * self.zdlon
        xlat = self.zslat + xldif * self.zdlat
        with np.errstate(invalid="ignore"):
            xlat = np.where(np.abs(xlat) > 90, np.nan, xlat)
            xlon = np.where((xlon > self.zslon + 180) | (xlon < self.zslon - 180), np.nan, xlon)
            if lon_circular:
                xlon = np.where(xlon < -180, xlon + 360, xlon)
                xlon = np.where(xlon > 180, xlon - 360, xlon)
        invalid = np.isnan(xlat) | np.isnan(xlon)
        lat = np.where(invalid, np.nan, xlat)
        lon = np.where(invalid, np.nan, -xlon if self.iwest == 1 else xlon)
        return lat, lon

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (any shape, broadcast together) to ``(line, element)`` in file coordinates."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        xlon = -lon if self.iwest == 1 else lon
        with np.errstate(invalid="ignore"):
            xlon = np.where(xlon > self.zslon + 180, xlon - 360, np.where(xlon < self.zslon - 180, xlon + 360, xlon))
        xlin = self.xrow - (lat - self.zslat) / self.zdlat
        if self.xcol == 1:
            xele = self.xcol - (xlon - self.zslon - 180 * self.iwest) / (self.zdlon * self.iwest)
        else:
            xele = self.xcol - (xlon - self.zslon) / (self.zdlon * self.iwest)
        return self._image_to_area(xlin, xele)

    def toLatLon(self, linele=None, lon_circular=True):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle], lon_circular)
        out = [None, None]
        out[self.indexLat], out[self.indexLon] = lat, lon
        return out

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def __str__(self):
        s = ''
        s += 'itype %i \n' % self.itype
        s += 'xrow %i \n' % self.xrow
        s += 'xcol %i \n' % self.xcol
        s += 'iwest %i \n' % self.iwest
        s += 'zslat %.6f \n' % self.zslat
        s += 'zslon %.6f \n' % self.zslon
        s += 'zdlat %.6f \n' % self.zdlat
        s += 'zdlon %.6f \n' % self.zdlon
        return s


_CDR = math.pi / 180.0
_CRD = 180.0 / math.pi


_F32 = np.float32


def _unit(v):
    """McIDAS mg1200: the vectors along the first axis scaled to length 1 (the zero vector stays zero)."""
    length = np.sqrt((v * v).sum(axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(length == 0.0, 0.0, v / length)


def _cross(a, b):
    """McIDAS mg1210."""
    return np.cross(a, b, axis=0)


def _unit_cross(a, b):
    """McIDAS mg1220."""
    return _unit(_cross(a, b))


def _angle(a, b):
    """McIDAS mg1230: the angle between two vectors, 0 for a zero vector."""
    dot = (a * b).sum(axis=0)
    squares = (a * a).sum(axis=0) * (b * b).sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        cosine = dot / np.sqrt(squares)
        cosine = np.where((cosine > 1.0) & (cosine - 1.0 < 0.000001), 1.0, cosine)
        return np.where(squares == 0.0, 0.0, np.arccos(cosine))


class GMSXNav(AreaNav):
    """Navigation of GMS stretched VISSR data (``GMSX``), a numpy port of the ``GMSXnav`` class of VisAD.

    VisAD ported it from McIDAS' nvxgmsx.dlm. The orbit and attitude block is decoded when the object is made, and
    ``to_latlon`` and ``to_lin_ele`` work on arrays. Like the Java, they use the visible channel's frame (mode 1):
    the infrared images of GMS are addressed in the same line and element numbers, at a lower resolution.
    """

    HPAI = math.pi / 2.0
    DPAI = math.pi * 2.0
    EA = 6378136.0
    EF = 1.0 / 298.257

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        navtype = struct.unpack('{byte_order:s}4s'.format(byte_order=self.byte_order),
                                struct.pack('{byte_order:s}{format_str:s}'.format(byte_order=self.byte_order,
                                                                                 format_str=self.int_format),
                                            navblock[self.STTYPE]))[0]
        if navtype.decode(errors='replace') != self.GMSX:
            raise Exception(f'Invalid navigation type {navtype}')

        # the data words are the ones between the text words at the start of each 128 word piece of the block:
        # words 1 to 126, then 127 words from each of 128, 256, 384 and 512
        words = np.asarray(navblock, dtype=np.int64)
        if words.size < 639:
            raise ValueError(f'A GMSX navigation block has 640 words, not {words.size}')
        pieces = [words[1:127]] + [words[start:start + 127] for start in (128, 256, 384, 512)]
        self.resLin = np.zeros(4, dtype=np.float32)
        self.resEle = np.zeros(4, dtype=np.float32)
        self.rlic = np.zeros(4, dtype=np.float32)
        self.relmfc = np.zeros(4, dtype=np.float32)
        self.senssu = np.zeros(4, dtype=np.float32)
        self.rline = np.zeros(4, dtype=np.float32)
        self.relem = np.zeros(4, dtype=np.float32)
        self.vmis = np.zeros(3, dtype=np.float32)
        self.elmis = np.zeros((3, 3), dtype=np.float32)
        self.orbt1 = np.zeros((35, 8), dtype=np.float64)
        self.atit = np.zeros((10, 10), dtype=np.float64)
        # The block is a stream of bytes the producer wrote, not integers. VisAD takes the bytes of each word most
        # significant first, which is right when the words were read big endian. Written by a little endian machine
        # the words come out swapped and the values are nonsense, so the other order is the one to use then.
        for order in ('>', '<'):
            data = (np.concatenate(pieces) & 0xFFFFFFFF).astype(order + 'u4').tobytes()
            self.bParms = np.zeros(3200, dtype=np.uint8)
            self.bParms[:len(data)] = np.frombuffer(data, dtype=np.uint8)
            self.decOABlock(form=0)
            if abs(self.subLat) <= 90.0 and abs(self.subLon) <= 360.0 and 0.0 < self.dspin < 1.0e4:
                break
        else:  # nothing plausible (an empty block, say): keep VisAD's reading
            data = (np.concatenate(pieces) & 0xFFFFFFFF).astype('>u4').tobytes()
            self.bParms[:len(data)] = np.frombuffer(data, dtype=np.uint8)
            self.decOABlock(form=0)

    def sv01000(self, offset, size, power):
        """Scaled integer R*size.power at ``offset`` of the block: sign and magnitude, big endian, over 10**power."""
        raw = bytes(self.bParms[offset:offset + size])
        magnitude = int.from_bytes(raw, 'big') & ((1 << (8 * size - 1)) - 1)
        value = magnitude / 10.0 ** power
        return -value if raw[0] & 0x80 else value

    def decOABlock(self, form=0):
        """Decode the orbit and attitude block (``form`` 0 is the short form, 1 the long one).

        The offsets are those of GMSXnav, which counts the sub-blocks from 0 but starts at ``(i - 1) * stride``.
        """
        sv = self.sv01000
        self.dtims = sv(0, 6, 8)
        self.dspin = sv(240, 6, 8)
        self.resLin[:] = [sv(6, 4, 8)] + [sv(10, 4, 8)] * 3
        self.resEle[:] = [sv(14, 4, 10)] + [sv(18, 4, 10)] * 3
        self.rlic[:] = [sv(22, 4, 4), sv(26, 4, 4), sv(110, 4, 4), sv(114, 4, 4)]
        self.relmfc[:] = [sv(30, 4, 4), sv(34, 4, 4), sv(118, 4, 4), sv(122, 4, 4)]
        self.senssu[:] = [sv(38, 4, 0)] + [sv(42, 4, 0)] * 3
        self.rline[:] = [sv(46, 4, 0)] + [sv(50, 4, 0)] * 3
        self.relem[:] = [sv(54, 4, 0)] + [sv(58, 4, 0)] * 3
        self.vmis[:] = [sv(62, 4, 10), sv(66, 4, 10), sv(70, 4, 10)]
        # misalignment matrix, column by column
        for k, (row, column, power) in enumerate([(0, 0, 7), (1, 0, 10), (2, 0, 10), (0, 1, 10), (1, 1, 7),
                                                  (2, 1, 10), (0, 2, 10), (1, 2, 10), (2, 2, 7)]):
            self.elmis[row, column] = sv(74 + 4 * k, 4, power)
        self.subLon = np.float32(sv(198, 6, 6))
        self.subLat = np.float32(sv(204, 6, 6))
        for i in range(10):
            j = (i - 1) * 64 + 256 if form == 1 else (i - 1) * 48 + 256
            self.atit[0, i] = sv(j, 6, 8)
            self.atit[2, i] = sv(j + 12, 6, 8)
            self.atit[3, i] = sv(j + 18, 6, 11)
            self.atit[4, i] = sv(j + 24, 6, 8)
            self.atit[5, i] = sv(j + 30, 6, 8)
        for i in range(8):
            j = (i - 1) * 256 + 896 if form == 1 else (i - 1) * 200 + 736
            self.orbt1[0, i] = sv(j, 6, 8)
            self.orbt1[8, i] = sv(j + 48, 6, 6)
            self.orbt1[9, i] = sv(j + 54, 6, 6)
            self.orbt1[10, i] = sv(j + 60, 6, 6)
            self.orbt1[14, i] = sv(j + 84, 6, 8)
            self.orbt1[17, i] = sv(j + 102, 6, 8)
            self.orbt1[18, i] = sv(j + 108, 6, 8)
            # nutation and precession matrix, column by column
            for k, (offset, power) in enumerate([(128, 12), (134, 14), (140, 14), (146, 14), (152, 12),
                                                 (158, 16), (164, 12), (170, 16), (176, 12)]):
                self.orbt1[19 + k, i] = sv(j + offset, 6, power)

    def _orbit_and_attitude(self, rtim):
        """Satellite position, spin axis and sun direction at the times ``rtim`` (mg1100 and mg1110).

        Returns ``beta, sat, sp, ss``; NaN where the time is outside the orbit or attitude predictions
        (VisAD silently keeps the values of the previous call there).
        """
        n = rtim.size
        orbit_times, atit_times = self.orbt1[0], self.atit[0]
        sat = np.full((3, n), nan)
        sitagt = np.full(n, nan)
        sunalp = np.full(n, nan)
        sundel = np.full(n, nan)
        npa = np.full((3, 3, n), nan)
        found = np.zeros(n, dtype=bool)
        o = self.orbt1
        for i in range(7):
            use = ~found & (rtim > orbit_times[i]) & (rtim < orbit_times[i + 1])
            if not use.any():
                continue
            found |= use
            delt = (rtim[use] - orbit_times[i]) / (orbit_times[i + 1] - orbit_times[i])
            for axis, row in enumerate((8, 9, 10)):
                sat[axis, use] = o[row, i] + (o[row, i + 1] - o[row, i]) * delt
            gst_step = o[14, i + 1] - o[14, i]
            if gst_step < 0.0:
                gst_step += 360.0
            sitagt[use] = (o[14, i] + gst_step * delt) * _CDR
            sun_step = o[17, i + 1] - o[17, i]
            if sun_step > 0.0:
                sun_step -= 360.0
            sunalp[use] = (o[17, i] + sun_step * delt) * _CDR
            sundel[use] = (o[18, i] + (o[18, i + 1] - o[18, i]) * delt) * _CDR
            for k, (row, column) in enumerate([(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)]):
                npa[row, column, use] = o[19 + k, i]

        beta = np.full(n, nan)
        attalp = np.full(n, nan)
        attdel = np.full(n, nan)
        found = np.zeros(n, dtype=bool)
        a = self.atit
        for i in range(9):
            use = ~found & (rtim >= atit_times[i]) & (rtim < atit_times[i + 1])
            if not use.any():
                continue
            found |= use
            delt = (rtim[use] - atit_times[i]) / (atit_times[i + 1] - atit_times[i])
            attalp[use] = a[2, i] + (a[2, i + 1] - a[2, i]) * delt
            attdel[use] = a[3, i] + (a[3, i + 1] - a[3, i]) * delt
            beta_step = a[4, i + 1] - a[4, i]
            if beta_step > 0.0:
                beta_step -= 360.0 * _CDR
            beta[use] = a[4, i] + beta_step * delt

        cos_del = np.cos(attdel)
        att1 = np.array([np.sin(attdel), cos_del * -np.sin(attalp), cos_del * np.cos(attalp)])
        att2 = np.einsum('ijn,jn->in', npa, att1)
        sin_gst, cos_gst = np.sin(sitagt), np.cos(sitagt)
        att3 = np.array([cos_gst * att2[0] + sin_gst * att2[1], -sin_gst * att2[0] + cos_gst * att2[1], att2[2]])
        sp = _unit(att3)
        cos_sundel = np.cos(sundel)
        ss = np.array([cos_sundel * np.cos(sunalp), cos_sundel * np.sin(sunalp), np.sin(sundel)])
        return beta, sat, sp, ss

    def _spin_axes(self, beta, sp, ss):
        """The unit vectors ``sx`` and ``sy`` of the VISSR frame, with ``sp`` the spin axis."""
        sw1 = _unit_cross(sp, ss)
        sw2 = _unit_cross(sw1, sp)
        sx = _unit(sw1 * np.sin(beta) + sw2 * np.cos(beta))
        return sx, _unit_cross(sp, sx)

    def _scan_time(self, line, elem):
        """Time (MJD) at which the VISSR scanned image ``line`` and ``elem``; each sensor takes a line of a scan."""
        sens, rsamp = _F32(self.senssu[0]), _F32(self.resEle[0])
        whole = np.rint(((line.astype(_F32) - _F32(1)) / sens).astype(float))
        fraction = (elem.astype(_F32) * rsamp).astype(float) / self.DPAI
        return (whole + fraction) / (self.dspin * 1440.0) + self.dtims

    def _image_to_latlon(self, line, elem):
        """VISSR image line and element (mode -1 of mgivsr) to latitude and longitude, NaN if the Earth is missed."""
        rstep, rsamp, rfcl, rfcp = (float(self.resLin[0]), float(self.resEle[0]), float(self.rlic[0]),
                                    float(self.relmfc[0]))
        beta, sat, sp, ss = self._orbit_and_attitude(self._scan_time(line, elem))
        sx, sy = self._spin_axes(beta, sp, ss)
        pc, ps = np.cos(rstep * (line - rfcl)), np.sin(rstep * (line - rfcl))
        qc, qs = np.cos(rsamp * (elem - rfcp)), np.sin(rsamp * (elem - rfcp))
        elmis = self.elmis.astype(float)
        sw1 = np.array([elmis[r, 0] * pc + elmis[r, 2] * ps for r in range(3)])
        sw2 = np.array([qc * sw1[0] - qs * sw1[1], qs * sw1[0] + qc * sw1[1], sw1[2]])
        sl = _unit(sx * sw2[0] + sy * sw2[1] + sp * sw2[2])
        de = (1.0 - self.EF) ** 2
        dda = de * (sl[0] ** 2 + sl[1] ** 2) + sl[2] ** 2
        ddb = de * (sat[0] * sl[0] + sat[1] * sl[1]) + sat[2] * sl[2]
        ddc = de * (sat[0] ** 2 + sat[1] ** 2 - self.EA ** 2) + sat[2] ** 2
        dd = ddb * ddb - dda * ddc
        with np.errstate(invalid='ignore', divide='ignore'):
            root = np.sqrt(dd)
            dk1, dk2 = (-ddb + root) / dda, (-ddb - root) / dda
            dk = np.where(np.abs(dk1) < np.abs(dk2), dk1, dk2)
            hit = sat + dk * sl
            lat = np.arctan(hit[2] / (de * np.sqrt(hit[0] ** 2 + hit[1] ** 2)))
            lon = np.arctan2(hit[1], hit[0])
        missed = ~((dd >= 0.0) & (dda != 0.0))
        lat = np.where(missed, nan, lat * _CRD).astype(_F32).astype(float)
        lon = np.where(missed, nan, lon * _CRD).astype(_F32).astype(float)
        return lat, lon

    def _latlon_to_image(self, lat, lon):
        """Latitude and longitude (mode 1 of mgivsr) to VISSR image line and element, NaN if not seen."""
        rstep, rsamp, rfcl, rfcp = (float(self.resLin[0]), float(self.resEle[0]), float(self.rlic[0]),
                                    float(self.relmfc[0]))
        sens = _F32(self.senssu[0])
        n = lat.size
        vmis = self.vmis.astype(float)
        dlat, dlon = lat.astype(_F32).astype(float) * _CDR, lon.astype(_F32).astype(float) * _CDR
        ee = 2.0 * self.EF - self.EF * self.EF
        en = self.EA / np.sqrt(1.0 - ee * np.sin(dlat) ** 2)
        stn1 = np.array([en * np.cos(dlat) * np.cos(dlon), en * np.cos(dlat) * np.sin(dlon),
                         (en * (1.0 - ee)) * np.sin(dlat)])
        with np.errstate(invalid='ignore', divide='ignore'):
            rio = (rfcl - np.arctan(np.sin(dlat) / (6.610689 - np.cos(dlat))) / rstep).astype(_F32)
            rtim = self.dtims + (rio / sens).astype(float) / 1440.0 / self.dspin
        ri = np.full(n, nan)
        rj = np.full(n, nan)
        active = np.isfinite(rtim)
        for _ in range(100):
            if not active.any():
                break
            index = np.flatnonzero(active)
            beta, sat, sp, ss = self._orbit_and_attitude(rtim[index])
            sx, sy = self._spin_axes(beta, sp, ss)
            sl = _unit(stn1[:, index] - sat)
            sw2 = _cross(sp, sl)
            sw3 = _cross(sy, sw2)
            tp = _angle(sy, sw2)
            tp = np.where((sp * sw3).sum(axis=0) < 0.0, -tp, tp)
            tl = _angle(sp, sl)
            new_i = ((self.HPAI - tl).astype(_F32) / _F32(rstep) + _F32(rfcl) - _F32(vmis[1] / rstep)).astype(float)
            new_j = (tp / rsamp + rfcp + vmis[2] / rsamp - (self.HPAI - tl) * math.tan(vmis[0]) / rsamp).astype(_F32)
            ri[index], rj[index] = new_i, new_j.astype(float)
            moved = np.abs(new_i - rio[index]) >= 1.0
            ok = np.isfinite(new_i) & np.isfinite(new_j)
            again = index[moved & ok]
            fraction = (new_j[moved & ok].astype(_F32) * _F32(rsamp)).astype(float) / self.DPAI
            whole = np.rint(((new_i[moved & ok].astype(_F32) - _F32(1)) / sens).astype(float))
            rtim[again] = (whole + fraction) / (self.dspin * 1440.0) + self.dtims
            rio[again] = new_i[moved & ok].astype(_F32)
            active = np.zeros(n, dtype=bool)
            active[again] = True
        else:
            ri[active] = rj[active] = nan  # did not settle
        rftl, rftp = float(_F32(self.rline[0] + 0.5)), float(_F32(self.relem[0] + 0.5))
        with np.errstate(invalid='ignore'):
            outside = ~((ri >= 0) & (ri <= rftl) & (rj >= 0) & (rj <= rftp))
        return np.where(outside, nan, ri), np.where(outside, nan, rj)

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        East longitude is positive. NaN for the side of the Earth the satellite does not see, and where the line of
        sight misses the Earth.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        lat, lon = self._image_to_latlon(np.ravel(image_line).astype(float), np.ravel(image_elem).astype(float))
        lon = np.where(lon > 180, lon - 360, lon)
        lon = np.where(lon < -180, lon + 360, lon)
        with np.errstate(invalid='ignore'):
            hidden = (np.abs(lon) > 180) | ((-lon > 90 - self.subLon) & (-lon < 270 - self.subLon))
        lat, lon = np.where(hidden, nan, lat), np.where(hidden, nan, lon)
        return lat.reshape(line.shape), lon.reshape(line.shape)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates. NaN where the point is not seen from the satellite. A longitude
        outside -180 to 180 is wrapped into it (VisAD rejects it).
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        flat_lat, flat_lon = np.ravel(lat).astype(float), np.ravel(lon).astype(float)
        flat_lon = np.where(flat_lon > 180.0, flat_lon - 360.0, flat_lon)
        flat_lon = np.where(flat_lon < -180.0, flat_lon + 360.0, flat_lon)
        with np.errstate(invalid='ignore'):
            usable = (np.abs(flat_lat) <= 90.0) & (np.abs(flat_lon) <= 180.0) \
                & ~((-flat_lon > 90 - self.subLon) & (-flat_lon < 270 - self.subLon))
        image_line = np.full(flat_lat.shape, nan)
        image_elem = np.full(flat_lat.shape, nan)
        if usable.any():
            image_line[usable], image_elem[usable] = self._latlon_to_image(flat_lat[usable], flat_lon[usable])
        line, elem = self._image_to_area(image_line, image_elem)
        return line.reshape(lat.shape), elem.reshape(lat.shape)

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        return [lat, lon]

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def scan_time(self, line, elem):
        """Time (MJD) at which the VISSR scanned the image line and element (AREA/file coordinates)."""
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        return self._scan_time(np.ravel(image_line), np.ravel(image_elem)).reshape(line.shape)

    def getSubpoint(self):
        return float(self.subLat), float(self.subLon)




# The constants of ABINnav.java (nvxabin.dlm of McIDAS-X): the GRS 80 ellipsoid of the GOES-R fixed grid.
_ABIN_DH = 42164.16  # radius of the satellite orbit, km
_ABIN_REQ = 6378.137  # radius of the Earth at the equator, km
_ABIN_RPO = 6356.7523  # radius of the Earth at the poles, km
_ABIN_FP = 1.006803  # (equatorial / polar radius) squared, as McIDAS has it
_ABIN_D = _ABIN_DH * _ABIN_DH - _ABIN_REQ * _ABIN_REQ


class ABINNav(AreaNav):
    """Navigation for GOES-R ABI fixed grid AREA files, nav type ABIN.

    Port of ``edu.wisc.ssec.mcidas.ABINnav`` (``nvxabin.dlm`` of McIDAS-X). The image line and element give the
    ABI scan angles linearly, and the angles give the Earth location on the ellipsoid, as in the GOES-R Product
    User's Guide. Words of the nav block: 2 and 3 the line and element offsets of the scan angles and 4 and 5 their
    scale factors (radians x 1e8), 6 the subpoint longitude (degrees east x 10), 7 the base resolution.
    """

    labels = {1: 'ABIN',
              2: 'line offset of the scan angle, radians x 1e8',
              3: 'element offset of the scan angle, radians x 1e8',
              4: 'line scale factor, radians per line x 1e8',
              5: 'element scale factor, radians per element x 1e8',
              6: 'subpoint longitude, degrees east x 10',
              7: 'base resolution'}

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        if self.navtype.strip() != self.ABIN:
            raise ValueError(f'Invalid navigation type: {self.navtype!r}')
        if len(navblock) < 7:
            raise ValueError(f'The ABIN navigation block has {len(navblock)} words, 7 are needed.')
        self.loff = navblock[1] / 100000000.0
        self.coff = navblock[2] / 100000000.0
        self.lfac = navblock[3] / 100000000.0
        self.cfac = navblock[4] / 100000000.0
        self.plon = navblock[5] / 10.0
        self.bres = float(navblock[6])

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        East longitude is positive, in -180 to 180. NaN where the line of sight misses the Earth, or the input is NaN.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        dh, fp = _ABIN_DH, _ABIN_FP
        with np.errstate(invalid='ignore', divide='ignore'):
            # image coordinates are in base resolution units; the scan angles are linear in the pixels
            xlin = (image_line - (self.bres - 1) / 2.0) / self.bres
            xele = (image_elem - (self.bres - 1) / 2.0) / self.bres
            theta_goes = xlin * self.lfac + self.loff
            lamda_goes = xele * self.cfac + self.coff
            # GOES to GEOS scan angles
            theta_geos = np.arcsin(np.sin(theta_goes) * np.cos(lamda_goes))
            lamda_geos = np.arctan(np.tan(lamda_goes) / np.cos(theta_goes))
            cosx, cosy = np.cos(lamda_geos), np.cos(theta_geos)
            sinx, siny = np.sin(lamda_geos), np.sin(theta_geos)

            a = dh * cosx * cosy
            k = cosy * cosy + fp * siny * siny
            sdd = a * a - k * _ABIN_D
            misses = sdd < 0.0
            sn = (a - np.sqrt(np.where(misses, 0.0, sdd))) / k
            s1 = dh - sn * cosx * cosy
            s2 = sn * sinx * cosy
            s3 = -(sn * siny)
            sxy = np.sqrt(s1 * s1 + s2 * s2)
            lon = np.degrees(np.arctan(s2 / s1) + math.radians(self.plon))
            lat = np.degrees(np.arctan(-(fp * s3 / sxy)))
            lon = np.where(lon > 180, lon - 360.0, np.where(lon < -180, lon + 360.0, lon))
        return np.where(misses, np.nan, lat), np.where(misses, np.nan, lon)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates. NaN where the point is on the far side of the Earth. As in
        VisAD, a point just beyond the limb still gets the scan angles it would have.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        dh, req2, rpo2 = _ABIN_DH, _ABIN_REQ ** 2, _ABIN_RPO ** 2
        with np.errstate(invalid='ignore', divide='ignore'):
            geographic_lat = np.radians(lat)
            dlon = np.radians(lon) - math.radians(self.plon)
            geocentric_lat = np.arctan(rpo2 / req2 * np.tan(geographic_lat))
            cos_gc = np.cos(geocentric_lat)
            r_earth = _ABIN_RPO / np.sqrt(1.0 - (req2 - rpo2) / req2 * cos_gc * cos_gc)
            r_1 = dh - r_earth * cos_gc * np.cos(dlon)
            r_2 = -(r_earth * cos_gc * np.sin(dlon))
            r_3 = r_earth * np.sin(geocentric_lat)
            lamda = np.arcsin(-(r_2 / np.sqrt(r_1 * r_1 + r_2 * r_2 + r_3 * r_3)))
            theta = np.arctan(r_3 / r_1)
            xlin = (theta - self.loff) / self.lfac * self.bres + (self.bres - 1) / 2.0
            xele = (lamda - self.coff) / self.cfac * self.bres + (self.bres - 1) / 2.0
            far_side = r_1 > dh
        line, elem = self._image_to_area(np.where(far_side, np.nan, xlin), np.where(far_side, np.nan, xele))
        return line, elem

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        out = [None, None]
        out[self.indexLat], out[self.indexLon] = lat, lon
        return out

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def toLatLon2(self, lines=None, cols=None):
        """Array version of :meth:`toLatLon`: ``lines`` and ``cols`` (broadcast together) to ``(lat, lon)``."""
        return self.to_latlon(lines, cols)

    def toLinEle2(self, lats=None, lons=None):
        """Array version of :meth:`toLinEle`: ``lats`` and ``lons`` to ``(lines, cols)``, NaN where not visible."""
        return self.to_lin_ele(lats, lons)

    def getSubpoint(self):
        """``(lat, lon)`` of the subpoint: on the equator, at the longitude of the block (degrees east)."""
        return 0.0, float(self.plon)


# The constants of GEOSnav.java (nvxgeos.dlm of McIDAS-X): EUMETSAT's LRIT/HRIT Global Specification (CGMS 03).
_GEOS_RADPOL = 6356.5838  # radius of the Earth at the poles, km
_GEOS_RADEQ = 6378.1690  # radius of the Earth at the equator, km
_GEOS_X42 = 42164.0  # radius of the satellite orbit, km
_GEOS_FP = 1.006803  # (equatorial / polar radius) squared, as in the forward formulas
_GEOS_FP_INVERSE = 0.993243  # (polar / equatorial radius) squared, as in the inverse formulas
_GEOS_D = 1737121856.0  # X42 ** 2 - RADEQ ** 2, typed in as a constant in the Java


class GEOSNav(AreaNav):
    """Navigation for geostationary AREA files laid out as in the LRIT/HRIT specification, nav type GEOS.

    Port of ``edu.wisc.ssec.mcidas.GEOSnav`` (``nvxgeos.dlm`` of McIDAS-X), used for Himawari, COMS-1 and the
    MPEF/OSIS products. The image line and element are the HRIT column and line numbers (``COFF``, ``LOFF``,
    ``CFAC``, ``LFAC``), with the scan angle in units of 2**-16 degrees. Words of the nav block: 2 and 3 the line and
    element offsets (x 10), 4 and 5 the line and element scale factors (x 10), 6 the subpoint longitude (degrees east
    x 10), 7 the base resolution (default 1) and 8 the pixel offset flag (1 for the half pixel convention of AHI).
    """

    labels = {1: 'GEOS',
              2: 'line offset (LOFF) x 10',
              3: 'element offset (COFF) x 10',
              4: 'line scale factor (LFAC) x 10',
              5: 'element scale factor (CFAC) x 10',
              6: 'subpoint longitude, degrees east x 10',
              7: 'base resolution',
              8: 'pixel offset flag (1: half pixel adjustment as for AHI)'}

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        if self.navtype.strip() != self.GEOS:
            raise ValueError(f'Invalid navigation type: {self.navtype!r}')
        if len(navblock) < 6:
            raise ValueError(f'The GEOS navigation block has {len(navblock)} words, 6 are needed.')
        self.loff = int(navblock[1])
        self.coff = int(navblock[2])
        self.lfac = int(navblock[3])
        self.cfac = int(navblock[4])
        self.plon = int(navblock[5])
        self.bres = int(navblock[6]) if len(navblock) > 6 and navblock[6] > 0 else 1
        self.pixelOffsetFlag = int(navblock[7]) if len(navblock) > 7 and navblock[7] > 0 else 0

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        East longitude is positive, in -180 to 180. NaN where the line of sight misses the Earth, or the input is NaN.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        bres = self.bres
        shift = (bres - 1) / 2.0 if self.pixelOffsetFlag == 1 else bres - 1
        with np.errstate(invalid='ignore', divide='ignore'):
            xlin = (image_line + shift) / bres
            xele = (image_elem + shift) / bres
            # the scan angles, in radians
            x = np.radians((xele - self.coff / 10.0) * 65536.0 / (self.cfac / 10.0))
            y = np.radians((xlin - self.loff / 10.0) * 65536.0 / (self.lfac / 10.0))
            cosx, cosy, sinx, siny = np.cos(x), np.cos(y), np.sin(x), np.sin(y)

            aux = _GEOS_X42 * cosx * cosy
            aux2 = cosy * cosy + _GEOS_FP * siny * siny
            sdd = aux * aux - aux2 * _GEOS_D
            misses = sdd < 0.0
            sn = (aux - np.sqrt(np.where(misses, 0.0, sdd))) / aux2
            s1 = _GEOS_X42 - sn * cosx * cosy
            s2 = sn * sinx * cosy
            s3 = -sn * siny
            sxy = np.sqrt(s1 * s1 + s2 * s2)
            lon = np.degrees(np.arctan(s2 / s1)) + self.plon / 10.0
            lat = np.degrees(np.arctan(_GEOS_FP * s3 / sxy))
            lon = np.where(lon > 180.0, lon - 360.0, np.where(lon < -180.0, lon + 360.0, lon))
        return np.where(misses, np.nan, lat), np.where(misses, np.nan, lon)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates. NaN where the point is not seen from the satellite.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        r_pol2, r_eq2 = _GEOS_RADPOL ** 2, _GEOS_RADEQ ** 2
        bres = self.bres
        shift = (bres - 1) / 2.0 if self.pixelOffsetFlag == 1 else bres - 1
        with np.errstate(invalid='ignore', divide='ignore'):
            dlon = np.radians(lon) - math.radians(self.plon / 10.0)
            c_lat = np.arctan(_GEOS_FP_INVERSE * np.tan(np.radians(lat)))
            cosc_lat = np.cos(c_lat)
            rl = _GEOS_RADPOL / np.sqrt(1.0 - ((r_eq2 - r_pol2) / r_eq2) * cosc_lat * cosc_lat)
            r1 = _GEOS_X42 - rl * cosc_lat * np.cos(dlon)
            r2 = -rl * cosc_lat * np.sin(dlon)
            r3 = rl * np.sin(c_lat)
            rn = np.sqrt(r1 * r1 + r2 * r2 + r3 * r3)

            # is the point visible from the satellite?
            ad2 = r1 * r1 + r2 * r2 + r3 * r3 * r_eq2 / r_pol2
            bd = _GEOS_X42 * r1
            delta2 = bd * bd - ad2 * (_GEOS_X42 ** 2 - r_eq2)
            halfsom = bd * rn / ad2
            visible = (delta2 >= 0.0) & (rn <= halfsom)

            x = np.degrees(np.arctan(-r2 / r1))
            y = np.degrees(np.arcsin(-r3 / rn))
            xele = self.coff / 10.0 + x / 65536.0 * self.cfac / 10.0
            xlin = self.loff / 10.0 + y / 65536.0 * self.lfac / 10.0
            rlin = np.where(visible, xlin * bres - shift, np.nan)
            rele = np.where(visible, xele * bres - shift, np.nan)
        return self._image_to_area(rlin, rele)

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        out = [None, None]
        out[self.indexLat], out[self.indexLon] = lat, lon
        return out

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def toLatLon2(self, lines=None, cols=None):
        """Array version of :meth:`toLatLon`: ``lines`` and ``cols`` (broadcast together) to ``(lat, lon)``."""
        return self.to_latlon(lines, cols)

    def toLinEle2(self, lats=None, lons=None):
        """Array version of :meth:`toLinEle`: ``lats`` and ``lons`` to ``(lines, cols)``, NaN where not visible."""
        return self.to_lin_ele(lats, lons)

    def getSubpoint(self):
        """``(lat, lon)`` of the subpoint: on the equator, at the longitude of the block (degrees east)."""
        return 0.0, self.plon / 10.0


# The constants of MSATnav.java (nvxmsat.dlm of McIDAS-X), the Meteosat first generation images
_MSAT_NOMORB = 42164.0  # nominal radial distance of the satellite, km
_MSAT_EARTH_RADIUS = 6378.155  # radius of the Earth at the equator, km
_MSAT_H = _MSAT_NOMORB - _MSAT_EARTH_RADIUS  # height of the satellite above the equatorial radius
_MSAT_FLATTENING = 1.0 / 297.0
_MSAT_RP = _MSAT_EARTH_RADIUS / (1.0 + _MSAT_FLATTENING)  # radius of the Earth at the poles
_MSAT_DELTA = 18.0 / 2500.0  # degrees of scan angle per step of 2 image pixels


class MSATNav(AreaNav):
    """Navigation for Meteosat first generation (MET-1 to MET-7) AREA files, nav type MSAT.

    Port of ``edu.wisc.ssec.mcidas.MSATnav`` (``nvxmsat.dlm`` of McIDAS-X). The images are 5000 x 5000 pixels (two
    image pixels per step of the 2500 x 2500 scan grid, ``18/2500`` degrees each) and the Earth is an ellipsoid with a
    flattening of 1/297. Words of the nav block (counted from 1): 4, 5 and 6 the three offsets of the scan grid and 7
    the longitude of the subpoint as a packed integer (DDDMMSS, west positive as in McIDAS).

    The reverse direction of the Java hard-codes the centre of the grid (5000 lines, i.e. 1250 for word 6), so
    ``to_lin_ele`` is only the inverse of ``to_latlon`` for files whose third offset is 1250, which is the case for
    the real ones.
    """

    labels = {1: 'MSAT',
              4: 'offset 1 of the scan grid',
              5: 'offset 2 of the scan grid',
              6: 'offset 3 of the scan grid (1250)',
              7: 'subpoint longitude, packed DDDMMSS, west positive'}

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        if self.navtype.strip() != self.MSAT:
            raise ValueError(f'Invalid navigation type: {self.navtype!r}')
        if len(navblock) < 7:
            raise ValueError(f'The MSAT navigation block has {len(navblock)} words, 7 are needed.')
        self.ioff = tuple(int(v) for v in navblock[3:6])
        self.sublon = utils.mcPI2F(navblock[6])

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        East longitude is positive. NaN where the line of sight misses the Earth, or the input is NaN.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        r, h, a, rp = _MSAT_EARTH_RADIUS, _MSAT_H, _MSAT_FLATTENING, _MSAT_RP
        with np.errstate(invalid='ignore', divide='ignore'):
            x = np.radians((1250.5 - image_elem / 2.0) * _MSAT_DELTA)
            y = np.radians((self.ioff[2] - (image_line / 2.0 + self.ioff[1] - self.ioff[0])) * _MSAT_DELTA)
            rs = r + h
            tanx, tany = np.tan(x), np.tan(y)
            val1 = 1.0 + tanx * tanx
            val2 = 1.0 + (tany * tany) * ((1.0 + a) * (1.0 + a))
            yk = rs / r
            misses = (val1 * val2) > ((yk * yk) / (yk * yk - 1))
            vmu = (rs - r * np.sqrt(yk * yk - (yk * yk - 1) * val1 * val2)) / (val1 * val2)
            # the reference longitude of the Java is 0: cos = 1 and sin = 0
            xt = rs + vmu * (-1.0)
            yt = -(vmu * tanx)
            zt = vmu * tany / np.cos(x)
            teta = np.arcsin(zt / rp)
            lat = np.degrees(np.arctan(np.tan(teta) * r / rp))
            lon = -(-np.degrees(np.arctan(yt / xt)) + self.sublon)  # the subpoint is west positive; east positive out
        return np.where(misses, np.nan, lat), np.where(misses, np.nan, lon)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates. NaN where the point is not seen from the satellite (with the test of
        the Java, which compares with the height of the satellite above the equatorial radius).
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        r, h, rp = _MSAT_EARTH_RADIUS, _MSAT_H, _MSAT_RP
        with np.errstate(invalid='ignore', divide='ignore'):
            xfi = np.radians(lat)
            xla = np.radians(lon + self.sublon)
            rom = (r * rp) / np.sqrt(rp * rp * np.cos(xfi) * np.cos(xfi) + r * r * np.sin(xfi) * np.sin(xfi))
            y = np.sqrt(h * h + rom * rom - 2 * h * rom * np.cos(xfi) * np.cos(xla))
            invisible = (y * y + rom * rom) > h * h
            rs = r + h
            teta = np.arctan((rp / r) * np.tan(xfi))
            xt = r * np.cos(teta) * np.cos(xla)
            yt = r * np.cos(teta) * np.sin(xla)
            zt = rp * np.sin(teta)
            # the reference longitude of the Java is 0: cos = 1 and sin = 0
            px = np.arctan(yt / (xt - rs))
            py = np.arctan(zt * ((np.tan(px) * 0.0 - 1.0) / (xt - rs)) * np.cos(px))
            xr = np.degrees(px) / _MSAT_DELTA
            yr = np.degrees(py) / _MSAT_DELTA
            xr = (1250.5 - xr) * 2
            yr = 5000 - (yr + self.ioff[2] + self.ioff[1] - self.ioff[0]) * 2
        return self._image_to_area(np.where(invisible, np.nan, yr), np.where(invisible, np.nan, xr))

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        out = [None, None]
        out[self.indexLat], out[self.indexLon] = lat, lon
        return out

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def toLatLon2(self, lines=None, cols=None):
        """Array version of :meth:`toLatLon`: ``lines`` and ``cols`` (broadcast together) to ``(lat, lon)``."""
        return self.to_latlon(lines, cols)

    def toLinEle2(self, lats=None, lons=None):
        """Array version of :meth:`toLinEle`: ``lats`` and ``lons`` to ``(lines, cols)``, NaN where not visible."""
        return self.to_lin_ele(lats, lons)

    def getSubpoint(self):
        """``(lat, lon)`` of the subpoint: on the equator, at the longitude of the file (degrees east)."""
        return 0.0, -float(self.sublon)  # the file has it west positive


class MSGTNav(AreaNav):
    """Navigation for Meteosat second generation (MET-8 to MET-11) AREA files, nav type MSGT.

    Port of ``edu.wisc.ssec.mcidas.MSGTnav`` (``nvxmsgt.dlm`` of McIDAS-X). The image is on the 11136 x 11136 grid of
    the high resolution visible channel; three of its pixels make one pixel of the 3712 x 3712 SEVIRI grid, which is
    the grid of the HRIT scan angles. Both the lines and the elements are counted from the north-west corner of the
    image, and the Earth is the ellipsoid with a flattening of 1/297 of Meteosat first generation. Words of the nav
    block (counted from 1): 2 and 3 the line and element offsets of the scan grid (LOFF and COFF, x 10), 4 and 5 its
    line and element factors (LFAC and CFAC, the HRIT values in units of 2**-16 degree times 1e6 / 2**16, so the
    scan angle step is ``1e6 / factor`` degrees) and 6 the subpoint longitude in degrees x 10000, west positive.
    """

    labels = {1: 'MSGT',
              2: 'line offset (LOFF) x 10',
              3: 'element offset (COFF) x 10',
              4: 'line factor (LFAC), 1e6 / degrees per step',
              5: 'element factor (CFAC), 1e6 / degrees per step',
              6: 'subpoint longitude, degrees x 10000, west positive'}

    def __init__(self, navblock=None, auxblock=None, **kwargs):
        if self.navtype.strip() != self.MSGT:
            raise ValueError(f'Invalid navigation type: {self.navtype!r}')
        if len(navblock) < 6:
            raise ValueError(f'The MSGT navigation block has {len(navblock)} words, 6 are needed.')
        self.loff, self.coff, self.lfac, self.cfac = (int(v) for v in navblock[1:5])
        if self.lfac == 0 or self.cfac == 0:
            raise ValueError(f'The MSGT scale factors are {self.lfac} and {self.cfac}; they cannot be 0.')
        self.sublon = -int(navblock[5]) / 10000.0  # east positive
        self.deltax = 1.0 / (self.cfac / 1000000.0)
        self.deltay = 1.0 / (self.lfac / 1000000.0)

    def to_latlon(self, line, elem):
        """Convert line/element (AREA/file coordinates, any shape, broadcast together) to ``(lat, lon)`` degrees.

        East longitude is positive. NaN where the line of sight misses the Earth, or the input is NaN.
        """
        line, elem = np.broadcast_arrays(np.asarray(line, dtype=float), np.asarray(elem, dtype=float))
        image_line, image_elem = self._area_to_image(line, elem)
        r, h, a, rp = _MSAT_EARTH_RADIUS, _MSAT_H, _MSAT_FLATTENING, _MSAT_RP
        rs = r + h
        yk = rs / r
        with np.errstate(invalid='ignore', divide='ignore'):
            xlin = ((11136.0 - image_line + 1.0) + 2.0) / 3.0
            xele = ((11136.0 - image_elem + 1.0) + 2.0) / 3.0
            xr = np.radians((xele - self.coff / 10.0) * self.deltax)
            yr = np.radians((xlin - self.loff / 10.0) * self.deltay)
            tanx, tany = np.tan(xr), np.tan(yr)
            v1 = 1.0 + tanx * tanx
            v2 = 1.0 + (tany * tany) * ((1.0 + a) * (1.0 + a))
            misses = (v1 * v2) > ((yk * yk) / (yk * yk - 1))
            vmu = (rs - r * np.sqrt(yk * yk - (yk * yk - 1) * v1 * v2)) / (v1 * v2)
            xt = rs - vmu
            yt = -vmu * tanx
            zt = vmu * tany / np.cos(xr)
            teta = np.arcsin(zt / rp)
            lat = np.degrees(np.arctan(np.tan(teta) * r / rp))
            lon = np.degrees(np.arctan(yt / xt)) + self.sublon
        return np.where(misses, np.nan, lat), np.where(misses, np.nan, lon)

    def to_lin_ele(self, lat, lon):
        """Convert lat/lon degrees (east positive, any shape, broadcast together) to ``(line, element)``.

        The result is in AREA (file) coordinates. NaN where the point is not seen from the satellite (with the test of
        the Java, which compares with the height of the satellite above the equatorial radius), or the input is NaN.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        r, h, rp = _MSAT_EARTH_RADIUS, _MSAT_H, _MSAT_RP
        rs = r + h
        with np.errstate(invalid='ignore', divide='ignore'):
            xfi = np.radians(lat)
            xla = np.radians(lon - self.sublon)
            rom = r * rp / np.sqrt(rp * rp * np.cos(xfi) * np.cos(xfi) + r * r * np.sin(xfi) * np.sin(xfi))
            y = np.sqrt(h * h + rom * rom - 2.0 * h * rom * np.cos(xfi) * np.cos(xla))
            invisible = (y * y + rom * rom) > h * h
            teta = np.arctan((rp / r) * np.tan(xfi))
            xt = r * np.cos(teta) * np.cos(xla)
            yt = r * np.cos(teta) * np.sin(xla)
            zt = rp * np.sin(teta)
            px = np.arctan(yt / (xt - rs))
            py = np.arctan(-zt / (xt - rs) * np.cos(px))
            xele = self.coff / 10.0 + np.degrees(px) / self.deltax
            xlin = self.loff / 10.0 + np.degrees(py) / self.deltay
            rlin = 11136.0 - (xlin * 3.0 - 2.0) + 1.0
            rele = 11136.0 - (xele * 3.0 - 2.0) + 1.0
        return self._image_to_area(np.where(invisible, np.nan, rlin), np.where(invisible, np.nan, rele))

    def toLatLon(self, linele=None):
        """Convert ``[[elements], [lines]]`` (file coordinates; elements first) to ``[[lats], [lons]]``."""
        lat, lon = self.to_latlon(linele[self.indexLine], linele[self.indexEle])
        out = [None, None]
        out[self.indexLat], out[self.indexLon] = lat, lon
        return out

    def toLinEle(self, latlon=None):
        """Convert ``[[lats], [lons]]`` to ``[[elements], [lines]]`` in file coordinates."""
        line, elem = self.to_lin_ele(latlon[self.indexLat], latlon[self.indexLon])
        out = [None, None]
        out[self.indexLine], out[self.indexEle] = line, elem
        return out

    def toLatLon2(self, lines=None, cols=None):
        """Array version of :meth:`toLatLon`: ``lines`` and ``cols`` (broadcast together) to ``(lat, lon)``."""
        return self.to_latlon(lines, cols)

    def toLinEle2(self, lats=None, lons=None):
        """Array version of :meth:`toLinEle`: ``lats`` and ``lons`` to ``(lines, cols)``, NaN where not visible."""
        return self.to_lin_ele(lats, lons)

    def getSubpoint(self):
        """``(lat, lon)`` of the subpoint: on the equator, at the longitude of the block (degrees east)."""
        return 0.0, float(self.sublon)
