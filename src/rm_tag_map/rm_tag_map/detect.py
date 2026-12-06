"""Find the three tags in one grey image and return their centre columns. No ROS here.

Backend: pupil-apriltags (Phases 2-4) when installed, else OpenCV's own AprilTag 36h11 dictionary (cv2.aruco),
so the same code runs on a machine without pupil-apriltags (the simulator, CI). Either way the centre is the
intersection of the tag's diagonals: the projected centre of the square, correct under perspective (the mean of the
four corners is not).

Only the column u is used (sheet N2): beta = atan((u0 - u) / alpha), + = left of centre, as +y is.
"""
import math

import cv2
import numpy as np

try:
    from pupil_apriltags import Detector as _PupilDetector
except ImportError:                                   # pragma: no cover - depends on the machine
    _PupilDetector = None


def diagonal_centre(corners):
    """Intersection of the diagonals 0-2 and 1-3 of a quadrilateral (4 x 2 array)."""
    p0, p1, p2, p3 = (np.asarray(c, float) for c in corners)
    d1, d2 = p2 - p0, p3 - p1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return np.mean(corners, axis=0)
    t = ((p1[0] - p0[0]) * d2[1] - (p1[1] - p0[1]) * d2[0]) / den
    return p0 + t * d1


class TagFinder:
    """find(gray) -> {tag_id: (u, v, margin, corners)} for the wanted IDs only."""

    def __init__(self, ids, quad_decimate=1.0, min_margin=20.0, backend='auto'):
        self.ids = [int(i) for i in ids]
        self.min_margin = float(min_margin)
        if backend == 'auto':
            backend = 'pupil' if _PupilDetector is not None else 'opencv'
        self.backend = backend
        if backend == 'pupil':
            self._det = _PupilDetector(families='tag36h11', quad_decimate=float(quad_decimate), refine_edges=True)
        else:
            ar = cv2.aruco
            params = ar.DetectorParameters() if hasattr(ar, 'ArucoDetector') else ar.DetectorParameters_create()
            params.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
            params.cornerRefinementWinSize = 3
            dic = ar.getPredefinedDictionary(ar.DICT_APRILTAG_36h11)
            if hasattr(ar, 'ArucoDetector'):                        # OpenCV >= 4.7
                det = ar.ArucoDetector(dic, params)
                self._detect = det.detectMarkers
            else:                                                   # OpenCV 4.6 (Ubuntu 24.04 apt)
                self._detect = lambda g: ar.detectMarkers(g, dic, parameters=params)

    def find(self, gray):
        out = {}
        if self.backend == 'pupil':
            for d in self._det.detect(gray):
                if d.tag_id in self.ids and d.decision_margin >= self.min_margin:
                    c = diagonal_centre(d.corners)
                    out[int(d.tag_id)] = (float(c[0]), float(c[1]), float(d.decision_margin), np.asarray(d.corners))
        else:
            corners, ids, _ = self._detect(gray)
            if ids is not None:
                for cs, i in zip(corners, ids.ravel()):
                    if int(i) in self.ids:
                        q = cs.reshape(4, 2)
                        c = diagonal_centre(q)
                        out[int(i)] = (float(c[0]), float(c[1]), math.nan, q)
        return out


def marker_image(tag_id, pixels):
    """The tag36h11 marker (black square incl. its border) as an image: for the simulator and printing."""
    ar = cv2.aruco
    dic = ar.getPredefinedDictionary(ar.DICT_APRILTAG_36h11)
    if hasattr(ar, 'generateImageMarker'):
        return ar.generateImageMarker(dic, int(tag_id), int(pixels))
    return ar.drawMarker(dic, int(tag_id), int(pixels))


def bearing(u, alpha, u0):
    """N2: beta = atan((u0 - u) / alpha), + = left of the image centre."""
    return math.atan((u0 - u) / alpha)
