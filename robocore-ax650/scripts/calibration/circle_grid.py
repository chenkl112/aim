"""Circle detection reused from the user's CS016 intrinsic calibration."""
import cv2
import numpy as np
GRID=(7,7)
PITCH_MM=20.0

def object_points():
    points = np.zeros((GRID[0] * GRID[1], 3), np.float32)
    points[:, :2] = np.mgrid[0:GRID[0], 0:GRID[1]].T.reshape(-1, 2) * PITCH_MM
    return points

def grid_is_consistent(centers):
    # Reject spurious blobs that do not belong to the planar 7x7 lattice.
    points = np.asarray(centers, np.float32).reshape(-1, 1, 2)
    homography, _ = cv2.findHomography(object_points()[:, :2], points, cv2.RANSAC, 1.5)
    if homography is None:
        return False
    predicted = cv2.perspectiveTransform(object_points()[:, :2].reshape(-1, 1, 2), homography)
    grid = points.reshape(GRID[1], GRID[0], 2)
    spacings = np.concatenate((np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel(),
                               np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel()))
    tolerance = max(2.0, 0.05 * float(np.median(spacings)))
    return float(np.linalg.norm(points - predicted, axis=2).max()) <= tolerance

def find_grid(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold, params.maxThreshold, params.thresholdStep = 5, 250, 10
    params.filterByArea, params.minArea = True, 12
    params.maxArea = float(gray.size / 30)
    params.filterByColor, params.blobColor = True, 0
    params.filterByCircularity, params.minCircularity = True, 0.5
    params.filterByConvexity, params.minConvexity = True, 0.8
    params.filterByInertia, params.minInertiaRatio = True, 0.1
    detector = cv2.SimpleBlobDetector_create(params)
    for source in (gray, cv2.bitwise_not(gray)):
        for flags in (cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING,
                      cv2.CALIB_CB_SYMMETRIC_GRID):
            found, centers = cv2.findCirclesGrid(source, GRID, flags=flags, blobDetector=detector)
            if found and grid_is_consistent(centers):
                return centers.astype(np.float32)
    return None

def ordered_grid(centers, anchors):
    grid = np.asarray(centers).reshape(7, 7, 2)
    anchors = np.asarray(anchors, float)
    if anchors.shape != (2, 2) or not np.isfinite(anchors).all():
        raise ValueError('Click the marked O corner, then the marked +X corner')
    choices = [np.rot90(g, k) for g in (grid, grid[:, ::-1]) for k in range(4)]
    score = lambda g: np.sum((np.asarray([g[0, 0], g[0, 1]])-anchors)**2)
    best = min(choices, key=score)
    spacing = np.median(np.linalg.norm(np.diff(best, axis=1), axis=2))
    if np.max(np.linalg.norm(np.asarray([best[0, 0],best[0, 1]])-anchors, axis=1)) > .5*spacing:
        raise ValueError('Clicks must identify two adjacent outer circle centers, O then +X')
    return np.ascontiguousarray(best.reshape(-1, 1, 2), dtype=np.float32)
