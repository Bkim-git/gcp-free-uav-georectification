"""Correspondence-based rectification (CbR): GCP tracking and homography fitting."""
import cv2
import numpy as np

from .pbr import apply_homography, warp_to_ground

LK = dict(winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FB_THRESHOLD_PX = 5.0        # forward-backward LK consistency
RANSAC_TRACK_PX = 15.0       # world->pixel RANSAC inlier threshold during tracking
RANSAC_FIT_M = 0.3           # pixel->world RANSAC inlier threshold when fitting the final homography
TEMPLATE_HALF = 25
SEARCH_HALF = 40
NCC_THRESHOLD = 0.6


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def in_frame(px, image_size):
    W, H = image_size
    return (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)


class GcpTracker:
    """Frame-by-frame GCP tracker: LK forward-backward check, RANSAC homography rescue, NCC refinement.

    World coordinates should be in a local origin (metres), not raw UTM.
    """

    def __init__(self, image0, px0, gcps_world=None):
        self.prev = _gray(image0)
        self.px = np.asarray(px0, np.float32).reshape(-1, 2)
        self.world = None if gcps_world is None else np.asarray(gcps_world, np.float32)[:, :2]
        self.templates = [self._patch(self.prev, *p) for p in self.px]
        self.H_prev = None

    @staticmethod
    def _patch(gray, x, y, half=TEMPLATE_HALF):
        H, W = gray.shape
        x, y = int(round(x)), int(round(y))
        return gray[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1].copy()

    def _refine(self, gray, template, cx, cy):
        H, W = gray.shape
        x0, y0 = max(0, int(cx) - SEARCH_HALF), max(0, int(cy) - SEARCH_HALF)
        search = gray[y0:int(cy) + SEARCH_HALF + 1, x0:int(cx) + SEARCH_HALF + 1]
        th, tw = template.shape
        if search.shape[0] < th or search.shape[1] < tw or template.size == 0:
            return None
        _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
        if score < NCC_THRESHOLD:
            return None
        return np.float32([x0 + loc[0] + tw / 2, y0 + loc[1] + th / 2])

    def update(self, image):
        """Returns (N, 2) pixel positions on this frame (may lie outside the image)."""
        gray = _gray(image)
        H, W = gray.shape
        seed = np.clip(self.px, [0, 0], [W - 1, H - 1]).astype(np.float32).reshape(-1, 1, 2)
        nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, seed, None, **LK)
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **LK)
        nxt = nxt.reshape(-1, 2)
        fb = np.linalg.norm(back.reshape(-1, 2) - seed.reshape(-1, 2), axis=1)
        ok = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb < FB_THRESHOLD_PX) & in_frame(nxt, (W, H))

        H_w2p, trusted = None, ok
        if self.world is not None and ok.sum() >= 4:
            H_w2p, mask = cv2.findHomography(self.world[ok], nxt[ok], cv2.RANSAC, RANSAC_TRACK_PX)
            if H_w2p is not None and mask is not None:
                trusted = ok.copy()
                trusted[np.where(ok)[0]] = mask.ravel().astype(bool)
        H_used = H_w2p if H_w2p is not None else self.H_prev
        if H_used is not None:
            pred = apply_homography(H_used, self.world).astype(np.float32)
            for i in np.where(~trusted)[0]:
                nxt[i] = pred[i]
                if 0 <= pred[i, 0] < W and 0 <= pred[i, 1] < H:
                    m = self._refine(gray, self.templates[i], *pred[i])
                    if m is not None and np.linalg.norm(m - pred[i]) <= SEARCH_HALF:
                        nxt[i] = m
        else:
            nxt[~ok] = self.px[~ok]
        if H_w2p is not None:
            self.H_prev = H_w2p
        self.prev, self.px = gray, nxt.astype(np.float32)
        return self.px.copy()


def fit_homography(gcps_px, gcps_world, image_size):
    """Image-to-world homography from in-frame GCPs (RANSAC, falls back to plain DLT)."""
    px, wd = np.asarray(gcps_px, float), np.asarray(gcps_world, float)[:, :2]
    ok = in_frame(px, image_size)
    if ok.sum() >= 4:
        px, wd = px[ok], wd[ok]
    H, mask = cv2.findHomography(px, wd, cv2.RANSAC, RANSAC_FIT_M)
    if H is None or mask.sum() < 4:
        H, _ = cv2.findHomography(px, wd)
    return H


def project_pixels_to_world(pixels, gcps_px, gcps_world, image_size):
    return apply_homography(fit_homography(gcps_px, gcps_world, image_size), pixels)


def orthorectify(image, gcps_px, gcps_world, gsd, max_dim=3000):
    H_img, W_img = image.shape[:2]
    return warp_to_ground(image, fit_homography(gcps_px, gcps_world, (W_img, H_img)), gsd, max_dim)
