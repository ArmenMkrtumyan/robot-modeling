"""The STEEReoCAM on the robot's front (right above the sonar): rectification, disparity, and the box ahead.

The calibration is the camera's own factory calibration (read from it with get_calibration_data and
scaled to the 640 x 520 eyes used here). The camera is fixed to the chassis, so unlike the arm camera its
pose does not depend on servo angles.

measure_box() finds the face of the box (shelf) straight ahead as a plane in the stereo depth, then its top
edge. How high the edge is above the camera is measured in the face plane itself ("up" is perpendicular
to the edge, within the vertical face), so the camera's tilt drops out; adding the camera's height above
the floor (a fixed number, `camera_height` in the calibration file) gives the box's height.
"""

import math

import cv2
import numpy as np
import yaml

MIN_DISPARITY, NUM_DISPARITIES = 48, 208      # px at 640 wide: 23 cm to about 1.2 m


class StereoRig:

    def __init__(self, calibration_file):
        with open(calibration_file) as handle:
            d = yaml.safe_load(handle)
        self.size = (int(d["width"]), int(d["height"]))
        K1, D1, K2, D2 = (np.array(d[k], float) for k in ("K1", "D1", "K2", "D2"))
        R, T = np.array(d["R"], float).reshape(3, 3), np.array(d["T"], float)
        K1, K2 = K1.reshape(3, 3), K2.reshape(3, 3)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, self.size, R, T, alpha=0)
        self.maps = (cv2.initUndistortRectifyMap(K1, D1, R1, P1, self.size, cv2.CV_16SC2),
                     cv2.initUndistortRectifyMap(K2, D2, R2, P2, self.size, cv2.CV_16SC2))
        self.f, self.cx, self.cy = float(P1[0, 0]), float(P1[0, 2]), float(P1[1, 2])
        self.baseline = float(np.linalg.norm(T))
        self.camera_height = d.get("camera_height")
        self.front_offset = d.get("front_offset")
        self.data = d
        self.sgbm = cv2.StereoSGBM_create(minDisparity=MIN_DISPARITY, numDisparities=NUM_DISPARITIES, blockSize=7,
                                          P1=8 * 49, P2=32 * 49, uniquenessRatio=10, speckleWindowSize=60,
                                          speckleRange=2)
        # floor cubes are small: a left-right check drops the occluded floor beside them (SGBM gives it the
        # cube's disparity), and a smaller speckle window keeps the cube's few matched edges
        self.small_cell_share = 0.10
        self.sgbm_small = cv2.StereoSGBM_create(minDisparity=MIN_DISPARITY, numDisparities=NUM_DISPARITIES,
                                                blockSize=5, P1=8 * 25, P2=32 * 25, uniquenessRatio=8,
                                                speckleWindowSize=20, speckleRange=2, disp12MaxDiff=1,
                                                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def rectify(self, left, right):
        (a, b), (c, e) = self.maps
        return (cv2.remap(left, a, b, cv2.INTER_LINEAR), cv2.remap(right, c, e, cv2.INTER_LINEAR))

    def disparity(self, left_r, right_r, matcher=None, first_row=0):
        """Disparity (px) for the left eye. SGBM leaves the leftmost minDisparity + numDisparities columns
        (256 of 640) without any: both eyes are padded on the left first, and a disparity that points
        outside the right image (into the padding) is dropped."""
        pad = MIN_DISPARITY + NUM_DISPARITIES
        left = cv2.copyMakeBorder(left_r[first_row:], 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
        right = cv2.copyMakeBorder(right_r[first_row:], 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
        d = (matcher or self.sgbm).compute(left, right).astype(np.float32)[:, pad:] / 16.0
        d[d > np.arange(d.shape[1], dtype=np.float32)[None, :]] = MIN_DISPARITY - 1
        if first_row:                   # rows above it: none
            d = np.vstack([np.full((first_row, d.shape[1]), MIN_DISPARITY - 1, np.float32), d])
        return d

    def measure_box(self, left_r, right_r, hint=None):
        """The nearest box face ahead: dict with face (m, perpendicular from the camera), above (m, top edge
        above the camera), height (m above the floor, if camera_height is known), tilt and yaw of the camera
        against the face (deg; "up" is the camera's fixed camera_pitch_deg when set, else the face's),
        top_row, points, columns, and an annotated image; or a dict with 'error'.
        Depth clusters are tried nearest first (after `hint`, m, e.g. from the sonar), and the first that is
        a plane facing the camera with a top edge in view is the face."""
        disp = self.disparity(left_r, right_r)
        H, W = disp.shape
        vv, uu = np.mgrid[0:H, 0:W]
        ok = disp > MIN_DISPARITY + 1
        Z = np.where(ok, self.f * self.baseline / np.where(ok, disp, 1.0), np.nan)
        X, Y = (uu - self.cx) * Z / self.f, (vv - self.cy) * Z / self.f
        counts, edges = np.histogram(Z[ok], bins=np.arange(0.2, 1.25, 0.02))
        smooth = np.convolve(counts, [1, 1, 1], "same")
        peaks = [0.5 * (edges[i] + edges[i + 1]) for i in range(len(counts))
                 if smooth[i] >= 3000 and smooth[i] >= max(smooth[max(0, i - 1):i + 2])]
        tries = ([hint] if hint else []) + sorted(peaks)
        errors = []
        for z0 in tries[:6]:
            out = self.face_at(left_r, Z, X, Y, ok, vv, z0)
            if "error" not in out:
                return out
            errors.append("%.0f cm: %s" % (z0 * 100, out["error"]))
        return {"error": "no box face found (" + "; ".join(errors) + ")" if errors else "nothing 23-120 cm ahead"}

    def cubes_on_top(self, Z, X, Y, ok, n, d, up, above, along, cube=0.033):
        """Cubes standing on the box top: points up to a cube's height above the top edge and at most 20 cm
        behind the face, grouped along the edge. Each: lateral (m along the edge, + to the camera's right),
        inset (m from the face plane back to the cube's front face) and width (m), left to right.
        Measured against the face plane itself, so the camera's mounting does not matter."""
        P = np.stack([X, Y, Z], -1)
        good = ok & np.isfinite(Z)
        inset = -(P @ n + d)
        h = P @ up - above
        sel = good & (h > 0.005) & (h < cube + 0.005) & (inset > -0.015) & (inset < 0.20)
        if sel.sum() < 100:
            return []
        lat, ins, pts = P[sel] @ along, inset[sel], P[sel]
        bins = np.arange(lat.min() - 0.01, lat.max() + 0.015, 0.005)
        occupied = np.histogram(lat, bins)[0] >= 15
        cubes, k = [], 0
        while k < len(occupied):
            if not occupied[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(occupied) and occupied[j + 1]:
                j += 1
            m = (lat >= bins[k]) & (lat < bins[j + 1])
            front = np.percentile(ins[m], 10)
            near = m & (ins < front + 0.008)          # its front face (a side face may show too)
            width = bins[j + 1] - bins[k]
            if 0.015 <= width <= 0.07 and near.sum() >= 50:
                cubes.append({"lateral": float(np.median(lat[near])), "inset": float(np.median(ins[near])),
                              "width": float(width), "points": int(m.sum()),
                              "at": [float(x) for x in np.median(pts[near], axis=0)]})
            k = j + 1
        return cubes

    def face_at(self, left_r, Z, X, Y, ok, vv, z0):
        """The face plane near depth z0 (m) and its top edge (see measure_box)."""
        H, W = Z.shape
        sel = ok & (np.abs(Z - z0) < 0.03)
        pts = np.stack([X[sel], Y[sel], Z[sel]], 1)
        # the face's share of the image shrinks with distance: 2000 points up to 33 cm, fewer beyond
        need = min(2000, max(800, int(2000 * (0.33 / max(z0, 0.2)) ** 2)))
        if len(pts) < need:
            return {"error": "too few points on the face (%d, %d needed)" % (len(pts), need)}
        rng = np.random.default_rng(0)
        best = None
        for _ in range(300):
            p = pts[rng.choice(len(pts), 3, replace=False)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            inl = np.abs(pts @ n - n @ p[0]) < 0.004
            if best is None or inl.sum() > best[1].sum():
                best = (n, inl)
        inl = best[1]
        c = pts[inl].mean(axis=0)
        n = np.linalg.svd(pts[inl] - c, full_matrices=False)[2][2]
        if n[2] > 0:
            n = -n                       # towards the camera
        d = -float(n @ c)                # plane: n . p + d = 0; d > 0 is the camera's distance to it
        if abs(n[2]) < 0.8:
            return {"error": "the surface ahead is not facing the camera (normal %s)" % np.round(n, 2)}
        mask = np.zeros((H, W), bool)
        mask[sel] = inl
        # top edge: per column, the first row from which 15 of the next 20 lie on the face ...
        firsts = []
        for u in range(0, W, 4):
            col = mask[:, u]
            if col.sum() < 60:
                continue
            hit = np.nonzero(np.convolve(col.astype(int), np.ones(20, int), "valid") >= 15)[0]
            if hit.size:
                firsts.append((u, hit[0]))
        if len(firsts) < 15:
            return {"error": "the face's top edge is not in view"}
        firsts = np.array(firsts)
        r0 = float(np.median(firsts[:, 1]))
        plain = firsts[np.abs(firsts[:, 1] - r0) < 12][:, 0]     # columns with no cube standing on the edge
        if len(plain) < 10 or r0 < 3:
            return {"error": "the face's top edge is not clear (or above the view)"}
        # ... then the strongest brightness edge near there, over those columns
        gy = np.abs(cv2.Sobel(cv2.GaussianBlur(left_r.astype(np.float32), (5, 5), 0), cv2.CV_32F, 0, 1, ksize=3))
        rows = range(max(1, int(r0) - 15), min(H - 1, int(r0) + 16))
        top = rows[int(np.argmax([np.median(gy[r, plain]) for r in rows]))]

        def on_face(u, v):
            ray = np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
            return ray * (-d / (n @ ray))

        ps = sorted(plain)
        edge = on_face(ps[-1], top) - on_face(ps[0], top)
        face_up = np.cross(n, edge / np.linalg.norm(edge))
        face_up /= np.linalg.norm(face_up)
        if face_up[1] > 0:
            face_up = -face_up           # image y points down
        pitch = self.data.get("camera_pitch_deg")
        if pitch is not None:            # the camera is fixed to the chassis: its own up (box faces lean a little)
            a = math.radians(float(pitch))
            up = np.array([0.0, -math.cos(a), -math.sin(a)])
        else:
            up = face_up
        above = float(np.median([on_face(u, top) @ up for u in plain]))
        out = {"face": d, "above": above, "tilt": math.degrees(math.asin(-face_up[2])),
               "yaw": math.degrees(math.atan2(n[0], -n[2])), "top_row": int(top), "points": int(inl.sum()),
               "columns": int(len(plain))}
        out["cubes"] = self.cubes_on_top(Z, X, Y, ok, n, d, up, above, edge / np.linalg.norm(edge))
        along = edge / np.linalg.norm(edge)
        seen = firsts[:, 0]           # columns where the top edge shows: the face's visible ends, along the edge
        out["span"] = [float(on_face(seen.min(), top) @ along), float(on_face(seen.max(), top) @ along)]
        if self.camera_height is not None:
            out["height"] = float(self.camera_height) + above
        shown = cv2.cvtColor(left_r, cv2.COLOR_GRAY2BGR)
        shown[mask] = (0.6 * shown[mask] + [0, 70, 0]).astype(np.uint8)
        cv2.line(shown, (0, top), (W, top), (0, 255, 255), 1)
        for u in plain:
            cv2.circle(shown, (int(u), int(top)), 2, (0, 0, 255), -1)
        for c in out["cubes"]:
            p = c["at"]
            u, v = int(self.cx + self.f * p[0] / p[2]), int(self.cy + self.f * p[1] / p[2])
            cv2.circle(shown, (u, v), 5, (255, 0, 255), -1)
            cv2.putText(shown, "%.1f cm in" % (c["inset"] * 100), (u - 30, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 0, 255), 1)
        text = "face %.1f cm, top %.1f cm above the camera%s" % (
            d * 100, above * 100, ", %.1f cm high" % (out["height"] * 100) if "height" in out else "")
        cv2.putText(shown, text, (8, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        out["image"] = shown
        return out

    def floor_cubes(self, left_r, right_r, cube=0.033):
        """Cubes standing on the floor ahead (23 cm to 1 m from the camera). The floor comes from the camera's
        fixed height and pitch (camera_height, camera_pitch_deg). Points 0.8 cm to a cube's height (plus a
        little) above the floor, binned 1 cm in the floor plane and grouped; a group 1.5-6.5 cm wide with
        little above a cube's height over it is a cube. Each: ahead (m from the camera along the floor to the
        cube's centre), lateral (m, + to the camera's right), top (m above the floor), width, points; nearest
        first. Plus an annotated image."""
        # floor cubes stand below the horizon (the camera is 8.7 cm up): match only those rows
        disp = self.disparity(left_r, right_r, self.sgbm_small, first_row=max(0, int(self.cy) - 40))
        H, W = disp.shape
        vv, uu = np.mgrid[0:H, 0:W]
        ok = disp > MIN_DISPARITY + 1
        Z = np.where(ok, self.f * self.baseline / np.where(ok, disp, 1.0), np.nan)
        X, Y = (uu - self.cx) * Z / self.f, (vv - self.cy) * Z / self.f
        if self.camera_height is None:
            return {"error": "camera_height is not set", "cubes": []}
        a = math.radians(float(self.data.get("camera_pitch_deg", 0.0)))
        up = np.array([0.0, -math.cos(a), -math.sin(a)])
        P = np.stack([X, Y, Z], -1)
        good = ok & np.isfinite(Z)
        height, floor = float(self.camera_height), "fixed"
        fit = self.fit_floor(P[good & (vv > 0.5 * H)], up, height)
        if fit is not None:
            up, height = fit
            floor = "fitted"
        fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
        fwd /= np.linalg.norm(fwd)
        side = np.cross(up, fwd)            # camera right, along the floor
        side *= np.sign(side[0])
        h = height + P @ up
        ahead = P @ fwd
        X = P @ side
        low = good & (h > 0.010) & (h < cube + 0.012) & (ahead > 0.2) & (ahead < 1.0)
        tall = good & (h >= cube + 0.012) & (h < 0.25) & (ahead > 0.2) & (ahead < 1.05)
        cell = 0.01
        A0, L0, NA, NL = 0.2, -0.6, 85, 120
        def grid(m):
            ia = np.clip(((ahead[m] - A0) / cell).astype(int), 0, NA - 1)
            il = np.clip(((X[m] - L0) / cell).astype(int), 0, NL - 1)
            g = np.zeros((NA, NL), np.int32)
            np.add.at(g, (ia, il), 1)
            return g
        g_low, g_tall = grid(low), grid(tall)
        # a cell of a cube's face holds many points (about (f*cell/Z)*(f*cube/Z) pixels, a good part matched);
        # stray floor points spread thin: cells need a share of that, so noise does not join a cube to its
        # surroundings
        z_cell = A0 + (np.arange(NA)[:, None] + 0.5) * cell
        need = np.maximum(6.0, self.small_cell_share * (self.f * cell / z_cell) * (self.f * cube / z_cell))
        n_lab, lab = cv2.connectedComponents((g_low >= need).astype(np.uint8), connectivity=8)
        cubes, rejected = [], []
        for k in range(1, n_lab):
            cells = lab == k
            points = int(g_low[cells].sum())
            ia, il = np.nonzero(cells)
            width = (il.max() - il.min() + 1) * cell
            depth = (ia.max() - ia.min() + 1) * cell
            why = {"points": points, "width": round(float(width), 3), "depth": round(float(depth), 3),
                   "ahead": round(float(A0 + ia.mean() * cell), 3), "lateral": round(float(L0 + il.mean() * cell), 3)}
            if points < 120 or not 0.015 <= width <= 0.08 or depth > 0.08:
                if points >= 60:
                    rejected.append(dict(why, reason="size"))
                continue
            # anything taller standing on these cells (or right behind them) makes it a leg or a box, not a cube
            behind = np.zeros_like(cells)
            behind[ia.min():min(NA, ia.max() + 3), il.min():il.max() + 1] = True
            if g_tall[behind].sum() > 0.3 * points:
                rejected.append(dict(why, reason="tall", tall=int(g_tall[behind].sum())))
                continue
            sel = low & np.isin(np.clip(((ahead - A0) / cell).astype(int), 0, NA - 1) * NL
                                + np.clip(((X - L0) / cell).astype(int), 0, NL - 1),
                                (ia * NL + il))
            front = float(np.percentile(ahead[sel], 10))
            top = float(np.percentile(h[sel], 95))
            if not 0.024 <= top <= cube + 0.012:
                rejected.append(dict(why, reason="top", top=round(top, 4)))
                continue
            # the left eye sees occluded floor left of a cube smeared onto it: when it looks wide, go by its
            # clean right edge
            lateral = float(np.median(X[sel])) if width <= 0.045 else float(np.percentile(X[sel], 92)) - cube / 2
            cubes.append({"ahead": front + cube / 2, "lateral": lateral, "top": top,
                          "width": float(width), "points": points,
                          "pixel": [float(np.median(uu[sel])), float(np.median(vv[sel]))]})
        cubes.sort(key=lambda c: math.hypot(c["ahead"], c["lateral"]))
        shown = cv2.cvtColor(left_r, cv2.COLOR_GRAY2BGR) if left_r.ndim == 2 else left_r.copy()
        shown[low] = (0.6 * shown[low] + [70, 0, 70]).astype(np.uint8)
        for c in cubes:
            u, v = int(c["pixel"][0]), int(c["pixel"][1])
            cv2.circle(shown, (u, v), 5, (0, 255, 0), -1)
            cv2.putText(shown, "%.1f ahead, %+.1f" % (c["ahead"] * 100, c["lateral"] * 100), (u - 50, v - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.putText(shown, "floor cubes: %d (cm from the camera; + = right)" % len(cubes), (8, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        return {"cubes": cubes, "rejected": rejected, "floor": floor, "camera_height": round(height, 4),
                "image": shown}

    @staticmethod
    def fit_floor(P, up0, height0, tries=300):
        """The floor plane among points P (the image's lower half): RANSAC, kept near the fixed mounting
        (normal within 5 deg of up0, camera height within 1.5 cm of height0). (up, camera height) or None."""
        if len(P) < 2000:
            return None
        rng = np.random.default_rng(0)
        best = None
        for _ in range(tries):
            s = P[rng.choice(len(P), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            if n @ up0 < 0:
                n = -n
            if n @ up0 < math.cos(math.radians(5.0)):
                continue
            hgt = -(n @ s[0])           # camera height above that plane
            if abs(hgt - height0) > 0.015:
                continue
            count = int((np.abs(P @ n + hgt) < 0.004).sum())
            if best is None or count > best[0]:
                best = (count, n, hgt)
        if best is None or best[0] < 0.2 * len(P):
            return None
        _, n, hgt = best
        inl = P[np.abs(P @ n + hgt) < 0.004]               # refine: least squares on the inliers
        c = inl.mean(axis=0)
        n2 = np.linalg.eigh((inl - c).T @ (inl - c))[1][:, 0]      # the least-spread direction
        if n2 @ up0 < 0:
            n2 = -n2
        return n2, float(-(n2 @ c))
