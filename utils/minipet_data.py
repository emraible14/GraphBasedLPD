"""
Measured MiniPET sinograms (MINC files from the scanner software) -> parallelproj sinograms.

Numpy only (no torch / parallelproj), so it can be tested on its own. Put it in utils/.

The file (e.g. sino40min.sino.mnc, made by `lr5bin -sin`) is a MINC1 volume
    zspace  35 planes   (1.27 mm, one per crystal ring: direct 2D planes)
    yspace  147 radial bins (0.673 mm, uniform in s)
    xspace  180 views   (1 deg, views over [0, 180) deg)
with corrected (non-integer, occasionally slightly negative) values and zeros in the
detector-module gaps (the diamond pattern, the same in every plane; see gap_mask).

resample_to_scanner() puts the data on the parallelproj sinogram of the MiniPET scanner using
the real LOR geometry: for every parallelproj bin it computes the LOR's normal angle theta,
signed distance s and axial position z, and interpolates the file at (z, s, theta). Views
wrap at 180 deg with the radial mirror (theta + pi, s) == (theta, -s). Bins that touch a gap
or fall outside the file are returned in `mask = False`.

A plain resize of the file to the parallelproj shape (Simone's loader) assumes both sinograms
cover the same radial range with uniform spacing; parallelproj's radial bins are crystal
pairs (non-uniform in s) and need not cover the same range, so the physical mapping is used
by default.
"""
import numpy as np

# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
FILE_AXES = ("zspace", "yspace", "xspace")       # (plane, radial, view), as in Simone's loader


def _minc1_scipy(path):
    from scipy.io import netcdf_file
    with netcdf_file(path, "r", mmap=False) as f:
        var = f.variables["image"]
        raw = var.data.astype(np.float64)
        dims = tuple(var.dimensions)
        attrs = var._attributes
        if "valid_range" in attrs:
            vmin, vmax = (float(v) for v in np.ravel(attrs["valid_range"])[:2])
        else:
            info = np.iinfo(var.data.dtype) if np.issubdtype(var.data.dtype, np.integer) else None
            vmin, vmax = (float(info.min), float(info.max)) if info else (0.0, 1.0)

        def per_slice(name, default):
            if name not in f.variables:
                return default
            v = f.variables[name]
            arr = np.asarray(v.data, dtype=np.float64)
            shape = [raw.shape[dims.index(d)] if d in v.dimensions else 1 for d in dims]
            return arr.reshape(shape) if arr.ndim else float(arr)

        imin, imax = per_slice("image-min", 0.0), per_slice("image-max", 1.0)
        if np.issubdtype(var.data.dtype, np.integer):
            data = (raw - vmin) / (vmax - vmin) * (imax - imin) + imin
            quant = float(np.max((np.asarray(imax) - np.asarray(imin)) / (vmax - vmin)))
        else:
            data, quant = raw, 0.0
        axes = {}
        for d in dims:
            a = f.variables[d]._attributes if d in f.variables else {}
            axes[d] = dict(step=float(a.get("step", 1.0)), start=float(a.get("start", 0.0)))
    return data.astype(np.float32), dims, axes, quant


def _minc_nibabel(path):
    import nibabel as nib
    img = nib.load(path)
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    zooms = img.header.get_zooms()
    dims = FILE_AXES
    axes = {d: dict(step=float(z), start=0.0) for d, z in zip(dims, zooms)}
    vals = np.unique(np.round(data[::4, ::4, ::4], 6))
    quant = float(np.min(np.diff(vals))) if vals.size > 1 else 0.0     # ~ one int16 step
    return data, dims, axes, quant


def read_minc_sinogram(path):
    """-> data (Z planes, Rf radial, Vf views) float32 and a dict with the axis steps.
    Uses scipy's NetCDF reader (MINC1); falls back to nibabel (e.g. MINC2 files)."""
    try:
        data, dims, axes, quant = _minc1_scipy(path)
    except Exception:
        data, dims, axes, quant = _minc_nibabel(path)
    if set(dims) == set(FILE_AXES):
        data = np.transpose(data, [dims.index(d) for d in FILE_AXES])
    z, r, v = (axes.get(d, dict(step=1.0, start=0.0)) for d in FILE_AXES)
    info = dict(z_step=abs(z["step"]), r_step=abs(r["step"]), v_step=abs(v["step"]), v_start=v["start"],
                shape=data.shape, quant_step=quant)
    return data, info


# --------------------------------------------------------------------------- #
# Diagnostics on the file grid
# --------------------------------------------------------------------------- #
def gap_mask(data, quant_step=0.0, min_plane_fraction=0.5):
    """True where the file has data. Module gaps and bins outside the FOV are stored as zero
    (after the int16 scaling: within one quantisation step of 0). The gap pattern is the same
    in every direct plane, so a (radial, view) bin is a gap if it is zero in at least
    min_plane_fraction of the planes; isolated zeros elsewhere are measured zeros and kept."""
    zero = np.abs(data) <= 1.5 * quant_step + 1e-12
    gap2d = zero.mean(axis=0) >= min_plane_fraction
    return np.broadcast_to(~gap2d, data.shape).copy()


def estimate_centre(data, valid, search=6.0, step=0.05):
    """Radial index of s = 0, from the wrap symmetry: the last view (180 - dv deg) must match
    the first view mirrored about the centre (= the view at 180 deg). Returns (centre, curve)."""
    Z, Rf, Vf = data.shape
    j = np.arange(Rf, dtype=np.float64)
    mid = (Rf - 1) / 2
    cands = np.arange(mid - search, mid + search + 1e-9, step)
    last, vlast = data[:, :, -1], valid[:, :, -1]
    errs = []
    for c in cands:
        jm = 2 * c - j
        first = np.stack([np.interp(jm, j, data[z, :, 0], left=0, right=0) for z in range(Z)])
        vfirst = np.stack([np.interp(jm, j, valid[z, :, 0].astype(float), left=0, right=0) for z in range(Z)])
        ok = (vfirst > 0.999) & vlast
        errs.append(np.mean((first[ok] - last[ok]) ** 2) if ok.any() else np.inf)
    errs = np.asarray(errs)
    # The curve has a small ripple (interpolating the mirrored view smooths the noise at
    # fractional positions), so fit one parabola over +-2.5 bins around the minimum instead of
    # refining the local minimum.
    i = int(np.argmin(errs))
    c = cands[i]
    for _ in range(2):
        win = np.isfinite(errs) & (np.abs(cands - c) <= 2.5)
        if win.sum() >= 5:
            a2, a1, _ = np.polyfit(cands[win], errs[win], 2)
            if a2 > 0:
                c = float(np.clip(-a1 / (2 * a2), cands[0], cands[-1]))
    return float(c), (cands, errs)


def estimate_noise_level(data, valid, min_value=None):
    """Variance / mean of the data from second differences along the views (Poisson data at
    noise level nu, i.e. Poisson(y / nu) * nu, give var = nu * mean). Views are the least
    correlated axis of these files (the planes are axially smoothed by the scanner software)."""
    if min_value is None:
        min_value = 0.1 * float(np.percentile(data[valid], 99))
    y = data.astype(np.float64)
    d = y[:, :, :-2] - 2 * y[:, :, 1:-1] + y[:, :, 2:]
    m = y[:, :, 1:-1]
    ok = valid[:, :, :-2] & valid[:, :, 1:-1] & valid[:, :, 2:] & (m > min_value)
    return float((d[ok] ** 2).sum() / (6 * m[ok].sum()))


def object_centre(data, valid, centre, file_info):
    """Transaxial centre (x0, y0) in mm of the activity, in the file's frame: the centre of mass
    of every view's profile is x0 cos(theta) + y0 sin(theta) (gaps bridged by interpolation).
    Also returns the half-width (mm) of the activity around that centre: the largest |s - s_c|
    over all views where the profile exceeds 5% of its peak above the background floor (the
    corrected data has a floor across the whole radial range)."""
    Z, Rf, Vf = data.shape
    prof = np.clip(data, 0, None).sum(axis=0).astype(np.float64)        # (Rf, Vf), summed over planes
    ok = valid.all(axis=0)
    j = np.arange(Rf)
    s = (j - centre) * file_info["r_step"]
    th = np.radians(np.arange(Vf) * file_info["v_step"] + file_info.get("v_start", 0.0))
    com, used, profiles = [], [], {}
    for v in range(Vf):
        if ok[:, v].sum() < 2:
            continue
        p = np.interp(j, j[ok[:, v]], prof[ok[:, v], v], left=0.0, right=0.0)
        if p.sum() <= 0:
            continue
        com.append((p * s).sum() / p.sum())
        used.append(v)
        profiles[v] = p
    A = np.stack([np.cos(th[used]), np.sin(th[used])], 1)
    (x0, y0), *_ = np.linalg.lstsq(A, np.asarray(com), rcond=None)
    half = 0.0
    for v, p in profiles.items():
        floor = np.percentile(p, 10)
        inside = p - floor > 0.05 * (p.max() - floor)
        sc = x0 * np.cos(th[v]) + y0 * np.sin(th[v])
        half = max(half, float(np.abs(s[inside] - sc).max()))
    return float(x0), float(y0), half


# --------------------------------------------------------------------------- #
# LOR geometry of the parallelproj scanner
# --------------------------------------------------------------------------- #
def lor_geometry(xstart, xend):
    """xstart / xend: (R, V, P, 3) LOR end points (parallelproj lor_desc.get_lor_coordinates()).
    -> theta (normal angle in [0, pi)), s (signed distance, mm), z (axial centre, mm, centred on
    the scanner), info. Line: {x : x . (cos theta, sin theta) = s} in the transaxial plane."""
    xs, xe = np.asarray(xstart, np.float64), np.asarray(xend, np.float64)
    d = xe - xs
    ax = int(np.argmin(np.abs(d).reshape(-1, 3).mean(0)))     # axial axis: LORs barely move along it
    a, b = [i for i in range(3) if i != ax]
    mid = 0.5 * (xs + xe)
    theta = np.mod(np.arctan2(d[..., b], d[..., a]) - np.pi / 2, 2 * np.pi)
    s = mid[..., a] * np.cos(theta) + mid[..., b] * np.sin(theta)
    upper = theta >= np.pi
    theta = np.where(upper, theta - np.pi, theta)
    s = np.where(upper, -s, s)
    zc = mid[..., ax]
    plane_z = zc.reshape(-1, zc.shape[-1]).mean(0)
    z = zc - 0.5 * (plane_z.min() + plane_z.max())
    oblique = float(np.abs(d[..., ax]).max())
    pitch = float(np.median(np.diff(np.sort(np.unique(np.round(plane_z, 4)))))) if zc.shape[-1] > 1 else 0.0
    info = dict(axial_axis=ax, max_axial_extent_mm=oblique, plane_pitch_mm=pitch,
                s_range_mm=(float(s.min()), float(s.max())))
    return theta, s, z, info


# --------------------------------------------------------------------------- #
# Resampling
# --------------------------------------------------------------------------- #
def _sample_zj(data, valid, zf, jf, view):
    """Bilinear in (plane, radial) at integer views; out-of-range corners count as invalid."""
    Z, Rf, _ = data.shape
    z0, j0 = np.floor(zf).astype(np.int64), np.floor(jf).astype(np.int64)
    wz, wj = zf - z0, jf - j0
    val = np.zeros(zf.shape, np.float64)
    ok = np.zeros(zf.shape, np.float64)
    for dz, fz in ((0, 1 - wz), (1, wz)):
        for dj, fj in ((0, 1 - wj), (1, wj)):
            zi, ji = z0 + dz, j0 + dj
            w = fz * fj
            inside = (zi >= 0) & (zi < Z) & (ji >= 0) & (ji < Rf)
            zc, jc = np.clip(zi, 0, Z - 1), np.clip(ji, 0, Rf - 1)
            v = data[zc, jc, view].astype(np.float64)
            g = valid[zc, jc, view] & inside
            val += np.where(inside, w * v, 0.0)
            ok += np.where(g, w, 0.0)
    return val, ok


def resample_to_scanner(data, valid, file_info, theta, s, z, centre, rotate_deg=0.0, flip_radial=False,
                        shift_mm=(0.0, 0.0)):
    """Interpolate the file sinogram at every parallelproj bin.

    data, valid  (Z, Rf, Vf) file sinogram and its gap mask
    theta, s, z  (R, V, P) from lor_geometry
    centre       radial index of s = 0 in the file (estimate_centre)
    rotate_deg   rotates the reconstructed object in the transaxial plane (orientation only)
    flip_radial  mirrors it (orientation only)
    shift_mm     (x0, y0) in the file's frame that is moved to the scanner centre (e.g. the
                 object_centre, so an off-centre animal fits the parallelproj FOV)
    -> sino (R, V, P) float32, mask (R, V, P) bool (True = measured, False = gap / outside)
    """
    Z, Rf, Vf = data.shape
    r_step, v_step, z_step = file_info["r_step"], file_info["v_step"], file_info["z_step"]
    if abs(Vf * v_step - 180.0) > 0.5 * v_step:
        raise ValueError(f"file views cover {Vf * v_step:.1f} deg, expected 180")
    ss = -s if flip_radial else s
    u = (np.degrees(theta) + rotate_deg - file_info.get("v_start", 0.0)) / v_step   # fractional view
    k = np.floor(u / Vf)
    u = u - k * Vf
    ss = np.where(np.mod(k, 2) == 1, -ss, ss)                 # each 180 deg wrap mirrors s
    thf = np.radians(u * v_step + file_info.get("v_start", 0.0))  # file angle of this bin
    ss = ss + shift_mm[0] * np.cos(thf) + shift_mm[1] * np.sin(thf)
    jf = np.round(ss / r_step + centre, 6)
    zf = np.round(z / z_step + (Z - 1) / 2, 6)
    u0 = np.floor(u).astype(np.int64) % Vf
    t = u - np.floor(u)
    u1 = u0 + 1
    wrap = u1 >= Vf
    u1 = np.where(wrap, 0, u1)
    j1 = np.where(wrap, 2 * centre - jf, jf)                  # view at 180 deg = first view mirrored
    v0, ok0 = _sample_zj(data, valid, zf, jf, u0)
    v1, ok1 = _sample_zj(data, valid, zf, j1, u1)
    sino = (1 - t) * v0 + t * v1
    ok = (1 - t) * ok0 + t * ok1
    mask = ok > 0.999
    return np.where(mask, sino, 0.0).astype(np.float32), mask