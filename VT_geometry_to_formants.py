"""
Centerline + Area Function from a closed, watertight vocal-tract STL (main airway only)

Method (semi-automated):
1) User picks two points on surface: near glottis end and lips end.
2) Voxelize interior to a binary 3D volume.
3) Compute distance-to-wall field inside.
4) Compute a minimum-cost path between endpoints that prefers high distance-to-wall (central path).
5) Smooth + resample centerline by arc length.
6) Compute area function A(s) from voxel cross-sections orthogonal to centerline tangent.

Dependencies:
  pip install pyvista numpy scipy scikit-image

Notes:
- This assumes the STL is the airway surface (enclosing the air volume).
- The area is computed from the binary volume, which is robust even if surface slicing is finicky.
"""

import numpy as np
import pyvista as pv

from scipy.signal import find_peaks
from scipy.interpolate import splprep, splev
from skimage.graph import route_through_array
from scipy.ndimage import distance_transform_edt

# ----------------------------
# Utility functions
# ----------------------------

def pick_two_points_on_mesh(mesh: pv.PolyData):
    picked = {"pts": []}

    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color="lightgray", opacity=1.0)
    plotter.add_text("Click lips end FIRST, then glottis end", font_size=10)

    def _pick_cb(point):
        if point is None:
            return
        picked["pts"].append(np.array(point, dtype=float))
        print(f"Picked {len(picked['pts'])}: {picked['pts'][-1]}")

    plotter.enable_surface_point_picking(
        callback=_pick_cb,
        show_point=True,
        color="red",
        point_size=15
    )

    # # Timer callback checks if we have 2 points, then closes cleanly
    # def _close_if_done():
    #     if len(picked["pts"]) >= 2:
    #         plotter.close()

    # # plotter.add_callback(_close_if_done, interval=100)  # ms
    plotter.show()

    if len(picked["pts"]) < 2:
        raise RuntimeError("Did not pick exactly 2 points.")
    return picked["pts"][0], picked["pts"][1]



def voxelize_interior(mesh: pv.PolyData, pitch: float, padding: float = 2.0):
    """
    Voxelize the *interior* of a closed surface mesh into a binary volume.
    Returns:
      - inside: (Z,Y,X) boolean numpy array (True = inside airway)
      - origin: world coordinate of voxel (0,0,0) corner (x0,y0,z0)
      - pitch: voxel size (world units)
    """
    # Expand bounds a bit so endpoints near surface don't clip
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    xmin -= padding * pitch
    xmax += padding * pitch
    ymin -= padding * pitch
    ymax += padding * pitch
    zmin -= padding * pitch
    zmax += padding * pitch

    # Construct a uniform grid covering bounds
    nx = int(np.ceil((xmax - xmin) / pitch)) + 1
    ny = int(np.ceil((ymax - ymin) / pitch)) + 1
    nz = int(np.ceil((zmax - zmin) / pitch)) + 1

    # PyVista expects dimensions as (nx, ny, nz)
    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(pitch, pitch, pitch),
        origin=(xmin, ymin, zmin),
    )

    # Determine which grid points are inside the closed surface
    # select_enclosed_points marks points inside the surface.
    enclosed = grid.select_enclosed_points(mesh, tolerance=0.0, check_surface=True)
    inside_points = enclosed["SelectedPoints"].astype(bool)

    # Convert point-data (flattened) to a 3D array.
    # ImageData points are ordered with x varying fastest, then y, then z.
    inside_3d = inside_points.reshape((nz, ny, nx))  # -> (z,y,x) for easier indexing

    origin = np.array([xmin, ymin, zmin], dtype=float)
    return inside_3d, origin, pitch


def world_to_voxel_index(p_world, origin, pitch):
    """Convert world coordinate to integer voxel index (z,y,x)."""
    p = (np.array(p_world, dtype=float) - origin) / pitch
    # p is in (x,y,z) index space; we store volume as (z,y,x)
    ix = int(np.round(p[0]))
    iy = int(np.round(p[1]))
    iz = int(np.round(p[2]))
    return np.array([iz, iy, ix], dtype=int)


def voxel_index_to_world(izyx, origin, pitch):
    """Convert voxel index (z,y,x) to world coordinate at voxel center."""
    iz, iy, ix = izyx
    return origin + pitch * np.array([ix, iy, iz], dtype=float)


def clamp_to_inside(idx_izyx, inside):
    """
    Ensure the endpoint voxel is inside the airway.
    If it's outside, search locally for the nearest inside voxel.
    """
    iz, iy, ix = idx_izyx
    nz, ny, nx = inside.shape

    iz = np.clip(iz, 0, nz - 1)
    iy = np.clip(iy, 0, ny - 1)
    ix = np.clip(ix, 0, nx - 1)
    idx_izyx = np.array([iz, iy, ix], dtype=int)

    if inside[iz, iy, ix]:
        return idx_izyx

    # Local search outward (small radius) for nearest inside voxel
    # This is usually enough if user clicked surface.
    max_r = 10
    best = None
    best_d2 = None
    for r in range(1, max_r + 1):
        for dz in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    zz = iz + dz
                    yy = iy + dy
                    xx = ix + dx
                    if 0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx and inside[zz, yy, xx]:
                        d2 = dz * dz + dy * dy + dx * dx
                        if best is None or d2 < best_d2:
                            best = np.array([zz, yy, xx], dtype=int)
                            best_d2 = d2
        if best is not None:
            return best

    raise RuntimeError("Could not find a nearby inside voxel for the picked endpoint. Try picking slightly more central points.")


def compute_centerline_path(inside, start_izyx, end_izyx, dist_weight_power=2.0, eps=1e-3):
    """
    Compute a minimum-cost path between start and end inside the airway, preferring central regions.

    cost = 1 / (distance_to_wall + eps)^p

    Returns:
      path_izyx: (N,3) array of voxel indices (z,y,x)
    """
    # Distance to the wall: distance_transform_edt on inside mask
    # dist is 0 on boundary/just outside; larger in center
    dist = distance_transform_edt(inside.astype(np.uint8))

    # Create cost: lower cost in center -> path goes central
    cost = 1.0 / np.power(dist + eps, dist_weight_power)

    # Important: Force outside voxels to be "blocked" (very high cost)
    big = np.max(cost[inside]) * 1e6
    cost_blocked = cost.copy()
    cost_blocked[~inside] = big

    # route_through_array expects indices in array order (z,y,x)
    indices, _ = route_through_array(
        cost_blocked,
        tuple(start_izyx.tolist()),
        tuple(end_izyx.tolist()),
        fully_connected=True,   # allow diagonal steps
        geometric=True
    )
    path_izyx = np.array(indices, dtype=int)
    return path_izyx, dist


def smooth_and_resample_centerline(points_xyz, step_mm, spline_s=1.0):
    """
    Smooth a polyline in 3D and resample at approximately constant arc-length spacing.

    points_xyz: (N,3) in world coords
    step_mm: desired step in world units (e.g., 1.0 if units are mm)
    spline_s: smoothing factor (higher -> smoother)
    """
    pts = np.asarray(points_xyz, dtype=float)
    # Arc length
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total <= 0:
        raise ValueError("Centerline length is zero.")

    # Normalize parameter to [0,1]
    t = s / total

    # Fit spline parameterized by t
    # k=3 cubic spline; need enough points
    k = 3 if len(pts) > 3 else 1
    tck, _ = splprep([pts[:, 0], pts[:, 1], pts[:, 2]], u=t, s=spline_s, k=k)

    # Resample
    n_samples = int(np.floor(total / step_mm)) + 1
    t_new = np.linspace(0.0, 1.0, n_samples)
    x_new, y_new, z_new = splev(t_new, tck)
    pts_new = np.vstack([x_new, y_new, z_new]).T

    # Arc-length along resampled curve
    seg2 = np.linalg.norm(np.diff(pts_new, axis=0), axis=1)
    s_new = np.concatenate([[0.0], np.cumsum(seg2)])
    return pts_new, s_new


def orthonormal_basis_from_tangent(t):
    """
    Given tangent vector t (3,), return two orthonormal vectors (u,v)
    spanning the plane perpendicular to t.
    """
    t = np.asarray(t, dtype=float)
    t_norm = np.linalg.norm(t)
    if t_norm < 1e-12:
        # fallback
        t = np.array([1.0, 0.0, 0.0])
    else:
        t = t / t_norm

    # Pick a vector not parallel to t
    a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(t, a)
    u /= (np.linalg.norm(u) + 1e-12)
    v = np.cross(t, u)
    v /= (np.linalg.norm(v) + 1e-12)
    return u, v


def estimate_area_at_point_from_voxels(p_world, t_world, inside, origin, pitch, dist_field,
                                      grid_margin=1.2):
    """
    Estimate cross-sectional area by sampling the binary volume in a plane orthogonal to tangent.

    - Use dist_field at the nearest voxel to set an adaptive sampling window size.
    - Build a square sampling grid in the plane; count inside pixels.

    Returns area in (world units)^2
    """
    # Find nearest voxel index for p_world
    idx = world_to_voxel_index(p_world, origin, pitch)
    idx = np.array([
        np.clip(idx[0], 0, inside.shape[0] - 1),
        np.clip(idx[1], 0, inside.shape[1] - 1),
        np.clip(idx[2], 0, inside.shape[2] - 1),
    ], dtype=int)

    # Use distance-to-wall (approx radius) to set window size
    r = float(dist_field[tuple(idx)]) * pitch  # in world units
    if r <= 0:
        return 0.0

    half = grid_margin * r  # half-width of square sampling window

    u, v = orthonormal_basis_from_tangent(t_world)

    # Sampling resolution: 1 sample per voxel pitch
    du = pitch
    n = int(np.ceil((2 * half) / du)) + 1
    # Keep it sane
    n = int(np.clip(n, 21, 301))

    # Build grid in plane coordinates
    lin = np.linspace(-half, half, n)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    pts = (p_world[None, None, :]
           + uu[..., None] * u[None, None, :]
           + vv[..., None] * v[None, None, :])

    # Map to voxel indices (nearest-neighbor)
    # pts are world coords -> voxel coords -> array indices (z,y,x)
    p = (pts - origin[None, None, :]) / pitch
    ix = np.rint(p[..., 0]).astype(int)
    iy = np.rint(p[..., 1]).astype(int)
    iz = np.rint(p[..., 2]).astype(int)

    valid = (
        (iz >= 0) & (iz < inside.shape[0]) &
        (iy >= 0) & (iy < inside.shape[1]) &
        (ix >= 0) & (ix < inside.shape[2])
    )

    mask = np.zeros((n, n), dtype=bool)
    mask[valid] = inside[iz[valid], iy[valid], ix[valid]]

    # Area estimation: count inside samples * (du*du)
    area = float(np.count_nonzero(mask)) * (du * du)
    return area


def compute_area_function(centerline_xyz, s, inside, origin, pitch, dist_field):
    """
    Compute A(s) along centerline using voxel-based cross-sections.
    """
    pts = np.asarray(centerline_xyz, dtype=float)
    # Tangents via central differences
    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]

    A = np.zeros(len(pts), dtype=float)
    for i in range(len(pts)):
        A[i] = estimate_area_at_point_from_voxels(
            p_world=pts[i],
            t_world=tangents[i],
            inside=inside,
            origin=origin,
            pitch=pitch,
            dist_field=dist_field,
            grid_margin=1.25
        )
    return A


def visualize(mesh, centerline_xyz, origin, pitch, inside=None, show_voxels=False):
    """
    Visualize mesh + centerline. Optionally show voxel cloud (can be heavy).
    """
    pl = pv.Plotter()
    pl.add_mesh(mesh, opacity=0.25, color="lightgray")

    cl = pv.Spline(np.asarray(centerline_xyz), 1000)
    pl.add_mesh(cl.tube(radius=0.5 * pitch), color="red")

    if show_voxels and inside is not None:
        # Show a sparse voxel point cloud for debugging
        zyx = np.argwhere(inside)
        # subsample
        if len(zyx) > 200000:
            zyx = zyx[::max(1, len(zyx)//200000)]
        xyz = np.array([voxel_index_to_world(i, origin, pitch) for i in zyx])
        cloud = pv.PolyData(xyz)
        pl.add_mesh(cloud, render_points_as_spheres=True, point_size=2)

    pl.show()

def visualize_area_function_in_mesh(
    mesh: pv.PolyData,
    centerline_xyz: np.ndarray,
    s: np.ndarray,
    A: np.ndarray,
    stride: int = 5,
    scale: float = 1.0,
    show_rings: bool = True,
    show_disks: bool = False,
    ring_resolution: int = 48,
    ring_tube_radius: float | None = None,
    centerline_tube_radius: float | None = None,
    mesh_opacity: float = 0.20,
):
    """
    Visualize the area function A(s) inside the 3D airway mesh along the extracted centerline.

    Parameters (match what you already have from your pipeline):
      mesh:
        The airway surface mesh (pyvista PolyData), e.g. pv.read("airway.stl")
      centerline_xyz:
        (N,3) centerline points in world coordinates (same coordinate system as mesh)
        -> this is the 'centerline_xyz' you saved/used.
      s:
        (N,) arc-length positions corresponding to each centerline point
      A:
        (N,) area function values corresponding to each centerline point (same indexing as s)
      stride:
        Use every `stride`-th sample for visualization (reduces clutter)
      scale:
        Multiplies the visual radius derived from area (purely for display; does NOT change data)
      show_rings:
        If True, draws circular rings (wireframe-style) oriented normal to centerline tangent
      show_disks:
        If True, draws filled disks (can be heavy; optional)
      ring_resolution:
        Number of points around each ring/disk
      ring_tube_radius:
        Thickness of ring line in world units. If None, chosen automatically from median radius.
      centerline_tube_radius:
        Thickness of the centerline tube. If None, chosen automatically.
      mesh_opacity:
        Opacity of the mesh in the viewer

    Notes:
      - This visualization uses radius r(s) = sqrt(A(s)/pi). For non-circular cross-sections,
        this is an *equivalent radius* (same area).
      - Tangent is computed by finite differences on centerline_xyz.
      - This does NOT slice the mesh; it visualizes the area function as equivalent circles
        placed along the centerline, which is the simplest and most stable visual QA.
    """

    # --- Validate inputs ---
    mesh = mesh.triangulate() if hasattr(mesh, "triangulate") else mesh
    cl = np.asarray(centerline_xyz, dtype=float)
    s = np.asarray(s, dtype=float).reshape(-1)
    A = np.asarray(A, dtype=float).reshape(-1)

    if cl.ndim != 2 or cl.shape[1] != 3:
        raise ValueError("centerline_xyz must be an (N,3) array.")
    if s.size != cl.shape[0] or A.size != cl.shape[0]:
        raise ValueError("s and A must have the same length as centerline_xyz (N).")
    if np.any(A <= 0):
        # for visualization, clamp tiny/negative to avoid NaNs
        A = np.maximum(A, np.max(A) * 1e-12)

    # --- Equivalent radius from area ---
    r = np.sqrt(A / np.pi) * float(scale)

    # --- Tangents (finite differences) ---
    tang = np.zeros_like(cl)
    tang[1:-1] = cl[2:] - cl[:-2]
    tang[0] = cl[1] - cl[0]
    tang[-1] = cl[-1] - cl[-2]
    tang_norm = np.linalg.norm(tang, axis=1) + 1e-12
    tang = (tang.T / tang_norm).T

    def orthonormal_basis_from_tangent(t):
        t = t / (np.linalg.norm(t) + 1e-12)
        a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(t, a)
        u = u / (np.linalg.norm(u) + 1e-12)
        v = np.cross(t, u)
        v = v / (np.linalg.norm(v) + 1e-12)
        return u, v

    # Auto thickness choices
    r_med = float(np.median(r))
    if ring_tube_radius is None:
        ring_tube_radius = max(0.01 * r_med, 1e-6)
    if centerline_tube_radius is None:
        centerline_tube_radius = max(0.02 * r_med, 1e-6)

    # Subsample indices for cleaner viewing
    idxs = np.arange(0, cl.shape[0], max(1, int(stride)))
    if idxs[-1] != cl.shape[0] - 1:
        idxs = np.append(idxs, cl.shape[0] - 1)

    # --- Build rings/disks as PolyData ---
    all_rings = []
    all_disks = []

    theta = np.linspace(0.0, 2.0 * np.pi, int(ring_resolution), endpoint=False)

    for i in idxs:
        c = cl[i]
        t = tang[i]
        rad = float(r[i])

        u, v = orthonormal_basis_from_tangent(t)

        circle_pts = (
            c[None, :]
            + (rad * np.cos(theta))[:, None] * u[None, :]
            + (rad * np.sin(theta))[:, None] * v[None, :]
        )

        ring = pv.PolyData(circle_pts)
        ring.lines = np.hstack([[len(circle_pts)] + list(range(len(circle_pts))) + [0]])
        all_rings.append(ring)

        if show_disks:
            # Filled disk: use pv.Polygon in plane with radius; easiest via Disk source
            # Construct disk aligned to tangent using a transform
            disk = pv.Disc(center=c, inner=0.0, outer=rad, normal=t, r_res=1, c_res=ring_resolution)
            all_disks.append(disk)

    rings_pd = all_rings[0].copy() if all_rings else pv.PolyData()
    for rr in all_rings[1:]:
        rings_pd = rings_pd.merge(rr)

    disks_pd = None
    if show_disks and all_disks:
        disks_pd = all_disks[0].copy()
        for dd in all_disks[1:]:
            disks_pd = disks_pd.merge(dd)

    # --- Centerline spline for nicer rendering ---
    cl_spline = pv.Spline(cl, max(200, cl.shape[0]))

    # --- Plot ---
    pl = pv.Plotter()
    pl.add_mesh(mesh, opacity=float(mesh_opacity), color="lightgray")

    # Centerline (tube)
    pl.add_mesh(cl_spline.tube(radius=float(centerline_tube_radius)), color="red")

    # Rings / disks
    if show_rings and rings_pd.n_points > 0:
        pl.add_mesh(rings_pd.tube(radius=float(ring_tube_radius)), color="white")
    if show_disks and disks_pd is not None and disks_pd.n_points > 0:
        pl.add_mesh(disks_pd, opacity=0.25)

    pl.add_axes()
    pl.show()

def first_four_formants_from_area_function(
    s: np.ndarray,
    A: np.ndarray,
    n_formants: int = 4,
    c: float = 343.0,          # m/s
    rho: float = 1.2,          # kg/m^3
    f_min: float = 200.0,
    f_max: float = 5000.0,
    n_freq: int = 20000,
    end_correction_factor: float = 0.61,
    peak_prominence_db: float = 6.0,
) -> np.ndarray:
    """
    Estimate first n_formants from vocal-tract area function A(s) using a 1D lossless
    transfer-matrix tube model (glottis ~ closed, lips ~ pressure-release).
    Prints the first 4 formants by default.

    Parameters are based on your area-function outputs:
      s: arc-length positions along centerline (mm or m)
      A: cross-sectional areas (mm^2 or m^2), same sampling as s
    """

    s = np.asarray(s, dtype=float).reshape(-1)
    A = np.asarray(A, dtype=float).reshape(-1)
    if s.size != A.size or s.size < 4:
        raise ValueError("s and A must be 1D arrays of the same length, length >= 4.")
    if np.any(np.diff(s) <= 0):
        raise ValueError("s must be strictly increasing (arc-length).")

    # ---- Unit guard: if length looks like mm-scale, convert to SI ----
    L = float(s[-1] - s[0])
    # Typical vocal tract length: ~0.10–0.20 m. If L > 1, it's almost certainly mm.
    if L > 1.0:
        s = s * 1e-3
        A = A * 1e-6
        L = L * 1e-3

    # Quick sanity: expected F1 quarter-wave
    F1_qw = c / (4.0 * max(L, 1e-6))
    if F1_qw < 50.0:
        raise ValueError(
            f"Tract length implies F1~{F1_qw:.1f} Hz (too low). "
            f"Check units: s must be meters (or will be auto-converted from mm)."
        )

    # Avoid zero/negative areas
    A = np.maximum(A, np.max(A) * 1e-10)

    # Segment model: piecewise-constant area per segment
    ds = np.diff(s)
    A_seg = 0.5 * (A[:-1] + A[1:])

    # Lip end correction: extend effective length by ~0.61*r_lip
    r_lip = np.sqrt(A[-1] / np.pi)
    ds = ds.copy()
    ds[-1] += end_correction_factor * r_lip

    # Frequency grid
    f = np.linspace(f_min, f_max, int(n_freq))
    w = 2.0 * np.pi * f
    k = w / c
    j = 1j

    Zin_mag = np.empty_like(f)

    # Transfer matrix cascade
    for idx, ki in enumerate(k):
        M00 = 1.0 + 0.0j
        M01 = 0.0 + 0.0j
        M10 = 0.0 + 0.0j
        M11 = 1.0 + 0.0j

        for Lseg, area in zip(ds, A_seg):
            Zc = rho * c / area
            ck = np.cos(ki * Lseg)
            sk = np.sin(ki * Lseg)

            T00 = ck
            T01 = j * Zc * sk
            T10 = j * (1.0 / Zc) * sk
            T11 = ck

            N00 = M00 * T00 + M01 * T10
            N01 = M00 * T01 + M01 * T11
            N10 = M10 * T00 + M11 * T10
            N11 = M10 * T01 + M11 * T11
            M00, M01, M10, M11 = N00, N01, N10, N11

        # Pressure-release lips (Z_L = 0) => Zin = B/D = M01/M11
        Zin = M01 / (M11 + 1e-30)
        Zin_mag[idx] = np.abs(Zin)

    # Work in dB relative to max
    Zin_db = 20.0 * np.log10(Zin_mag / (np.max(Zin_mag) + 1e-30) + 1e-30)

    # Find peaks (resonances) in |Zin|
    peaks, props = find_peaks(Zin_db, prominence=peak_prominence_db)

    formants = f[peaks][:n_formants]
    if formants.size < n_formants:
        # If too strict, relax slightly
        peaks, _ = find_peaks(Zin_db, prominence=max(2.0, peak_prominence_db * 0.5))
        formants = f[peaks][:n_formants]

    print("Estimated formants (Hz): " + ", ".join(f"{x:.1f}" for x in formants))

    return formants

# ----------------------------
# Main script
# ----------------------------

def main():
    stl_path = "data/VT_174_tract_only.stl"   
    pitch = 0.75              # voxel size in your units (mm if your STL is in mm). Smaller = better but slower.
    resample_step = 4.0       # centerline sampling step (mm)
    spline_smoothing = 5.0    # larger -> smoother centerline

    mesh = pv.read(stl_path)
    mesh = mesh.triangulate()

    # 1) User picks endpoints
    p1, p2 = pick_two_points_on_mesh(mesh)
    print("\nPicked endpoints (world):")
    print("  P1:", p1)
    print("  P2:", p2)

    # 2) Voxelize interior
    print("\nVoxelizing interior...")
    inside, origin, pitch = voxelize_interior(mesh, pitch=pitch, padding=3.0)
    print("Volume shape (z,y,x):", inside.shape)

    # 3) Convert picked points to voxel indices and clamp to inside
    start = clamp_to_inside(world_to_voxel_index(p1, origin, pitch), inside)
    end = clamp_to_inside(world_to_voxel_index(p2, origin, pitch), inside)
    print("Start voxel (z,y,x):", start, "End voxel (z,y,x):", end)

    # 4) Compute centerline path
    print("\nComputing centerline path (minimum-cost, center-preferring)...")
    path_izyx, dist_field = compute_centerline_path(
        inside=inside,
        start_izyx=start,
        end_izyx=end,
        dist_weight_power=2.0
    )
    print("Raw path length (voxels):", len(path_izyx))

    # Convert voxel path to world coordinates
    path_xyz = np.array([voxel_index_to_world(idx, origin, pitch) for idx in path_izyx])

    # 5) Smooth + resample
    print("\nSmoothing and resampling centerline...")
    centerline_xyz, s = smooth_and_resample_centerline(
        points_xyz=path_xyz,
        step_mm=resample_step,
        spline_s=spline_smoothing
    )
    print("Resampled centerline points:", len(centerline_xyz), "Total length:", s[-1])

    # 6) Area function
    print("\nComputing area function A(s)...")
    A = compute_area_function(centerline_xyz, s, inside, origin, pitch, dist_field)

    # Save outputs
    np.savetxt("centerline_xyz.txt", centerline_xyz, header="x y z", comments="")
    np.savetxt("area_function.txt", np.column_stack([s, A]), header="s A", comments="")
    print("\nSaved:")
    print("  centerline_xyz.txt (x y z)")
    print("  area_function.txt (s A)")

    # 7) Visualize
    visualize(mesh, centerline_xyz, origin, pitch, inside=inside, show_voxels=False)
    visualize_area_function_in_mesh(mesh, centerline_xyz, s, A, stride=2)

    # 8) Estimate first four formants
    _ = first_four_formants_from_area_function(s, A[::-1])

    # Optional: quick plot if you want (matplotlib)
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(s, A)
        plt.xlabel("s (arc length)")
        plt.ylabel("A(s) (area)")
        plt.title("Area Function")
        plt.show()
    except Exception as e:
        print("Matplotlib plot skipped:", e)

if __name__ == "__main__":
    main()
