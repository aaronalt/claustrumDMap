"""
Reproducible 3D Slicer camera positions for claustrum surfaces.

Paste this whole file into Slicer's Python console (View > Python Console),
or load it via:
    exec(open('/Users/aaronalthauser/MRI_local/myShapeDNA/Csernansky_et_al_2005/claustrumDMap/slicer_claustrum_views.py').read())

Then call e.g.:
    set_view('lh', 'lateral')
    set_view('rh', 'medial')
    capture_all_views('/tmp/claustrum_figure')

Coordinate frame: RAS  (R+ = right, A+ = anterior, S+ = superior).
LH claustrum sits at R-, RH at R+. Camera distance is set in parallel
projection (orthographic) so panel sizes match exactly across views.
"""

import os
import slicer
import vtk


# ---------------------------------------------------------------------------
# Resolve model nodes from the loaded scene by partial name match.
# ---------------------------------------------------------------------------
def get_model(hemi):
    """Return the loaded conjunction model node for 'lh' or 'rh'."""
    needle = f"mean_surface_{hemi}_conjunction"
    for n in slicer.util.getNodesByClass("vtkMRMLModelNode"):
        if needle in n.GetName():
            return n
    raise RuntimeError(f"No model matching '{needle}' loaded in the scene.")


def model_center(model):
    bounds = [0]*6
    model.GetBounds(bounds)
    return [(bounds[0]+bounds[1])/2,
            (bounds[2]+bounds[3])/2,
            (bounds[4]+bounds[5])/2]


def model_radius(model):
    """Half the bounding-box diagonal — useful for setting parallel scale."""
    b = [0]*6
    model.GetBounds(b)
    dx, dy, dz = b[1]-b[0], b[3]-b[2], b[5]-b[4]
    return 0.5 * (dx*dx + dy*dy + dz*dz) ** 0.5


# ---------------------------------------------------------------------------
# 3D view + camera handles
# ---------------------------------------------------------------------------
def get_threeD_view(index=0):
    lm = slicer.app.layoutManager()
    return lm.threeDWidget(index).threeDView()


def get_camera(index=0):
    view = get_threeD_view(index)
    renderer = view.renderWindow().GetRenderers().GetFirstRenderer()
    return view, renderer.GetActiveCamera()


def get_viewnode(index=0):
    return get_threeD_view(index).mrmlViewNode()


# ---------------------------------------------------------------------------
# Coordinate system of the loaded meshes.
#   "RAS": patient-left = -X, anterior = +Y, superior = +Z   (NIfTI/Slicer)
#   "LPS": patient-left = +X, posterior = +Y, superior = +Z  (DICOM/VTK)
# If lateral/medial come out swapped, you're probably in LPS — set MESH_COORD
# = "LPS". A-P flipped? Same thing.
# ---------------------------------------------------------------------------
MESH_COORD = "LPS"


def _axis(name):
    """Return a unit vector in mesh-coordinate space for a named anatomical axis."""
    if MESH_COORD == "RAS":
        return {
            "R": ( 1,  0,  0), "L": (-1,  0,  0),
            "A": ( 0,  1,  0), "P": ( 0, -1,  0),
            "S": ( 0,  0,  1), "I": ( 0,  0, -1),
        }[name]
    elif MESH_COORD == "LPS":
        return {
            "R": (-1,  0,  0), "L": ( 1,  0,  0),
            "A": ( 0, -1,  0), "P": ( 0,  1,  0),
            "S": ( 0,  0,  1), "I": ( 0,  0, -1),
        }[name]
    raise ValueError(f"Unknown MESH_COORD: {MESH_COORD}")


# ---------------------------------------------------------------------------
# View presets — defined in anatomical terms (not raw XYZ).
# Each entry: (from_axis, up_axis, roll_deg)
#   from_axis = which anatomical direction the camera looks from
#   up_axis   = which anatomical direction points "up" on screen *before* roll
#   roll_deg  = additional on-screen rotation in degrees (positive = clockwise)
# ---------------------------------------------------------------------------
VIEW_PRESETS = {
    "lh": {
        "lateral":  ("L", "S", -90),   # patient's left side, then rotate
        "medial":   ("R", "S",  90),   # opposite-side view; +180 from lateral
        "superior": ("S", "A", -90),
        "anterior": ("A", "S", -90),
        "inferior": ("I", "A", -90),
        "posterior":("P", "S", -90),
    },
    "rh": {
        "lateral":  ("R", "S", -90),
        "medial":   ("L", "S",  90),
        "superior": ("S", "A", -90),
        "anterior": ("A", "S", -90),
        "inferior": ("I", "A", -90),
        "posterior":("P", "S", -90),
    },
}

DEFAULT_VIEWS = ["lateral", "medial", "superior", "anterior"]


# ---------------------------------------------------------------------------
# Configure the 3D view for figure-quality renders.
# ---------------------------------------------------------------------------
def clean_view(view_index=0, bg_white=True):
    vn = get_viewnode(view_index)
    vn.SetBoxVisible(False)
    vn.SetAxisLabelsVisible(False)
    if bg_white:
        vn.SetBackgroundColor(1, 1, 1)
        vn.SetBackgroundColor2(1, 1, 1)
    else:
        vn.SetBackgroundColor(0, 0, 0)
        vn.SetBackgroundColor2(0, 0, 0)


# ---------------------------------------------------------------------------
# Main entry point: position the camera for one hemisphere/view.
# ---------------------------------------------------------------------------
def set_view(hemi, view_name, view_index=0, margin=1.15, parallel=True,
             roll_deg=None):
    """
    Position the active 3D view camera to look at the {hemi} claustrum
    from {view_name}. Uses parallel (orthographic) projection by default
    so panel sizes are identical across views.

    Pass roll_deg to override the per-view roll in VIEW_PRESETS for one call.
    margin > 1 leaves padding around the bounding sphere.
    """
    assert hemi in ("lh", "rh")
    assert view_name in VIEW_PRESETS[hemi], (
        f"Unknown view '{view_name}'. Available: {list(VIEW_PRESETS[hemi])}")

    model    = get_model(hemi)
    focal    = model_center(model)
    radius   = model_radius(model)

    from_axis, up_axis, preset_roll = VIEW_PRESETS[hemi][view_name]
    direction = _axis(from_axis)        # camera sits along this axis from focal
    view_up   = _axis(up_axis)
    roll = preset_roll if roll_deg is None else roll_deg

    dist = radius * 4.0
    position = [focal[i] + direction[i] * dist for i in range(3)]

    view, cam = get_camera(view_index)
    cam.SetFocalPoint(*focal)
    cam.SetPosition(*position)
    cam.SetViewUp(*view_up)
    cam.SetParallelProjection(parallel)
    cam.SetParallelScale(radius * margin)
    cam.SetClippingRange(dist - radius * 2, dist + radius * 2)

    if roll:
        cam.Roll(roll)

    clean_view(view_index)
    view.renderWindow().Render()
    print(f"  set_view({hemi}, {view_name}): focal={focal}, "
          f"radius={radius:.2f}, parallel_scale={radius*margin:.2f}")


# ---------------------------------------------------------------------------
# Visibility helper: show only one hemisphere at a time.
# ---------------------------------------------------------------------------
def show_only(hemi):
    """Make {hemi} visible and hide the other claustrum model."""
    for h in ("lh", "rh"):
        try:
            m = get_model(h)
            m.GetDisplayNode().SetVisibility(h == hemi)
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# Screenshot capture
# ---------------------------------------------------------------------------
def capture(filepath, view_index=0, width=1200, height=1200):
    """Save the current 3D view to PNG at the requested resolution."""
    view = get_threeD_view(view_index)
    # Force a render first so the framebuffer is up to date.
    view.renderWindow().Render()

    cap = slicer.qMRMLScreenShotDialog()  # noqa: F841  (unused; ScreenCapture is cleaner)
    # Use vtkRenderLargeImage for high-res screenshots that match the FOV.
    rw = view.renderWindow()
    renderer = rw.GetRenderers().GetFirstRenderer()

    rli = vtk.vtkRenderLargeImage()
    rli.SetInput(renderer)
    # magnification = round(width / current_window_width) — keep simple at 2x
    rli.SetMagnification(max(1, int(round(width / rw.GetSize()[0]))))
    rli.Update()

    writer = vtk.vtkPNGWriter()
    writer.SetFileName(filepath)
    writer.SetInputConnection(rli.GetOutputPort())
    writer.Write()
    print(f"  wrote {filepath}")


def capture_all_views(out_dir, views=None, hemispheres=("lh", "rh"),
                      width=1200, height=1200):
    """Generate a full panel set: hemi x view PNGs in {out_dir}."""
    os.makedirs(out_dir, exist_ok=True)
    views = views or DEFAULT_VIEWS
    for hemi in hemispheres:
        show_only(hemi)
        for vw in views:
            set_view(hemi, vw)
            capture(os.path.join(out_dir, f"claustrum_{hemi}_{vw}.png"),
                    width=width, height=height)
    # Restore both visible at end
    for h in hemispheres:
        try:
            get_model(h).GetDisplayNode().SetVisibility(True)
        except RuntimeError:
            pass
    print(f"\nDone. Panels written to {out_dir}")
