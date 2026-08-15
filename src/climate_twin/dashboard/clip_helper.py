from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from shapely.geometry import MultiPolygon, Polygon


def _geom_to_mpl_path(geom):
    """Convert a shapely (Multi)Polygon to a matplotlib Path, holes included."""
    verts, codes = [], []

    def add_ring(ring):
        coords = list(ring.coords)
        verts.extend(coords)
        codes.append(MplPath.MOVETO)
        codes.extend([MplPath.LINETO] * (len(coords) - 2))
        codes.append(MplPath.CLOSEPOLY)

    polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    for poly in polys:
        add_ring(poly.exterior)
        for hole in poly.interiors:
            add_ring(hole)

    return MplPath(verts, codes)


def clip_to_boundary(artist, ax, boundary_gdf):
    """
    Clip a matplotlib artist (e.g. QuadMesh from pcolormesh) to a
    GeoDataFrame boundary. Slices through pixels at the border.
    """
    boundary_gdf = boundary_gdf.to_crs("EPSG:4326")
    geom = boundary_gdf.unary_union   # merge all features into one shape
    path = _geom_to_mpl_path(geom)
    patch = PathPatch(path, transform=ax.transData, facecolor="none",
                      edgecolor="none")
    ax.add_patch(patch)
    artist.set_clip_path(patch)