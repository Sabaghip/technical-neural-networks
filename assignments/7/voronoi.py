"""
Assignment 37: Voronoi tessellation of the N=2-dimensional unit square for the
given P=8 points, computed with scipy.spatial.Voronoi and clipped to the unit
square boundary.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi

points = np.array(
    [
        [0.1, 0.1],
        [0.5, 0.2],
        [0.2, 0.4],
        [0.9, 0.4],
        [0.6, 0.5],
        [0.2, 0.6],
        [0.7, 0.7],
        [0.4, 0.9],
    ]
)

# mirror the points across all 4 sides of the unit square so that the Voronoi
# diagram of the (finite) mirrored set, clipped to [0,1]x[0,1], gives exactly
# the tessellation of the 8 points bounded by the unit square.
mirrored = [
    points,
    np.column_stack([-points[:, 0], points[:, 1]]),       # reflect across x1=0
    np.column_stack([2 - points[:, 0], points[:, 1]]),    # reflect across x1=1
    np.column_stack([points[:, 0], -points[:, 1]]),       # reflect across x2=0
    np.column_stack([points[:, 0], 2 - points[:, 1]]),    # reflect across x2=1
]
all_points = np.vstack(mirrored)  # original 8 points stay at indices 0..7

vor = Voronoi(all_points)

fig, ax = plt.subplots(figsize=(6, 6))
for ridge_points, ridge_vertices in zip(vor.ridge_points, vor.ridge_vertices):
    if -1 in ridge_vertices:
        continue
    p1, p2 = ridge_points
    if p1 >= len(points) and p2 >= len(points):
        continue
    v1, v2 = vor.vertices[ridge_vertices[0]], vor.vertices[ridge_vertices[1]]
    ax.plot([v1[0], v2[0]], [v1[1], v2[1]], color="tab:blue", linewidth=1.2)

ax.scatter(points[:, 0], points[:, 1], color="black", zorder=5, s=35)
for i, (x, y) in enumerate(points, start=1):
    ax.annotate(f"{i}X", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=10)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Voronoi tessellation of the unit square, P=8 points")
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("voronoi.png", dpi=130)
print("saved voronoi.png")
