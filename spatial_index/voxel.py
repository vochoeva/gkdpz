# VOXEL GRID - SPATIAL HASHING, NEAREST NEIGHBOURS AND CURVATURE

# Authors: Hana Struňáková, Eva Vochozková
# Date: 22.11.2026

# Reference materials and library documentation:
# - BAYER, T.: Geoinformatika example code (Prostorová indexace s využıtím gridu)
  
# - NumPy:
#   https://numpy.org/doc/stable/reference/generated/numpy.cov.html
#   https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html

# - Matplotlib:
#   https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.plot.html
#   https://matplotlib.org/stable/api/toolkits/mplot3d/axes3d.html

# - Python Software Foundation: time.process_time()
#   https://docs.python.org/3/library/time.html#time.process_time

# AI tools assisted with the general approach, syntax, debugging and code refinement; the authors are responsible for verifying the results.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from time import process_time


# Read the X, Y and Z coordinates from a text file
# Each line contains three numbers: X, Y and Z.
def loadPoints(file):
    X = []
    Y = []
    Z = []

    with open(file) as f:
        for line in f:
            x, y, z = line.split()
            X.append(float(x))
            Y.append(float(y))
            Z.append(float(z))

    return X, Y, Z


# Set up the voxel grid
# Divide the point cloud into n_r parts along X, Y and Z.
# This makes a 3D grid of small cells.
def init_spat_index(X, Y, Z, n_r):
    x_min = min(X)
    y_min = min(Y)
    z_min = min(Z)

    # Find the size of the point cloud in each direction
    dx = max(X) - x_min
    dy = max(Y) - y_min
    dz = max(Z) - z_min

    # Find the size of one voxel
    bx = dx / n_r
    by = dy / n_r
    bz = dz / n_r

    return x_min, y_min, z_min, dx, dy, dz, bx, by, bz


# Find which voxel a point belongs to
# Use the coordinates to find the right cell.
def get3Dindex(x, y, z, dx, dy, dz, x_min, y_min, z_min, n_r):
    ix = int((x - x_min) / dx * n_r)
    iy = int((y - y_min) / dy * n_r)
    iz = int((z - z_min) / dz * n_r)

    # Make sure the cell number stays inside the grid
    # Points on the outer edge must stay inside the grid.
    ix = min(ix, n_r - 1)
    iy = min(iy, n_r - 1)
    iz = min(iz, n_r - 1)

    return ix, iy, iz


# Give each voxel its own number
# Use one number to find the voxel in the dictionary.
def hash(ix, iy, iz, n_r):
    return ix + iy * n_r + iz * n_r**2


# Put the points into their voxels using a dictionary
# H stores the points in each voxel; J stores the voxel for each point.
# We only save voxels that contain points.
def voxelize(X, Y, Z, dx, dy, dz, x_min, y_min, z_min, n_r):
    H = {}  # voxel number -> point numbers
    J = []  # point number -> voxel number

    for i in range(len(X)):
        ix, iy, iz = get3Dindex(
            X[i], Y[i], Z[i], dx, dy, dz, x_min, y_min, z_min, n_r
        )
        voxel_id = hash(ix, iy, iz, n_r)

        if voxel_id not in H:
            H[voxel_id] = []

        H[voxel_id].append(i)
        J.append(voxel_id)

    return H, J


# Find the closest point by checking nearby cells
# Start in the current cell and continue into nearby cells.
def getNNVoxel(i, X, Y, Z, H, J, n_r, bx, by, bz):
    d_min = float('inf')
    nearest = -1

    # Find the X, Y and Z cell numbers of this point
    voxel_id = J[i]
    ix0 = voxel_id % n_r
    iy0 = (voxel_id // n_r) % n_r
    iz0 = voxel_id // n_r**2
    # Use the smallest cell side to decide when to stop searching.
    min_size = min(bx, by, bz)

    # Check nearby cells, one layer at a time
    for radius in range(n_r):
        for ix in range(max(0, ix0 - radius), min(n_r, ix0 + radius + 1)):
            for iy in range(max(0, iy0 - radius), min(n_r, iy0 + radius + 1)):
                for iz in range(max(0, iz0 - radius), min(n_r, iz0 + radius + 1)):

                    # Check only the new layer of cells
                    if max(abs(ix - ix0), abs(iy - iy0), abs(iz - iz0)) != radius:
                        continue

                    candidates = H.get(hash(ix, iy, iz, n_r), [])

                    for j in candidates:
                        # Skip the point itself, even if other points have the same coordinates.
                        if i == j:
                            continue

                        dx = X[i] - X[j]
                        dy = Y[i] - Y[j]
                        dz = Z[i] - Z[j]
                        d = (dx*dx + dy*dy + dz*dz)**0.5

                        if d < d_min:
                            d_min = d
                            nearest = j

        # Stop when points in other cells cannot be closer
        if d_min <= radius * min_size:
            break

    return nearest, d_min


# Find the k closest points by checking nearby cells and keep them for the curvature calculation.
def getKNNVoxel(i, X, Y, Z, H, J, n_r, bx, by, bz, k=30):
    distances = []

    voxel_id = J[i]
    ix0 = voxel_id % n_r
    iy0 = (voxel_id // n_r) % n_r
    iz0 = voxel_id // n_r**2
    # Use the smallest cell side to decide when to stop searching.
    min_size = min(bx, by, bz)

    # Check nearby cells, one layer at a time
    for radius in range(n_r):
        for ix in range(max(0, ix0 - radius), min(n_r, ix0 + radius + 1)):
            for iy in range(max(0, iy0 - radius), min(n_r, iy0 + radius + 1)):
                for iz in range(max(0, iz0 - radius), min(n_r, iz0 + radius + 1)):

                    # Check only the new layer of cells
                    if max(abs(ix - ix0), abs(iy - iy0), abs(iz - iz0)) != radius:
                        continue

                    candidates = H.get(hash(ix, iy, iz, n_r), [])

                    for j in candidates:
                        # Skip the point itself, even if other points have the same coordinates.
                        if i == j:
                            continue

                        dx = X[i] - X[j]
                        dy = Y[i] - Y[j]
                        dz = Z[i] - Z[j]
                        d2 = dx*dx + dy*dy + dz*dz
                        distances.append((d2, j))

        if len(distances) >= k:
            distances.sort()
            kth_distance2 = distances[k - 1][0]

            # Stop when points in other cells cannot be closer
            if kth_distance2 <= (radius * min_size)**2:
                break

    distances.sort()
    neighbours = [j for d2, j in distances[:k]]
    return neighbours


# Calculate density using distances to the closest points
def computeDensity(X, Y, Z, H, J, n_r, bx, by, bz):
    sum_dist = 0

    for i in range(len(X)):
        nearest, distance = getNNVoxel(i, X, Y, Z, H, J, n_r, bx, by, bz)
        sum_dist += distance

    d_aver = sum_dist / len(X)
    rho = 1 / d_aver**3
    return d_aver, rho


# Calculate the curvature of one point using PCA
# Use the 30 closest points to calculate the local shape.
# Calculate curvature from the three values returned by PCA.
def computeCurvature(i, X, Y, Z, H, J, n_r, bx, by, bz):
    neighbours = getKNNVoxel(i, X, Y, Z, H, J, n_r, bx, by, bz, k=30)
    points = np.array([[X[j], Y[j], Z[j]] for j in neighbours])

    covariance = np.cov(points, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    total = sum(eigenvalues)

    # If all nearby points are at one place, return zero.
    if total == 0:
        return 0.0

    return eigenvalues[0] / total


# MAIN
# Run the calculations and measure their times.
# The times show how much CPU time the calculations take.

# Load all the points
X, Y, Z = loadPoints('tree_18.txt')
n = len(X)
n_r = 10  # number of voxels in each direction

# Build the spatial index
t_start = process_time()
x_min, y_min, z_min, dx, dy, dz, bx, by, bz = init_spat_index(X, Y, Z, n_r)
H, J = voxelize(X, Y, Z, dx, dy, dz, x_min, y_min, z_min, n_r)
index_time = process_time() - t_start

# Calculate density
t_start = process_time()
d_aver, rho = computeDensity(X, Y, Z, H, J, n_r, bx, by, bz)
density_time = process_time() - t_start

# Calculate curvature for all points
t_start = process_time()
curvatures = []
for i in range(n):
    curvature = computeCurvature(i, X, Y, Z, H, J, n_r, bx, by, bz)
    curvatures.append(curvature)
curvature_time = process_time() - t_start

# Print the results
print("Average nearest neighbour distance:", d_aver)
print("Spatial density:", rho)
print("Spatial indexing time:", index_time, "seconds")
print("Density calculation time:", density_time, "seconds")
print("Curvature calculation time:", curvature_time, "seconds")
print("Total calculation time:", index_time + density_time + curvature_time, "seconds")


# TIME TEST: How time changes with the number of points
# Test the same point counts as in the other scripts.
test_sizes = [100, 500, 1000, 2500, 5000, 10000, 15000, n]
test_times = []

for size in test_sizes:
    X_test = X[:size]
    Y_test = Y[:size]
    Z_test = Z[:size]

    t_start = process_time()

    x0, y0, z0, dx_t, dy_t, dz_t, bx_t, by_t, bz_t = init_spat_index(
        X_test, Y_test, Z_test, n_r
    )
    H_test, J_test = voxelize(
        X_test, Y_test, Z_test, dx_t, dy_t, dz_t, x0, y0, z0, n_r
    )
    computeDensity(
        X_test, Y_test, Z_test, H_test, J_test, n_r, bx_t, by_t, bz_t
    )

    test_times.append(process_time() - t_start)
    print("Points:", size, "Time:", test_times[-1], "seconds")


# TIME TEST: How time changes with voxel size
# Use the same points, but change the number of voxels.
# Time both creating the grid and calculating density.
grid_sizes = [6, 8, 10, 12, 15, 20]
voxel_volumes = []
voxel_times = []

for n_r_test in grid_sizes:
    t_start = process_time()

    x0, y0, z0, dx_t, dy_t, dz_t, bx_t, by_t, bz_t = init_spat_index(
        X, Y, Z, n_r_test
    )
    H_test, J_test = voxelize(
        X, Y, Z, dx_t, dy_t, dz_t, x0, y0, z0, n_r_test
    )
    computeDensity(
        X, Y, Z, H_test, J_test, n_r_test, bx_t, by_t, bz_t
    )

    voxel_volume = bx_t * by_t * bz_t
    voxel_volumes.append(voxel_volume)
    voxel_times.append(process_time() - t_start)

    print("Grid size:", n_r_test,
          "Voxel volume:", voxel_volume,
          "Time:", voxel_times[-1], "seconds")


# GRAPH: Calculation time for different numbers of points
plt.figure(figsize=(8, 5))
plt.plot(test_sizes, test_times, marker='o')
plt.xlabel("Number of points")
plt.ylabel("Calculation time [s]")
plt.title("Voxel search - calculation time")
plt.grid(True)
plt.tight_layout()

# GRAPH: Calculation time for different voxel sizes
plt.figure(figsize=(8, 5))
plt.plot(voxel_volumes, voxel_times, marker='o')
plt.xlabel("Voxel volume [coordinate units³]")
plt.ylabel("Calculation time [s]")
plt.title("Voxel search - calculation time vs voxel size")
plt.grid(True)
plt.tight_layout()

# GRAPH: Show the points in 3D, coloured by curvature
# Keep the tree from looking stretched.
fig = plt.figure(figsize=(10, 8))
ax = fig.add_axes([0.06, 0.10, 0.78, 0.78], projection='3d')
points = ax.scatter(X, Y, Z, c=curvatures, cmap='viridis', s=1.2, linewidths=0)

# Choose the viewing angle and keep the tree shape correct
ax.set_box_aspect((dx, dy, dz), zoom=0.97)
ax.set_proj_type('ortho')
ax.view_init(elev=16, azim=-50)

# Set labels and numbers on the axes
ax.set_xlabel("X", labelpad=6)
ax.set_ylabel("Y", labelpad=6)
ax.set_zlabel("Z", labelpad=8)
ax.set_xticks([min(X), (min(X) + max(X)) / 2])
ax.set_yticks([(min(Y) + max(Y)) / 2, max(Y)])
ax.set_zticks(np.linspace(min(Z), max(Z), 4))

# Choose how the axis numbers are displayed
ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.zaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.tick_params(labelsize=9, pad=0)
ax.set_title("Point cloud curvature - Voxel method", pad=8)

# Add a colour scale for curvature
cax = fig.add_axes([0.78, 0.23, 0.022, 0.56])
fig.colorbar(points, cax=cax, label="Curvature")

# Show all three graphs
plt.show()
