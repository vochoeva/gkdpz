# OCTREE - 3D NEAREST NEIGHBOURS, SPATIAL DENSITY AND CURVATURE

# Authors: Hana Strunakova, Eva Vochozkova
# Date: 22.11.2026

# Reference materials and library documentation:
# - RIZKI, P. N. M., PARK, J., OH, S., LEE, H. (2015):
#   STR-octree indexing method for processing LiDAR data. IEEE SENSORS.
#   https://doi.org/10.1109/ICSENS.2015.7370455
#   General Octree background only; STR-Octree extensions are NOT used here.

# - BAYER, T.: Geoinformatika example code (Prostorova indexace s vyuzitim gridu)
   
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


# Store one part of the Octree
# Each part is a cube. The smallest cubes store the points.
class OctreeNode:
    def __init__(self, center, half_size, indices):
        self.center = center
        self.half_size = half_size
        self.indices = indices
        self.children = [None] * 8


# Create the Octree and search for nearby points
# Divide the space into smaller cubes to make searching faster.
class Octree:
    def __init__(self, X, Y, Z, max_points=30, max_depth=16):
        self.points = [(X[i], Y[i], Z[i]) for i in range(len(X))]
        self.max_points = max_points
        self.max_depth = max_depth

        # Start with one cube around all the points
        # Make the cube large enough to fit every point.
        # Addextra space around the edges.
        center = (
            (min(X) + max(X)) / 2,
            (min(Y) + max(Y)) / 2,
            (min(Z) + max(Z)) / 2
        )
        max_extent = max(
            max(X) - min(X),
            max(Y) - min(Y),
            max(Z) - min(Z)
        )
        half_size = max_extent / 2 + 1e-6

        indices = list(range(len(self.points)))
        self.root = OctreeNode(center, half_size, indices)
        self._subdivide(self.root, 0)

    # Split each cube into up to eight smaller cubes
    # Stop when a cube has few enough points or is too deep.
    def _subdivide(self, node, depth):
        if len(node.indices) <= self.max_points or depth >= self.max_depth:
            return

        cx, cy, cz = node.center
        child_half = node.half_size / 2
        groups = [[] for _ in range(8)]

        # Put each point into one of the eight smaller cubes
        # Use X, Y and Z to choose the right cube.
        for i in node.indices:
            x, y, z = self.points[i]
            child_id = int(x >= cx) + 2 * int(y >= cy) + 4 * int(z >= cz)
            groups[child_id].append(i)

        # Create only cubes that contain points
        for child_id in range(8):
            if not groups[child_id]:
                continue

            child_center = (
                cx + child_half * (1 if child_id & 1 else -1),
                cy + child_half * (1 if child_id & 2 else -1),
                cz + child_half * (1 if child_id & 4 else -1)
            )
            child = OctreeNode(child_center, child_half, groups[child_id])
            node.children[child_id] = child
            self._subdivide(child, depth + 1)

        # Keep the point numbers only in the smallest cubes
        # Bigger cubes only help to find where to look.
        node.indices = None

    # Find the closest point
    def getNN(self, i):
        query = self.points[i]
        nearest, d_min2 = self._searchNN(
            self.root, query, i, -1, float('inf')
        )
        return nearest, d_min2**0.5

    # Search for the closest point
    # Compare distances
    def _searchNN(self, node, query, i, nearest, d_min2):
        if node is None:
            return nearest, d_min2

        cx, cy, cz = node.center
        h = node.half_size

        # Find how close the point could be to this cube.
        # The distance is zero if the point is inside the cube.
        dx = max(abs(query[0] - cx) - h, 0)
        dy = max(abs(query[1] - cy) - h, 0)
        dz = max(abs(query[2] - cz) - h, 0)
        box_d2 = dx*dx + dy*dy + dz*dz

        # Skip cubes that are too far away
        if box_d2 > d_min2:
            return nearest, d_min2

        if node.indices is not None:
            # Check the points stored in this small cube
            for j in node.indices:
                if i == j:
                    continue

                px = query[0] - self.points[j][0]
                py = query[1] - self.points[j][1]
                pz = query[2] - self.points[j][2]
                d2 = px*px + py*py + pz*pz

                if d2 < d_min2:
                    d_min2 = d2
                    nearest = j
        else:
            # First check the cube containing our point
            child_id = (
                int(query[0] >= cx)
                + 2 * int(query[1] >= cy)
                + 4 * int(query[2] >= cz)
            )
            nearest, d_min2 = self._searchNN(
                node.children[child_id], query, i, nearest, d_min2
            )

            # Then check other cubes if they might have a closer point
            for j in range(8):
                if j == child_id:
                    continue
                nearest, d_min2 = self._searchNN(
                    node.children[j], query, i, nearest, d_min2
                )

        return nearest, d_min2

    # Find the k closest points
    # Keep a list of up to k closest points and distances.
    def getKNN(self, i, k=30):
        query = self.points[i]
        best = []  # list of distances and point numbers
        self._searchKNN(self.root, query, i, k, best)
        return [index for d2, index in best]

    # Search for the k closest points
    def _searchKNN(self, node, query, i, k, best):
        if node is None:
            return

        cx, cy, cz = node.center
        h = node.half_size

        # Find how close the point could be to this cube.
        # The distance is zero if the point is inside the cube.
        dx = max(abs(query[0] - cx) - h, 0)
        dy = max(abs(query[1] - cy) - h, 0)
        dz = max(abs(query[2] - cz) - h, 0)
        box_d2 = dx*dx + dy*dy + dz*dz

        # Skip cubes that are too far away
        if len(best) == k and box_d2 > best[-1][0]:
            return

        if node.indices is not None:
            # Keep the k closest points, but not the point itself
            # Other points at the same location still count.
            for j in node.indices:
                if i == j:
                    continue

                px = query[0] - self.points[j][0]
                py = query[1] - self.points[j][1]
                pz = query[2] - self.points[j][2]
                d2 = px*px + py*py + pz*pz
                candidate = (d2, j)

                if len(best) < k:
                    best.append(candidate)
                    best.sort()
                elif candidate < best[-1]:
                    best[-1] = candidate
                    best.sort()
        else:
            # First check the cube containing our point
            child_id = (
                int(query[0] >= cx)
                + 2 * int(query[1] >= cy)
                + 4 * int(query[2] >= cz)
            )
            self._searchKNN(node.children[child_id], query, i, k, best)

            # Check the other small cubes
            for j in range(8):
                if j == child_id:
                    continue
                self._searchKNN(node.children[j], query, i, k, best)


# Calculate density from the average distance to the closest point
def computeDensity(tree):
    n = len(tree.points)
    sum_dist = 0

    for i in range(n):
        nearest, distance = tree.getNN(i)
        sum_dist += distance

    d_aver = sum_dist / n
    rho = 1 / d_aver**3
    return d_aver, rho


# Calculate the curvature of one point using PCA
# PCA gives three values for how the nearby points are spread out.
# Use the smallest value divided by their total.
def computeCurvature(tree, i):
    neighbours = tree.getKNN(i, k=30)
    points = np.array([tree.points[j] for j in neighbours])

    covariance = np.cov(points, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    total = sum(eigenvalues)

    # Return zero if the total is zero.
    if total == 0:
        return 0.0

    return eigenvalues[0] / total


# MAIN
# Run the calculations and measure their times.
# The times show how much CPU time the calculations take.

# Load all the points
X, Y, Z = loadPoints('tree_18.txt')
n = len(X)

# Build the spatial index
t_start = process_time()
tree = Octree(X, Y, Z)
index_time = process_time() - t_start

# Calculate density
t_start = process_time()
d_aver, rho = computeDensity(tree)
density_time = process_time() - t_start

# Calculate curvature for all points
t_start = process_time()
curvatures = []
for i in range(n):
    curvature = computeCurvature(tree, i)
    curvatures.append(curvature)
curvature_time = process_time() - t_start

# Print the results
print('Average nearest neighbour distance:', d_aver)
print('Spatial density:', rho)
print('Octree construction time:', index_time, 'seconds')
print('Density calculation time:', density_time, 'seconds')
print('Curvature calculation time:', curvature_time, 'seconds')
print('Total calculation time:', index_time + density_time + curvature_time, 'seconds')


# TIME TEST: How time changes with the number of points
# Include time for building the tree in the test.
# Test the same point counts as in the other scripts.
test_sizes = [100, 500, 1000, 2500, 5000, 10000, 15000]
test_times = []

for size in test_sizes:
    X_test = X[:size]
    Y_test = Y[:size]
    Z_test = Z[:size]

    t_start = process_time()
    tree_test = Octree(X_test, Y_test, Z_test)
    computeDensity(tree_test)
    test_times.append(process_time() - t_start)

    print('Points:', size, 'Time:', test_times[-1], 'seconds')

# Use the time already measured for all the points
test_sizes.append(n)
test_times.append(index_time + density_time)


# GRAPH: Calculation time for different numbers of points
plt.figure(figsize=(8, 5))
plt.plot(test_sizes, test_times, marker='o')
plt.xlabel('Number of points')
plt.ylabel('Calculation time [s]')
plt.title('Octree search - calculation time')
plt.grid(True)
plt.tight_layout()

# GRAPH: Show the points in 3D, coloured by curvature
# Use the same view and colours as the other scripts.
dx = max(X) - min(X)
dy = max(Y) - min(Y)
dz = max(Z) - min(Z)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_axes([0.06, 0.10, 0.78, 0.78], projection='3d')
points = ax.scatter(X, Y, Z, c=curvatures, cmap='viridis', s=1.2, linewidths=0)

# Choose the viewing angle and keep the tree shape correct
ax.set_box_aspect((dx, dy, dz), zoom=0.97)
ax.set_proj_type('ortho')
ax.view_init(elev=16, azim=-50)

# Set labels and numbers on the axes
ax.set_xlabel('X', labelpad=6)
ax.set_ylabel('Y', labelpad=6)
ax.set_zlabel('Z', labelpad=8)
ax.set_xticks([min(X), (min(X) + max(X)) / 2])
ax.set_yticks([(min(Y) + max(Y)) / 2, max(Y)])
ax.set_zticks(np.linspace(min(Z), max(Z), 4))

# Choose how the axis numbers are displayed
ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.zaxis.set_major_formatter(FormatStrFormatter('%.1f'))
ax.tick_params(labelsize=9, pad=0)
ax.set_title('Point cloud curvature - Octree method', pad=8)

# Add a colour scale for curvature
cax = fig.add_axes([0.78, 0.23, 0.022, 0.56])
fig.colorbar(points, cax=cax, label='Curvature')

# Show both graphs
plt.show()
