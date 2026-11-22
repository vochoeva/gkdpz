# KD-TREE - 3D NEAREST NEIGHBOURS, SPATIAL DENSITY AND CURVATURE

# Authors: Hana Struňáková, Eva Vochozková
# Date: 22.11.2026

# Reference materials and library documentation:
# - University of Illinois, CS 225: k-d Trees (median-based tree construction)
#   https://courses.grainger.illinois.edu/cs225/sp2026/resources/kd-tree/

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


# Store one point in the KD-tree
# Keep the point number, even if two points share a location.
class KDNode:
    def __init__(self, point, axis, point_index):
        self.point = point
        self.axis = axis
        self.point_index = point_index
        self.left = None
        self.right = None


# Create the KD-tree and use it to find nearby points
# Split the points into smaller groups to make searching faster.
class KDTree:
    def __init__(self, X, Y, Z):
        self.points = [[X[i], Y[i], Z[i]] for i in range(len(X))]
        indices = list(range(len(self.points)))
        self.root = self._build_tree(indices, 0)

    # Split the points into two groups, using one axis at a time
    # Switch between X, Y and Z and choose the middle point.
    # The remaining points go to the left or right side.
    def _build_tree(self, indices, depth):
        if not indices:
            return None

        axis = depth % 3  # switch between X, Y and Z
        indices.sort(key=lambda i: self.points[i][axis])
        middle = len(indices) // 2
        point_index = indices[middle]

        node = KDNode(self.points[point_index], axis, point_index)
        node.left = self._build_tree(indices[:middle], depth + 1)
        node.right = self._build_tree(indices[middle + 1:], depth + 1)

        return node

    # Find the closest point
    def getNN(self, i):
        query = self.points[i]
        nearest, d_min2 = self._searchNN(
            self.root, query, i, -1, float('inf')
        )
        return nearest, d_min2**0.5

    # Search for the closest point
    def _searchNN(self, node, query, i, nearest, d_min2):
        if node is None:
            return nearest, d_min2

        dx = query[0] - node.point[0]
        dy = query[1] - node.point[1]
        dz = query[2] - node.point[2]
        d2 = dx*dx + dy*dy + dz*dz

        # Do not count the point itself as its own neighbour
        # Other points at the same location are allowed.
        if node.point_index != i and d2 < d_min2:
            d_min2 = d2
            nearest = node.point_index

        axis = node.axis
        diff = query[axis] - node.point[axis]

        # Start with the side where the point is located
        if diff < 0:
            first = node.left
            second = node.right
        else:
            first = node.right
            second = node.left

        nearest, d_min2 = self._searchNN(
            first, query, i, nearest, d_min2
        )

        # Use the dividing line to check if the other side is worth searching.
        # Check the other side too, if it could have a closer point
        if diff*diff <= d_min2:
            nearest, d_min2 = self._searchNN(
                second, query, i, nearest, d_min2
            )

        return nearest, d_min2

    # Find the k closest points
    # Save up to k closest points and their distances.
    def getKNN(self, i, k=30):
        query = self.points[i]
        best = []  # list of distances and point numbers
        self._searchKNN(self.root, query, i, k, best)
        return [index for d2, index in best]

    # Search for the k closest points
    def _searchKNN(self, node, query, i, k, best):
        if node is None:
            return

        dx = query[0] - node.point[0]
        dy = query[1] - node.point[1]
        dz = query[2] - node.point[2]
        d2 = dx*dx + dy*dy + dz*dz

        # Keep the k closest points, but not the point itself
        if node.point_index != i:
            candidate = (d2, node.point_index)

            if len(best) < k:
                best.append(candidate)
                best.sort()
            elif candidate < best[-1]:
                best[-1] = candidate
                best.sort()

        axis = node.axis
        diff = query[axis] - node.point[axis]

        # Start with the side where the point is located
        if diff < 0:
            first = node.left
            second = node.right
        else:
            first = node.right
            second = node.left

        self._searchKNN(first, query, i, k, best)

        # Check the other side if we do not have enough points
        # or if it might contain a closer point.
        if len(best) < k or diff*diff <= best[-1][0]:
            self._searchKNN(second, query, i, k, best)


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
# Find three values showing how the nearby points are spread out.
# Use the smallest value divided by their total.
def computeCurvature(tree, i):
    neighbours = tree.getKNN(i, k=30)
    points = np.array([tree.points[j] for j in neighbours])

    covariance = np.cov(points, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    total = sum(eigenvalues)

    # The nearby points might all have the same coordinates.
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
tree = KDTree(X, Y, Z)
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
print("Average nearest neighbour distance:", d_aver)
print("Spatial density:", rho)
print("KD-tree construction time:", index_time, "seconds")
print("Density calculation time:", density_time, "seconds")
print("Curvature calculation time:", curvature_time, "seconds")
print("Total calculation time:", index_time + density_time + curvature_time, "seconds")


# TIME TEST: How time changes with the number of points
# Build a new tree for each test, and include that time.
# Test the same point counts as in the other scripts.
test_sizes = [100, 500, 1000, 2500, 5000, 10000, 15000]
test_times = []

for size in test_sizes:
    X_test = X[:size]
    Y_test = Y[:size]
    Z_test = Z[:size]

    t_start = process_time()
    tree_test = KDTree(X_test, Y_test, Z_test)
    computeDensity(tree_test)
    test_times.append(process_time() - t_start)

    print("Points:", size, "Time:", test_times[-1], "seconds")

# Use the time already measured for all the points
test_sizes.append(n)
test_times.append(index_time + density_time)


# GRAPH: Calculation time for different numbers of points
plt.figure(figsize=(8, 5))
plt.plot(test_sizes, test_times, marker='o')
plt.xlabel("Number of points")
plt.ylabel("Calculation time [s]")
plt.title("KD-tree search - calculation time")
plt.grid(True)
plt.tight_layout()

# GRAPH: Show the points in 3D, coloured by curvature
# Use the same 3D view as in the other scripts.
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
ax.set_title("Point cloud curvature - KD-tree method", pad=8)

# Add a colour scale for curvature
cax = fig.add_axes([0.78, 0.23, 0.022, 0.56])
fig.colorbar(points, cax=cax, label="Curvature")

# Show both graphs
plt.show()
