# NAIVE SEARCH - 3D NEAREST NEIGHBOURS AND SPATIAL DENSITY

# Authors: Hana Strunakova, Eva Vochozkova
# Date: 22.11.2026

# Reference materials and library documentation:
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


from time import process_time
import matplotlib.pyplot as plt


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


# Find the closest point by checking every other point
def getNN(i, X, Y, Z):
    d_min = float('inf')
    nearest = -1

    # Check the distance to each of the other points
    for j in range(len(X)):
        # Skip the point itself, but allow another point at the same location.
        if i == j:
            continue

        dx = X[i] - X[j]
        dy = Y[i] - Y[j]
        dz = Z[i] - Z[j]
        d = (dx*dx + dy*dy + dz*dz)**0.5

        if d < d_min:
            d_min = d
            nearest = j

    return nearest, d_min


# Calculate density from the average distance to the closest point
# Use the density formula from the assignment.
def computeDensity(X, Y, Z):
    n = len(X)
    sum_dist = 0

    for i in range(n):
        nearest, distance = getNN(i, X, Y, Z)
        sum_dist += distance

    d_aver = sum_dist / n
    rho = 1 / (d_aver**3)

    return d_aver, rho


# MAIN
# Run the calculations and measure their CPU times.

# Load the points
X, Y, Z = loadPoints('tree_18.txt')
n = len(X)

# Calculate density by checking all the points
start = process_time()
d_aver, rho = computeDensity(X, Y, Z)
elapsed_time = process_time() - start

print("Number of points:", n)
print("Average nearest neighbour distance:", d_aver)
print("Spatial density:", rho)
print("Density calculation time:", elapsed_time, "seconds")


# TIME TEST: How time changes with the number of points

# Test the same point counts as in the other scripts.
# Use the first 100, 500, etc. points for each test.
test_sizes = [100, 500, 1000, 2500, 5000, 10000, 15000]
test_times = []

for size in test_sizes:
    X_test = X[:size]
    Y_test = Y[:size]
    Z_test = Z[:size]

    start = process_time()
    computeDensity(X_test, Y_test, Z_test)
    test_times.append(process_time() - start)

# Use the time already measured for all the points
test_sizes.append(n)
test_times.append(elapsed_time)


# GRAPH: Calculation time for different numbers of points
plt.figure(figsize=(8, 5))
plt.plot(test_sizes, test_times, marker='o')
plt.xlabel("Number of points")
plt.ylabel("Calculation time [s]")
plt.title("Naive search - calculation time")
plt.grid(True)
plt.tight_layout()
plt.show()
