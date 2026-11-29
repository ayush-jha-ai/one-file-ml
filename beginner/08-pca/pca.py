import numpy as np


def main():
    # Load our data set
    # each row is one child: [height in m, arm span in m]
    x_train = np.array([[1.30, 1.28],
                        [1.38, 1.40],
                        [1.42, 1.39],
                        [1.50, 1.53],
                        [1.25, 1.22],
                        [1.45, 1.48]])   #features

    # move the data so its middle sits at (0, 0)
    x_centred, mean = centre_data(x_train)

    # some search settings
    # we will try this many directions, one degree apart, and keep the best
    number_of_angles = 180

    # run the search for the most spread-out direction
    best_angle, best_direction, spread_history = find_best_direction(x_centred, number_of_angles)

    # how much of all the spread does that one direction keep?
    total_spread = total_variance(x_centred)
    kept = spread_history[best_angle] / total_spread

    print(f"best direction: {best_angle} degrees, which is ({best_direction[0]:.4f}, {best_direction[1]:.4f})")
    print(f"one number per child keeps {kept:.1%} of the spread")

    # Each child's two measurements become one number: their position along that direction
    positions = project(x_centred, best_direction)
    print(f"each child as one number: {np.round(positions, 3)}")


def centre_data(x):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]

    # The average of each feature
    mean = np.zeros(n)
    for i in range(m):
        mean += x[i]
    mean *= 1/m

    # Take the average away from every example
    x_centred = np.zeros((m, n))
    for i in range(m):
        x_centred[i] = x[i] - mean

    return x_centred, mean


def project(x, direction):
    # Number of examples
    m = x.shape[0]
    positions = np.zeros(m)

    # Each example's position along the direction (a "dot product"):
    # first feature times the direction's first part, plus second times second
    for i in range(m):
        positions[i] = x[i, 0] * direction[0] + x[i, 1] * direction[1]

    return positions


def variance(values):
    # Number of values
    m = values.shape[0]
    total = 0

    # How spread out the values are: the average squared distance from 0
    # (the data is centred, so 0 is the middle)
    for i in range(m):
        total += values[i] ** 2

    return 1/m * total


def total_variance(x):
    # The spread along the first feature plus the spread along the second
    return variance(x[:, 0]) + variance(x[:, 1])


def find_best_direction(x, number_of_angles):
    # List to store the spread for every angle we try
    spread_history = []
    best_angle = 0
    best_spread = -1

    for angle in range(number_of_angles):
        # A direction one step long, pointing at this angle
        radians = np.radians(angle)
        direction = np.array([np.cos(radians), np.sin(radians)])

        # How spread out are the points along this direction?
        spread = variance(project(x, direction))
        spread_history.append(spread)

        # Keep the widest one so far
        if spread > best_spread:
            best_spread = spread
            best_angle = angle

    radians = np.radians(best_angle)
    best_direction = np.array([np.cos(radians), np.sin(radians)])

    return best_angle, best_direction, spread_history   # the winner, and the spread at every angle


if __name__ == "__main__":
    main()
