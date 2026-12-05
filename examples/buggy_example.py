"""Example Python script with an intentional IndexError bug for debugging demos."""


def calculate_moving_differences(numbers: list[int]) -> list[int]:
    """Return pairwise differences between consecutive elements."""
    differences: list[int] = []
    # Intentional bug: range(len(numbers)) accesses numbers[i + 1] past the end
    for i in range(len(numbers)):
        differences.append(numbers[i + 1] - numbers[i])
    return differences


def main() -> None:
    sample = [10, 15, 22, 30]
    result = calculate_moving_differences(sample)
    print(f"Moving differences: {result}")


if __name__ == "__main__":
    main()

