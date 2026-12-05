"""Sample project entry point with an intentional NameError bug."""

from calculator import average


def run_report() -> None:
    scores = [88.0, 92.5, 79.5]
    mean_score = average(scores)
    # Intentional bug: misspelled variable name `mean_scroe`
    print(f"Average score: {mean_scroe:.2f}")


if __name__ == "__main__":
    run_report()

