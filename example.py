"""A synthetic width mismatch. No images, models, or files are read."""
import json
import numpy as np
from octa_metrics import per_eye_summary


def main():
    thin = np.zeros((40, 40), dtype=bool)
    thin[20, 5:35] = True
    wide = thin | np.roll(thin, 1, axis=0) | np.roll(thin, -1, axis=0)
    short = thin.copy()
    short[20, 32:] = False
    result = per_eye_summary(wide, thin, short, thin)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
