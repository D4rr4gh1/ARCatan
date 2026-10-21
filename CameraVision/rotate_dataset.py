"""TEMPORARY: multiplies a labelled pieces dataset by 6 using 60 degree rotations.

The top-down board is a regular hexagon centred in the image, so turning it by any multiple
of 60 degrees gives another valid board. Each image is saved at all 6 rotations with its
labels rotated to match.

Expects a YOLO dataset folder with images/ and labels/ (same file names, .txt labels).
Both label formats work:
  detect: class cx cy w h            (axis-aligned box, values 0-1)
  obb:    class x1 y1 x2 y2 x3 y3 x4 y4  (rotated box corners, values 0-1)
Axis-aligned boxes grow when rotated (the new box must contain the turned one), so rotated
roads get loose boxes. Labelling with obb avoids that.

Rotate only the training split. Rotated copies of a validation image would make the
validation score look better than it is.

Usage: python rotate_dataset.py <dataset folder> <output folder>
"""
import os
import sys
import cv2
import numpy as np


def rotate_points(points, matrix):
  """Applies a 2x3 rotation to an (N, 2) array of pixel points."""
  return cv2.transform(np.float32([points]), matrix)[0]


def rotate_label_line(line, matrix, width, height):
  """Rotates one YOLO label line. Returns the new line, or None if it left the image."""
  values = line.split()
  cls, numbers = values[0], np.float32(values[1:])
  scale = np.float32([width, height])

  if len(numbers) == 8:  # obb: rotate the 4 corners
    corners = rotate_points(numbers.reshape(4, 2) * scale, matrix) / scale
    if not ((corners >= 0) & (corners <= 1)).all():
      return None  # partly out of the image (only pieces off the board can be)
    return " ".join([cls] + [f"{v:.6f}" for v in corners.ravel()])

  if len(numbers) == 4:  # detect: rotate the box corners, then take their bounding box
    cx, cy, w, h = numbers
    corners = np.float32([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                          [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
    corners = rotate_points(corners * scale, matrix) / scale
    low, high = corners.min(axis=0), corners.max(axis=0)
    if (low < 0).any() or (high > 1).any():
      return None
    centre, size = (low + high) / 2, high - low
    return f"{cls} {centre[0]:.6f} {centre[1]:.6f} {size[0]:.6f} {size[1]:.6f}"

  raise ValueError(f"Unrecognised label line: {line!r}")


def main(source, output):
  os.makedirs(os.path.join(output, "images"), exist_ok=True)
  os.makedirs(os.path.join(output, "labels"), exist_ok=True)
  count = 0
  for filename in sorted(os.listdir(os.path.join(source, "images"))):
    name, extension = os.path.splitext(filename)
    image = cv2.imread(os.path.join(source, "images", filename))
    if image is None:
      continue
    label_path = os.path.join(source, "labels", name + ".txt")
    lines = open(label_path).read().split("\n") if os.path.exists(label_path) else []
    lines = [line for line in lines if line.strip()]
    height, width = image.shape[:2]

    for angle in range(0, 360, 60):
      # Rotate about the image centre, which is the board centre in the top-down view.
      # The corners outside the board turn into black triangles; nothing is labelled there.
      matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
      rotated = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC)
      new_lines = [rotate_label_line(line, matrix, width, height) for line in lines]
      suffix = f"_r{angle}"
      cv2.imwrite(os.path.join(output, "images", name + suffix + extension), rotated)
      with open(os.path.join(output, "labels", name + suffix + ".txt"), "w") as f:
        f.write("\n".join(line for line in new_lines if line is not None) + "\n")
      count += 1
  print(f"Wrote {count} images to {output}")


if __name__ == "__main__":
  if len(sys.argv) != 3:
    sys.exit(__doc__)
  main(sys.argv[1], sys.argv[2])
