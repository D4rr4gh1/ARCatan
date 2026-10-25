import functools
import cv2
import numpy as np

# Ocean frame colour range in OpenCV HSV (H: 0-179, S and V: 0-255).
# Wide on purpose: the ocean's hue, saturation and brightness all drift with the room light.
# The tray is blue too, but it is told apart by shape (MAX_BLUE_FILL), not by colour.
BOARD_LOWER = [92, 80, 35]
BOARD_UPPER = [112, 255, 255]
MIN_BOARD_AREA = 0.01  # smallest blue blob tried as the board, as a fraction of the frame (the board
                       # is only ~2.5% when the camera sees the whole table)
MAX_BLUE_FILL = 0.6    # most of the outline that may be blue. The board is a ring of ocean around
                       # the tiles (about 35% blue); the tray's floor is solid (about 80%).
MAX_SIDE_RATIO = 1.8   # longest hexagon side over shortest; perspective stretches it a little
CANVAS_SIZE = 1000    # side of the square top-down image the board is warped into
# How far the board frame's corners stand out beyond the outermost hex centres, in hex spacings.
# Measured on the base board (where the hex spacing is 0.31 of the frame's corner radius) and
# assumed the same for the 5-6 player frame. This is only the starting guess: fit_lattice()
# then snaps the lattice onto the tile borders.
FRAME_CORNER = 1 / 0.31 - 2
# Largest correction fit_lattice() may make to the ideal guess: the change in scale or shear,
# and how far the board's centre moves, as a fraction of the hex spacing. A bigger one means
# the alignment went astray.
MAX_LATTICE_STRETCH = 0.1
MAX_LATTICE_SHIFT = 0.75
# fit_lattice() first searches shifts of the grid for the best start, as the fine alignment
# only finds its way from about a quarter of a hex away. The tiles sit loosely in the frame (on
# the 5-6 board up to half a hex from where the frame puts them), and the search stays under
# the hex spacing, where the repeating grid would match again one hex over. Scale is left to
# the fine alignment: searching it too favoured shrunken grids, which score over less board.
SEARCH_REACH = 0.6   # furthest shift searched, as a fraction of the hex spacing
SEARCH_STEPS = 13    # shifts tried across that reach, in each direction
SEARCH_SIZE = 0.25   # the search runs on the board shrunk by this much, for speed
# fit_lattice() ends with a precision pass against a sharp grid (thin lines, little blur). The
# usual grid is blurred so the alignment can find its way from further off, but that also makes
# it settle a few pixels loose. The pass tightened the fit on all 16 boards it was tried on,
# moving the grid about 4 px on a well-fitted 5-6 board. It may only shift and turn the grid:
# with the sharp grid only the borders between tiles count, and given scale (or perspective)
# too it shrank grids, pulling the outer edges in off the coastline roads.
SHARP_GRID = (3, 1.5)        # line width and blur of the sharp grid, in pixels
MAX_PRECISION_MOVE = 0.25    # most the precision pass may move any hex, as a fraction of the spacing
HEX_CROP = 1.0     # side of a hex crop (for the resource model), as a fraction of the hex spacing
TOKEN_CROP = 0.85  # side of a number token crop; tokens sit a little off-centre, so leave margin
# The pieces model was trained on top-down boards with everything outside the board hexagon
# blacked out, grown by this much so pieces on the coastline aren't clipped.
PIECES_MASK_MARGIN = 1.03
# Furthest a piece's centre may be from its slot, as a fraction of the hex spacing. Neighbouring
# road slots (edge midpoints) are half a spacing apart, so this must stay below 0.25.
SNAP_DISTANCE = 0.2
# Readings in a row the robber must be seen on a new hex before it counts as moved. A single
# reading isn't trusted: the robber's own red light changes how it looks, and a robber that
# flickered between seen and unseen made its light flash on and off.
ROBBER_STABLE_READINGS = 3
# Player piece colours as (L, a, b) in OpenCV's 8-bit Lab, where a = b = 128 is neutral. Each
# colour has two references, one measured in brighter and one in dimmer light: dim light dulls
# colours towards grey, and a single reference read dim blue as purple. Measured under the
# projector's light from the 5-6 and base captures. Room light gives quite different colours
# (white turns yellow, purple turns blue), and these misread about a third of pieces there.
PLAYER_COLOURS = {
  "red": [(123, 164, 146), (101, 158, 137)],
  "blue": [(130, 129, 86), (117, 138, 79)],
  "orange": [(168, 141, 166), (141, 138, 154)],
  "white": [(213, 120, 128), (193, 127, 127)],
  "green": [(148, 102, 135), (80, 123, 132)],
  "purple": [(104, 130, 120), (88, 132, 119)],
}
# How much lightness counts next to hue (a, b). Some is needed, as purple and white have nearly
# the same hue, but not much: a piece in shadow is darker but keeps its hue, and comparing
# lightness fully read shadowed orange as red.
LIGHTNESS_WEIGHT = 0.2
# Furthest a piece may be from its player colour (in weighted Lab) before it is called unknown.
# Pieces measured up to 23 from their colour.
MAX_COLOUR_DISTANCE = 30
COLOUR_SAMPLE = 0.6  # middle part of a piece's box that is sampled, so the tile behind is left out
ROLL_DIM = 0.25  # brightness of the hexes that don't produce in the roll view


class Layout:
  """A board layout: how many hexes each row has, and how many of each tile and token come
  with it. All the board geometry (hex centres, the frame outline, the hex spacing in the
  top-down view) is derived from the rows."""

  def __init__(self, name, rows, resource_counts, token_counts):
    self.name = name
    self.rows = rows                        # hexes per row, top to bottom
    self.resource_counts = resource_counts  # named as the resource model's classes
    self.token_counts = token_counts        # the desert(s) have none

    # Hex centres in units of the hex spacing, centred on the board. Rows are closer together
    # than the spacing because the hexes interlock.
    units = []
    for row, count in enumerate(rows):
      y = (row - (len(rows) - 1) / 2) * np.sqrt(3) / 2
      units += [(i - (count - 1) / 2, y) for i in range(count)]
    units = np.float32(units)

    # The frame is a hexagon (stretched for 5-6 players) with corners at 0, 60, ... degrees.
    # Each corner stands FRAME_CORNER beyond the outermost hex centre in its direction.
    directions = np.float32([[np.cos(a), np.sin(a)] for a in np.radians(np.arange(6) * 60)])
    outline = np.float32([units[np.argmax(units @ d)] + FRAME_CORNER * d for d in directions])

    # Scale so the frame fills 95% of the canvas, then centre everything in it.
    self.spacing = CANVAS_SIZE / 2 * 0.95 / np.abs(outline).max()  # pixels between hex centres
    self.units = units
    self.outline = CANVAS_SIZE / 2 + outline * self.spacing  # frame corners, clockwise from 0 degrees
    # How many ways the found frame corners can be matched to the outline that give different
    # boards: 1 for the base board (it looks the same after any 60 degree turn), 3 for the 5-6
    # board (the same only after a half turn).
    sides = np.round(np.linalg.norm(np.roll(self.outline, -1, axis=0) - self.outline, axis=1))
    self.turns = len({tuple(np.roll(sides, -shift)) for shift in range(6)})

  def hex_centres(self, warp=None):
    """Pixel centres of the hexes in the rectified view, row by row.
    `warp` is the correction from fit_lattice(); without it this is the ideal guess."""
    return apply_warp(CANVAS_SIZE / 2 + self.units * self.spacing, warp)

  def hex_corners(self, centre):
    """The 6 corners of the pointy-top hexagon around an (unwarped) centre."""
    x, y = centre
    size = self.spacing / np.sqrt(3)  # centre-to-corner distance
    return [(x + size * np.sin(np.radians(a)), y - size * np.cos(np.radians(a)))
            for a in range(0, 360, 60)]

  def shape_mismatch(self, corners):
    """How unlike this layout's frame the found corners are, and the rotation of the corners
    that matches it best. Compares the sides' relative lengths, so size doesn't matter."""
    def relative_sides(points):
      sides = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
      return sides / sides.mean()
    target = relative_sides(self.outline)
    mismatches = [np.abs(relative_sides(np.roll(corners, -shift, axis=0)) - target).sum()
                  for shift in range(6)]
    return min(mismatches), int(np.argmin(mismatches))


BASE = Layout("base", [3, 4, 5, 4, 3],
              {"forest": 4, "sheep": 4, "wheat": 4, "brick": 3, "ore": 3, "desert": 1},
              {2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 1})
# The 5-6 player extension adds 2 of each resource, a second desert and 10 more tokens.
FIVE_SIX = Layout("5-6", [3, 4, 5, 6, 5, 4, 3],
                  {"forest": 6, "sheep": 6, "wheat": 6, "brick": 5, "ore": 5, "desert": 2},
                  {2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 8: 3, 9: 3, 10: 3, 11: 3, 12: 2})
LAYOUTS = [BASE, FIVE_SIX]


def find_board(frame, exclude=None):
  """Finds the board's outer hexagon. Returns its 6 corners (clockwise), or None.
  `exclude` is an outline (camera pixels) to ignore: the dice tray, which is blue too and,
  set down touching the board, merged with it into one shape that isn't a hexagon. If nothing
  is found with it left out, the whole frame is tried, in case the outline was the board."""
  corners = find_board_once(frame, exclude)
  if corners is None and exclude is not None:
    corners = find_board_once(frame)
  return corners


def find_board_once(frame, exclude=None):
  hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
  mask = cv2.inRange(hsv, np.array(BOARD_LOWER), np.array(BOARD_UPPER))
  if exclude is not None:
    cv2.fillPoly(mask, [np.int32(exclude)], 0)
  # Closing joins the blue patches that the tiles, harbours and pieces cut apart.
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

  contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  # Try the blue blobs from biggest down and take the first one that is a board-shaped
  # hexagon. The biggest blob isn't always the board (tape, dice pieces, the tray).
  for contour in sorted(contours, key=cv2.contourArea, reverse=True):
    if cv2.contourArea(contour) < MIN_BOARD_AREA * frame.shape[0] * frame.shape[1]:
      break  # the rest are even smaller
    corners = board_corners(contour, mask)
    if corners is not None:
      return corners
  return None


def board_corners(contour, mask):
  """The 6 corners (clockwise) if this blue blob is shaped like the board, else None."""
  # The hull smooths out the jigsaw edge.
  hull = cv2.convexHull(contour)

  # A solid blue hexagon is the dice tray, not the board.
  inside_hull = np.zeros(mask.shape, np.uint8)
  cv2.fillPoly(inside_hull, [hull], 255)
  if np.count_nonzero(mask & inside_hull) > MAX_BLUE_FILL * np.count_nonzero(inside_hull):
    return None

  # Loosen the simplification until 6 corners remain.
  for epsilon in np.arange(0.01, 0.1, 0.005):
    corners = cv2.approxPolyDP(hull, epsilon * cv2.arcLength(hull, True), True)
    if len(corners) <= 6:
      break
  if len(corners) != 6:
    return None

  # Order clockwise around the centre so corner i always maps to hexagon point i.
  corners = corners.reshape(6, 2).astype(np.float32)
  centre = corners.mean(axis=0)
  angles = np.arctan2(corners[:, 1] - centre[1], corners[:, 0] - centre[0])
  corners = corners[np.argsort(angles)]

  # A real hexagon has six sides of similar length. Other blue shapes (a monitor
  # screen) can also simplify to 6 corners but have very uneven sides.
  sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
  if sides.max() > MAX_SIDE_RATIO * sides.min():
    return None
  return corners


def detect_layout(frame, corners, layouts=LAYOUTS):
  """The board's layout and turn: the pair whose grid of tile borders lies best on the real
  tile borders once the board is flattened with it. Returns (layout, shift) for rectify_board().

  The frame's shape alone (a regular hexagon for the base game, stretched for 5-6) proved too
  close to call: the 5-6 frame is only about 30% longer than it is wide, and a slightly tilted
  camera or clutter on a frame corner made it read as the base game, flattening the board at
  the wrong angle. The tiles are unmistakable: a base grid can't lie on 30 tiles, nor a 5-6
  grid turned the wrong way."""
  candidates = [(layout, shift) for layout in layouts for shift in range(layout.turns)]
  return max(candidates,
             key=lambda c: lattice_score(rectify_board(frame, corners, *c)[0], c[0]))


def rectify_board(frame, corners, layout, shift=None):
  """Warps the board into a flat top-down view, with corner `shift` of the found corners on
  the layout's first outline corner. Without a shift, the one that best matches the frame's
  side lengths is used. Returns (image, homography)."""
  if shift is None:
    _, shift = layout.shape_mismatch(corners)
  corners = np.roll(corners, -shift, axis=0)
  homography, _ = cv2.findHomography(corners, layout.outline)  # uses all 6 corners, not just 4
  return warp_board(frame, homography), homography


def warp_board(frame, homography):
  """Warps a camera frame into the top-down board view. The board is stretched to fit the
  canvas, and cubic interpolation keeps small pieces a little crisper than the default."""
  return cv2.warpPerspective(frame, homography, (CANVAS_SIZE, CANVAS_SIZE), flags=cv2.INTER_CUBIC)


def apply_warp(points, warp):
  """Applies a fit_lattice() correction (2x3 affine or 3x3 perspective) to points."""
  if warp is None:
    return [tuple(p) for p in points]
  if warp.shape == (3, 3):
    return [tuple(p) for p in cv2.perspectiveTransform(np.float32([points]), warp)[0]]
  return [tuple(p) for p in cv2.transform(np.float32([points]), warp)[0]]


@functools.lru_cache(maxsize=None)
def lattice_template(layout, width=6, blur=4):
  """The ideal grid of tile borders for a layout, drawn `width` pixels wide and blurred by
  `blur`, and the area inside the tiles it is compared over. Returns (template, inside), both
  CANVAS_SIZE square."""
  # Count each hex edge: edges seen twice sit between two tiles, edges seen once are the rim.
  edges = {}
  for centre in layout.hex_centres():
    corners = layout.hex_corners(centre)
    for a, b in zip(corners, corners[1:] + corners[:1]):
      key = tuple(sorted((tuple(np.round(a)), tuple(np.round(b)))))
      edges[key] = edges.get(key, 0) + 1

  # The shared edges drawn as lines, blurred so an alignment has a slope to follow.
  template = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  for (a, b), count in edges.items():
    if count == 2:
      cv2.line(template, np.int32(a), np.int32(b), 255, width)
  template = cv2.GaussianBlur(template.astype(np.float32), (0, 0), blur)

  # Compare only inside the tiles, so the coastline beyond the rim can't influence it.
  inside = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  for centre in layout.hex_centres():
    cv2.fillPoly(inside, [np.int32(np.round(layout.hex_corners(centre)))], 255)
  margin = int(layout.spacing * 0.15)
  return template, cv2.erode(inside, np.ones((margin, margin), np.uint8))


def tile_borders(rectified, blur=4):
  """The cream tile borders of a top-down board, blurred. They are bright and pale, so
  brightness minus saturation makes them stand out."""
  hsv = cv2.cvtColor(rectified, cv2.COLOR_BGR2HSV)
  borders = np.clip(hsv[:, :, 2].astype(np.float32) - hsv[:, :, 1], 0, 255)
  return cv2.GaussianBlur(borders, (0, 0), blur)


def grid_correlation(template, inside, borders, warp):
  """How well a grid template, moved by a 3x3 warp, lies on the tile borders: their
  correlation inside the moved tiles, from -1 to 1."""
  size = (CANVAS_SIZE, CANVAS_SIZE)
  mask = cv2.warpPerspective(inside, warp, size) > 127
  grid, seen = cv2.warpPerspective(template, warp, size)[mask], borders[mask]
  grid, seen = grid - grid.mean(), seen - seen.mean()
  return float((grid * seen).sum() / (np.linalg.norm(grid) * np.linalg.norm(seen) + 1e-6))


def lattice_score(rectified, layout):
  """How well the layout's grid of tile borders lies on the real borders of a top-down board:
  their correlation inside the tiles, from -1 to 1."""
  template, inside = lattice_template(layout)
  borders, inside = tile_borders(rectified)[inside > 0], inside > 0
  template = template[inside]
  template, borders = template - template.mean(), borders - borders.mean()
  return float((template * borders).sum() / (np.linalg.norm(template) * np.linalg.norm(borders) + 1e-6))


def fit_lattice(rectified, layout):
  """Snaps the lattice onto the real tiles. Returns a 3x3 correction for hex_centres().

  The cream borders between tiles form a crisp hexagon grid. We draw the ideal grid, search
  shifts of it for the one that lies best on those borders, then let OpenCV's ECC alignment
  refine the shift, rotation and scale from there, and finish with a sharper precision pass.
  It uses every border pixel, so one bumped tile barely moves the result.

  Only borders shared by two tiles are used. The board's outer edge also has a cream
  coastline on the sea frame, which would pull the outer ring outwards."""
  template, inside = lattice_template(layout)
  borders = tile_borders(rectified)
  start = search_lattice(template, inside, borders, layout)
  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
  try:
    _, warp = cv2.findTransformECC(template, borders, start.copy(), cv2.MOTION_AFFINE, criteria,
                                   inside, 5)
  except cv2.error:
    warp = start  # alignment didn't converge (board covered?): keep the search's best
  # ECC can also "converge" onto nonsense (folding the lattice onto itself), which would put
  # every hex, token and piece slot in the wrong place. The search's best is safer.
  centre = np.float32([CANVAS_SIZE / 2, CANVAS_SIZE / 2, 1])
  if (np.abs(warp[:, :2] - np.eye(2)).max() > MAX_LATTICE_STRETCH
      or np.linalg.norm(warp @ centre - centre[:2]) > MAX_LATTICE_SHIFT * layout.spacing):
    warp = start
  return sharpen_lattice(rectified, layout, np.vstack([warp, [0, 0, 1]]))


def sharpen_lattice(rectified, layout, warp):
  """The precision pass: shifts and turns a lattice warp (3x3, affine) to fit the sharp grid.
  Keeps the refinement only if it fits the sharp grid better and moves no hex more than
  MAX_PRECISION_MOVE."""
  template, inside = lattice_template(layout, *SHARP_GRID)
  borders = tile_borders(rectified, SHARP_GRID[1])
  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
  # ECC's shift-and-turn mode works on a pure rotation, so the main fit's scale and shear are
  # taken out first, by refining against the borders seen through that part of the warp.
  shape = np.eye(3, dtype=np.float32)
  shape[:2, :2] = warp[:2, :2]
  size = (CANVAS_SIZE, CANVAS_SIZE)
  centre = np.float32([CANVAS_SIZE / 2, CANVAS_SIZE / 2])
  shape[:2, 2] = centre - shape[:2, :2] @ centre  # scale and shear about the board's centre
  rest = warp @ np.linalg.inv(shape)              # what's left: the shift
  shaped = cv2.warpPerspective(template, shape, size), cv2.warpPerspective(inside, shape, size)
  try:
    _, motion = cv2.findTransformECC(shaped[0], borders, rest[:2].astype(np.float32),
                                     cv2.MOTION_EUCLIDEAN, criteria, shaped[1], 3)
  except cv2.error:
    return warp
  sharper = np.vstack([motion, [0, 0, 1]]) @ shape
  moved = np.linalg.norm(np.float32(apply_warp(layout.hex_centres(), sharper))
                         - np.float32(apply_warp(layout.hex_centres(), warp)), axis=1).max()
  if (moved > MAX_PRECISION_MOVE * layout.spacing or grid_correlation(template, inside, borders, sharper)
      <= grid_correlation(template, inside, borders, warp)):
    return warp
  return sharper


def search_lattice(template, inside, borders, layout):
  """The shift of the ideal grid (as a 2x3 affine, like fit_lattice's) that lies best on the
  tile borders, from a coarse search over SEARCH_REACH."""
  size = int(CANVAS_SIZE * SEARCH_SIZE)
  template, inside, borders = (cv2.resize(image, (size, size)) for image in (template, inside, borders))
  best, best_score = np.eye(2, 3, dtype=np.float32), -np.inf
  shifts = np.linspace(-SEARCH_REACH, SEARCH_REACH, SEARCH_STEPS) * layout.spacing
  for dx in shifts:
    for dy in shifts:
      small = np.float32([[1, 0, dx * SEARCH_SIZE], [0, 1, dy * SEARCH_SIZE]])
      mask = cv2.warpAffine(inside, small, (size, size)) > 127
      grid = cv2.warpAffine(template, small, (size, size))[mask]
      seen = borders[mask]
      grid, seen = grid - grid.mean(), seen - seen.mean()
      score = (grid * seen).sum() / (np.linalg.norm(grid) * np.linalg.norm(seen) + 1e-6)
      if score > best_score:
        best, best_score = np.float32([[1, 0, dx], [0, 1, dy]]), score
  return best


def lattice_slots(layout, warp=None):
  """The vertices and edges of the hex lattice, where settlements, cities and roads go.
  Returns (vertex points, edges), each edge a pair of vertex indices."""
  vertices, edges = {}, set()
  for centre in layout.hex_centres():
    indices = []
    for corner in layout.hex_corners(centre):
      # Neighbouring hexes share corners; rounding merges the copies into one vertex.
      indices.append(vertices.setdefault(tuple(np.round(corner)), len(vertices)))
    for a, b in zip(indices, indices[1:] + indices[:1]):
      edges.add((min(a, b), max(a, b)))
  return apply_warp(list(vertices), warp), sorted(edges)


def nearest(points, point, limit):
  """Index of the point nearest to `point`, or None if it is further away than `limit`."""
  distances = np.linalg.norm(np.float32(points) - np.float32(point), axis=1)
  index = int(np.argmin(distances))
  return index if distances[index] <= limit else None


def mask_outside_board(rectified, layout):
  """Blacks out everything outside the board frame, as the pieces model was trained on, so
  pieces lying off the board (supply, dice tray, cards) aren't detected."""
  points = np.int32(CANVAS_SIZE / 2 + PIECES_MASK_MARGIN * (layout.outline - CANVAS_SIZE / 2))
  mask = np.zeros(rectified.shape[:2], np.uint8)
  cv2.fillPoly(mask, [points], 255)
  return cv2.bitwise_and(rectified, rectified, mask=mask)


def read_colour(lab, corners, colours=PLAYER_COLOURS):
  """The player colour of the piece inside `corners` (its box in the Lab image), or None if
  it is not close to any of `colours`."""
  corners = np.float32(corners)
  centre = corners.mean(axis=0)
  inner = np.int32(np.round(centre + COLOUR_SAMPLE * (corners - centre)))
  # Mask only the piece's own bounding box: a whole-board mask per piece took 80 ms a board.
  x0, y0 = np.maximum(inner.min(axis=0), 0)
  x1, y1 = inner.max(axis=0) + 1
  mask = np.zeros((max(y1 - y0, 0), max(x1 - x0, 0)), np.uint8)
  cv2.fillPoly(mask, [inner - (x0, y0)], 255)
  pixels = lab[y0:y1, x0:x1][mask[:lab.shape[0] - y0, :lab.shape[1] - x0] > 0]
  if len(pixels) == 0:
    return None
  weight = np.float32([LIGHTNESS_WEIGHT, 1, 1])
  names = [name for name, references in colours.items() for _ in references]
  references = [np.float32(r) * weight for refs in colours.values() for r in refs]
  index = nearest(references, np.median(pixels, axis=0) * weight, MAX_COLOUR_DISTANCE)
  return None if index is None else names[index]


def crop_hexes(rectified, layout, fraction, warp=None):
  """Square crops centred on each hex, `fraction` of the hex spacing wide, row by row."""
  half = int(fraction * layout.spacing / 2)
  return [rectified[int(y) - half:int(y) + half, int(x) - half:int(x) + half]
          for x, y in layout.hex_centres(warp)]


def classify_hexes(model, crops, device):
  """Class probabilities for each crop, one row per crop and one column per model class.
  Tiles and tokens lie at any angle, so each crop is classified at 4 rotations and averaged."""
  probabilities = []
  for crop in crops:
    rotations = [crop] + [cv2.rotate(crop, r) for r in
                          (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    results = model(rotations, verbose=False, device=device)
    probabilities.append(np.mean([r.probs.data.cpu().numpy() for r in results], axis=0))
  return np.array(probabilities)


def assign_by_counts(probabilities, labels, counts):
  """Gives each hex one of `labels` (one per probability column), most confident first, so no
  label is handed out more often than `counts` allows. Returns one (label, confidence) per
  hex; a hex left over when the labels run out gets (None, 0.0)."""
  remaining = dict(counts)
  readings = [(None, 0.0)] * len(probabilities)
  # Every (hex, label) pair, most likely first.
  for flat_index in np.argsort(probabilities, axis=None)[::-1]:
    hex_index, column = divmod(int(flat_index), len(labels))
    label = labels[column]
    if readings[hex_index][0] is None and remaining[label] > 0:
      readings[hex_index] = (label, float(probabilities[hex_index, column]))
      remaining[label] -= 1
  return readings


def read_numbers(model, rectified, device, layout, deserts, warp=None):
  """Reads the number token on every hex except the `deserts` (hex indices, from the resource
  model). Returns one (number, confidence) per hex, with number None for a desert.

  The deserts come from the resource model because it finds them reliably, while the number
  model has no "no token" class: left to itself, one misread token moved a desert elsewhere.
  Two tricks make up for the model's mistakes (it reads some 2s and 12s as 3s): rotation
  averaging, and handing out the layout's fixed set of tokens so a number can't appear more
  often than it exists."""
  numbers = [int(model.names[i]) for i in range(len(model.names))]
  crops = crop_hexes(rectified, layout, TOKEN_CROP, warp)
  tokened = [i for i in range(len(crops)) if i not in deserts]
  probabilities = classify_hexes(model, [crops[i] for i in tokened], device)
  readings = [(None, 0.0)] * len(crops)
  for i, reading in zip(tokened, assign_by_counts(probabilities, numbers, layout.token_counts)):
    readings[i] = reading
  return readings


def read_resources(model, rectified, device, layout, warp=None):
  """Reads the resource tile on every hex. Returns one (resource, confidence) per hex.
  Like read_numbers, the layout's fixed set of tiles is handed out most confident first,
  so the whole board is fitted at once rather than hex by hex."""
  resources = [model.names[i] for i in range(len(model.names))]
  probabilities = classify_hexes(model, crop_hexes(rectified, layout, HEX_CROP, warp), device)
  return assign_by_counts(probabilities, resources, layout.resource_counts)


class Board:
  """A board found and read by lock_board(). The board and its tiles don't move during a
  game, so this is done once, not every frame. Pieces do move: read_pieces() updates them."""

  def __init__(self, layout, homography, warp, resources, numbers):
    self.layout = layout          # BASE or FIVE_SIX
    self.homography = homography  # camera frame -> top-down view
    self.warp = warp              # lattice correction from fit_lattice, so hexes sit on the real tiles
    self.resources = resources    # resource tile readings per hex, from read_resources
    self.numbers = numbers        # number token readings per hex, from read_numbers
    self.centres = layout.hex_centres(warp)
    self.outlines = [apply_warp(layout.hex_corners(c), warp) for c in layout.hex_centres()]
    self.vertices, self.edges = lattice_slots(layout, warp)
    self.edge_midpoints = [tuple((np.float32(self.vertices[a]) + self.vertices[b]) / 2)
                           for a, b in self.edges]
    # Latest pieces from read_pieces(): (kind, colour, slot, confidence, box corners) each.
    # The colour is a PLAYER_COLOURS name, or None for the robber or an unclear piece. The slot
    # is a vertex index for settlements and cities, an edge index for roads and a hex index
    # for the robber, or None if the piece isn't near any slot.
    self.pieces = []
    self.pieces_image = None  # the top-down board the latest pieces were read on, as the model saw it
    self.pieces_reading = 0   # how many pieces readings there have been
    self.fixed_tiles = set()  # hexes whose tile was corrected by hand (set_tile)
    self.robber_set = None    # (hex, robber hex detected then) while the robber is placed by hand
    self.robber_marked = None  # the robber's hex when a 7 was rolled, lit until the robber moves
    self.robber_seen = None    # the robber's hex, once seen there ROBBER_STABLE_READINGS times
    self.robber_candidate = (None, 0)  # (hex, readings in a row) the robber was last seen on

  def read_pieces(self, model, frame, device, colours=PLAYER_COLOURS):
    """Detects the pieces on the board in a camera frame, reads each one's player colour
    (one of `colours`, the colours in play) and snaps it to its slot."""
    flat = mask_outside_board(warp_board(frame, self.homography), self.layout)
    self.pieces_image, self.pieces_reading = flat, self.pieces_reading + 1  # for Corrections.py
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    limit = SNAP_DISTANCE * self.layout.spacing
    self.pieces = []
    for result in model(flat, verbose=False, device=device):
      obb = result.obb
      for cls, confidence, (x, y, *_), corners in zip(obb.cls.tolist(), obb.conf.tolist(),
                                                      obb.xywhr.tolist(), obb.xyxyxyxy.tolist()):
        kind = result.names[int(cls)]
        colour = None if kind == "robber" else read_colour(lab, corners, colours)
        if kind == "road":
          slot = nearest(self.edge_midpoints, (x, y), limit)
        elif kind == "robber":
          slot = nearest(self.centres, (x, y), self.layout.spacing / 2)  # anywhere on the hex
        else:
          slot = nearest(self.vertices, (x, y), limit)
        self.pieces.append((kind, colour, slot, confidence, corners))
    self.settle_robber()
    return self.pieces

  def settle_robber(self):
    """Moves the robber's hex to where the latest pieces saw it, once it has been seen there
    ROBBER_STABLE_READINGS readings in a row. A reading without it (a hand over it, or its own
    red light) keeps it where it was."""
    hex = next((slot for kind, _, slot, *_ in self.pieces if kind == "robber" and slot is not None),
               None)
    if hex is None:
      return
    previous, count = self.robber_candidate
    count = count + 1 if hex == previous else 1
    self.robber_candidate = (hex, count)
    if count >= ROBBER_STABLE_READINGS or self.robber_seen is None:
      self.robber_seen = hex

  def set_tile(self, hex, resource, number):
    """Corrects a hex's tile by hand: its resource, and its number (None for the desert)."""
    self.resources[hex] = (resource, 1.0)
    self.numbers[hex] = (None if resource == "desert" else number, 1.0)
    self.fixed_tiles.add(hex)

  def set_robber(self, hex):
    """Places the robber by hand. It stays there until the camera sees the robber move: until
    it is detected on a hex other than the one it was detected on now."""
    self.robber_set = (hex, self.detected_robber())

  def detected_robber(self):
    """The hex the camera has the robber on (settle_robber), or None if it hasn't seen it yet."""
    return self.robber_seen

  def robber_hex(self):
    """The hex the robber is on: where it was placed by hand, until the camera sees it move,
    else where it was seen, or None."""
    detected = self.detected_robber()
    if self.robber_set is not None:
      hex, seen = self.robber_set
      if detected is None or detected == seen:  # not seen (a hand over it) holds the placement
        return hex
      self.robber_set = None
    return detected

  def mark_robber(self):
    """Marks the robber's hex when a 7 is rolled, so it stays lit (even the desert) until the
    robber is moved."""
    self.robber_marked = self.robber_hex()

  def marked_robber(self):
    """The hex marked by mark_robber(), or None once the robber has been seen or placed on
    another hex. The robber going unseen (a hand over it) keeps the mark."""
    robber = self.robber_hex()
    if robber is not None and robber != self.robber_marked:
      self.robber_marked = None
    return self.robber_marked

  def rolled_hexes(self, total):
    """The hexes whose number token matches the roll, as (producing, blocked): a hex with the
    robber on it doesn't produce. A 7 matches no hex."""
    matching = [i for i, (number, _) in enumerate(self.numbers) if number == total]
    robber = self.robber_hex()
    return [i for i in matching if i != robber], [i for i in matching if i == robber]

  def roll_view(self, frame, total):
    """The live frame warped top-down for a roll: the hexes that produce are lit and outlined,
    everything else is dimmed, and a hex the robber blocks is crossed out in red."""
    flat = warp_board(frame, self.homography)
    producing, blocked = self.rolled_hexes(total)
    # This is drawn every frame while the roll window is up, so the dimming is a lookup table
    # and the lit hexes a masked copy: the same image as multiplying and indexing the arrays,
    # in a fraction of the time.
    out = cv2.LUT(flat, (np.arange(256) * ROLL_DIM).astype(np.uint8))
    lit = np.zeros(flat.shape[:2], np.uint8)
    for i in producing:
      cv2.fillPoly(lit, [np.int32(self.outlines[i])], 255)
    cv2.copyTo(flat, lit, out)
    for i in producing:
      cv2.polylines(out, [np.int32(self.outlines[i])], True, (0, 255, 255), 4)
    for i in blocked:
      corners = np.int32(self.outlines[i])
      cv2.polylines(out, [corners], True, (0, 0, 255), 4)
      for a, b in ((0, 3), (1, 4), (2, 5)):  # opposite corners
        cv2.line(out, tuple(corners[a]), tuple(corners[b]), (0, 0, 255), 4)

    if total == 7:
      text = "Rolled 7: no hexes produce"
    else:
      text = f"Rolled {total}: {len(producing)} hex{'es' if len(producing) != 1 else ''}"
      if blocked:
        text += ", 1 blocked by the robber"
    cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return out

  def view(self, frame):
    """The live frame warped top-down with the hex lattice and the latest pieces on top.
    If the lattice drifts off the tiles, the board was bumped."""
    out = draw_lattice(warp_board(frame, self.homography), self.layout, self.numbers, self.warp,
                       self.resources)
    for kind, colour, slot, confidence, corners in self.pieces:
      # Outlined in the colour that was read; grey if unclear, black for the robber.
      outline = (0, 0, 0) if kind == "robber" else DRAW_COLOURS.get(colour, (128, 128, 128))
      cv2.polylines(out, [np.int32(corners)], True, outline, 2)
      if slot is None:
        x, y = np.int32(np.float32(corners).mean(axis=0))
        cv2.putText(out, "no slot", (x - 25, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 0, 255), 2)
      else:
        points = {"road": self.edge_midpoints, "robber": self.centres}.get(kind, self.vertices)
        cv2.circle(out, np.int32(points[slot]), 4, outline, -1)
    return out


# How each player colour is drawn in the board view (BGR).
DRAW_COLOURS = {"red": (0, 0, 255), "blue": (255, 80, 0), "orange": (0, 140, 255),
                "white": (255, 255, 255), "green": (0, 170, 0), "purple": (150, 50, 120)}


def lock_board(frame, resource_model, number_model, device, layout=None, exclude=None):
  """Finds the board in a camera frame, fits the hex lattice and reads the resource tiles
  and number tokens. The layout and its turn are told from the tiles (detect_layout); `layout`
  limits that to one layout, and `exclude` is passed to find_board(). Returns a Board, or None
  if no board was found."""
  corners = find_board(frame, exclude)
  if corners is None:
    return None
  layout, shift = detect_layout(frame, corners, [layout] if layout else LAYOUTS)
  flat, homography = rectify_board(frame, corners, layout, shift)
  warp = fit_lattice(flat, layout)
  resources = read_resources(resource_model, flat, device, layout, warp)
  deserts = {i for i, (resource, _) in enumerate(resources) if resource == "desert"}
  return Board(layout, homography, warp, resources,
               read_numbers(number_model, flat, device, layout, deserts, warp))


def draw_lattice(rectified, layout, numbers=None, warp=None, resources=None):
  """Draws the hex lattice over the rectified board, to check it lines up with the tiles.
  If `numbers` (from read_numbers) or `resources` (from read_resources) are given, each hex
  is labelled with its readings: the resource above the centre, the number below."""
  out = rectified.copy()
  size = int(layout.spacing / np.sqrt(3))
  for i, (centre, (x, y)) in enumerate(zip(layout.hex_centres(), layout.hex_centres(warp))):
    points = apply_warp(layout.hex_corners(centre), warp)
    cv2.polylines(out, [np.int32(points)], True, (0, 255, 255), 2)
    if numbers is not None:
      number, confidence = numbers[i]
      text = "desert" if number is None else str(number)
      cv2.putText(out, f"{text} {confidence:.2f}", (int(x) - 35, int(y) + size // 2),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if resources is not None:
      resource, confidence = resources[i]
      cv2.putText(out, f"{resource} {confidence:.2f}", (int(x) - 40, int(y) - size // 3),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
  return out
