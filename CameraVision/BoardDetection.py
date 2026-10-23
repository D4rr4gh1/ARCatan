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
# Distance between neighbouring hex centres, as a fraction of the board frame's corner radius.
# This is only the starting guess: fit_lattice() then snaps the lattice onto the tile borders.
HEX_SPACING = 0.31
# Largest correction fit_lattice() may make to the ideal guess: the change in scale or shear,
# and the shift as a fraction of HEX_SPACING. A bigger one means the alignment went astray.
MAX_LATTICE_STRETCH = 0.1
MAX_LATTICE_SHIFT = 0.5
LAYOUT_ROWS = [3, 4, 5, 4, 3]  # hexes per row of the base game, top to bottom
HEX_CROP = 1.0     # side of a hex crop (for the resource model), as a fraction of HEX_SPACING
TOKEN_CROP = 0.85  # side of a number token crop; tokens sit a little off-centre, so leave margin
# How many of each number token a base game board has. The desert has none.
TOKEN_COUNTS = {2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 1}
# How many of each resource tile a base game board has, named as the resource model's classes.
RESOURCE_COUNTS = {"forest": 4, "sheep": 4, "wheat": 4, "brick": 3, "ore": 3, "desert": 1}
# The pieces model was trained on top-down boards with everything outside the board hexagon
# blacked out, grown by this much so pieces on the coastline aren't clipped.
PIECES_MASK_MARGIN = 1.03
# Furthest a piece's centre may be from its slot, as a fraction of HEX_SPACING. Neighbouring
# road slots (edge midpoints) are half a spacing apart, so this must stay below 0.25.
SNAP_DISTANCE = 0.2
# Player piece colours as (a, b) in OpenCV's 8-bit Lab, where 128 is neutral. Lightness is
# left out on purpose: a piece in shadow is darker but keeps its hue, and comparing lightness
# read shadowed orange as red and shadowed white as orange. Measured under room light from
# the pieces dataset, so re-measure once the projector is the light source.
PLAYER_COLOURS = {"red": (171, 160), "blue": (133, 99), "orange": (153, 188), "white": (130, 145)}
# Furthest a piece's (a, b) may be from its player colour before it is called unknown. Pieces
# measured up to 24 from their colour, and the closest two colours are 34 apart.
MAX_COLOUR_DISTANCE = 30
COLOUR_SAMPLE = 0.6  # middle part of a piece's box that is sampled, so the tile behind is left out


def find_board(frame):
  """Finds the board's outer hexagon. Returns its 6 corners (clockwise), or None."""
  hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
  mask = cv2.inRange(hsv, np.array(BOARD_LOWER), np.array(BOARD_UPPER))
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


def rectify_board(frame, corners):
  """Warps the board into a flat top-down view. Returns (image, homography)."""
  # A regular hexagon centred in the canvas. Any corner can map to any point because
  # the board looks the same after a 60 degree turn, so the starting corner doesn't matter.
  radius = CANVAS_SIZE / 2 * 0.95
  angles = np.radians(np.arange(6) * 60)
  target = np.float32([[CANVAS_SIZE / 2 + radius * np.cos(a),
                        CANVAS_SIZE / 2 + radius * np.sin(a)] for a in angles])
  homography, _ = cv2.findHomography(corners, target)  # uses all 6 corners, not just 4
  return warp_board(frame, homography), homography


def warp_board(frame, homography):
  """Warps a camera frame into the top-down board view. The board is stretched to fit the
  canvas, and cubic interpolation keeps small pieces a little crisper than the default."""
  return cv2.warpPerspective(frame, homography, (CANVAS_SIZE, CANVAS_SIZE), flags=cv2.INTER_CUBIC)


def hex_spacing():
  """Distance in pixels between neighbouring hex centres in the rectified view."""
  return HEX_SPACING * CANVAS_SIZE / 2 * 0.95


def hex_centres(warp=None):
  """Pixel centres of the 19 hexes in the rectified view, row by row.
  `warp` is the correction from fit_lattice(); without it this is the ideal guess."""
  spacing = hex_spacing()
  centres = []
  for row, count in enumerate(LAYOUT_ROWS):
    y = CANVAS_SIZE / 2 + (row - 2) * spacing * np.sqrt(3) / 2  # rows are closer than spacing
    for i in range(count):
      x = CANVAS_SIZE / 2 + (i - (count - 1) / 2) * spacing
      centres.append((x, y))
  return apply_warp(centres, warp)


def hex_corners(centre):
  """The 6 corners of the pointy-top hexagon around an (unwarped) centre."""
  x, y = centre
  size = hex_spacing() / np.sqrt(3)  # centre-to-corner distance
  return [(x + size * np.sin(np.radians(a)), y - size * np.cos(np.radians(a)))
          for a in range(0, 360, 60)]


def apply_warp(points, warp):
  if warp is None:
    return [tuple(p) for p in points]
  return [tuple(p) for p in cv2.transform(np.float32([points]), warp)[0]]


def fit_lattice(rectified):
  """Snaps the lattice onto the real tiles. Returns a 2x3 affine correction for hex_centres().

  The cream borders between tiles form a crisp hexagon grid. We draw the ideal grid and let
  OpenCV's ECC alignment find the small shift, rotation and scale that best overlays it on
  those borders. It uses every border pixel, so one bumped tile barely moves the result.

  Only borders shared by two tiles are used. The board's outer edge also has a cream
  coastline on the sea frame, which would pull the outer ring outwards."""
  # Count each hex edge: edges seen twice sit between two tiles, edges seen once are the rim.
  edges = {}
  for centre in hex_centres():
    corners = hex_corners(centre)
    for a, b in zip(corners, corners[1:] + corners[:1]):
      key = tuple(sorted((tuple(np.round(a)), tuple(np.round(b)))))
      edges[key] = edges.get(key, 0) + 1

  # Ideal grid: the shared edges drawn as lines, blurred so the alignment has a slope to follow.
  template = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  for (a, b), count in edges.items():
    if count == 2:
      cv2.line(template, np.int32(a), np.int32(b), 255, 6)
  template = cv2.GaussianBlur(template.astype(np.float32), (0, 0), 4)

  # Compare only inside the tiles, so the coastline beyond the rim can't influence the fit.
  inside = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  for centre in hex_centres():
    cv2.fillPoly(inside, [np.int32(np.round(hex_corners(centre)))], 255)
  margin = int(hex_spacing() * 0.15)
  inside = cv2.erode(inside, np.ones((margin, margin), np.uint8))

  # Tile borders are bright and pale: brightness minus saturation makes them stand out.
  hsv = cv2.cvtColor(rectified, cv2.COLOR_BGR2HSV)
  borders = np.clip(hsv[:, :, 2].astype(np.float32) - hsv[:, :, 1], 0, 255)
  borders = cv2.GaussianBlur(borders, (0, 0), 4)

  warp = np.eye(2, 3, dtype=np.float32)  # start from the ideal guess
  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
  try:
    _, warp = cv2.findTransformECC(template, borders, warp, cv2.MOTION_AFFINE, criteria, inside, 5)
  except cv2.error:
    return None  # alignment didn't converge (board covered?): keep the ideal guess
  # ECC can also "converge" onto nonsense (folding the lattice onto itself), which would
  # put every hex, token and piece slot in the wrong place. The ideal guess is safer.
  if (np.abs(warp[:, :2] - np.eye(2)).max() > MAX_LATTICE_STRETCH
      or np.hypot(*warp[:, 2]) > MAX_LATTICE_SHIFT * hex_spacing()):
    return None
  return warp


def lattice_slots(warp=None):
  """The vertices and edges of the hex lattice, where settlements, cities and roads go.
  Returns (vertex points, edges), each edge a pair of vertex indices."""
  vertices, edges = {}, set()
  for centre in hex_centres():
    indices = []
    for corner in hex_corners(centre):
      # Neighbouring hexes share corners; rounding merges the copies into one vertex.
      indices.append(vertices.setdefault(tuple(np.round(corner)), len(vertices)))
    for a, b in zip(indices, indices[1:] + indices[:1]):
      edges.add((min(a, b), max(a, b)))
  return apply_warp(list(vertices), warp), sorted(edges)


def nearest(points, point, limit):
  """Index of the point nearest to `point`, or None if it is further away than `limit`."""
  distances = np.hypot(*(np.float32(points) - np.float32(point)).T)
  index = int(np.argmin(distances))
  return index if distances[index] <= limit else None


def mask_outside_board(rectified):
  """Blacks out everything outside the board hexagon, as the pieces model was trained on, so
  pieces lying off the board (supply, dice tray, cards) aren't detected."""
  radius = CANVAS_SIZE / 2 * 0.95 * PIECES_MASK_MARGIN  # the hexagon from rectify_board()
  angles = np.radians(np.arange(6) * 60)
  points = np.int32([[CANVAS_SIZE / 2 + radius * np.cos(a), CANVAS_SIZE / 2 + radius * np.sin(a)]
                     for a in angles])
  mask = np.zeros(rectified.shape[:2], np.uint8)
  cv2.fillPoly(mask, [points], 255)
  return cv2.bitwise_and(rectified, rectified, mask=mask)


def read_colour(lab, corners, colours=PLAYER_COLOURS):
  """The player colour of the piece inside `corners` (its box in the Lab image), or None if
  it is not close to any of `colours`."""
  corners = np.float32(corners)
  centre = corners.mean(axis=0)
  inner = np.zeros(lab.shape[:2], np.uint8)
  cv2.fillPoly(inner, [np.int32(np.round(centre + COLOUR_SAMPLE * (corners - centre)))], 255)
  pixels = lab[inner > 0]
  if len(pixels) == 0:
    return None
  ab = np.median(pixels[:, 1:], axis=0)
  names = list(colours)
  index = nearest(list(colours.values()), ab, MAX_COLOUR_DISTANCE)
  return None if index is None else names[index]


def crop_hexes(rectified, fraction, warp=None):
  """Square crops centred on each hex, `fraction` of the hex spacing wide, row by row."""
  half = int(fraction * hex_spacing() / 2)
  return [rectified[int(y) - half:int(y) + half, int(x) - half:int(x) + half]
          for x, y in hex_centres(warp)]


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


def read_numbers(model, rectified, device, warp=None):
  """Reads the number token on every hex. Returns one (number, confidence) per hex,
  with number None for the desert.

  Two tricks make up for the model's mistakes (it reads some 2s as 3s): rotation averaging,
  and handing out the board's fixed set of tokens (TOKEN_COUNTS) so a number can't appear
  more often than it exists. The one hex left without a token is the desert (the model
  has no "no token" class)."""
  numbers = [int(model.names[i]) for i in range(len(model.names))]
  probabilities = classify_hexes(model, crop_hexes(rectified, TOKEN_CROP, warp), device)
  return assign_by_counts(probabilities, numbers, TOKEN_COUNTS)


def read_resources(model, rectified, device, warp=None):
  """Reads the resource tile on every hex. Returns one (resource, confidence) per hex.
  Like read_numbers, the board's fixed set of tiles (RESOURCE_COUNTS) is handed out most
  confident first, so the whole board is fitted at once rather than hex by hex."""
  resources = [model.names[i] for i in range(len(model.names))]
  probabilities = classify_hexes(model, crop_hexes(rectified, HEX_CROP, warp), device)
  return assign_by_counts(probabilities, resources, RESOURCE_COUNTS)


class Board:
  """A board found and read by lock_board(). The board and its tiles don't move during a
  game, so this is done once, not every frame. Pieces do move: read_pieces() updates them."""

  def __init__(self, homography, warp, resources, numbers):
    self.homography = homography  # camera frame -> top-down view
    self.warp = warp              # lattice correction from fit_lattice, so hexes sit on the real tiles
    self.resources = resources    # resource tile readings per hex, from read_resources
    self.numbers = numbers        # number token readings per hex, from read_numbers
    self.centres = hex_centres(warp)
    self.vertices, self.edges = lattice_slots(warp)
    self.edge_midpoints = [tuple((np.float32(self.vertices[a]) + self.vertices[b]) / 2)
                           for a, b in self.edges]
    # Latest pieces from read_pieces(): (kind, colour, slot, confidence, box corners) each.
    # The colour is a PLAYER_COLOURS name, or None for the robber or an unclear piece. The slot
    # is a vertex index for settlements and cities, an edge index for roads and a hex index
    # for the robber, or None if the piece isn't near any slot.
    self.pieces = []

  def desert_agrees(self):
    """Whether both models put the desert on the same hex. If not, one of them misread."""
    return ([r for r, _ in self.resources].index("desert")
            == [n for n, _ in self.numbers].index(None))

  def read_pieces(self, model, frame, device, colours=PLAYER_COLOURS):
    """Detects the pieces on the board in a camera frame, reads each one's player colour
    (one of `colours`, the colours in play) and snaps it to its slot."""
    flat = mask_outside_board(warp_board(frame, self.homography))
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    limit = SNAP_DISTANCE * hex_spacing()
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
          slot = nearest(self.centres, (x, y), hex_spacing() / 2)  # anywhere on the hex
        else:
          slot = nearest(self.vertices, (x, y), limit)
        self.pieces.append((kind, colour, slot, confidence, corners))
    return self.pieces

  def view(self, frame):
    """The live frame warped top-down with the hex lattice and the latest pieces on top.
    If the lattice drifts off the tiles, the board was bumped."""
    out = draw_lattice(warp_board(frame, self.homography), self.numbers, self.warp,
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
                "white": (255, 255, 255)}


def lock_board(frame, resource_model, number_model, device):
  """Finds the board in a camera frame, fits the hex lattice and reads the resource tiles
  and number tokens. Returns a Board, or None if no board was found."""
  corners = find_board(frame)
  if corners is None:
    return None
  flat, homography = rectify_board(frame, corners)
  warp = fit_lattice(flat)
  return Board(homography, warp, read_resources(resource_model, flat, device, warp),
               read_numbers(number_model, flat, device, warp))


def draw_lattice(rectified, numbers=None, warp=None, resources=None):
  """Draws the hex lattice over the rectified board, to check it lines up with the tiles.
  If `numbers` (from read_numbers) or `resources` (from read_resources) are given, each hex
  is labelled with its readings: the resource above the centre, the number below."""
  out = rectified.copy()
  size = int(hex_spacing() / np.sqrt(3))
  for i, (centre, (x, y)) in enumerate(zip(hex_centres(), hex_centres(warp))):
    points = apply_warp(hex_corners(centre), warp)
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
