"""What the projector shows on the board: its normal light, and the effect played for each roll.

Everything here is drawn on the top-down board (a CANVAS_SIZE square, in board pixels), and
Projection.render warps it onto the projector. Drawn there, shapes and text lie flat on the
board however the projector is angled.

A roll plays in one of two styles (STYLES, switched with "e" in the main loop):
- subtle: the number fades in, then the hexes that produce fade up in their resource's tint and
  a dot of light runs from each to the settlements and cities on its corners.
- flashy: the number swirls in, splits and flies to its hexes, which fill with light from the
  token outward; streams of light then run to the pieces, which flash as they are hit.
A 7 lights no hexes. Flashy: the board flares red, a red 7 slams down and beats like a heart
while the board smoulders, then the robber, a masked ninja, appears close up over the board in a
puff of smoke, glares about, spins round and runs off into the board to its hex, shrinking into
the distance, and vanishes there, leaving its hex pulsing red.
Subtle: a red 7, then the robber's hex pulses.
VideoEffects.py holds a second set, imitating the reference video, built on RollEffect.
Every effect ends by fading back to the normal light, and RollEffect.skip() cuts it short.
"""
import math
import cv2
import numpy as np
from BoardDetection import CANVAS_SIZE, DRAW_COLOURS

NORMAL_LIGHT = (255, 255, 255)  # the board's normal look: even white light
ROBBER_LIGHT = (0, 0, 255)      # a numbered hex the robber is on is lit red instead
# The red covers this much of the hex, about its centre, so it stops well short of the corners
# and edges: red light on a settlement, city or road there would throw its colour reading, and
# at 0.8 it still reached the inner side of the pieces.
ROBBER_LIGHT_SIZE = 0.55
# The lit area is the board frame grown by this much. No margin: with the light aligned (`a`)
# it lands within a few pixels of the frame, and any margin is light spilling onto the table.
BOARD_MARGIN = 1.0

# Player labels ("Gabete / 2 VP", as in the video) are lit on the table just off the board, in
# front of each player's side of the frame and facing them: on the board's sea they would cover
# the ports. They are drawn on a table canvas reaching TABLE_MARGIN past the board canvas.
TABLE_MARGIN = 220   # board pixels of table round the board canvas, for the labels
LABEL_HEIGHT = 110   # board pixels; the board's frame is about 950 across
LABEL_GAP = 18       # board pixels between the frame's edge and a label
LABEL_WIDTH = 0.85   # widest a label may be, as a fraction of its side of the frame
LABEL_FONT = cv2.FONT_HERSHEY_DUPLEX
# The projector's pixels spread out with distance, so a label on the far side of the board gets
# fewer of them and comes out small and soft. Each label is grown to get as many projector
# pixels as one by the board's centre would, up to this many times its size.
LABEL_MAX_GROW = 1.6

STYLES = ("flashy", "subtle")
DURATIONS = {"subtle": 2.8, "flashy": 4.6}        # seconds, for a roll that lights hexes
SEVEN_DURATIONS = {"subtle": 2.8, "flashy": 5.6}  # seconds, for a 7
FADE_OUT = 0.4  # the last seconds of every effect, fading back to the normal light
# Light tints (BGR) for the hexes that produce, by resource. Pale, because the light is coloured
# again by the tile it lands on, and a deep tint on a deep-coloured tile comes out nearly black.
RESOURCE_TINTS = {"brick": (90, 140, 255), "forest": (120, 255, 140), "ore": (255, 205, 170),
                  "sheep": (170, 255, 210), "wheat": (100, 220, 255)}
GLOW = (80, 200, 255)  # the golden glow round the flashy number
RED = (0, 0, 255)
# The rolled 7's own light: pale red, as a deep red number on a board flared red can't be read.
# Its red glow round it keeps it a red 7.
SEVEN_CORE = (170, 170, 255)
# The rolled number's font: the video style's fat slanted figures (VideoEffects.GLYPH_FONT), the
# easiest to read on the board.
FONT = cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC
ROBBER_SIZE = 2.0  # height of the robber as it reaches its hex, in hex radii
ROBBER_CLOSE_UP = 1.35  # its height close up, in board radii
# The robber is a ninja drawn as an outlined cartoon: white light, with its outlines left dark,
# so its overlapping limbs stay apart.
ROBBER_BODY = (225, 225, 225)
DARK = (0, 0, 0)
ROBBER_SMOKE = (200, 200, 210)  # the puff it appears in
NUMBER_HEIGHT = 0.25  # height of the rolled number, as a fraction of the board's height (the
# video style's is 0.22: bigger, the number takes in more of the busy board art and reads worse)
NUMBER_WEIGHT = 1 / 4.5  # stroke width of a rolled number, as a fraction of its height
# A rolled number is ringed with darkness this wide (a fraction of its height), so it stands
# apart from the light and the board's own colours round it.
NUMBER_RIM = 0.06
TOKEN_HEIGHT = 0.45    # height of a number as it lands on its token, in hex radii
PIECE_REACH = 0.35     # a piece within this many hex radii of a hex's corner is on that hex


def phase(t, start, end):
  """How far t is through [start, end], from 0 to 1."""
  return min(max((t - start) / (end - start), 0.0), 1.0)


def ease_out(x):
  return 1 - (1 - x) ** 3


def ease_in_out(x):
  return 3 * x ** 2 - 2 * x ** 3


def ease_out_back(x):
  """Overshoots 1 a little before settling, like something landing with a bounce."""
  return 1 + 2.7 * (x - 1) ** 3 + 1.7 * (x - 1) ** 2


def scaled(colour, strength):
  return tuple(int(c * min(max(strength, 0.0), 1.0)) for c in colour)


def polygon(points):
  return np.int32(np.round(points))


def text_mask(text, centre, height, angle=0.0):
  """A canvas-sized mask of the text, `height` pixels tall, centred on `centre` and turned
  `angle` degrees anticlockwise."""
  mask = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  if height < 4:
    return mask
  scale = height / 22  # Hershey glyphs are about 22 px tall at scale 1
  thickness = max(2, int(height * NUMBER_WEIGHT))
  (width, text_height), _ = cv2.getTextSize(text, FONT, scale, thickness)
  side = int(max(width, text_height) * 1.6) + 2 * thickness  # room to turn it in
  patch = np.zeros((side, side), np.uint8)
  cv2.putText(patch, text, ((side - width) // 2, (side + text_height) // 2), FONT, scale, 255,
              thickness, cv2.LINE_AA)
  turn = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
  turn[:, 2] += np.float32(centre) - side / 2
  return cv2.warpAffine(patch, turn, (CANVAS_SIZE, CANVAS_SIZE), dst=mask)


def paint(canvas, mask, colour, strength=1.0):
  """Lights the mask (0-255) on the canvas in `colour`, keeping whatever is brighter, as light
  adds up rather than covering what's under it."""
  layer = cv2.merge([cv2.convertScaleAbs(mask, alpha=c / 255 * strength) for c in colour])
  cv2.max(canvas, layer, dst=canvas)


def glow(canvas, mask, colour, strength, spread):
  """Paints a soft halo round the mask, `spread` pixels wide."""
  small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
  # Blurred in floating point: OpenCV's blur of 8-bit images is slow for wide halos (up to
  # 70 ms a frame for the slammed 7), and this is over 10 times faster for the same halo.
  halo = cv2.resize(cv2.GaussianBlur(np.float32(small), (0, 0), max(spread / 4, 1)), mask.shape[::-1])
  paint(canvas, halo, colour, strength * 2)


def normal_canvas(board):
  """The board's normal look: white light on the board, and red on the hex the robber is on if
  it is numbered, or, after a 7, wherever it is (the desert too) until it is moved."""
  canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
  centre = board.layout.outline.mean(axis=0)
  cv2.fillPoly(canvas, [polygon(centre + BOARD_MARGIN * (board.layout.outline - centre))],
               NORMAL_LIGHT, cv2.LINE_AA)
  robber = board.robber_hex()
  marked = board.marked_robber()
  if robber is None:
    robber = marked  # a hand over it: keep showing where it was after the 7
  # The desert only after a 7, as a robber there blocks nothing but has to be moved.
  if robber is not None and (board.numbers[robber][0] is not None or robber == marked):
    hex_centre = np.float32(board.centres[robber])
    cv2.fillPoly(canvas, [polygon(hex_centre + ROBBER_LIGHT_SIZE * (board.outlines[robber] - hex_centre))],
                 ROBBER_LIGHT, cv2.LINE_AA)
  return canvas


def table_to_board():
  """Maps table canvas pixels to board canvas pixels."""
  return np.float64([[1, 0, -TABLE_MARGIN], [0, 1, -TABLE_MARGIN], [0, 0, 1]])


def seat_sides(board):
  """Each seat's side of the frame: (middle of its outer edge, outward normal, length). Seat k
  is the side from frame corner k to corner k + 1."""
  outline = np.float32(board.layout.outline)
  centre = outline.mean(axis=0)
  sides = []
  for k in range(6):
    a, b = outline[k], outline[(k + 1) % 6]
    along = (b - a) / np.linalg.norm(b - a)
    normal = np.float32([along[1], -along[0]])
    if np.dot((a + b) / 2 - centre, normal) < 0:
      normal = -normal
    sides.append(((a + b) / 2, normal, float(np.linalg.norm(b - a))))
  return sides


def label_patch(name, points, colour, height, max_width):
  """A label drawn flat: the name over its points, with a bar of the player's colour down the
  left, lit on black."""
  name_scale = height * 0.4 / 22    # Hershey glyphs are about 22 px tall at scale 1
  points_scale = height * 0.4 / 22  # as big as the name: the points are what players look for
  thickness = max(2, int(height / 15))
  text = f"{points} VP"
  name_width = cv2.getTextSize(name, LABEL_FONT, name_scale, thickness)[0][0]
  if name_width > max_width - height * 0.5:  # a long name is shrunk to fit
    name_scale *= (max_width - height * 0.5) / name_width
    name_width = cv2.getTextSize(name, LABEL_FONT, name_scale, thickness)[0][0]
  points_width = cv2.getTextSize(text, LABEL_FONT, points_scale, thickness)[0][0]
  width = int(height * 0.5 + max(name_width, points_width))
  patch = np.zeros((int(height), width, 3), np.uint8)
  cv2.rectangle(patch, (0, 0), (int(height * 0.12), int(height)), DRAW_COLOURS.get(colour, NORMAL_LIGHT), -1)
  left = int(height * 0.3)
  cv2.putText(patch, name, (left, int(height * 0.44)), LABEL_FONT, name_scale, NORMAL_LIGHT,
              thickness, cv2.LINE_AA)
  cv2.putText(patch, text, (left, int(height * 0.94)), LABEL_FONT, points_scale, NORMAL_LIGHT,
              thickness, cv2.LINE_AA)
  return patch


def projected_scale(homography, point):
  """How many times longer a short line at `point` comes out under the homography (the square
  root of how much it scales area there)."""
  x, y = point
  w = homography[2, 0] * x + homography[2, 1] * y + homography[2, 2]
  mapped = (homography[:2, :2] @ np.float64([x, y]) + homography[:2, 2]) / w
  jacobian = (homography[:2, :2] - np.outer(mapped, homography[2, :2])) / w
  return math.sqrt(abs(np.linalg.det(jacobian)))


def label_canvas(board, labels, to_projector=None):
  """The players' labels, each (name, colour, points, seat) as from Game.labels(), on the table
  canvas: just off the frame in front of each seat, readable from it (the text runs along the
  side with its top towards the board). Players sharing a seat are spread along it. Given
  `to_projector`, the table canvas -> projector homography, labels where the projector's pixels
  are spread thinner are drawn bigger (LABEL_MAX_GROW)."""
  size = CANVAS_SIZE + 2 * TABLE_MARGIN
  if to_projector is not None:
    centre = board.layout.outline.mean(axis=0) + TABLE_MARGIN
    reference = projected_scale(to_projector, centre)
  canvas = np.zeros((size, size, 3), np.uint8)
  sides = seat_sides(board)
  by_seat = {}
  for label in labels:
    by_seat.setdefault(label[3] % 6, []).append(label)
  for seat, group in by_seat.items():
    middle, normal, length = sides[seat]
    along = np.float32([normal[1], -normal[0]])  # the reader's right, looking in from the seat
    for n, (name, colour, points, _) in enumerate(group):
      along_side = along * length * ((n + 0.5) / len(group) - 0.5)
      height = LABEL_HEIGHT
      if to_projector is not None:
        near = middle + normal * (LABEL_GAP + LABEL_HEIGHT / 2) + TABLE_MARGIN + along_side
        grow = reference / projected_scale(to_projector, near)
        height = LABEL_HEIGHT * min(max(grow, 1.0), LABEL_MAX_GROW)
      patch = label_patch(name, points, colour, height, LABEL_WIDTH * length / len(group))
      spot = middle + normal * (LABEL_GAP + height / 2) + TABLE_MARGIN + along_side
      h, w = patch.shape[:2]
      # Patch x runs along the side, patch y outwards, so its top faces the board.
      place = np.float32([[along[0], normal[0], 0], [along[1], normal[1], 0]])
      place[:, 2] = spot - place[:, :2] @ np.float32([w / 2, h / 2])
      cv2.max(canvas, cv2.warpAffine(patch, place, (size, size)), dst=canvas)
  return canvas


def resource_flows(board, hexes):
  """Where resources go from each hex: (hex, piece position, 1 for a settlement or 2 for a city)
  for every settlement and city on the hex's corners, from the latest pieces reading."""
  flows = []
  for i in hexes:
    centre, corners = np.float32(board.centres[i]), np.float32(board.outlines[i])
    reach = PIECE_REACH * np.linalg.norm(corners[0] - centre)
    for kind, _, slot, *_ in board.pieces:
      if kind in ("settlement", "city") and slot is not None:
        position = np.float32(board.vertices[slot])
        if np.linalg.norm(corners - position, axis=1).min() < reach:
          flows.append((i, position, 2 if kind == "city" else 1))
  return flows


class RollEffect:
  """One roll as the projector shows it. frame(now) draws it at a moment in time."""

  def __init__(self, total, board, start, style=STYLES[0]):
    self.total, self.start, self.style = total, start, style
    self.producing, self.blocked = board.rolled_hexes(total)
    self.duration = (SEVEN_DURATIONS if total == 7 else DURATIONS)[style]
    outline = board.layout.outline
    self.centre = outline.mean(axis=0)
    self.board_outline = np.float32(outline)
    self.number_height = NUMBER_HEIGHT * np.ptp(outline[:, 1])
    self.board_radius = np.linalg.norm(outline - self.centre, axis=1).max()
    self.board_mask = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
    cv2.fillPoly(self.board_mask, [polygon(outline)], 255)
    self.normal = normal_canvas(board)  # what it fades back to
    self.centres = [np.float32(c) for c in board.centres]
    self.outlines = [np.float32(o) for o in board.outlines]
    self.hex_radius = float(np.linalg.norm(self.outlines[0][0] - self.centres[0]))
    # Each hex that matches the roll at full strength: producing ones in their resource's tint,
    # blocked ones red.
    self.lit = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
    for i in self.producing:
      cv2.fillPoly(self.lit, [polygon(self.outlines[i])],
                   RESOURCE_TINTS.get(board.resources[i][0], NORMAL_LIGHT), cv2.LINE_AA)
    for i in self.blocked:
      cv2.fillPoly(self.lit, [polygon(self.outlines[i])], RED, cv2.LINE_AA)
    self.tints = {i: RESOURCE_TINTS.get(board.resources[i][0], NORMAL_LIGHT) for i in self.producing}
    self.flows = resource_flows(board, self.producing)
    robber = board.robber_hex()
    self.robber = robber
    self.robber_point = self.centres[robber] if robber is not None else np.float32(self.centre)
    self.flicker = np.random.default_rng(total).uniform(0, 2 * math.pi, (len(self.centres), 2))
    self.skipped = False

  def skip(self):
    self.skipped = True

  def done(self, now):
    return self.skipped or now - self.start >= self.duration

  def frame(self, now):
    """The effect at time `now`, on the top-down board."""
    t = now - self.start
    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
    self.draw(canvas, t)
    back = phase(t, self.duration - FADE_OUT, self.duration)
    if back > 0:
      canvas = cv2.addWeighted(canvas, 1 - back, self.normal, back, 0)
    return cv2.bitwise_and(canvas, canvas, mask=self.board_mask)  # no light off the board

  def draw(self, canvas, t):
    """Draws the effect `t` seconds in onto the dark canvas."""
    if self.total == 7:
      (self.flashy_seven if self.style == "flashy" else self.subtle_seven)(canvas, t)
    else:
      (self.flashy_roll if self.style == "flashy" else self.subtle_roll)(canvas, t)

  # --- Drawing pieces shared by the effects ---

  def number(self, canvas, centre, height, strength, colour=NORMAL_LIGHT, angle=0.0, halo=None,
             halo_strength=1.0):
    mask = text_mask(str(self.total), centre, height, angle)
    if halo is not None:
      glow(canvas, mask, halo, strength * halo_strength, height * 0.25)
    # Grown at quarter size: a wide rim grown at full size took up to 150 ms a frame.
    rim = max(int(height * NUMBER_RIM / 4), 1)
    small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1)))
    # Thresholded once grown back, so the rim's edge is as sharp as the number's: a soft one
    # blurred the number's outline on the board.
    dark = cv2.max(cv2.threshold(cv2.resize(small, mask.shape[::-1]), 127, 255, cv2.THRESH_BINARY)[1],
                   mask)
    keep = cv2.convertScaleAbs(dark, alpha=-min(max(strength, 0.0), 1.0), beta=255)
    cv2.multiply(canvas, cv2.merge([keep] * 3), dst=canvas, scale=1 / 255)
    paint(canvas, mask, colour, strength)

  def lit_hexes(self, canvas, strength, mask=None):
    layer = cv2.convertScaleAbs(self.lit, alpha=min(max(strength, 0.0), 1.0))
    if mask is not None:
      layer = cv2.bitwise_and(layer, layer, mask=mask)
    cv2.max(canvas, layer, dst=canvas)

  def ring(self, canvas, centre, radius, colour, strength, thickness):
    if radius > 0 and strength > 0:
      cv2.circle(canvas, tuple(np.int32(centre)), int(radius), scaled(colour, strength),
                 max(int(thickness), 1), cv2.LINE_AA)

  def streams(self, canvas, t, start, travel, per_piece, spread, size):
    """Light running from each producing hex to its pieces: `per_piece` dots per resource
    (a city takes two), launched over `spread` seconds from `start`, each taking `travel`
    seconds. A piece flashes as each dot reaches it."""
    for n, (i, target, count) in enumerate(self.flows):
      source, tint = self.centres[i], self.tints[i]
      route = target - source
      side = np.float32([-route[1], route[0]]) * (0.25 if n % 2 else -0.25)  # curve the path
      dots = per_piece * count
      for k in range(dots):
        launch = start + spread * k / max(dots - 1, 1)
        p = phase(t, launch, launch + travel)
        if 0 < p < 1:
          q = ease_in_out(p)
          point = source + route * q + side * 4 * q * (1 - q)
          cv2.circle(canvas, tuple(np.int32(point)), int(size), tint, -1, cv2.LINE_AA)
          cv2.circle(canvas, tuple(np.int32(point)), max(int(size / 2), 1), NORMAL_LIGHT, -1, cv2.LINE_AA)
        hit = t - (launch + travel)
        if 0 <= hit < 0.3:
          self.ring(canvas, target, self.hex_radius * (0.15 + 0.35 * hit / 0.3), tint,
                    1 - hit / 0.3, size / 2)

  # --- A roll that lights hexes ---

  def subtle_roll(self, canvas, t):
    # The number fades in and grows slightly, holds, then gives way to the hexes.
    shown = ease_out(phase(t, 0, 0.4)) * (1 - phase(t, 0.7, 1.0))
    if shown > 0:
      self.number(canvas, self.centre, self.number_height * (0.85 + 0.15 * ease_out(phase(t, 0, 0.4))),
                  shown)
    hexes = ease_in_out(phase(t, 0.7, 1.1))
    if hexes > 0:
      self.lit_hexes(canvas, hexes * (0.92 + 0.08 * math.cos(2 * math.pi * 1.2 * (t - 1.1))))
    self.streams(canvas, t, 1.1, 0.7, 1, 0.2, self.hex_radius * 0.07)

  def flashy_roll(self, canvas, t):
    targets = self.producing + self.blocked
    # 0 - 0.6 s: the number swirls in, overshooting its size. It then holds still, pulsing
    # gently, until 1.8 s: a number still turning or racing off can't be read, and the video
    # style, which holds its number still for about 1.5 s, is the one that reads well. Its glow
    # goes as it stops turning: on the board a halo round the number blurs it into a blob, and
    # the video style's number, which reads well, has none.
    if t < 1.8:
      grow = ease_out_back(phase(t, 0, 0.6))
      pulse = 1 + 0.03 * math.sin(2 * math.pi * 1.5 * max(t - 0.6, 0))
      self.number(canvas, self.centre, self.number_height * grow * pulse, min(1, t / 0.3),
                  angle=-360 * (1 - ease_out(phase(t, 0, 0.6))), halo=GLOW,
                  halo_strength=0.5 * (1 - phase(t, 0.4, 0.7)))
      if self.total in (2, 12):  # rare rolls get a burst of rings
        for k in range(3):
          p = phase(t, 0.5 + 0.12 * k, 1.1 + 0.12 * k)
          self.ring(canvas, self.centre, self.board_radius * ease_out(p), GLOW, 1 - p, 8)
    t -= 0.6  # from here on, times are as they were before the number held still longer
    # 1.2 - 1.7 s: it splits and flies to each matching hex, shrinking to token size, while a
    # shockwave runs out across the board.
    fly = phase(t, 1.2, 1.7)
    if 0 < fly < 1:
      q = ease_in_out(fly)
      height = self.number_height * (1 - q) + TOKEN_HEIGHT * self.hex_radius * q
      for i in targets:
        self.number(canvas, self.centre + (self.centres[i] - self.centre) * q, height, 1, halo=GLOW)
      self.ring(canvas, self.centre, self.board_radius * ease_out(fly), GLOW, 1 - fly, 10)
    # 1.7 - 2.1 s: each hex fills with light from its token outward, flashing white as it lands.
    fill = ease_out(phase(t, 1.7, 2.1))
    if fill > 0:
      grown = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
      for i in targets:
        cv2.circle(grown, tuple(np.int32(self.centres[i])), int(1.1 * self.hex_radius * fill), 255, -1)
      pulse = 0.85 + 0.15 * math.cos(2 * math.pi * 1.5 * max(t - 2.1, 0))
      self.lit_hexes(canvas, pulse, grown)
      for i in self.blocked:  # once filled, the robber's hex blinks red twice, then stays dim
        if t > 2.1:
          blink = 0.5 + 0.5 * abs(math.cos(math.pi * phase(t, 2.1, 2.9) * 2))
          cv2.fillPoly(canvas, [polygon(self.outlines[i])], scaled(RED, blink), cv2.LINE_AA)
      flash = 1 - phase(t, 1.9, 2.4)
      if flash > 0:
        white = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
        for i in self.producing:
          cv2.fillPoly(white, [polygon(self.outlines[i])], 255)
        paint(canvas, cv2.bitwise_and(white, grown), NORMAL_LIGHT, flash)
    # 2.2 - 3.4 s: streams of light run to the pieces on the lit hexes.
    self.streams(canvas, t, 2.2, 0.5, 5, 0.7, self.hex_radius * 0.06)

  # --- A 7 ---

  def subtle_seven(self, canvas, t):
    shown = ease_out(phase(t, 0, 0.4)) * (1 - phase(t, 1.0, 1.4))
    if shown > 0:
      self.number(canvas, self.centre, self.number_height, shown, SEVEN_CORE)
    if self.robber is not None:
      pulse = phase(t, 1.2, 1.5) * (0.6 + 0.4 * math.cos(2 * math.pi * 1.5 * max(t - 1.5, 0)))
      cv2.fillPoly(canvas, [polygon(self.outlines[self.robber])], scaled(RED, pulse), cv2.LINE_AA)

  def flashy_seven(self, canvas, t):
    # 0 - 0.35 s: the whole board flares red.
    flare = 1 - ease_out(phase(t, 0, 0.35))
    if flare > 0:
      paint(canvas, self.board_mask, RED, flare)
    # 0.6 - 3.0 s: the board smoulders, each hex flickering dark red, dying down as the robber
    # runs.
    smoulder = phase(t, 0.6, 1.0) * (1 - phase(t, 2.6, 3.2))
    if smoulder > 0:
      for i, outline in enumerate(self.outlines):
        a, b = self.flicker[i]
        flicker = 0.18 + 0.12 * math.sin(7 * t + a) + 0.06 * math.sin(17 * t + b)
        cv2.fillPoly(canvas, [polygon(outline)], scaled(RED, smoulder * flicker), cv2.LINE_AA)
    # 2.6 s on: the robber's hex glows red, brighter and pulsing once the robber has gone.
    if self.robber is not None and t > 2.6:
      gone = phase(t, 4.2, 4.5)
      pulse = phase(t, 2.6, 2.9) * (0.4 + gone * (0.25 + 0.35 * math.cos(2 * math.pi * 2 * (t - 4.5))))
      cv2.fillPoly(canvas, [polygon(self.outlines[self.robber])], scaled(RED, pulse), cv2.LINE_AA)
    # 0.15 - 0.6 s: a huge red 7 slams down onto the board, sending out a shockwave and shaking.
    # It then beats like a heart, and fades as the robber appears.
    slam = phase(t, 0.15, 0.6)
    shown = (1 - phase(t, 2.3, 2.6)) * min(1, slam * 3)
    if shown > 0:
      landed = max(t - 0.6, 0)
      shake = 0.05 * self.number_height * math.exp(-landed * 6) * (slam >= 1)
      offset = shake * np.float32([math.sin(t * 90), math.cos(t * 77)])
      beat = sum(math.exp(-((t - b) / 0.08) ** 2) for b in (1.3, 1.6, 2.0, 2.3))
      height = self.number_height * (2.2 - 1.2 * slam ** 2) * (1 + 0.12 * beat)
      # Its red glow goes once it has landed, as for the other numbers.
      self.number(canvas, self.centre + offset, height, shown, SEVEN_CORE, halo=RED,
                  halo_strength=1 - phase(t, 0.6, 0.9))
      if beat > 0.05:
        self.number(canvas, self.centre + offset, height, shown * beat * 0.6, NORMAL_LIGHT)
    wave = phase(t, 0.6, 1.3)
    if 0 < wave < 1:
      self.ring(canvas, self.centre, self.board_radius * ease_out(wave), NORMAL_LIGHT, 1 - wave, 14)
      self.ring(canvas, self.centre, self.board_radius * ease_out(wave) * 0.9, RED, 1 - wave, 24)
    self.running_robber(canvas, t)

  def running_robber(self, canvas, t):
    """The robber, a ninja after the cartoon reference. 2.5 - 3.3 s: it appears close up over
    the board in a puff of smoke, as in the cartoon, and glares about. 3.3 - 3.46 s: it spins
    round. 3.46 - 4.3 s: it runs off into the board towards its hex, shrinking into the
    distance, and vanishes there in a little puff."""
    if not 2.5 <= t <= 4.5:
      return
    close = ROBBER_CLOSE_UP * self.board_radius  # its height close up
    near = np.float32(self.centre) + [0, close * 0.5]  # its feet close up, centred on the board
    far = np.float32(self.robber_point) + [0, self.hex_radius * 0.3]  # its feet at its hex
    smoke = phase(t, 2.5, 3.0)
    if 0 < smoke < 1:
      self.puff(canvas, np.float32(self.centre), close * 0.55, smoke)
    if t < 2.6:
      return
    if t < 3.38:
      pop = ease_out_back(phase(t, 2.6, 2.85))
      turn = 1 - phase(t, 3.3, 3.38)  # squashed sideways as it spins away
      look = math.sin(2 * math.pi * 1.6 * (t - 2.9)) if t > 2.9 else 0.0
      draw_ninja_front(canvas, near, close * pop, t, look, turn)
      return
    run = phase(t, 3.46, 4.3)
    q = ease_in_out(run)
    feet = near + q * (far - near)
    # Shrinking as if running away: its size falls off steadily, then it vanishes.
    size = close * (ROBBER_SIZE * self.hex_radius / close) ** q
    gone = phase(t, 4.25, 4.5)
    if gone > 0:
      self.puff(canvas, far - [0, size * 0.4], self.hex_radius * 0.8, gone)
    if run < 1:
      draw_ninja_back(canvas, feet, size, t * 15, phase(t, 3.38, 3.46))

  def puff(self, canvas, middle, reach, progress):
    """A ring of smoke bursting out to `reach` round `middle` and fading, `progress` 0 to 1."""
    for k in range(10):
      angle = 2 * math.pi * k / 10 + 0.4
      out = reach * (0.25 + 0.75 * ease_out(progress))
      puff = middle + out * np.float32([math.cos(angle), 0.8 * math.sin(angle)])
      cv2.circle(canvas, tuple(np.int32(puff)), int(reach * (0.18 + 0.12 * progress)),
                 scaled(ROBBER_SMOKE, 0.7 * (1 - progress) ** 0.7), -1, cv2.LINE_AA)


class Ink:
  """Draws a figure like an inked cartoon: shapes in light with dark outlines, so overlapping
  parts stay apart. Points are (x right, y up) in fractions of the figure's height `size` from
  its `feet`, squashed sideways by `width` (1 normal, 0 edge on, as it turns)."""

  def __init__(self, canvas, feet, size, width=1.0, lean=0.0):
    self.canvas, self.feet, self.size, self.width, self.lean = canvas, feet, size, width, lean
    self.ink = max(int(round(size * 0.012)), 1)

  def point(self, x, y):
    x += self.lean * (y - 0.3)
    return (int(round(self.feet[0] + self.width * x * self.size)),
            int(round(self.feet[1] - y * self.size)))

  def points(self, points):
    return np.int32([self.point(*p) for p in points])

  def shape(self, points, colour=None):
    points = self.points(points)
    cv2.fillPoly(self.canvas, [points], ROBBER_BODY if colour is None else colour, cv2.LINE_AA)
    cv2.polylines(self.canvas, [points], True, DARK, self.ink, cv2.LINE_AA)

  def limb(self, points, width, colour=None):
    points, width = self.points(points), max(int(width * self.size * max(self.width, 0.3)), 1)
    cv2.polylines(self.canvas, [points], False, DARK, width + 2 * self.ink, cv2.LINE_AA)
    cv2.polylines(self.canvas, [points], False, ROBBER_BODY if colour is None else colour, width,
                  cv2.LINE_AA)

  def oval(self, x, y, rx, ry, colour=None, angle=0.0):
    axes = (max(int(rx * self.size * self.width), 1), max(int(ry * self.size), 1))
    centre = self.point(x, y)
    cv2.ellipse(self.canvas, centre, (axes[0] + self.ink, axes[1] + self.ink), angle, 0, 360,
                DARK, -1, cv2.LINE_AA)
    cv2.ellipse(self.canvas, centre, axes, angle, 0, 360,
                ROBBER_BODY if colour is None else colour, -1, cv2.LINE_AA)

  def line(self, points, width=None):
    width = self.ink if width is None else max(int(width * self.size), 1)
    cv2.polylines(self.canvas, [self.points(points)], False, DARK, width, cv2.LINE_AA)

  def ribbon(self, middle, widths, colour=None):
    """A strip of cloth along `middle`, `widths` wide at each point (as fractions)."""
    middle = np.float32(middle)
    along = np.gradient(middle, axis=0)
    across = np.float32([(-dy, dx) for dx, dy in along])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-6)
    half = np.float32(widths)[:, None] / 2
    self.shape(list(middle + across * half) + list((middle - across * half)[::-1]), colour)


def curve(x0, x1, y, bow, n=9):
  """Points from x0 to x1 at height y, bowed up in the middle by `bow` (down if negative)."""
  return [(x, y + bow * (1 - ((2 * x - x0 - x1) / (x1 - x0)) ** 2)) for x in np.linspace(x0, x1, n)]


def head_band(cx, cy, rx, ry, top, bottom, bow):
  """The outline of a band wrapped round an oval head (centre, radii) from `top` down to
  `bottom`, its edges bowed by `bow` as they go round it, and standing a little proud of it."""
  def half(y):
    return rx * math.sqrt(max(1 - ((y - cy) / ry) ** 2, 0)) + 0.012
  upper = [(cx + x, top + bow * (1 - (x / half(top)) ** 2)) for x in np.linspace(-half(top), half(top), 9)]
  lower = [(cx + x, bottom + bow * (1 - (x / half(bottom)) ** 2))
           for x in np.linspace(-half(bottom), half(bottom), 9)]
  side = lambda sign: [(cx + sign * half(y), y) for y in np.linspace(top, bottom, 4)[1:-1]]
  return upper + side(1) + lower[::-1] + side(-1)[::-1]


def draw_ninja_front(canvas, feet, size, t, look=0.0, width=1.0):
  """The ninja close up, as in the cartoon it is drawn after: leaping towards us three-quarters
  on, fists up, glaring over its mask, its headband's tails flying. `look` (-1 to 1) turns its
  eyes; `width` squashes it sideways as it spins away. It bobs and its cloth flutters with `t`."""
  if size < 8 or width <= 0.02:
    return
  ink = Ink(canvas, (feet[0], feet[1] - size * 0.015 * math.sin(t * 9)), size, width)
  flutter = math.sin(t * 13)
  # The headband's tails, behind the head: a forked one flicking up to the left, a long wavy
  # one out to the right.
  ink.shape([(-0.2, 0.85), (-0.3, 0.86), (-0.42, 0.84 + 0.02 * flutter), (-0.33, 0.815),
             (-0.38, 0.78 + 0.015 * flutter), (-0.21, 0.795)])
  ink.ribbon([(0.17 + 0.25 * f, 0.84 + 0.035 * math.sin(4 * f + t * 11) * f + 0.01 * f)
              for f in np.linspace(0, 1, 10)], [0.05 * (1 - 0.6 * f) for f in np.linspace(0, 1, 10)])
  # The back leg, going away down to the right, its trouser flaring at the cuff.
  back = scaled(ROBBER_BODY, 0.8)
  ink.limb([(0.08, 0.36), (0.13, 0.2), (0.25, 0.16)], 0.14, back)
  ink.shape([(0.22, 0.22), (0.33, 0.2), (0.35, 0.12), (0.24, 0.1)], back)
  # The right arm: a wide sleeve out to the elbow, the fist down at the right.
  ink.limb([(0.12, 0.55), (0.3, 0.52), (0.38, 0.47)], 0.12)
  ink.oval(0.39, 0.45, 0.075, 0.07)
  ink.line([(0.35, 0.47), (0.42, 0.44)])
  ink.line([(0.36, 0.43), (0.43, 0.41)])
  # The gi: the body under the big head, its collar crossed down to the belt.
  ink.shape([(-0.2, 0.58), (0.18, 0.58), (0.16, 0.36), (-0.17, 0.36)])
  ink.line([(-0.1, 0.56), (0.05, 0.39)])
  ink.line([(0.06, 0.56), (-0.02, 0.47)])
  # The front leg, bent at the knee and coming down to a big shoe at the front.
  ink.limb([(-0.1, 0.36), (-0.27, 0.21), (-0.2, 0.06)], 0.15)
  ink.oval(-0.18, 0.04, 0.085, 0.04, angle=-15)
  ink.line([(-0.25, 0.24), (-0.18, 0.2)])  # a crease at the knee
  # The belt, knotted at the front: one end hanging down, one curling off to the left.
  ink.shape([(-0.18, 0.4), (0.17, 0.4), (0.165, 0.345), (-0.175, 0.345)])
  ink.ribbon([(-0.02 + 0.07 * f, 0.36 - 0.13 * f + 0.01 * flutter * f) for f in np.linspace(0, 1, 6)],
             [0.04] * 6)
  ink.ribbon([(-0.05 - 0.22 * f, 0.37 + 0.03 * math.sin(3 * f) + 0.015 * flutter * f)
              for f in np.linspace(0, 1, 8)], [0.035] * 8)
  ink.oval(-0.03, 0.37, 0.025, 0.022)
  # The left arm: out to the elbow, the fist up at the left.
  ink.limb([(-0.17, 0.55), (-0.34, 0.56), (-0.4, 0.52)], 0.12)
  ink.oval(-0.42, 0.51, 0.07, 0.065)
  ink.line([(-0.46, 0.53), (-0.4, 0.5)])
  ink.line([(-0.46, 0.49), (-0.41, 0.47)])

  # The head: big and egg-shaped, the mask hanging over its chin onto the chest.
  ink.oval(-0.03, 0.73, 0.21, 0.27)
  ink.shape(curve(-0.2, 0.15, 0.56, -0.08) + curve(-0.2, 0.15, 0.62, 0.0)[::-1])
  cv2.ellipse(canvas, ink.point(-0.03, 0.73),
              (max(int(0.21 * size * width) - ink.ink, 1), int(0.27 * size) - ink.ink), 0, 0, 360,
              ROBBER_BODY, -1, cv2.LINE_AA)  # covers the drape's top edge
  # The headband: thick cloth wrapped round the forehead, following the round of the head,
  # with folds in it.
  ink.shape(head_band(-0.03, 0.73, 0.21, 0.27, 0.9, 0.765, 0.04))
  ink.line(head_band(-0.03, 0.73, 0.21, 0.27, 0.85, 0.85, 0.04)[:9])
  ink.line(head_band(-0.03, 0.73, 0.21, 0.27, 0.8, 0.8, 0.035)[1:7])
  # The mask's top edge under the eyes, and a few folds in its cloth at the cheeks and chin.
  ink.line(curve(-0.225, 0.165, 0.635, -0.015))
  for fold in ([(-0.19, 0.6), (-0.11, 0.565)], [(0.03, 0.56), (0.12, 0.6)],
               [(-0.08, 0.5), (0.02, 0.49)]):
    ink.line(fold)
  # The eyes: big and round, rimmed in ink, the pupils turning with `look`, each with a glint;
  # thick brows slanting down to the middle in a scowl.
  for x in (-0.13, 0.07):
    ink.oval(x, 0.672, 0.045, 0.043)
    cv2.ellipse(canvas, ink.point(x, 0.672), (max(int(0.03 * size * width), 1), int(0.03 * size)),
                0, 0, 360, DARK, ink.ink, cv2.LINE_AA)
    pupil = ink.point(x + 0.013 * look, 0.668)
    cv2.circle(canvas, pupil, max(int(0.019 * size * max(width, 0.3)), 1), DARK, -1, cv2.LINE_AA)
    cv2.circle(canvas, ink.point(x + 0.013 * look + 0.007, 0.677), max(int(0.006 * size), 1),
               ROBBER_BODY, -1, cv2.LINE_AA)
  for outer, inner in (((-0.2, 0.73), (-0.07, 0.69)), ((0.14, 0.73), (0.01, 0.69))):
    ink.shape([(outer[0], outer[1] + 0.02), (inner[0], inner[1] + 0.012), (inner[0], inner[1] - 0.008),
               (outer[0], outer[1] - 0.002)], DARK)


def draw_ninja_back(canvas, feet, size, stride, width=1.0):
  """The ninja from behind, running away from us: arms and legs pumping, the headband's knot
  at the back of its head and its tails streaming. `width` squashes it sideways as it spins
  round to this view."""
  if size < 4 or width <= 0.02:
    return
  swing = math.sin(stride)
  ink = Ink(canvas, (feet[0], feet[1] - size * 0.03 * abs(math.cos(stride))), size, width)
  # The tails, streaming back towards us from the knot, out to either side and rippling.
  for side in (-1, 1):
    ink.ribbon([(side * (0.04 + 0.34 * f), 0.84 + 0.06 * f + 0.04 * math.sin(4 * f + stride + side))
                for f in np.linspace(0, 1, 9)], [0.07 * (1 - 0.6 * f) for f in np.linspace(0, 1, 9)])
  # Legs: each lifts in turn, showing the sole of its shoe as it kicks back.
  for side in (-1, 1):
    lift = max(0.0, side * swing)
    foot = (side * 0.1, 0.02 + 0.2 * lift)
    ink.limb([(side * 0.08, 0.37), (side * 0.12, 0.2 + 0.08 * lift), foot], 0.14)
    ink.oval(foot[0], foot[1] - 0.02, 0.06, 0.03 + 0.02 * lift, DARK if lift > 0.3 else None)
  # Arms pumping, elbows out, against the legs.
  for side in (-1, 1):
    up = -side * swing
    elbow = (side * 0.27, 0.45 + 0.05 * up)
    ink.limb([(side * 0.15, 0.55), elbow, (side * 0.2, 0.52 + 0.1 * up)], 0.11)
    ink.oval(side * 0.2, 0.52 + 0.1 * up, 0.06, 0.055)
  ink.shape([(-0.19, 0.58), (0.19, 0.58), (0.16, 0.36), (-0.16, 0.36)])
  ink.line([(0.0, 0.56), (0.0, 0.42)])  # the seam down its back
  ink.shape([(-0.17, 0.4), (0.17, 0.4), (0.165, 0.345), (-0.165, 0.345)])
  ink.oval(0.0, 0.76, 0.21, 0.24)
  ink.shape(head_band(0.0, 0.76, 0.21, 0.24, 0.89, 0.79, -0.03))
  ink.oval(0.0, 0.83, 0.035, 0.03)  # the knot
