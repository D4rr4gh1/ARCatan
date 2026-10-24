"""The second set of roll effects: as close an imitation of the reference video as can be done
with light alone (`Video by mateoandreassi [DelxpUXoULp].mp4`, rolls at 6.5 s and 11.2 s, the
robber at 18.4 s).

A roll (3.7 s):
1. Sparkle: random hexes flicker on and off in pale light, dying out.
2. Fire: a hexagonal ring of fire, yellow at its inner edge through orange and pink to purple at
   the rim, pushed out to the board's edge by a dark hexagon opening from the centre, while the
   number swirls in at the centre.
3. The number alone, in fat slanted pale lime.
4. A moment of dark, then the hexes that produce fade in, lit pale. A hex the robber is on stays
   dark, as in the video.
5. Dark again, then back to the normal light.
A 7 (6.2 s) plays 1 - 3, then the robber: a masked bandit drawn in rainbow neon lines appears
over the board, the view zooms in on its face until its eye holes light the hexes beneath, it
turns side-on in a smear of lines and sprints off the board, and the robber's hex is left lit
pale.
"""
import math
import cv2
import numpy as np
from BoardDetection import CANVAS_SIZE
from Effects import RollEffect, ease_in_out, ease_out, paint, phase, polygon, scaled

DURATION = 3.7        # seconds, for a roll that lights hexes
SEVEN_DURATION = 6.2  # seconds, for a 7
VIDEO_LIGHT = (215, 255, 225)   # the pale mint light the video lights hexes with (BGR)
GLYPH_COLOUR = (120, 255, 225)  # the number's pale lime
GLYPH_HEIGHT = 0.22   # the number's height, as a fraction of the board's height
GLYPH_FONT = cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC
# The fire's colours from its inner edge (0) to the board's rim (1), BGR.
FIRE_STOPS = [(0.0, (90, 230, 255)), (0.25, (40, 140, 255)), (0.6, (90, 50, 245)),
              (0.85, (190, 60, 220)), (1.0, (255, 70, 150))]
FIRE_BANDS = 7        # the fire is drawn in stepped hexagonal bands, as it looks in the video
ROBBER_START = 2.35   # when the robber appears in a 7, after the number
# The neon robber's lines run through these colours from the top of the figure to its feet
# (BGR, by fraction of its height): yellow-green, orange, pink, purple, as in the video.
NEON_STOPS = [(0.0, (60, 255, 180)), (0.35, (60, 160, 255)), (0.7, (170, 80, 255)),
              (1.0, (255, 80, 150))]
EYE_LIGHT = (255, 240, 205)  # the pale light filling the robber's eye holes


def colour_ramp(stops):
  """A 256-entry colour table running through (fraction, BGR colour) stops."""
  return np.uint8([[np.interp(f, [s for s, _ in stops], [c[k] for _, c in stops]) for k in range(3)]
                   for f in np.linspace(0, 1, 256)])


FIRE_LUT = colour_ramp(FIRE_STOPS)
NEON_LUT = colour_ramp(NEON_STOPS)


def glyph_mask(text, height):
  """The rolled number as the video draws it: fat, slanted and pale. Returns a square mask with
  the number at its centre, with room to turn it."""
  side = int(height * 3.2)
  mask = np.zeros((side, side), np.uint8)
  scale = height / 22
  thickness = max(int(height / 4.5), 2)
  (width, text_height), _ = cv2.getTextSize(text, GLYPH_FONT, scale, thickness)
  cv2.putText(mask, text, ((side - width) // 2, (side + text_height) // 2), GLYPH_FONT, scale, 255,
              thickness, cv2.LINE_AA)
  return mask


class VideoRollEffect(RollEffect):
  """A roll as the reference video shows it. Same use as RollEffect: frame(now), done(now),
  skip()."""

  def __init__(self, total, board, start):
    super().__init__(total, board, start)
    self.style = "video"
    self.duration = SEVEN_DURATION if total == 7 else DURATION
    rng = np.random.default_rng(total)
    self.sparkle = rng.random((20, len(self.outlines)))  # which hexes are lit in each flicker
    # Slowly drifting brightness for the fire, so it flickers rather than glowing evenly.
    coarse = rng.uniform(0.55, 1.0, (CANVAS_SIZE // 50, CANVAS_SIZE // 50)).astype(np.float32)
    self.embers = cv2.resize(coarse, (CANVAS_SIZE, 2 * CANVAS_SIZE), interpolation=cv2.INTER_CUBIC)
    self.glyph_height = GLYPH_HEIGHT * np.ptp(board.layout.outline[:, 1])
    self.glyph = glyph_mask(str(total), self.glyph_height)

  def draw(self, canvas, t):
    self.sparkle_hexes(canvas, t)
    self.fire(canvas, t)
    self.number_glyph(canvas, t)
    if self.total == 7:
      self.neon_robber(canvas, t - ROBBER_START)
      lit = ease_out(phase(t, ROBBER_START + 2.65, ROBBER_START + 2.9))
      if self.robber is not None and lit > 0:  # a black fill would cut into the robber
        cv2.fillPoly(canvas, [polygon(self.outlines[self.robber])], scaled(VIDEO_LIGHT, lit), cv2.LINE_AA)
    else:
      for n, i in enumerate(self.producing):  # fading in one after another
        lit = ease_out(phase(t, 2.35 + 0.08 * n, 2.6 + 0.08 * n)) * (1 - phase(t, 3.2, 3.3))
        if lit > 0:
          cv2.fillPoly(canvas, [polygon(self.outlines[i])], scaled(VIDEO_LIGHT, lit), cv2.LINE_AA)

  def sparkle_hexes(self, canvas, t):
    """0 - 0.55 s: random hexes flicker on and off, fewer and fewer."""
    if t >= 0.55:
      return
    density = 0.6 * (1 - t / 0.55) ** 0.7
    flicker = self.sparkle[int(t * 16) % len(self.sparkle)]
    for i, outline in enumerate(self.outlines):
      if flicker[i] < density:
        cv2.fillPoly(canvas, [polygon(outline)], scaled(VIDEO_LIGHT, 0.9), cv2.LINE_AA)

  def fire(self, canvas, t):
    """0.6 - 1.45 s: a hexagonal ring of fire, pushed out to the rim by a dark hexagon opening
    from the centre."""
    p = phase(t, 0.6, 1.45)
    if not 0 < p < 1:
      return
    brightness = phase(t, 0.6, 0.85) * (1 - phase(t, 1.3, 1.45))
    hole = 0.3 + 0.62 * ease_in_out(p)  # the dark centre, as a fraction of the board's size
    outline, centre = self.board_outline, self.centre
    layer = np.zeros_like(canvas)
    for k in range(FIRE_BANDS):  # from the rim inwards, purple to yellow
      size = 1 - k * (1 - hole) / FIRE_BANDS
      colour = FIRE_LUT[int(255 * (1 - k / (FIRE_BANDS - 1)))]
      cv2.fillPoly(layer, [polygon(centre + size * (outline - centre))], scaled(colour, brightness))
    cv2.fillPoly(layer, [polygon(centre + hole * (outline - centre))], (0, 0, 0))
    rise = int(t * 400) % CANVAS_SIZE  # the embers drift up the board
    embers = self.embers[rise:rise + CANVAS_SIZE]
    layer = np.uint8(layer * embers[..., None])
    small = cv2.resize(layer, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    layer = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), canvas.shape[1::-1])  # soft, like the video
    cv2.max(canvas, layer, dst=canvas)

  def number_glyph(self, canvas, t):
    """0.7 - 1.4 s: the number swirls in at the centre, growing as it turns. It then holds,
    growing slowly, until 2.25 s."""
    if not 0.7 <= t <= 2.25:
      return
    p = ease_out(phase(t, 0.7, 1.4))
    scale = (0.15 + 0.85 * p) * (1 + 0.08 * phase(t, 1.4, 2.25))
    angle = -300 * (1 - p)
    side = self.glyph.shape[0]
    turn = cv2.getRotationMatrix2D((side / 2, side / 2), angle, scale)
    turn[:, 2] += np.float32(self.centre) - side / 2
    mask = cv2.warpAffine(self.glyph, turn, (CANVAS_SIZE, CANVAS_SIZE))
    paint(canvas, mask, GLYPH_COLOUR, 1 - phase(t, 2.15, 2.25))

  def neon_robber(self, canvas, u):
    """The robber from the reference video, `u` seconds in:
    0 - 0.4 s   a front-on masked bandit draws itself in neon lines over the board,
    0.3 - 1.3 s the view zooms in on its face, its eye holes filling with light,
    1.3 - 1.6 s it smears sideways as it turns,
    1.5 - 2.8 s side-on, it sprints off the board with speed lines behind, shrinking as it goes.
    It runs away from the robber's hex, towards the far side of the board."""
    if not 0 <= u <= 2.8:
      return
    centre, radius = np.float32(self.centre), self.board_radius
    if u < 1.6:
      zoom = ease_in_out(phase(u, 0.3, 1.3))
      head = radius * (0.2 + 0.65 * zoom)  # head radius
      origin = centre + np.float32([0, -0.7 * radius * 0.2 * (1 - zoom)])
      turn = phase(u, 1.3, 1.6)
      neon(canvas, BANDIT_FRONT, origin, head, 1, strength=1 - turn, draw=phase(u, 0, 0.4),
           height=(-1.0, 2.8), eyes=BANDIT_FRONT_EYES, eye_light=phase(u, 0.7, 1.0),
           smear=turn * radius * 0.6)
    if u > 1.45:
      away = -1 if self.robber_point[0] > centre[0] else 1
      run = phase(u, 1.5, 2.8)
      head = radius * 0.14 * (1 - 0.3 * run)
      origin = centre + np.float32([away * radius * (-0.25 + 1.6 * run ** 1.5),
                                    -radius * 0.15 + abs(math.sin(u * 18)) * head * -0.15])
      neon(canvas, bandit_side(u * 18), origin, head, away, strength=phase(u, 1.45, 1.6),
           height=(-1.0, 4.3), eyes=BANDIT_SIDE_EYES, eye_light=1)


def ellipse(cx, cy, rx, ry, start=0, end=360, n=36):
  angles = np.radians(np.linspace(start, end, n))
  return np.float32(np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1))


def path(*points):
  return np.float32(points)


# The bandit, as line paths in head radii: x forward (to the right when facing right), y down,
# the head's centre at (0, 0). Closed paths are listed with True.
BANDIT_FRONT_EYES = [ellipse(-0.42, 0.02, 0.22, 0.13), ellipse(0.42, 0.02, 0.22, 0.13)]
BANDIT_FRONT = [
  (ellipse(0, 0, 1.0, 0.97), True),                               # head
  (ellipse(0, -0.62, 0.9, 0.16, 15, 165, 20), False),             # cap brim
  (path((-1.0, -0.2), (-0.5, -0.24), (0.5, -0.24), (1.0, -0.2), (1.0, 0.2), (0.75, 0.3),
        (0.42, 0.24), (0.12, 0.3), (0, 0.18), (-0.12, 0.3), (-0.42, 0.24), (-0.75, 0.3),
        (-1.0, 0.2)), True),                                      # mask
  *[(eye, True) for eye in BANDIT_FRONT_EYES],
  (ellipse(1.02, 0.0, 0.08, 0.08), True),                         # mask knot and its tails
  (path((1.05, -0.04), (1.3, -0.25), (1.55, -0.12)), False),
  (path((1.05, 0.05), (1.35, 0.16), (1.5, 0.38)), False),
  (path((-0.72, -0.36), (-0.2, -0.27)), False),                   # scowling brows
  (path((0.2, -0.27), (0.72, -0.36)), False),
  (path((0, 0.36), (0.07, 0.46), (0, 0.52)), False),              # nose
  (path((-0.32, 0.66), (0, 0.72), (0.34, 0.6)), False),           # smirk
  (path((-0.3, 0.95), (-0.32, 1.15), (-1.2, 1.35), (-1.6, 1.8), (-1.75, 2.8)), False),  # body
  (path((0.3, 0.95), (0.32, 1.15), (1.2, 1.35), (1.6, 1.8), (1.75, 2.8)), False),
  (path((-0.32, 1.15), (0, 1.6), (0.32, 1.15)), False),           # collar
  (path((-1.63, 2.0), (1.63, 2.0)), False),                       # striped jumper
  (path((-1.7, 2.45), (1.7, 2.45)), False),
  (ellipse(-1.75, 0.55, 0.75, 0.7), True),                        # sack over the shoulder
  (path((-1.3, -0.05), (-1.12, -0.28)), False),
  (path((-1.3, -0.05), (-1.48, -0.3)), False),
  (ellipse(-1.15, 0.95, 0.16, 0.16), True),                       # hand holding it
]
BANDIT_SIDE_EYES = [path((0.36, -0.08), (0.84, -0.08), (0.74, 0.22), (0.46, 0.22))]


def outline(points, width):
  """A closed outline round a polyline, `width` wide: how the video draws arms and legs."""
  points = np.float32(points)
  left, right = [], []
  for k, point in enumerate(points):
    ahead = points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)]
    normal = np.float32([-ahead[1], ahead[0]]) / max(np.linalg.norm(ahead), 1e-6)
    left.append(point + normal * width / 2)
    right.append(point - normal * width / 2)
  return np.float32(left + right[::-1])


def bandit_side(stride):
  """The bandit side-on and running, facing right, as in the video's close-ups at 20.3 - 20.7 s:
  a big domed head, the mask band streaming far behind it into speed lines, one angular eye
  hole, a striped jumper leaning forward, and outlined arms and legs in a wide stride. `stride`
  is how far (radians) the arms and legs are into their cycle."""
  swing = math.sin(stride)
  flutter = 0.05 * math.sin(stride * 1.3)
  hip, shoulder = np.float32([-0.4, 2.15]), np.float32([0.1, 1.1])
  def edge(y, top, bottom):  # x along a torso edge from top (x, y) to bottom (x, y)
    return top[0] + (bottom[0] - top[0]) * (y - top[1]) / (bottom[1] - top[1])
  back_top, back_bottom, front_top, front_bottom = (-0.6, 0.85), (-1.0, 2.2), (0.45, 0.9), (0.2, 2.25)
  paths = [
    (ellipse(0, 0, 1.05, 0.95), True),                                  # domed head
    (path((1.02, 0.32), (1.14, 0.42), (1.0, 0.52)), False),             # nose
    (path((0.68, 0.7), (0.88, 0.64)), False),                           # mouth
    # The mask band across the eyes, streaming far behind as two lines, with its knot on them.
    (path((1.04, -0.1), (-1.0, -0.1), (-2.2, -0.14 + flutter), (-3.6, -0.16)), False),
    (path((1.02, 0.22), (-1.0, 0.22), (-2.2, 0.27 - flutter), (-3.5, 0.3)), False),
    (ellipse(-1.9, -0.13, 0.38, 0.07), True),
    *[(eye, True) for eye in BANDIT_SIDE_EYES],
    (path((0.6, -0.04), (0.68, 0.17)), False),                          # pupil
    # Speed lines: rungs between the streaming band, a lower line and a frame closing them off.
    *[(path((x + 0.12, -0.15), (x, 0.28)), False) for x in (-3.35, -3.1, -2.85)],
    (path((-3.6, -0.16), (-3.75, 0.95), (-1.5, 0.95)), False),
    (path((-3.75, 0.95), (-3.85, 1.15), (-3.45, 1.15)), False),
    (path((-3.2, 1.45), (-1.7, 1.45)), False),
    # The jumper, leaning forward, with its stripes.
    (path(back_top, front_top, front_bottom, back_bottom), True),
    *[(path((edge(y, back_top, back_bottom), y), (edge(y, front_top, front_bottom), y)), False)
      for y in (1.25, 1.6, 1.95)],
  ]
  # Legs in a wide stride, the knee bending most as the leg swings back.
  for sign in (-1, 1):
    angle = 1.0 * swing * sign
    knee = hip + 1.0 * np.float32([math.sin(angle), math.cos(angle)])
    bend = 0.3 + 0.8 * max(0.0, -math.sin(stride) * sign)
    foot = knee + 1.0 * np.float32([math.sin(angle - bend), math.cos(angle - bend)])
    paths.append((outline([hip, knee, foot], 0.28), True))
    paths.append((outline([foot, foot + np.float32([0.42, 0.02])], 0.24), True))  # shoe
  # Arms swinging against the legs, outlined, the front one ending in a fist.
  for sign, start in ((1, shoulder), (-1, np.float32([-0.45, 1.05]))):
    angle = -0.9 * swing * sign
    elbow = start + 0.75 * np.float32([math.sin(angle), math.cos(angle)])
    hand = elbow + 0.6 * np.float32([math.sin(angle + 1.6), math.cos(angle + 1.6)])
    paths.append((outline([start, elbow, hand], 0.22), True))
    if sign == 1:
      paths.append((ellipse(hand[0], hand[1], 0.16, 0.16), True))
  return paths


def neon(canvas, paths, origin, size, facing, strength, height, draw=1.0, eyes=(), eye_light=0.0,
         smear=0.0):
  """Draws line paths as glowing neon on the canvas, coloured by NEON_LUT from the top of the
  figure to its feet. `size` pixels to a unit of the paths, placed at `origin` and facing right
  (1) or left (-1); `height` is the figure's (top, bottom) in path units, for the colours.
  `draw` (0 - 1) draws only that much of each path, as if being drawn; `eye_light` fills the
  eye paths with light; `smear` drags faded copies of the lines this many pixels sideways."""
  if strength <= 0 or size < 1:
    return
  def place(points):
    return np.int32(np.round(origin + size * points * np.float32([facing, 1])))
  thickness = int(min(max(size * 0.06, 3), 16))
  lines = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  for points, closed in paths:
    count = len(points) if draw >= 1 else max(int(round(draw * len(points))), 0)
    if count >= 2:
      cv2.polylines(lines, [place(points[:count])], closed and draw >= 1, 255, thickness, cv2.LINE_AA)
  if smear > 0:
    smeared = lines.copy()
    for k in range(1, 6):
      shifted = np.roll(lines, int(facing * smear * k / 5), axis=1)
      cv2.max(smeared, cv2.convertScaleAbs(shifted, alpha=1 - k / 6), dst=smeared)
    lines = smeared
  top, bottom = origin[1] + size * height[0], origin[1] + size * height[1]
  rows = np.clip((np.arange(CANVAS_SIZE) - top) / max(bottom - top, 1) * 255, 0, 255).astype(np.uint8)
  colours = np.ascontiguousarray(np.broadcast_to(NEON_LUT[rows][:, None, :], canvas.shape))
  halo = cv2.GaussianBlur(cv2.resize(lines, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
                          (0, 0), max(thickness / 2, 1))
  light = cv2.max(lines, cv2.convertScaleAbs(cv2.resize(halo, lines.shape[::-1]), alpha=1.6))
  layer = cv2.multiply(colours, cv2.merge([light] * 3), scale=strength / 255)
  if eye_light > 0 and eyes:
    filled = np.zeros_like(lines)
    cv2.fillPoly(filled, [place(eye) for eye in eyes], 255, cv2.LINE_AA)
    paint(layer, filled, EYE_LIGHT, eye_light * strength * 0.8)
  cv2.max(canvas, layer, dst=canvas)
