"""The game's opening: the sunrise from Catan's box art (assets/catan_sunrise.png), brought to
life on the board.

The picture is pulled apart into layers once, at start-up: the sky and the sun are drawn again
from colours measured on the picture, so the sun can move; the clouds and the land are cut out
of it. Each frame puts them back together, lit for the time of day, and the result is lit onto
the board, cut to the board's hexagon like every effect.

The opening (10 s):
1. Night (0 - 1 s): the normal light fades into a starry indigo sky over the dark land.
2. Sunrise (1 - 5.6 s): a glow spreads along the horizon, then the sun rises from behind the
   hills, deep orange at first and yellow by the time it is up. The sky warms to the picture's
   crimson and orange, the stars go out, and the land lights up a little behind the sky.
3. Day (5.6 - 8.6 s): the picture as on the box, alive: the clouds drift, the wheat sways,
   birds fly across, and the sun's glow and rays pulse gently.
4. Normal light (8.6 - 10 s): it fades into the board's normal light.

start_effect(board) starts it now. It plays like a roll effect: frame(now), done(now), skip().
"""
import math
import os
import time
import cv2
import numpy as np
from BoardDetection import CANVAS_SIZE
from Effects import RollEffect, ease_in_out, ease_out, phase

PICTURE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets",
                            "catan_sunrise.png")
DURATION = 10.0  # seconds, the last 1.4 fading into the normal light
# Where things are in the picture (pixels of the 480 px square), measured on it.
SUN_CENTRE = (243.0, 303.4)  # fitted to the sun's upper edge; its bottom is behind the hills
SUN_RADIUS = 141.8
SUN_COLOUR = (138, 244, 255)  # its pale yellow face (BGR)
SUN_LOW = (30, 95, 250)       # deep orange, the colour it rises in
# The horizon: where the land meets the sky or the sun, from left to right. Outside the sun it
# was found from the colours, inside it (where the hazy hills are close to the sun's colour)
# traced by hand. Everything below it is land and stays in front of the sun.
HORIZON = [(0, 258.3), (8, 254.1), (16, 249.1), (24, 247.6), (32, 247.8), (40, 251.3), (48, 256.9),
           (56, 262.0), (64, 268.9), (72, 276.1), (80, 277.9), (88, 275.3), (96, 272.7),
           (104, 272.6), (112, 277.0), (120, 281.9), (128, 286.8), (136, 290.0), (144, 292.7),
           (152, 295.3), (160, 297.9), (168, 298.6), (176, 299.3), (184, 299.9), (192, 298.3),
           (200, 295.1), (208, 291.7), (216, 291.1), (224, 291.5), (232, 291.9), (240, 290.2),
           (248, 289.7), (256, 291.5), (264, 292.0), (272, 292.7), (280, 295.3), (288, 300.5),
           (296, 301.4), (304, 300.6), (312, 299.2), (320, 296.0), (328, 292.8), (336, 287.2),
           (344, 280.8), (352, 273.5), (360, 266.9), (368, 264.9), (376, 267.6), (384, 270.4),
           (392, 272.3), (400, 275.3), (408, 276.3), (416, 277.1), (424, 277.9), (432, 279.3),
           (440, 277.0), (448, 275.8), (456, 272.2), (464, 274.3), (472, 278.3), (479, 278.0)]
BIRD_BOX = (400, 250, 430, 275)  # x0, y0, x1, y1 of the picture's bird, left out of the clouds
WHEAT_TOP = 340  # the wheat field is the golden part of the picture below this row

NIGHT_TOP = (40, 6, 14)      # the night sky at the top of the picture (BGR, dim: it is light)
NIGHT_HORIZON = (70, 20, 45)  # and just above the horizon, a little paler and purpler
NIGHT_LAND = (0.16, 0.09, 0.08)  # how much of the land's colour shows at night (B, G, R): blue
DAWN_GLOW = (40, 110, 255)   # the glow along the horizon before the sun is up
HALO = (40, 140, 255)        # the glow round the sun
STARS = 70
BIRDS = 3
BIRD_COLOUR = (25, 30, 45)   # dark against the sky, like the picture's bird
CLOUD = (40, 105, 225)  # the clouds' orange, as where they cross the sun in the picture
CLOUD_DRIFT = 4.0  # picture pixels a second the clouds drift to the right
SWAY = 1.6         # picture pixels the wheat sways either way
SKY_SCALE = 2      # the sky is worked out at 1/SKY_SCALE of the picture's size
# Where the picture's two clouds are (x0, y0, x1, y1). Only there is what differs from the sky
# and the sun taken for cloud, so the sun's own glow and edge never are.
CLOUD_BOXES = [(195, 198, 370, 232), (92, 250, 215, 274)]


def start_effect(board, now=None):
  """The game's opening on `board`, starting at `now` (by default, now). Starting the game
  plays it, from the web app's Start game or the main loop's "g" key."""
  return StartEffect(board, time.time() if now is None else now)


class StartEffect(RollEffect):
  """The game's opening. Same use as RollEffect: frame(now), done(now), skip(). It is a roll of
  0, so it lights no hexes and needs nothing new from the main loop or the projector."""

  def __init__(self, board, start):
    super().__init__(0, board, start)
    self.style = "start"
    self.duration = DURATION
    self.layers = picture_layers()
    # The square picture covers the board's hexagon, centred on it.
    low, high = self.board_outline.min(axis=0), self.board_outline.max(axis=0)
    self.side = int(np.ceil((high - low).max()))
    self.corner = np.int32(np.round((low + high) / 2 - self.side / 2))

  def draw(self, canvas, t):
    picture = np.clip(scene(self.layers, t), 0, 255).astype(np.uint8)
    picture = cv2.resize(picture, (self.side, self.side), interpolation=cv2.INTER_LINEAR)
    paste(canvas, picture, self.corner)
    # Out of the normal light into the night over the first 0.8 s, so the start doesn't flash
    # to dark, and back into it over the last 1.4 s, more gently than a roll's quick fade.
    back = max(1 - ease_in_out(phase(t, 0, 0.8)), ease_in_out(phase(t, DURATION - 1.4, DURATION)))
    if back > 0:
      canvas[:] = cv2.addWeighted(canvas, 1 - back, self.normal, back, 0)


def scene(layers, t):
  """The picture at `t` seconds into the opening, as a float BGR image."""
  t = float(t)
  size = layers["land"].shape[0]
  fade_in = ease_out(phase(t, 0, 1.0))
  dawn = ease_in_out(phase(t, 0.6, 3.0))   # the glow along the horizon
  rise = ease_in_out(phase(t, 1.0, 5.6))   # the sun from below the hills to its place
  day = ease_in_out(phase(t, 1.2, 5.2))    # the sky's colour, night to day
  lit = ease_in_out(phase(t, 2.0, 6.0))    # the land's light, behind the sky's
  alive = phase(t, 5.0, 6.0)               # gentle motion once it is day

  # The sky is smooth, so it is worked out at SKY_SCALE of the size (in the picture's
  # coordinates) and scaled up: it took most of the time at full size.
  ys, xs = layers["sky_ys"], layers["sky_xs"]
  sky = layers["night"] + day * (layers["sky"] - layers["night"])
  sky = sky + (dawn * (1 - 0.5 * day) * layers["dawn_reach"])[..., None] * np.float32(DAWN_GLOW)

  # The sun: rising from just below the hills, deep orange low down, yellow when up.
  cx = SUN_CENTRE[0]
  cy = layers["sun_start"] + rise * (SUN_CENTRE[1] - layers["sun_start"])
  distance = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
  face = np.clip((SUN_RADIUS + 3 - distance) / 6, 0, 1)  # its edge, soft over 6 px
  colour = np.float32(SUN_LOW) + rise ** 1.5 * (np.float32(SUN_COLOUR) - SUN_LOW)
  outside = np.maximum(distance - SUN_RADIUS, 0)
  pulse = 1 + 0.06 * alive * math.sin(t * 2.4)
  halo = np.exp(-outside / (40 * pulse)) * (0.2 + 0.35 * rise) * fade_in
  if alive > 0:  # faint rays turning slowly round it, once it is day
    rays = (0.5 + 0.5 * np.cos(14 * np.arctan2(ys - cy, xs - cx) + 0.25 * t)) ** 4
    halo = halo + 0.08 * alive * rays * np.exp(-outside / 160)
  sky = sky + (halo * (1 - face))[..., None] * np.float32(HALO)
  sky = sky * (1 - face[..., None]) + face[..., None] * colour * (0.35 + 0.65 * fade_in)

  # Clouds, drifting to the right. They shade whatever is behind them, so they darken with
  # the sky at night and turn the sun orange where they cross it.
  drift = np.float32([[1, 0, CLOUD_DRIFT * t / SKY_SCALE], [0, 1, 0]])
  shade = cv2.warpAffine(layers["cloud_shade"], drift, sky.shape[1::-1])[..., None]
  sky = sky * (1 - shade) + shade * np.float32(CLOUD) * (0.15 + 0.85 * day)

  # Stars, going out as the sky warms. They are added, so a fading star never darkens the sky.
  stars = 1 - phase(t, 1.2, 3.5)
  if stars > 0:
    twinkle = stars * (0.6 + 0.4 * np.sin(t * 3 + layers["star_phase"]))
    sky = sky + (layers["stars"] @ twinkle)[..., None] * np.float32((230, 220, 210))

  sky = cv2.resize(sky.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
  # Birds, crossing from right to left in the day.
  for start, height, speed, flap in layers["birds"]:
    x = size + 20 - (t - start) * speed
    if 0 < t - start and -20 < x < size + 20:
      bird(sky, x, height + 6 * math.sin(t * 0.9 + start), math.sin(t * flap))

  # The land in front (already weighted by how much of each pixel is land), its wheat swaying,
  # lit from night to day. OpenCV's arithmetic is used at full size, being several times faster
  # there than NumPy's.
  land = layers["land"]
  if alive > 0:
    sway = SWAY * alive * layers["wheat"] * np.sin(layers["wheat_wave"] + 2.0 * t)
    land = cv2.remap(land, layers["xs"] + sway.astype(np.float32), layers["ys"],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
  light = [n + lit * (1 - n) for n in NIGHT_LAND]
  land = cv2.multiply(land, (*light, 0))
  # The hills nearest the sun catch its light as it rises.
  catch = rise * (1 - lit) * 0.3
  if catch > 0:
    land = cv2.add(land, cv2.multiply(layers["haze"], (*(colour * catch).tolist(), 0)))
  picture = cv2.add(cv2.multiply(sky, layers["sky_weight"]), land)
  return cv2.multiply(picture, (fade_in,) * 3 + (0,))


def bird(image, x, y, wings):
  """A little bird in flight at (x, y), its wings at `wings` (-1 down to 1 up)."""
  span, lift = 7, 4 * wings
  points = np.float32([(x - span, y - lift), (x - span / 2, y - lift / 2 - 1), (x, y),
                       (x + span / 2, y - lift / 2 - 1), (x + span, y - lift)])
  cv2.polylines(image, [np.int32(np.round(points * 8))], False, BIRD_COLOUR, 2, cv2.LINE_AA,
                shift=3)


def paste(canvas, picture, corner):
  """Puts `picture` on the canvas with its top left at `corner`, cutting off what falls off it."""
  x, y = corner
  x0, y0 = max(x, 0), max(y, 0)
  x1 = min(x + picture.shape[1], canvas.shape[1])
  y1 = min(y + picture.shape[0], canvas.shape[0])
  canvas[y0:y1, x0:x1] = picture[y0 - y:y1 - y, x0 - x:x1 - x]


_layers = {}


def picture_layers():
  """The picture pulled apart into what the opening animates, worked out once and kept."""
  if _layers:
    return _layers
  picture = cv2.imread(PICTURE_FILE).astype(np.float32)
  size = picture.shape[0]
  ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
  points = np.float32(HORIZON)
  horizon = np.interp(np.arange(size), points[:, 0], points[:, 1]).astype(np.float32)
  sun_distance = np.hypot(xs - SUN_CENTRE[0], ys - SUN_CENTRE[1])

  # The sky's colour by row, measured well away from the sun, and kept the same below the
  # lowest row clear of the hills.
  clear = int(horizon.min()) - 4
  rows = [np.median(picture[y][sun_distance[y] > SUN_RADIUS + 25], axis=0) for y in range(clear)]
  rows += [rows[-1]] * (size - clear)
  sky = np.repeat(np.float32(rows)[:, None, :], size, axis=1)
  # The night's, from indigo at the top to purple at the horizon.
  height = np.clip(ys / horizon[None, :], 0, 1)[..., None]
  night = np.float32(NIGHT_TOP) + height * (np.float32(NIGHT_HORIZON) - NIGHT_TOP)

  # The land: everything below the horizon, its edge softened over a pixel or two.
  land_alpha = np.clip(ys - horizon[None, :] + 1, 0, 1)
  land_alpha = cv2.GaussianBlur(land_alpha, (0, 0), 0.7)

  # The clouds: how much darker the picture is than it would be without them, inside the
  # clouds' boxes. Without them it would be the sun's face, its glow (measured ring by ring
  # round it, on rows the clouds don't cross) or the plain sky.
  ring = np.int32(np.round(sun_distance))
  clean = ~np.any([(ys >= y0) & (ys <= y1) for _, y0, _, y1 in CLOUD_BOXES], axis=0)
  clean &= land_alpha < 0.01
  glow = {}
  for r in range(int(SUN_RADIUS) - 15, int(SUN_RADIUS) + 40):
    on_ring = (ring == r) & clean
    if on_ring.any():
      glow[r] = np.median(picture[on_ring], axis=0)
  background = sky.copy()
  for r, colour in glow.items():
    background[ring == r] = colour
  background[sun_distance < SUN_RADIUS - 15] = SUN_COLOUR
  boxes = np.zeros((size, size), np.float32)
  for x0, y0, x1, y1 in CLOUD_BOXES:
    boxes[y0:y1, x0:x1] = 1
  boxes = cv2.GaussianBlur(boxes, (0, 0), 4) * (1 - land_alpha)
  darker = 1 - np.clip(picture.sum(axis=2) / np.maximum(background.sum(axis=2), 1), 0, 1)
  cloud_shade = np.clip((darker - 0.04) * 1.6, 0, 0.8) * boxes
  cloud_shade = cv2.GaussianBlur(cloud_shade, (0, 0), 1.0)

  # The wheat: the golden part of the field at the bottom right, which sways.
  hsv = cv2.cvtColor(picture.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
  wheat = ((hsv[..., 0] > 12) & (hsv[..., 0] < 30) & (hsv[..., 1] > 120) & (hsv[..., 2] > 150)
           & (ys > WHEAT_TOP) & (xs > SUN_CENTRE[0] - 40)).astype(np.float32)
  wheat = cv2.GaussianBlur(wheat, (0, 0), 3)
  # The hazy hills near the horizon, which glow first as the sun comes up behind them.
  haze = np.exp(-((ys - horizon[None, :]) / 30) ** 2 - ((xs - SUN_CENTRE[0]) / 150) ** 2)
  haze = np.repeat((haze * land_alpha)[..., None], 3, axis=2).astype(np.float32)

  # The sky's layers at SKY_SCALE of the size, in the picture's coordinates.
  small = size // SKY_SCALE
  shrink = lambda image: cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA)
  sky_ys, sky_xs = (np.mgrid[0:small, 0:small].astype(np.float32) + 0.5) * SKY_SCALE - 0.5
  dawn_reach = np.exp(-((sky_ys - np.interp(sky_xs, points[:, 0], points[:, 1])) / 70) ** 2
                      - ((sky_xs - SUN_CENTRE[0]) / 230) ** 2) * 0.8

  rng = np.random.default_rng(7)
  stars = np.zeros((small, small, STARS), np.float32)
  placed = 0
  while placed < STARS:
    x, y = rng.uniform(0, size), rng.uniform(0, size)
    if y < horizon[int(x)] - 15:
      stars[int(y / SKY_SCALE), int(x / SKY_SCALE), placed] = 1
      placed += 1
  _layers.update(
    ys=ys, xs=xs, land=picture * land_alpha[..., None], haze=haze, wheat=wheat,
    sky_weight=np.repeat(1 - land_alpha[..., None], 3, axis=2).astype(np.float32),
    wheat_wave=0.08 * ys + 0.03 * xs,
    sky_ys=sky_ys, sky_xs=sky_xs, sky=shrink(sky), night=shrink(night), dawn_reach=dawn_reach,
    cloud_shade=shrink(cloud_shade), stars=stars, star_phase=rng.uniform(0, 2 * math.pi, STARS),
    # The sun starts just below the lowest point of the hills in front of it.
    sun_start=float(horizon[int(SUN_CENTRE[0] - SUN_RADIUS):int(SUN_CENTRE[0] + SUN_RADIUS)].max()
                    + SUN_RADIUS + 6),
    # Each bird: when it sets off, its height, its speed (px/s) and how fast it flaps.
    birds=[(5.2, 120, 70, 9), (5.9, 95, 60, 11), (6.6, 150, 80, 8)][:BIRDS],
  )
  return _layers
