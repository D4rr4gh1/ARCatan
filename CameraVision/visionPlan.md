# AR Catan: Vision and Detection Design

## Intent and why

Build an augmented-reality layer for a physical game of Catan. A fixed overhead
camera watches the table, a fixed overhead projector lights the board and draws
effects onto it. The system reads the game (dice, board, pieces) from the camera
and responds with projected effects and information.

The model is a video the author is basing the project on
(`~/Pictures/Video by mateoandreassi [DelxpUXoULp].mp4`, "Catan en realidad
aumentada"). In it the room is dark, the projector is the main light on the
board, and after each dice roll:

1. A number glyph swirls on the dark board.
2. The whole board goes dark except the hexes carrying the rolled number.
3. The board returns to its normal projected look after a few seconds.

Player names and points are projected on the table in front of each seat
("Gabete, 2 pts").

This document covers vision and detection, plus the parts of projection and
game logic that vision feeds.

## Goals

Version 1 supports the **base game and the 5-6 player expansion**.

Must-haves:

- **Dice roll effect.** When a roll is confirmed, play a short projected effect
  that shows the rolled number.
- **Hex lighting.** After the effect, light the hexes whose number token matches
  the roll and darken the rest, then return to the normal state.
- **Player score labels.** Show each player's public score near their seat.

Public score for version 1 (computed from the board only):

- 1 point per settlement, 2 per city, 2 for longest road.
- Hidden points (VP cards) are never shown. The label shows only what other
  players could work out themselves.
- Largest army is a later addition.

Supporting requirements:

- Setup flow: detect the initial hex resources and number tokens, then confirm
  and correct them in a webapp. The same webapp sets each player's seat, name
  and piece colour.
- A manual override in the webapp for anything detection gets wrong, including
  the robber's position in version 1.

## Non-goals and anti-goals

Not in version 1:

- Seafarers and its 5-6 player expansion. They are a later stretch goal, with
  the scenario chosen from a list in the webapp (not detected from whatever is
  built on the table). The design must not block them (see "Board model").
- Largest army and development card tracking. Hidden information (dev cards,
  resource cards, VP cards) cannot be seen and is out of scope.
- Automatic robber detection (manual tap in the webapp for now).
- Pieces glowing next to lit hexes, and the robber, knight and build effects
  from the original plan. They are nice-to-haves for later.

Anti-goals (failures even if the code technically works):

- A label or effect that is wrong because of a transient error: a hand covering
  the board, a tray passing over it, a projected effect misread as a piece.
  Holding the last known state is always better than flickering.
- Showing information players could not legitimately know.
- Visible flashing or blanking of the projector for detection purposes. The
  design avoids this (see "Detection under projection").

## Physical setup and constraints

- One camera and one projector, both fixed overhead, covering the whole table
  (board, dice tray, player seats). The author owns the hardware and chooses
  models. An iPhone camera is already used in the existing code. The builder
  should state camera and projector requirements (resolution, latency) rather
  than assume devices.
- **Hardware for now:** the author's phone camera and laptop. Camera, projector
  and computer may be changed or optimised later, once the project works
  reasonably well. Keep the layers loosely coupled, models small and exportable,
  and avoid laptop-specific assumptions so a later move to a mini PC or edge
  board stays possible.
- The dice tray is **moving**. It is passed from player to player during play.
  The board is fixed once placed.
- The 5-6 player board is larger than the base board and has up to six seats.
  The camera must resolve the dice well enough to read them wherever the tray
  is. Dice may be only tens of pixels across in a full-table view, so check
  this early.
- Dark-room operation is the reference look. The projector is the main light
  source.
- Existing code to build on: `CameraVision/CameraVision.py` (main loop: camera,
  models, windows and keys), `CameraVision/DiceRolling.py` (HSV tray-floor
  tracker plus YOLO dice reader), `CameraVision/BoardDetection.py` (board
  finding, rectification, lattice fit, number reading) and `requirements.txt`
  (opencv-python, ultralytics).

## Architecture

Four layers. Detection emits events only. It never contains game rules.

1. **Calibration** (once per session, re-verify if the camera or board is
   bumped): align camera to projector with a homography, and rectify the board
   to a fixed top-down view. In the rectified view every hex, vertex and edge is
   a known pixel location.
2. **Detection** (continuous): tray tracking, dice reading, piece classification
   on the board, hand and motion detection. Output is events such as
   `dice(4, 3)` or `piece_placed(vertex 17, red, settlement)`.
3. **Game state and rules**: turns detection events into board state, public
   scores and which hexes produce on a roll. Owns longest road.
4. **Projection**: draws the normal state, roll effects, hex lighting and score
   labels from game state. Tells detection when an effect is active.

### Board model

Build the board as a hex grid from a **layout definition** (a list of hex
positions), not hard-coded numbers. Derive vertices, edges and the hexes
adjacent to each vertex from it. Base game and 5-6 player are two layout
entries. Seafarers later adds entries, plus ships on water edges, a pirate, gold
and fog hexes, but needs no new core model.

Built as `Layout` in `BoardDetection.py`: `BASE` (rows 3-4-5-4-3) and
`FIVE_SIX` (rows 3-4-5-6-5-4-3, 30 hexes). Each holds its tile and token
counts, and the frame outline is derived from the rows plus a frame width
measured on the base board. When the board is locked its layout and turn are
told from the tiles: the board is flattened as each layout and turn, and the
one whose grid lies best on the tile borders wins. The frame's shape alone was
too close to call on the real rig and flattened a 5-6 board as a base board.
`lock_board(layout=...)` limits it to one layout when the webapp chooses
it (auto, base or 5-6). Once the tray is locked (`c`) it is left out when finding the board, as it
merged with the board when the two touched (if nothing is found, the whole
frame is tried, in case the "tray" was the board). On real 5-6 photos the
frame width held and the tile and token counts matched.

- The lock still depends on seeing all six frame corners. Clutter lying on the
  frame (a bag over a corner) skews the flattening and the grid drifts off the
  tiles. Automatic corrections from the tile borders (ECC, affine and
  homography, judged by fit score) were tried and weren't reliable for errors
  that large. The plan's fallback, clicking the corners, is the robust option.
- `fit_lattice()` searches shifts of the grid (up to 0.6 of a hex) before its
  fine alignment: the tiles sit loosely in the frame, up to half a hex from
  where the frame puts them on the 5-6 board, and the fine alignment only finds
  its way from about a quarter of a hex away. A final pass against a sharp grid
  tightens it by a few pixels; it may only shift and turn the grid, as scale
  or perspective let it shrink the grid off the coastline.

### Tray tracking and dice (extends existing code)

- Track the tray every frame (the existing blue-floor HSV tracker is the
  starting point).
- Read dice only when the tray is stationary. A confirmed roll needs the tray
  still and two dice stable over several frames.
- Re-arm for the next roll when the dice leave. Done: `DiceTracker` reports a
  roll once, then waits until it has been gone for `REARM_FRAMES` frames before
  confirming another, so two identical rolls in a row count as two rolls.
- Optional signal: tray position near a seat hints at who is rolling.

### Piece detection on the board

- Treat detection as classification of known slots, not free object detection:
  each vertex (empty, settlement, city, by colour) and each edge (empty or road,
  by colour).
- Player colours come from the webapp setup. Six colours are possible with 5-6
  players (red, blue, orange, white, green and purple), and green pieces are
  easy to confuse with green hexes, so classification should use shape cues as
  well as colour.
- A slot is **unknown** (keep last state) when a hand, a hand shadow, the tray,
  or a projected effect covers it.
- A change is accepted only after it holds over stable frames.

### Detection under projection

- Normal state: the projector shows a stable, re-coloured copy of the board art.
  Tune detection thresholds under exactly this projection.
- During effects the board is dark or tinted, so **freeze** board updates (hold
  last state) for the duration of an effect. Effects are short (about 1 to 3
  seconds) and triggered by the system, so the system always knows when to
  freeze. No blanking of the projector is needed.
- Effects must not stay on the vertex, edge or robber slots longer than needed.
  Long-lived highlights go on hex borders.
- Hands cast hard shadows because the projector is the main light. Treat shadow
  as part of "hand present".
- Built (Motion.py): the pieces are only read once the board has been still
  for 0.6 s (under 0.5% of it changing between frames) and looks as it did at
  the last reading (under 3% changed: a hand resting on it covers more, a
  turn's pieces less). A board that stays still but different for 5 s is read
  anyway, so a nudged camera or new room light can't stop readings for good.
  Shadows count, as any change does. The camera window says when the board is
  moving or covered. Pausing whole readings is simpler than marking the slots
  under the hand unknown, and pieces are placed one at a time anyway.
- The dice: once a roll is read, the dice model isn't run again until 2% of
  the tray has changed (a die is about 5%), which also saves about 23 ms a
  frame. The same values read again with both dice within half a die of
  where they were aren't a new roll, so a hand over the dice isn't one.

### Projection (started)

Built in `Projection.py`, with OpenCV like the rest (no game engine yet):

- The projector is an OpenCV window, full screen on the projector's display
  (`PROJECTOR_ORIGIN`, `PROJECTOR_SIZE`) or a preview window when there is no
  projector.
- Calibration (`k`) projects a grid of ArUco markers and then its inverse, and
  finds the markers in the difference of the two camera views. Room light and
  the table's own colours cancel in the difference, so it works with the lights
  on (detecting markers in a single frame found 1 of 40 in a lit room). With a
  board in view only markers on the table around it are used, as the image can
  spill onto chairs and floor. It fits a camera-to-projector homography, saved
  to `calibration.json` (not tracked); what it saw is saved to
  `captures/calibration_view.jpg`.
- With the board's homography this places anything from the top-down board on
  the real table. Everything is drawn on the top-down board and warped, so a
  projector on a tripod off to the side works too (turn off its own keystone
  correction). Tested against simulated projectors overhead and from the side:
  within about 1 projector pixel over the board.
- An angled projector still has physical limits: light aimed at raised things
  (pieces) lands offset, shadows are longer, and the far side is dimmer and
  softer.
- Normal state is even white light over the whole image until the board is
  locked (the camera needs it to find the board), then over the board only.
  A numbered hex the robber is on is lit red instead of white, over the
  middle 55% of the hex so the red stays off the pieces at its corners and
  edges (it would throw their colour reading; at 80% it still reached them).
  The robber's hex only moves once the robber is seen on a new hex in three
  readings, and a reading that misses it keeps it where it was: its own red
  light changes how it looks, and when every missed reading put the light
  back to white, the light flashed on and off. The robber on the desert
  changes nothing, except after a 7: then the robber's hex is lit red
  wherever it is, the desert included, from the end of the 7's effect until
  the robber is seen or placed on another hex (a hand hiding it keeps the
  light).
- A roll plays an effect drawn frame by frame on the top-down board, in one of
  three styles from two sets (`e` cycles; `r` plays a test roll; space skips;
  `PreviewEffects.py` plays them over a saved frame without the rig):
  - video (`VideoEffects.py`): as close an imitation of the
    reference video as light alone allows (rolls at 6.5 s and 11.2 s, robber
    at 18.4 s). A roll (3.7 s): random hexes sparkle pale and die out; a
    hexagonal ring of fire (yellow inside to purple at the rim) is pushed to
    the board's edge by a dark hexagon opening from the centre while the
    number swirls in; the number alone, fat, slanted and pale lime;
    dark, then the producing hexes fade in pale mint (not a hex the robber is
    on); dark, then normal. A 7 (6.2 s) plays the sparkle, fire and number,
    then the robber: a masked bandit in rainbow neon lines appears over the
    board, the view zooms in on its face until its eye holes light the hexes
    beneath, it turns side-on in a smear and sprints off (redrawn from the
    close-ups at 20.3 to 20.7 s: mask band streaming back into speed lines,
    striped jumper, outlined limbs),
    and the robber's hex is left lit pale. The bandit is drawn from line
    paths (`BANDIT_FRONT`, `bandit_side`), so it is a likeness, not a copy.
  - flashy and subtle (`Effects.py`, the original set; flashy is the
    default): flashy (4.6 s) swirls
    the number in, flies copies to its hexes, fills them from the token
    outward in their resource's tint, and streams light to the pieces on
    them; subtle (2.8 s) fades the number and tinted hexes, with a dot of
    light to each piece. A hex the robber blocks lights red. Their 7: flashy
    (5.6 s) flares the board red, slams down a beating red 7 over a
    smouldering board, then the robber, a masked ninja drawn from line
    shapes after the owner's cartoon reference (big egg-shaped head, a
    headband wrapped round it with a forked and a wavy tail, scowling brows
    over big round eyes, a mask over the chest, gi and knotted belt, fists
    up), appears close up over the whole board in a puff of smoke, glares
    about, spins round and runs back into the board to its hex, shrinking
    into the distance, and vanishes there in a puff, leaving the hex pulsing
    red; subtle pulses the hex.
  Neither pieces nor dice are read while an effect plays. Streams to pieces
  use the latest pieces reading, so are only as good as the piece colours
  under the projector. Drawing takes 3 to 12 ms a frame.
- The game's opening (`StartEffect.py`, issue #29):
  the sunrise from Catan's box art (`assets/catan_sunrise.png`) brought to
  life over 10 s. It replaced a first version that imitated the reference
  video's opening. The picture is pulled apart once into layers: the sky (a
  gradient by row) and the sun (centre, radius and colour fitted on the
  picture) are drawn again so the sun can move; the clouds are kept as shading
  from where the picture's two cloud streaks are; the land is everything below
  a horizon line (found from the colours outside the sun, traced by hand where
  the hazy hills cross it). The normal light fades into a starry indigo night
  (0 to 1 s); a glow spreads along the horizon and the sun rises behind the
  hills, orange turning yellow, as the sky warms to the picture's and the land
  lights up (1 to 5.6 s); then the picture holds with clouds drifting, wheat
  swaying, birds crossing and the sun's glow and rays pulsing (to 8.6 s); and
  it fades into the normal light (to 10 s). The picture covers the board's
  hexagon, upright in the top-down view, and is cut to it like every effect,
  so its corners are lost. It is a RollEffect (a roll of 0, lighting no
  hexes), so the main loop and the projector play it like a roll's. Starting
  the game (Start game in the web app, or `g`) plays it, `g` plays it in
  `PreviewEffects.py`, space skips it, and pieces and dice aren't read while it
  plays. Drawing takes about 11 ms a frame (the sky is worked out at half size).
- Align light (`a`): with the board locked and lit, the camera finds where the
  light actually lands and the calibration is corrected to put it on the
  board's frame. The marker calibration was up to about 20 camera px off at the
  board; one alignment brought simulated errors like that to 2 to 10 px. The
  lit area has no margin past the frame, so aligned light doesn't spill.
- Correcting the light by hand, for when `k` or `a` fail or are slightly off,
  as the rig is never set up quite the same twice: the web app's Projection
  panel draws the board's frame and where its light lands, and four of the
  light's corners (the frame corners at 60, 120, 240 and 300 degrees, the
  widest quad of the six) are dragged the way the light needs to move on the
  table, or selected and nudged with the arrow keys or buttons (5 board px a
  step, 1 in Fine mode, which also slows dragging to a fifth). Four corners
  fix a homography exactly, so each stays where it is dropped; six would
  over-fit and pull on each other. Each move is sent as it is made and the
  projector redraws at once, so the light follows the drag. The correction is
  a homography in projector pixels applied after the calibration, so it
  corrects the projector's mapping rather than the board and holds when the
  board is locked again; it moves everything drawn, labels included, so they
  keep their place by the board. It is saved in `calibration.json` with the
  calibration (`manual_correction`). Reset drops it; `k` drops it, as a fresh
  calibration replaces what it made up for; `a` measures with it on, so the
  aligned calibration takes it in and it is dropped. With no calibration at
  all, the first move starts from a guess that the projector covers the
  camera's view the same way round, which `k` later replaces. It needs a
  locked board, and works in setup and mid-game. Tested against simulated
  projectors: from an off calibration, two or three corrective drags put the
  light within a board pixel of the frame; from the guess it takes more when
  the projector is turned against the camera (a 25 degree turn took about
  six), and dragging feels wrong-way-round if it is turned much further.
- Player labels: each player's name and public score ("Gabete / 5 VP", as in
  the video) is lit on the table just off the board, in front of their seat's
  side of the frame and read the right way up from it, with a bar of their
  colour. Seats are the frame's six sides. On the board's sea strip they would
  cover the ports, which sit at different places depending on how the frame is
  put together. They stay lit through roll effects (effects only light the
  board), and are switched off while aligning the light (`a`), which would
  otherwise take them for light that missed the board. The points are as big
  as the name. A label where the projector's pixels are spread thinner (the
  far side of the board from the projector) is drawn bigger, up to 1.6 times,
  so it gets as many projector pixels as one by the board's centre; the
  softness from the lens's focus there can't be helped in software.
- Rolled numbers are drawn in the video style's fat slanted figures (they
  read well on the board), ringed with a dark rim, so they stand apart from
  the light and the board's colours under them. Flashy's number now swirls
  in over 0.6 s and holds still until 1.8 s: it used to spin for 0.8 s and
  leave after 1.2 s, too soon to read. Its glow (and the 7's red glow) goes
  once it stops moving, as on the board a halo blurred it into a white blob,
  and it is a quarter of the board's height rather than a third, near the
  video style's 0.22, so it takes in less of the busy board art. The red 7
  has a pale red core inside its red glow, as deep red on a board flared red
  can't be read.
- In use on the real rig, with the projector off to the side of the table.
  Still to do: a re-coloured board look, and checking latency against the
  one-second goal.

### Setup flow

1. Calibrate and verify camera and projector alignment.
2. Under normal projection, detect hex resources and number tokens from the
   rectified board. Hex tiles do not move in the base game, so this is read
   once.
3. Send the result to the webapp. The user verifies and corrects resources and
   numbers, sets seats, names and colours, and confirms.
4. Only after confirmation does the game start.

Built in the webapp's Setup section: choose the layout (auto, base or 5-6),
Lock board, check and correct the tiles and players, then Start game. The `b`
and `g` keys do the same on the laptop. Locking, unlocking and starting all go
through the main loop's commands, whichever asked, and a game starts only in
`start_game()`, which plays the game's opening (`StartEffect.py`).

Until the game starts:

- Dice rolls and the webapp's roll buttons play nothing. Rolls in setup decide
  who goes first and aren't part of the game. The `r` test roll still plays,
  for checking the projector.
- Pieces are read, so the board window and the robber stay up to date, but
  none count towards a score. Pieces on the board before the start aren't the
  game's yet.
- Player labels are projected, so seats can be checked against the table.
- Corrections in the webapp work as in play.

Unlocking and locking the board again, after it is bumped, keeps the game in
play: the scores and counted pieces are kept, and there is no second start.
Only a fresh run starts in setup. Counted pieces are dropped if the board is
locked again as another layout, as slot numbers differ. Mid-game the webapp
asks before unlocking, as locking again reads the tiles afresh and loses any
tile corrections.

### Game state and rules (version 1)

Built in `Game.py`: players (name, piece colour, seat) and the layout choice are
set in the web app and saved to `game.json` (gitignored) with the longest road
holder. Pieces count only once the game has started (see "Setup flow"). Pieces count
once read the same way three readings in a row (1.5 s) and stop counting once
missing for three; a piece read with no clear colour changes nothing. Scores
are rebuilt from the counted pieces after each reading.

- Hex lighting: on a confirmed roll, light every hex whose number token matches
  the roll. Do not light a hex the robber is on (robber position from the
  webapp for now).
- Settlements and cities per player: 1 and 2 points.
- **Longest road** (hardest piece):
  - A road chain of at least 5 roads, measured as the longest path in the road
    graph.
  - A chain is broken where another player's settlement or city sits on a
    junction.
  - A tie never takes the title from the current holder, so the state must
    remember the holder. It cannot be recomputed from scratch each frame.
  - Roads not yet confirmed over stable frames do not count. If a road is
    uncertain, the label holds its last value.
  - Switched off for now (`LONGEST_ROAD_ENABLED` in Game.py) until the pieces
    model and the colour reading can be trusted with roads: nobody holds it
    and it scores nothing, but road lengths are still shown in the web app.
- **Corrections** hold until changed by hand (another correction, or "Use the
  camera's reading"). The camera never undoes one: a colour misread for a few
  readings looked just like the board changing, and undid corrections.
  - One missed road can change the title, so the webapp override is the safety
    net while road detection is tuned.

### Performance

Measured on the saved 1920x1080 frames with the real models on the laptop's
GPU (mps), without the camera or windows. Drawing a window can't be timed
without a screen, so it is estimated from the code's own figures: about 10 ms
for the 1280-wide camera window, 5 ms for a 700-wide board window, and 15 ms
for the projector when its image changes.

| Stage | Time |
|---|---|
| Dice (`DiceTracker.update`): tray mask 3.5 ms, model 23 ms | 29.5 ms |
| Pieces (`read_pieces`), every 0.5 s | 66 ms |
| Board window redraw, with each pieces reading | 7 ms |
| Roll window, every frame for 4 s after a roll | 7 ms |
| Game update and web app snapshot, every 0.5 s | under 1 ms |
| Projector, normal look (kept) or white light (kept) | under 0.1 ms |
| Projector during an effect: video, subtle, flashy (mean) | 2 to 8 ms |
| Projector during an effect: slowest frame | 10 to 22 ms |

- Nothing backs up: `LatestFrame` keeps only the newest frame, so a slow
  frame skips camera frames rather than queueing them, and each frame is
  read once.
- Frame rate: about 41 ms a frame (24 fps) with or without a locked board,
  and about 120 ms on the frame a pieces reading lands on (dice 30 ms, pieces
  66 ms, board window 12 ms, camera window 11 ms). During an effect, with the
  roll window up and dice and pieces not read, 41 to 48 ms (21 to 24 fps).
- Roll to effect: once the dice settle, a roll needs `STABLE_FRAMES` (10)
  identical readings, about 410 ms at 41 ms a frame, or 490 ms if a pieces
  reading lands among them, then about 20 ms to draw the effect's first
  frame. That leaves about half a second of the one-second goal for the
  camera's and projector's own delay, which hasn't been measured.
- Made faster without changing what is shown: the roll window (14 to 7 ms a
  frame), the white light before the board is locked (3 ms a frame to none),
  the flashy effect's glow (its slammed 7 took up to 49 ms a frame, now
  10 ms; the halo differs by at most 4 of 255 levels), and the dice boxes
  (0.7 ms a frame).
- The pieces model can't simply move to a thread: two threads using the GPU
  at once crash PyTorch's mps backend. On the CPU in a thread it takes about
  380 ms a reading but slows the dice by only about 2 ms.

## Milestones

1. Calibration, tray tracking and dice, extending the existing code, including
   the re-arm fix. Verify dice readability across the table.
2. Setup: hex resources and numbers read from the board, plus the webapp for
   confirming layout and setting seats, names and colours.
3. **Milestone 1 demo:** roll the dice and the matching hexes light up with the
   roll effect. No piece detection needed.
4. Settlement and city detection, then score labels.
5. Road detection and longest road.
6. Later: robber detection, largest army, extra effects, Seafarers.

## Setup detection pipeline and model strategy

### Setup detection pipeline (run once, so it can be slow and careful)

1. **Find the board:** segment the blue ocean frame and take its outer outline
   (same HSV and largest-blob approach as the tray tracker). Compute a
   homography to a canonical top-down view. If auto-detection fails, fall back
   to the corner clicks in the calibration step. The hexagon's six-fold symmetry
   leaves the orientation ambiguous. That is harmless: pick any orientation and
   let the webapp rotate it when seats are assigned.
2. **Fit a hex lattice, don't detect hexes:** the layout (base or 5-6 player) is
   chosen in the webapp, so the hex centres lie on a known lattice and only its
   scale and offset are unknown. Detect the round number tokens (circle
   detection) and fit the lattice to their centres. The desert has no token and
   is filled in by the lattice.
3. **Classify the resource per hex:** crop each hex, masking the token, pieces
   and rim. Start with colour statistics under plain projected light. Assign
   tiles to hexes by best overall fit under the known tile counts rather than
   classifying each hex independently. Base game counts: 4 forest, 4 pasture,
   4 fields, 3 hills, 3 mountains, 1 desert. The 5-6 player counts must be
   checked against the author's own set.
4. **Read the number tokens:** use a high-resolution still or averaged frames,
   not the live stream. Use the classifier below, cross-checked by the red
   colour of 6 and 8, the pip dots under each digit, and the known token counts
   (base game: one 2, one 12, two each of 3 to 6 and 8 to 11).
5. **Verify and confirm:** check resource and token counts, flag low-confidence
   hexes, and send everything to the webapp for correction.

### Trained models (in `CameraVision/models/`)

All four are trained. The datasets and training scripts are not kept in the repo.

| Model | Type | Classes | Input | Wired in |
|---|---|---|---|---|
| `diceDetection.pt` | YOLO detect | dice faces 1-6 | tray crop, 640px | yes, `DiceTracker` |
| `tileNumbers.pt` | YOLO classify | tokens 2-12 (no 7) | token crop (`TOKEN_CROP`), 128px | yes, `read_numbers()` |
| `resourceClassifier.pt` | YOLO classify | brick, desert, forest, ore, sheep, wheat | hex crop (`HEX_CROP`), 128px | yes, `read_resources()` |
| `gamePieces.pt` | YOLO OBB | city, settlement, road, robber | whole rectified board, 1024px | yes, `Board.read_pieces()` |

Number tokens are read only on the hexes the resource model calls desert-free.
The number model has no "no token" class, so left to itself one misread token
moved a desert. On the 5-6 board it confuses 12 with 3 or 2; retraining it with
the 5-6 token crops is the fix.

Notes on `gamePieces.pt`:

- It was trained on rectified boards with everything outside the board hexagon
  blacked out, so `mask_outside_board()` applies the same mask before it runs.
- `Board.read_pieces()` snaps each detection to a slot: a vertex for
  settlements and cities, an edge for roads, a hex for the robber. It runs
  about twice a second, not every frame, since the model takes about 50 ms.
- The player colour of each piece is read by colour, not by the model (it has
  no colour classes): the median Lab colour of the middle of its box, matched
  to the nearest of `PLAYER_COLOURS`. All six colours (base and 5-6) are
  measured, each with a brighter and a dimmer reference, because dim light
  dulls colours towards grey. Hue counts fully and lightness only a little
  (`LIGHTNESS_WEIGHT`): purple and white differ mainly in lightness, but shadow
  changes it too. The references are measured under the projector's light.
  The old room-light references read only 68% of 509 projector-lit pieces
  correctly. Re-measured, it is about 87% on captures held out from the
  measurement. Keeping both sets made both lightings worse.
- Most of the remaining errors come from the projector lighting only the
  tops of pieces. Their sides stay dark and brownish, so a green, red or
  orange piece seen mostly from the side reads as purple. This is the next
  fix. Sampling only the brightest pixels did not help, as the lit top is
  often a thin strip.
- Pieces under a hand are detected on the skin and given a colour. They need
  the hand handling below rather than a colour fix.
- Still to build on top of it: confirming changes over stable readings, and
  treating slots under a hand or the tray as unknown.
- It also detects the robber, so automatic robber position is within reach
  earlier than the milestones below assumed.

### Original model plan

Kept for the reasoning. Where it differs from the table above, the table is
what was built.

- **Number tokens (trained, milestone 2):** a small image classifier on fixed
  crops, 11 classes, with rotation augmentation and a pretrained backbone. The
  lattice fit supplies the crops, so no detector is needed. Ultralytics'
  classification training (already a dependency) is the starting point.
- **Piece slots (trained, milestone 4):** a small classifier on rectified slot
  crops (empty, settlement, city, road, by colour). Run only on slots whose
  pixels changed. This is needed to separate settlements from cities, handle
  partial occlusion, and separate green pieces from green
  hexes.
- **Dice (trained, existing):** the current YOLO model.
- **Not trained, at least at first:** board frame, lattice fit and tray tracking
  (classical); resource tiles (colour statistics plus counts, with a classifier
  only if that falls short, trained on the author's own board since tile art
  differs between editions); hand and shadow detection (background subtraction
  against the reference board image).

### Training principles

- **Train on the finished rig.** Collect data only after the camera and
  projector are mounted, since the models depend on that lighting and angle.
  The projector is the main light source, so live data resembles training data
  and the gap that usually breaks models is small.
- **Free labels:** every correction made in the webapp is saved as a labelled
  crop. Known tokens or pieces laid out at known slots also label themselves.
  Built for the pieces (Corrections.py): a piece or robber correction saves
  the top-down board the latest reading was made on, as the model saw it, with
  YOLO OBB labels (the model's boxes, every correction in force applied) to
  captures/corrections/, plus a preview and notes. A piece the model missed
  gets a box made up from its slot, drawn yellow in the preview, to tidy up
  before it goes into the dataset. More corrections to the same reading update
  the same files. Tile corrections aren't saved yet.
- **Confidence threshold:** anything below it goes to the webapp as "please
  check this" rather than being guessed, consistent with the anti-goal about
  wrong labels.
- **Scope:** only the number-token classifier is needed for milestone 2. Piece
  classification waits for milestone 4.

## Calls made by the design writer

These were not discussed with the author. They are sensible defaults, marked so
they can be reversed.

- **Roller attribution:** no version 1 feature needs to know who rolled. Tray-to-seat
  mapping is deferred.
- **Normal projection:** version 1 projects even illumination plus dimming,
  highlights and labels over the real board. The full re-coloured board art from
  the video is a later nicety. This keeps the printed number tokens and piece
  colours readable to the camera.
- **Setup reading:** hex resources and number tokens are read under plain
  projected light. If reading fails, manual entry in the webapp is acceptable
  for version 1, with detection pre-filling what it can.
- **Room light:** a dim room is required, as in the video. Ambient light is not
  supported in version 1.
- **Latency:** aim for the roll effect to start within about one second of the
  dice settling. This favours a wired or low-latency camera path over wireless
  streaming. Measure before committing.
- **A roll of 7:** show the number glyph, light no hexes, and point at the
  robber's hex (see the roll effects under projection).
- **Roll override:** the webapp can correct or manually set a roll, so a
  confirmed misread never has to stand.
- **Webapp:** built in `WebApp.py` and `webapp/index.html` with Python's own HTTP
  server (nothing to install), on port 8000, its address printed at start. The
  main loop stays the only thing that changes the game: requests are queued as
  commands, and the loop publishes a snapshot every 0.5 s. So far it draws the
  board as read, colonist.io style (tiles, number tokens, robber, and the
  pieces that count), with the seats and players round it; shows the scores;
  sets the players; plays a roll by hand (the roll override); skips an effect;
  switches effect style; and runs the setup: the layout choice, Lock and Unlock
  board, and Start game (see "Setup flow"). Corrections ("Edit board", then click a hex, corner
  or edge): a hex's resource and number (written onto the locked board, so a
  re-lock reads afresh), the robber's hex (held until the camera sees the
  robber on another hex), and the piece on a corner or edge, or empty (held
  until the camera's confirmed reading of that slot changes, as then the board
  itself changed; "use the camera's reading" drops it). Fixes are marked with
  a yellow dot and rescore at once. Its Projection panel corrects where the
  projector's light lands by dragging the corners of the board's light (see
  Projection). A Help button opens a section with the steps of a game, what
  each part of the page does, and the laptop's keys; `?` on the laptop shows
  the same steps and keys in a Help window. Both read them from `Help.py`, so
  they stay the same. Still to do: overriding the longest road.
  Requirement: a browser page on the laptop at the table, served on the local
  network. It must be usable during play, since overrides happen then. A
  phone-friendly layout is later work.
- **Persistence:** game state (layout, seats, confirmed pieces, longest-road
  holder) is saved to disk on every confirmed change. Recalibrating mid-game
  keeps the game state. So far the players, layout choice and longest-road
  holder are saved. Whether the game has started is not: after a restart the
  board must be locked and checked again, so the game starts in setup.
- **Layout choice:** base versus 5-6 player is chosen in the webapp. Built,
  with auto (told from the tiles) as the default.
- **Calibration reference:** the author clicks the board corners at the start of
  each session. Fiducial markers are an optional improvement.
- **Platform:** detection and projection run on one laptop, with the projector as
  a second display.

## Left to the builder

- The choice of detection technique per element (YOLO, classical CV, or a
  mix), subject to the slot-classification approach above.
- The webapp's technology and the camera-to-software transport.
- How the projector software is built (engine or library) and how the roll
  effect and glyph look, using the video as reference.
- Exact thresholds, stable-frame counts and timing, to be tuned on real
  hardware.
- Camera and projector requirements, derived from dice size and latency tests.
