"""Game state and rules: the players, the pieces held as confirmed, and each player's public score.

Detection only reports what it sees; this decides what counts. A piece counts once it has been
read the same way for STABLE_READINGS readings in a row, and stops counting once it has been
missing for as many. A piece read with no clear colour changes nothing. So a hand over the
board, or a reading thrown by projected light, holds the last known state rather than making
scores flicker.

Pieces can be corrected by hand in the web app (set_piece). A correction holds until it is
changed by hand: another correction, or going back to the camera's reading (clear_correction).
The camera never undoes one, as a misread colour held for a few readings looks just like the
board changing. So a corrected settlement that is upgraded to a city stays a settlement until it
is corrected again or handed back to the camera.

Public score: 1 point per settlement, 2 per city, and 2 for the longest road (a chain of at
least LONGEST_ROAD_MIN roads, broken where another player has built on a junction). A tie
never takes the longest road from its holder, so the holder is remembered. The longest road is
switched off for now (LONGEST_ROAD_ENABLED).

Players (name, piece colour, seat) and the layout to lock the board as are set in the web app
and saved to GAME_FILE with the longest road holder, so a restart keeps the game.

A game starts in setup: the board is locked and its tiles and the players checked in the web
app, and only then is the game started (`started`). Until then the main loop reads no rolls and
counts no pieces. Whether the game has started isn't saved, as a restart needs the board locked
and checked again anyway.
"""
import json
import os

GAME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "game.json")
STABLE_READINGS = 3     # readings in a row a piece must be seen, or missed, to change what counts
LONGEST_ROAD_MIN = 5    # fewest roads in a chain for the longest road
# Off until the pieces model and the colour reading can be trusted with roads: a missed or
# miscoloured road would hand the longest road and its 2 points to the wrong player. While off,
# nobody holds it and the saved holder is left alone. Road lengths are still shown.
LONGEST_ROAD_ENABLED = False
LONGEST_ROAD_POINTS = 2
POINTS = {"settlement": 1, "city": 2}
SEATS = 6               # a seat is a side of the board's frame, 0 - 5
LAYOUT_CHOICES = ("auto", "base", "5-6")  # "auto" tells the layout from the tiles when locking


class Player:
  def __init__(self, name, colour, seat):
    self.name, self.colour, self.seat = name, colour, seat

  def to_json(self):
    return {"name": self.name, "colour": self.colour, "seat": self.seat}


def longest_road(roads, blocked):
  """The most roads in one chain, where `roads` are (vertex, vertex) pairs and a chain may end
  at, but not pass through, a `blocked` vertex (another player's settlement or city). Roads
  may not be used twice, but a chain may cross itself, as in the rules."""
  touching = {}
  for k, (a, b) in enumerate(roads):
    touching.setdefault(a, []).append(k)
    touching.setdefault(b, []).append(k)
  def walk(vertex, used):
    best = 0
    for k in touching[vertex]:
      if k not in used:
        a, b = roads[k]
        onward = b if a == vertex else a
        rest = 0 if onward in blocked else walk(onward, used | {k})
        best = max(best, 1 + rest)
    return best
  return max((walk(vertex, frozenset()) for vertex in touching), default=0)


class Game:
  def __init__(self, players=(), longest_holder=None, layout="auto"):
    self.players = list(players)
    self.longest_holder = longest_holder  # colour holding the longest road, or None
    self.layout = layout  # one of LAYOUT_CHOICES: the layout the board is locked as
    self.started = False  # False while the game is being set up, True once it has started
    self.pieces_layout = None  # the layout the pieces' slot numbers refer to (board_locked)
    # Pieces by slot: ("vertex", index) for settlements and cities, ("edge", index) for roads.
    self.confirmed = {}   # slot -> (kind, colour) that counts
    self.candidate = {}   # slot -> ((kind, colour), readings in a row it has been seen)
    self.missing = {}     # slot -> readings in a row a confirmed piece hasn't been seen
    self.corrections = {} # slot -> (kind, colour), or None for empty, set by hand
    self.scores = {}      # colour -> score details, from update()

  @classmethod
  def load(cls, path=GAME_FILE):
    if not os.path.exists(path):
      return cls()
    with open(path) as f:
      data = json.load(f)
    layout = data.get("layout", "auto")
    return cls([Player(p["name"], p["colour"], p["seat"]) for p in data.get("players", [])],
               data.get("longest_holder"), layout if layout in LAYOUT_CHOICES else "auto")

  def save(self, path=GAME_FILE):
    with open(path, "w") as f:
      json.dump({"players": [p.to_json() for p in self.players],
                 "longest_holder": self.longest_holder, "layout": self.layout}, f, indent=2)

  def set_players(self, players):
    """Replaces the players (from the web app) and saves. Players without a name are dropped,
    as is a second player with a colour already taken, since pieces are told apart by colour."""
    self.players = []
    for p in players:
      name, colour = str(p.get("name", "")).strip()[:20], p.get("colour")
      if name and colour not in {q.colour for q in self.players}:
        self.players.append(Player(name, colour, int(p.get("seat", 0)) % SEATS))
    if self.longest_holder not in {p.colour for p in self.players}:
      self.longest_holder = None
    self.save()

  def set_layout(self, layout):
    """Chooses the layout the board is next locked as (one of LAYOUT_CHOICES) and saves."""
    self.layout = layout
    self.save()

  def board_locked(self, board):
    """Called when a board is locked. Pieces are held by slot number, which means the same
    place only on the same layout, so a board locked as another layout starts them afresh.
    The same layout keeps them, so unlocking and locking again mid-game loses nothing."""
    if self.pieces_layout not in (None, board.layout.name):
      self.confirmed, self.candidate, self.missing, self.corrections = {}, {}, {}, {}
    self.pieces_layout = board.layout.name
    self.scores = self.score(board)

  def update(self, board):
    """Takes the board's latest pieces reading, updates what counts, and rescores. Returns
    whether any score changed."""
    seen = {}
    for kind, colour, slot, *_ in board.pieces:
      if slot is None or kind == "robber":
        continue
      key = ("edge" if kind == "road" else "vertex", slot)
      seen[key] = None if colour is None else (kind, colour)  # None: seen but unclear
    for key, piece in seen.items():
      self.missing.pop(key, None)
      if piece is None:
        continue
      previous, count = self.candidate.get(key, (None, 0))
      count = count + 1 if piece == previous else 1
      self.candidate[key] = (piece, count)
      if count >= STABLE_READINGS:
        self.confirmed[key] = piece
    for key in list(self.confirmed):
      if key not in seen:
        self.missing[key] = self.missing.get(key, 0) + 1
        if self.missing[key] >= STABLE_READINGS:
          del self.confirmed[key]
          self.candidate.pop(key, None)
          self.missing.pop(key)
    for key in list(self.candidate):
      if key not in seen and key not in self.confirmed:
        del self.candidate[key]
    before = self.scores
    self.scores = self.score(board)
    return self.scores != before

  def set_piece(self, where, slot, piece):
    """Corrects a slot by hand: `where` is "vertex" or "edge", `piece` a (kind, colour) or None
    for empty."""
    key = (where, slot)
    self.corrections[key] = piece

  def clear_correction(self, where, slot):
    """Goes back to the camera's reading for a slot."""
    self.corrections.pop((where, slot), None)

  def counted(self):
    """The pieces that count, by slot: the confirmed readings with the corrections applied."""
    pieces = dict(self.confirmed)
    for key, piece in self.corrections.items():
      if piece is None:
        pieces.pop(key, None)
      else:
        pieces[key] = piece
    return pieces

  def score(self, board):
    """Each player's score details from the pieces that count, updating the longest road."""
    counted = self.counted()
    buildings = {slot: piece for (where, slot), piece in counted.items() if where == "vertex"}
    lengths = {}
    for player in self.players:
      roads = [board.edges[slot] for (where, slot), (_, colour) in counted.items()
               if where == "edge" and colour == player.colour]
      blocked = {slot for slot, (_, colour) in buildings.items() if colour != player.colour}
      lengths[player.colour] = longest_road(roads, blocked)
    if LONGEST_ROAD_ENABLED:
      self.update_longest_holder(lengths)
    scores = {}
    for player in self.players:
      settlements = sum(1 for kind, colour in buildings.values()
                        if colour == player.colour and kind == "settlement")
      cities = sum(1 for kind, colour in buildings.values()
                   if colour == player.colour and kind == "city")
      longest = LONGEST_ROAD_ENABLED and self.longest_holder == player.colour
      scores[player.colour] = {
        "settlements": settlements, "cities": cities, "road": lengths[player.colour],
        "longest_road": longest,
        "points": settlements * POINTS["settlement"] + cities * POINTS["city"]
                  + (LONGEST_ROAD_POINTS if longest else 0)}
    return scores

  def update_longest_holder(self, lengths):
    """The holder keeps the longest road while nobody has a longer chain and theirs still
    qualifies. Otherwise it goes to the one longest qualifying chain, or nobody on a tie."""
    best = max(lengths.values(), default=0)
    holder = self.longest_holder
    if holder in lengths and lengths[holder] >= LONGEST_ROAD_MIN and lengths[holder] == best:
      return
    leaders = [colour for colour, length in lengths.items() if length == best]
    new = leaders[0] if best >= LONGEST_ROAD_MIN and len(leaders) == 1 else None
    if new != holder:
      self.longest_holder = new
      self.save()

  def pieces(self):
    """The pieces that count: (kind, colour, slot) each, the slot a vertex index for
    settlements and cities and an edge index for roads."""
    return [(kind, colour, slot) for (_, slot), (kind, colour) in self.counted().items()]

  def labels(self):
    """What the projector shows round the board: (name, colour, points, seat) per player."""
    return tuple((p.name, p.colour, self.scores.get(p.colour, {}).get("points", 0), p.seat)
                 for p in self.players)
