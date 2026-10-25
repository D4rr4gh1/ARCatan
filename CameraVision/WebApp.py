"""The web app: a page served from the laptop to the local network, for setting up and running a
game from a phone or laptop at the table (webapp/index.html).

It runs Python's own HTTP server on a background thread, so it needs nothing installed. The
main loop stays the only thing that changes the game: the page's requests are queued as
commands for the loop to carry out (commands()), and the loop publishes a snapshot of the game
for the page to read (publish()).

  GET  /              the page, which draws the board from the snapshot
  GET  /api/state     the latest snapshot, as JSON
  POST /api/<command> a command with a JSON body, one of COMMANDS
"""
import json
import os
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8000
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp", "index.html")
COMMANDS = {
  "lock",     # {}: lock the board, as the chosen layout (the b key)
  "unlock",   # {}: unlock the board; a started game carries on once it is locked (the b key)
  "layout",   # {"layout": "auto"/"base"/"5-6"}: the layout the board is next locked as
  "start",    # {}: start the game once the setup is checked (the g key)
  "players",  # {"players": [{"name", "colour", "seat"}, ...]}: replace the players
  "roll",     # {"total": 2-12}: play a roll as if the dice had been read (the roll override)
  "skip",     # {}: skip the roll effect playing
  "style",    # {"style": one of the effect styles}: switch the roll effect's style
  "tile",     # {"hex", "resource", "number"}: correct a tile (number null for none)
  "robber",   # {"hex"}: place the robber
  "piece",    # {"where": "vertex"/"edge", "slot", "kind", "colour"}: correct a slot; kind null
              # empties it, "auto" goes back to the camera's reading
  "projection",        # {"corners": [[x, y] x 4]}: where the light of the frame corners
                       # Projection.HANDLE_CORNERS should land (top-down board pixels)
  "projection_reset",  # {}: drop the manual projection correction
}


def local_address():
  """This laptop's address on the local network, for the link to give out."""
  probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    probe.connect(("10.255.255.255", 1))  # sends nothing; just picks the outgoing interface
    return probe.getsockname()[0]
  except OSError:
    return "127.0.0.1"
  finally:
    probe.close()


class WebApp:
  def __init__(self, port=PORT):
    self.lock = threading.Lock()
    self.state = {}
    self.queue = queue.Queue()
    self.server = ThreadingHTTPServer(("0.0.0.0", port), handler_for(self))
    self.url = f"http://{local_address()}:{port}"
    threading.Thread(target=self.server.serve_forever, daemon=True).start()

  def publish(self, state):
    """Replaces the snapshot the page reads."""
    with self.lock:
      self.state = state

  def commands(self):
    """The commands the page has sent since the last call, as (name, body) pairs."""
    while True:
      try:
        yield self.queue.get_nowait()
      except queue.Empty:
        return

  def close(self):
    self.server.shutdown()


def handler_for(app):
  class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json"):
      self.send_response(status)
      self.send_header("Content-Type", content_type)
      self.send_header("Cache-Control", "no-store")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self):
      path = self.path.split("?")[0]
      if path == "/":
        with open(PAGE, "rb") as f:
          self.reply(200, f.read(), "text/html; charset=utf-8")
      elif path == "/api/state":
        with app.lock:
          body = json.dumps(app.state).encode()
        self.reply(200, body)
      else:
        self.reply(404, b'{"error": "not found"}')

    def do_POST(self):
      name = self.path.split("?")[0].removeprefix("/api/")
      if name not in COMMANDS:
        self.reply(404, b'{"error": "unknown command"}')
        return
      try:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
      except (ValueError, json.JSONDecodeError):
        self.reply(400, b'{"error": "bad JSON"}')
        return
      app.queue.put((name, body))
      self.reply(200, b'{"ok": true}')

    def log_message(self, *args):  # keep the terminal for the main loop's messages
      pass

  return Handler
