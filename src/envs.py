"""Turn-based visual puzzle environments for the reasoning-budget sweep.

Each env is generated from a seed, has an exact BFS solver (used only to
measure the optimal solution length), renders to a PIL image, and parses one
text action per step.
"""
import random
import re
from collections import deque

from PIL import Image, ImageDraw, ImageFont

CELL = 64


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def bfs(start, neighbors, is_goal, max_states=500_000):
    """Shortest number of actions from start to a goal state, or None."""
    if is_goal(start):
        return 0
    seen, frontier = {start}, deque([(start, 0)])
    while frontier:
        state, d = frontier.popleft()
        for nxt in neighbors(state):
            if nxt in seen:
                continue
            if is_goal(nxt):
                return d + 1
            seen.add(nxt)
            if len(seen) > max_states:
                return None
            frontier.append((nxt, d + 1))
    return None


def _pick(rng, v):
    """Config value: a number, or [lo, hi] for a random integer in that range (drawn per level)."""
    return rng.randint(v[0], v[1]) if isinstance(v, (list, tuple)) else v


def _random_goal(env):
    """random_goal: true = every level has a random target picture; a number p = that share of levels
    (the rest use the standard goal, with no target picture). Draws from the RNG only when 0 < p < 1."""
    p = env.cfg.get("random_goal", False)
    if p is True or p == 1:
        return True
    return bool(p) and env.rng.random() < p


def _with_target(board_img, target_img):
    """Board on the left, smaller labelled target on the right (goal-conditioned variants)."""
    gap, label = 40, 36
    w = board_img.width + gap + target_img.width
    h = max(board_img.height, target_img.height + label)
    img = Image.new("RGB", (w, h), "white")
    img.paste(board_img, (0, 0))
    x = board_img.width + gap
    ImageDraw.Draw(img).text((x + target_img.width / 2, label / 2), "Target", fill="black", font=_font(26), anchor="mm")
    img.paste(target_img, (x, label))
    return img


class Env:
    name = ""
    rules = ""
    action_format = ""

    def __init__(self, seed, **cfg):
        self.rng = random.Random(seed)
        self.seed = seed
        self.cfg = cfg
        self.optimal = None
        self._generate()

    # subclasses implement: _generate, _apply(action_str) -> (ok, msg),
    # solved (property), render() -> PIL.Image, ascii() -> str

    def step(self, action):
        if action is None:
            return False, "Could not parse an action from your reply."
        return self._apply(action)


# --------------------------------------------------------------------------
# Sokoban
# --------------------------------------------------------------------------
DIRS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


class Sokoban(Env):
    name = "Sokoban"
    rules = (
        "Push every box onto a target. You can move UP, DOWN, LEFT or RIGHT. "
        "Walking into a box pushes it one cell if the cell behind it is free. "
        "You cannot pull boxes, push two boxes at once, or walk through walls. "
        "A box pushed into a corner can never be moved out again."
    )
    legend = (
        "Image legend: dark gray = wall, light gray = floor, red ring = target, "
        "brown square = box, green square = box already on a target, blue circle = you."
    )
    action_format = "one of UP, DOWN, LEFT, RIGHT"

    def _generate(self):
        n = self.cfg.get("size", 6)
        n_boxes = self.cfg.get("boxes", 1)
        min_opt = self.cfg.get("min_optimal", 4)
        for _ in range(1000):
            walls = {(r, c) for r in range(n) for c in range(n) if r in (0, n - 1) or c in (0, n - 1)}
            inner = [(r, c) for r in range(1, n - 1) for c in range(1, n - 1)]
            for cell in self.rng.sample(inner, self.cfg.get("inner_walls", 2)):
                walls.add(cell)
            free = [c for c in inner if c not in walls]
            picks = self.rng.sample(free, n_boxes + 1)
            targets, player = set(picks[:n_boxes]), picks[-1]
            boxes = set(targets)
            # reverse play: random walk where the player may pull a box behind it
            for _ in range(self.cfg.get("reverse_steps", 40)):
                dr, dc = self.rng.choice(list(DIRS.values()))
                nxt = (player[0] + dr, player[1] + dc)
                if nxt in walls or nxt in boxes:
                    continue
                behind = (player[0] - dr, player[1] - dc)
                if behind in boxes and self.rng.random() < 0.7:
                    boxes.remove(behind)
                    boxes.add(player)
                player = nxt
            if boxes == targets:
                continue
            self.walls, self.targets = walls, targets
            opt = bfs((player, frozenset(boxes)), self._neighbors, self._goal)
            if opt is not None and opt >= min_opt and opt <= self.cfg.get("max_optimal", 10**9):
                self.n, self.player, self.boxes, self.optimal = n, player, set(boxes), opt
                return
        raise RuntimeError("could not generate Sokoban level")

    def _move(self, player, boxes, d):
        dr, dc = DIRS[d]
        nxt = (player[0] + dr, player[1] + dc)
        if nxt in self.walls:
            return None
        if nxt in boxes:
            beyond = (nxt[0] + dr, nxt[1] + dc)
            if beyond in self.walls or beyond in boxes:
                return None
            boxes = (boxes - {nxt}) | {beyond}
        return nxt, boxes

    def _neighbors(self, state):
        player, boxes = state
        for d in DIRS:
            res = self._move(player, boxes, d)
            if res:
                yield res[0], frozenset(res[1])

    def _goal(self, state):
        return set(state[1]) == self.targets

    fmt = staticmethod(lambda a: a)

    @staticmethod
    def parse(text):
        m = re.findall(r"\b(UP|DOWN|LEFT|RIGHT)\b", text.upper())
        return m[-1] if m else None

    def _apply(self, action):
        res = self._move(self.player, frozenset(self.boxes), action)
        if res is None:
            return False, f"{action} was blocked; nothing changed."
        self.player, self.boxes = res[0], set(res[1])
        return True, f"Moved {action}."

    @property
    def solved(self):
        return self.boxes == self.targets

    def render(self):
        img = Image.new("RGB", (self.n * CELL, self.n * CELL), "white")
        d = ImageDraw.Draw(img)
        for r in range(self.n):
            for c in range(self.n):
                x, y = c * CELL, r * CELL
                d.rectangle([x, y, x + CELL - 1, y + CELL - 1],
                            fill=(70, 70, 70) if (r, c) in self.walls else (215, 215, 215),
                            outline=(180, 180, 180))
                if (r, c) in self.targets:
                    d.ellipse([x + 10, y + 10, x + CELL - 10, y + CELL - 10], outline=(220, 30, 30), width=5)
                if (r, c) in self.boxes:
                    col = (40, 170, 60) if (r, c) in self.targets else (150, 95, 40)
                    d.rectangle([x + 8, y + 8, x + CELL - 8, y + CELL - 8], fill=col, outline="black", width=2)
                if (r, c) == self.player:
                    d.ellipse([x + 14, y + 14, x + CELL - 14, y + CELL - 14], fill=(40, 90, 230), outline="black", width=2)
        return img

    def ascii(self):
        rows = []
        for r in range(self.n):
            row = ""
            for c in range(self.n):
                p = (r, c)
                if p in self.walls:
                    ch = "#"
                elif p == self.player:
                    ch = "+" if p in self.targets else "@"
                elif p in self.boxes:
                    ch = "*" if p in self.targets else "$"
                else:
                    ch = "." if p in self.targets else " "
                row += ch
            rows.append(row)
        return ("Legend: # wall, @ you, + you on target, $ box, * box on target, . target\n"
                + "\n".join(rows))


# --------------------------------------------------------------------------
# Sliding puzzle (Tatham's "Fifteen", 3x3 by default)
# --------------------------------------------------------------------------
class Sliding(Env):
    name = "Sliding puzzle"
    action_format = "MOVE <n>, where n is the number of a tile next to the empty space"

    @property
    def rules(self):
        k = self.n
        return (
            f"A {k}x{k} board holds tiles numbered 1 to {k * k - 1} and one empty space. "
            "MOVE n slides tile n into the empty space; only tiles directly above, below, "
            "left or right of the empty space can move. "
            + ("Goal: make the board match the target arrangement shown next to it, with the empty "
               "space in the bottom-right corner." if self.goal_shown else
               "Goal: tiles in order 1, 2, 3, ... reading left to right, top to bottom, with the empty "
               "space in the bottom-right corner.")
        )

    @property
    def legend(self):
        return ("Image legend: numbered squares are tiles, the dark square is the empty space."
                + (" The smaller board on the right, labelled Target, is the goal." if self.goal_shown else ""))

    def _generate(self):
        self.n = n = _pick(self.rng, self.cfg.get("size", 3))
        self.goal = tuple(list(range(1, n * n)) + [0])
        self.goal_shown = _random_goal(self)
        if self.goal_shown:  # tiles shuffled, empty space stays bottom-right
            tiles = list(range(1, n * n))
            self.rng.shuffle(tiles)
            self.goal = tuple(tiles + [0])
        for _ in range(1000):
            board, prev = list(self.goal), None
            for _ in range(_pick(self.rng, self.cfg.get("scramble", 14))):
                b = board.index(0)
                opts = [t for t in self._adjacent(board, b) if t != prev]
                t = self.rng.choice(opts)
                i = board.index(t)
                board[b], board[i] = board[i], 0
                prev = t
            opt = goal_distance(self, tuple(board))
            if opt is not None and self.cfg.get("min_optimal", 6) <= opt <= self.cfg.get("max_optimal", 10**9):
                self.board, self.optimal = board, opt
                return
        raise RuntimeError("could not generate sliding level")

    def _adjacent(self, board, b):
        r, c, out = b // self.n, b % self.n, []
        for dr, dc in DIRS.values():
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.n and 0 <= cc < self.n:
                out.append(board[rr * self.n + cc])
        return out

    def _neighbors(self, state):
        b = state.index(0)
        for t in self._adjacent(state, b):
            s = list(state)
            i = s.index(t)
            s[b], s[i] = t, 0
            yield tuple(s)

    fmt = staticmethod(lambda a: f"MOVE {a}")

    @staticmethod
    def parse(text):
        m = re.findall(r"MOVE\s*(\d+)", text.upper())
        return int(m[-1]) if m else None

    def _apply(self, tile):
        b = self.board.index(0)
        if tile not in self._adjacent(self.board, b):
            return False, f"Tile {tile} is not next to the empty space; nothing changed."
        i = self.board.index(tile)
        self.board[b], self.board[i] = tile, 0
        return True, f"Moved tile {tile}."

    @property
    def solved(self):
        return tuple(self.board) == self.goal

    def relabel(self, s):
        """Board in the numbering where this level's goal is the standard goal (same distance to goal)."""
        if self.goal == self.std_goal:
            return tuple(s)
        m = {t: g for t, g in zip(self.goal, self.std_goal)}
        return tuple(m[t] for t in s)

    @property
    def std_goal(self):
        return tuple(list(range(1, self.n * self.n)) + [0])

    def _draw(self, board, s, font):
        img = Image.new("RGB", (self.n * s, self.n * s), "white")
        d = ImageDraw.Draw(img)
        for i, t in enumerate(board):
            x, y = (i % self.n) * s, (i // self.n) * s
            if t == 0:
                d.rectangle([x, y, x + s - 1, y + s - 1], fill=(60, 60, 60))
            else:
                d.rectangle([x + 3, y + 3, x + s - 4, y + s - 4], fill=(245, 225, 170), outline="black", width=3)
                d.text((x + s / 2, y + s / 2), str(t), fill="black", font=font, anchor="mm")
        return img

    def render(self):
        img = self._draw(self.board, CELL * 2, _font(48))
        if not self.goal_shown:
            return img
        return _with_target(img, self._draw(self.goal, CELL, _font(26)))

    def _grid_text(self, board):
        w = len(str(self.n * self.n - 1))
        return "\n".join(" ".join(("_" if t == 0 else str(t)).rjust(w) for t in board[r * self.n:(r + 1) * self.n])
                         for r in range(self.n))

    def ascii(self):
        out = "Board (_ = empty space):\n" + self._grid_text(self.board)
        if self.goal_shown:
            out += "\nTarget:\n" + self._grid_text(self.goal)
        return out


# --------------------------------------------------------------------------
# Lights Out (Tatham's "Flip" with the cross pattern)
# --------------------------------------------------------------------------
class LightsOut(Env):
    name = "Lights Out"
    action_format = "PRESS <row> <col>, with 1-based row and column numbers as labelled on the board"

    @property
    def rules(self):
        return (
            f"A {self.n}x{self.n} grid of lights; some are on (yellow). Pressing a cell toggles it "
            "and its up, down, left and right neighbours. "
            + ("Goal: make the grid match the target pattern shown next to it." if self.goal_shown
               else "Goal: turn every light off.")
        )

    @property
    def legend(self):
        return ("Image legend: yellow = on, dark = off. Row numbers are on the left, column numbers on top."
                + (" The smaller grid on the right, labelled Target, is the goal." if self.goal_shown else ""))

    def _generate(self):
        self.n = n = _pick(self.rng, self.cfg.get("size", 4))
        self.goal_shown = _random_goal(self)
        self.goal = self.rng.getrandbits(n * n) if self.goal_shown else 0
        for _ in range(1000):
            cells = self.rng.sample(range(n * n), _pick(self.rng, self.cfg.get("presses", 4)))
            state = self.goal
            for i in cells:
                state = self._press(state, i)
            opt = goal_distance(self, state)
            if opt is not None and self.cfg.get("min_optimal", 3) <= opt <= self.cfg.get("max_optimal", 10**9):
                self.state, self.optimal = state, opt
                return
        raise RuntimeError("could not generate lights-out level")

    def _press(self, state, i):
        r, c = divmod(i, self.n)
        for dr, dc in [(0, 0)] + list(DIRS.values()):
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.n and 0 <= cc < self.n:
                state ^= 1 << (rr * self.n + cc)
        return state

    def _neighbors(self, state):
        for i in range(self.n * self.n):
            yield self._press(state, i)

    fmt = staticmethod(lambda a: f"PRESS {a[0]} {a[1]}")

    @staticmethod
    def parse(text):
        m = re.findall(r"PRESS\s*\(?\s*(\d+)\s*[, ]\s*(\d+)", text.upper())
        return (int(m[-1][0]), int(m[-1][1])) if m else None

    def _apply(self, rc):
        r, c = rc
        if not (1 <= r <= self.n and 1 <= c <= self.n):
            return False, f"({r}, {c}) is outside the grid; nothing changed."
        self.state = self._press(self.state, (r - 1) * self.n + (c - 1))
        return True, f"Pressed row {r}, column {c}."

    @property
    def solved(self):
        return self.state == self.goal

    def _draw(self, state, m, s, f):
        size = int(m + self.n * s)
        img = Image.new("RGB", (size, size), "white")
        d = ImageDraw.Draw(img)
        for k in range(self.n):
            d.text((m + k * s + s / 2, m / 2), str(k + 1), fill="black", font=f, anchor="mm")
            d.text((m / 2, m + k * s + s / 2), str(k + 1), fill="black", font=f, anchor="mm")
        for i in range(self.n * self.n):
            r, c = divmod(i, self.n)
            x, y = m + c * s, m + r * s
            on = (state >> i) & 1
            d.rectangle([x + 3, y + 3, x + s - 4, y + s - 4], fill=(250, 210, 40) if on else (50, 50, 70),
                        outline="black", width=2)
        return img

    def render(self):
        img = self._draw(self.state, 40, CELL * 1.5, _font(26))
        if not self.goal_shown:
            return img
        return _with_target(img, self._draw(self.goal, 24, CELL * 0.75, _font(16)))

    def _grid_text(self, state):
        rows = ["    " + " ".join(str(c + 1) for c in range(self.n))]
        for r in range(self.n):
            rows.append(f"{r + 1} | " + " ".join("1" if (state >> (r * self.n + c)) & 1 else "0"
                                                  for c in range(self.n)))
        return "\n".join(rows)

    def ascii(self):
        out = "Grid (1 = on, 0 = off):\n" + self._grid_text(self.state)
        if self.goal_shown:
            out += "\nTarget:\n" + self._grid_text(self.goal)
        return out


# --------------------------------------------------------------------------
# Newer puzzles. They implement a small protocol used by the module-level helpers
# (get_state, _successors, goal_distance, puzzle_key, grid_classes, state_grid):
#   state() -> hashable state, successors(s) -> [(action, next_state)], distance(s) -> moves to goal,
#   pkey() -> puzzle identity, n_classes() and grid(s) -> privileged board for the world-model targets,
#   all_actions() -> every action string (random baseline).
# --------------------------------------------------------------------------
class Maze(Env):
    """Grid maze; reach the goal. view = radius of the visible window (None = whole maze visible);
    preview = number of first screens on which the whole maze is shown. With view: 1, preview: 1 the
    agent sees the full map once and must then navigate from memory (memory maze)."""

    name = "Maze"
    action_format = "one of UP, DOWN, LEFT, RIGHT"

    @property
    def rules(self):
        base = "Move through the maze to the goal. You can move UP, DOWN, LEFT or RIGHT; you cannot walk through walls."
        if self.view is None:
            return base
        return (base + f" The whole maze is shown only on the first {self.preview} screen(s). After that you only "
                f"see the cells within {self.view} step(s) of you; everything else is hidden (black), so you must "
                "remember the maze.")

    legend = "Image legend: dark gray = wall, light gray = floor, green square = goal, blue circle = you, black = hidden."

    def _generate(self):
        c = _pick(self.rng, self.cfg.get("cells", 4))
        self.n = n = 2 * c + 1
        self.view, self.preview, self.t = self.cfg.get("view"), self.cfg.get("preview", 0), 0
        min_opt = self.cfg.get("min_optimal", 4)
        for _ in range(1000):
            walls = {(r, q) for r in range(n) for q in range(n)}
            start = (1, 1)
            walls.discard(start)
            stack, seen = [start], {start}
            while stack:  # randomized depth-first search carves a perfect maze
                r, q = stack[-1]
                nbrs = [(r + 2 * dr, q + 2 * dq, r + dr, q + dq) for dr, dq in DIRS.values()
                        if 0 < r + 2 * dr < n and 0 < q + 2 * dq < n and (r + 2 * dr, q + 2 * dq) not in seen]
                if not nbrs:
                    stack.pop()
                    continue
                r2, q2, rw, qw = self.rng.choice(nbrs)
                walls.discard((rw, qw))
                walls.discard((r2, q2))
                seen.add((r2, q2))
                stack.append((r2, q2))
            inner = sorted(w for w in walls if 0 < w[0] < n - 1 and 0 < w[1] < n - 1)
            for w in self.rng.sample(inner, int(len(inner) * self.cfg.get("loops", 0.1))):
                walls.discard(w)  # a few loops, so there is more than one route
            free = sorted({(r, q) for r in range(n) for q in range(n)} - walls)
            player, goal = self.rng.sample(free, 2)
            self.walls, self.goal = walls, goal
            self._dmap = self._bfs_from_goal()
            opt = self._dmap.get(player)
            if opt is not None and min_opt <= opt <= self.cfg.get("max_optimal", 10**9):
                self.player, self.optimal = player, opt
                return
        raise RuntimeError("could not generate maze")

    def _bfs_from_goal(self):
        dist, q = {self.goal: 0}, deque([self.goal])
        while q:
            r, c = q.popleft()
            for dr, dc in DIRS.values():
                nb = (r + dr, c + dc)
                if nb not in self.walls and 0 <= nb[0] < self.n and 0 <= nb[1] < self.n and nb not in dist:
                    dist[nb] = dist[(r, c)] + 1
                    q.append(nb)
        return dist

    fmt = staticmethod(lambda a: a)
    parse = staticmethod(Sokoban.parse)

    def _move(self, p, a):
        dr, dc = DIRS[a]
        nb = (p[0] + dr, p[1] + dc)
        return None if nb in self.walls else nb

    def _apply(self, action):
        self.t += 1
        nb = self._move(self.player, action)
        if nb is None:
            return False, f"{action} was blocked by a wall; nothing changed."
        self.player = nb
        return True, f"Moved {action}."

    @property
    def solved(self):
        return self.player == self.goal

    def _visible(self, cell):
        if self.view is None or self.t < self.preview:
            return True
        return abs(cell[0] - self.player[0]) <= self.view and abs(cell[1] - self.player[1]) <= self.view

    def render(self):
        s = 40
        img = Image.new("RGB", (self.n * s, self.n * s), "white")
        d = ImageDraw.Draw(img)
        for r in range(self.n):
            for c in range(self.n):
                x, y = c * s, r * s
                if not self._visible((r, c)):
                    d.rectangle([x, y, x + s - 1, y + s - 1], fill=(0, 0, 0))
                    continue
                d.rectangle([x, y, x + s - 1, y + s - 1], fill=(70, 70, 70) if (r, c) in self.walls else (215, 215, 215),
                            outline=(180, 180, 180))
                if (r, c) == self.goal:
                    d.rectangle([x + 6, y + 6, x + s - 6, y + s - 6], fill=(40, 170, 60))
                if (r, c) == self.player:
                    d.ellipse([x + 9, y + 9, x + s - 9, y + s - 9], fill=(40, 90, 230), outline="black", width=2)
        return img

    def ascii(self):
        rows = []
        for r in range(self.n):
            row = ""
            for c in range(self.n):
                p = (r, c)
                row += ("?" if not self._visible(p) else "@" if p == self.player else "G" if p == self.goal
                        else "#" if p in self.walls else ".")
            rows.append(row)
        return "Legend: # wall, . floor, G goal, @ you, ? hidden\n" + "\n".join(rows)

    def state(self):
        return self.player

    def successors(self, s):
        return [(a, nb) for a in DIRS if (nb := self._move(s, a)) is not None]

    def distance(self, s):
        return self._dmap.get(s)

    def pkey(self):
        return ("maze", self.n, tuple(sorted(self.walls)), self.goal, self.player)

    def n_classes(self):
        return 4  # floor, wall, goal, you

    def grid(self, s):
        return [[3 if (r, c) == s else 2 if (r, c) == self.goal else 1 if (r, c) in self.walls else 0
                 for c in range(self.n)] for r in range(self.n)]

    def all_actions(self):
        return list(DIRS)


class Cards(Env):
    """Memory pairs. Every card is shown face up on the first screen, then turned face down. FLIP r c
    turns a card up; two matching cards stay up, a mismatched pair is shown once and turned back at the
    next flip. With perfect memory every pair takes exactly two flips."""

    name = "Memory cards"
    action_format = "FLIP <row> <col>, with 1-based row and column numbers as labelled on the board"

    @property
    def rules(self):
        return ("Find all matching pairs. Every card is shown face up on the first screen only; after that "
                "cards are face down (blue) unless matched (green) or just flipped. FLIP r c turns a card face "
                "up. If the two cards you turned up match they stay up; otherwise they are turned back down "
                "when you flip the next card. Solve it in as few flips as possible.")

    legend = "Image legend: blue = face down, white with a letter = face up, green = matched. Rows on the left, columns on top."

    def _generate(self):
        shapes = self.cfg.get("shapes", [[3, 4]])
        self.rows, self.cols = self.rng.choice(shapes)
        self.n = max(self.rows, self.cols)
        pairs = self.rows * self.cols // 2
        layout = [i // 2 for i in range(2 * pairs)]
        self.rng.shuffle(layout)
        self.layout = tuple(layout)
        self.matched, self.up, self.t = frozenset(), (), 0
        self.optimal = 2 * pairs

    fmt = staticmethod(lambda a: f"FLIP {a[0]} {a[1]}")

    @staticmethod
    def parse(text):
        m = re.findall(r"FLIP\s*\(?\s*(\d+)\s*[, ]\s*(\d+)", text.upper())
        return (int(m[-1][0]), int(m[-1][1])) if m else None

    def _flip(self, s, i):
        matched, up = s
        if len(up) == 2:  # a shown mismatch is turned back down first
            up = ()
        if i in matched or i in up:
            return None
        up = up + (i,)
        if len(up) == 2 and self.layout[up[0]] == self.layout[up[1]]:
            matched, up = matched | set(up), ()
        return (frozenset(matched), up)

    def _apply(self, rc):
        self.t += 1
        r, c = rc
        if not (1 <= r <= self.rows and 1 <= c <= self.cols):
            return False, f"({r}, {c}) is outside the grid; nothing changed."
        nxt = self._flip((self.matched, self.up), (r - 1) * self.cols + (c - 1))
        if nxt is None:
            return False, f"The card at row {r}, column {c} is already face up; nothing changed."
        self.matched, self.up = nxt
        return True, f"Flipped the card at row {r}, column {c}."

    @property
    def solved(self):
        return len(self.matched) == len(self.layout)

    def render(self):
        m, s = 40, 72
        img = Image.new("RGB", (m + self.cols * s, m + self.rows * s), "white")
        d, f = ImageDraw.Draw(img), _font(26)
        for k in range(self.cols):
            d.text((m + k * s + s / 2, m / 2), str(k + 1), fill="black", font=f, anchor="mm")
        for k in range(self.rows):
            d.text((m / 2, m + k * s + s / 2), str(k + 1), fill="black", font=f, anchor="mm")
        big = _font(36)
        for i, sym in enumerate(self.layout):
            r, c = divmod(i, self.cols)
            x, y = m + c * s, m + r * s
            box = [x + 4, y + 4, x + s - 5, y + s - 5]
            if i in self.matched:
                d.rectangle(box, fill=(150, 215, 150), outline="black", width=2)
                d.text((x + s / 2, y + s / 2), chr(65 + sym), fill="black", font=big, anchor="mm")
            elif self.t == 0 or i in self.up:
                d.rectangle(box, fill=(250, 250, 245), outline="black", width=2)
                d.text((x + s / 2, y + s / 2), chr(65 + sym), fill="black", font=big, anchor="mm")
            else:
                d.rectangle(box, fill=(60, 90, 170), outline="black", width=2)
        return img

    def ascii(self):
        rows = ["    " + " ".join(str(c + 1) for c in range(self.cols))]
        for r in range(self.rows):
            cells = []
            for c in range(self.cols):
                i = r * self.cols + c
                shown = i in self.matched or self.t == 0 or i in self.up
                cells.append(chr(65 + self.layout[i]) if shown else "?")
            rows.append(f"{r + 1} | " + " ".join(cells))
        return "Cards (? = face down):\n" + "\n".join(rows)

    def state(self):
        return (self.matched, self.up)

    def successors(self, s):
        out = []
        for i in range(len(self.layout)):
            nxt = self._flip(s, i)
            if nxt is not None:
                out.append((f"FLIP {i // self.cols + 1} {i % self.cols + 1}", nxt))
        return out

    def distance(self, s):
        matched, up = s
        left = (len(self.layout) - len(matched)) // 2
        return 2 * left - (1 if len(up) == 1 else 0)

    def pkey(self):
        return ("cards", self.rows, self.cols, self.layout, tuple(sorted(self.matched)), self.up)

    def n_classes(self):
        return len(self.layout) // 2 + 1  # 0 = matched, 1.. = the letter of a card still in play

    def grid(self, s):
        matched = s[0]
        return [[0 if (r * self.cols + c) in matched else self.layout[r * self.cols + c] + 1
                 for c in range(self.cols)] for r in range(self.rows)]

    def all_actions(self):
        return [f"FLIP {r} {c}" for r in range(1, self.rows + 1) for c in range(1, self.cols + 1)]


class Hanoi(Env):
    """Tower of Hanoi from a random legal position; move every disk to peg 3."""

    name = "Tower of Hanoi"
    action_format = "MOVE <from> <to>, with peg numbers 1, 2 or 3"
    legend = "Image legend: colored bars are disks (wider = larger), the pegs are numbered 1 to 3 below."
    _TABLES = {}

    @property
    def rules(self):
        return (f"There are {self.disks} disks on three pegs. MOVE a b moves the top disk of peg a onto peg b. "
                "A disk can never be placed on a smaller disk. Goal: all disks on peg 3.")

    def _generate(self):
        self.disks = n = _pick(self.rng, self.cfg.get("disks", 4))
        self.n = n
        table = self._table(n)
        for _ in range(1000):
            pegs = tuple(self.rng.randrange(3) for _ in range(n))  # peg of each disk, disk 0 smallest
            opt = table[pegs]
            if self.cfg.get("min_optimal", 1) <= opt <= self.cfg.get("max_optimal", 10**9):
                self.pegs, self.optimal = pegs, opt
                return
        raise RuntimeError("could not generate hanoi level")

    @classmethod
    def _table(cls, n):
        if n not in cls._TABLES:
            goal = (2,) * n
            dist, q = {goal: 0}, deque([goal])
            while q:
                s = q.popleft()
                for _, t in cls._moves(s):
                    if t not in dist:
                        dist[t] = dist[s] + 1
                        q.append(t)
            cls._TABLES[n] = dist
        return cls._TABLES[n]

    @staticmethod
    def _moves(s):
        tops = {}
        for disk in range(len(s) - 1, -1, -1):  # smallest disk on a peg ends up as its top
            tops[s[disk]] = disk
        out = []
        for a in range(3):
            if a not in tops:
                continue
            for b in range(3):
                if b != a and (b not in tops or tops[b] > tops[a]):
                    t = list(s)
                    t[tops[a]] = b
                    out.append(((a + 1, b + 1), tuple(t)))
        return out

    fmt = staticmethod(lambda a: f"MOVE {a[0]} {a[1]}")

    @staticmethod
    def parse(text):
        m = re.findall(r"MOVE\s*(?:FROM\s*)?(?:PEG\s*)?([1-3])\s*(?:TO|,|->)?\s*(?:PEG\s*)?([1-3])", text.upper())
        return (int(m[-1][0]), int(m[-1][1])) if m else None

    def _apply(self, ab):
        for mv, t in self._moves(self.pegs):
            if mv == tuple(ab):
                self.pegs = t
                return True, f"Moved the top disk from peg {ab[0]} to peg {ab[1]}."
        return False, f"MOVE {ab[0]} {ab[1]} is not allowed; nothing changed."

    @property
    def solved(self):
        return all(p == 2 for p in self.pegs)

    def render(self):
        w, h = 540, 60 + 28 * self.disks + 60
        img = Image.new("RGB", (w, h), "white")
        d, f = ImageDraw.Draw(img), _font(26)
        base = h - 50
        colors = [(220, 60, 60), (240, 150, 40), (230, 210, 50), (70, 180, 80), (60, 140, 220), (130, 80, 200), (200, 90, 160)]
        for p in range(3):
            cx = 90 + p * 180
            d.rectangle([cx - 4, base - 28 * self.disks - 20, cx + 4, base], fill=(90, 70, 50))
            d.text((cx, base + 25), str(p + 1), fill="black", font=f, anchor="mm")
            stack = [disk for disk in range(self.disks - 1, -1, -1) if self.pegs[disk] == p]
            for level, disk in enumerate(stack):
                half = 14 + 11 * disk
                y = base - 28 * (level + 1)
                d.rectangle([cx - half, y + 2, cx + half, y + 26], fill=colors[disk % len(colors)], outline="black", width=2)
        d.line([20, base, w - 20, base], fill="black", width=3)
        return img

    def ascii(self):
        lines = []
        for p in range(3):
            stack = [str(disk + 1) for disk in range(self.disks - 1, -1, -1) if self.pegs[disk] == p]
            lines.append(f"Peg {p + 1} (bottom to top): " + (" ".join(stack) if stack else "empty"))
        return "Disks are numbered by size (1 = smallest).\n" + "\n".join(lines)

    def state(self):
        return self.pegs

    def successors(self, s):
        return [(f"MOVE {a} {b}", t) for (a, b), t in self._moves(s)]

    def distance(self, s):
        return self._table(self.disks)[s]

    def pkey(self):
        return ("hanoi", self.disks, self.pegs)

    def n_classes(self):
        return self.disks + 1  # 0 = empty, k = disk k (1 = smallest)

    def grid(self, s):
        """Rows top to bottom (height = number of disks), one column per peg, cell = disk size."""
        cols = []
        for p in range(3):
            stack = [disk + 1 for disk in range(self.disks - 1, -1, -1) if s[disk] == p]  # bottom first
            cols.append(stack + [0] * (self.disks - len(stack)))
        return [[cols[p][level] for p in range(3)] for level in range(self.disks - 1, -1, -1)]

    def all_actions(self):
        return [f"MOVE {a} {b}" for a in range(1, 4) for b in range(1, 4) if a != b]


ENVS = {"sokoban": Sokoban, "sliding": Sliding, "lightsout": LightsOut, "maze": Maze, "cards": Cards, "hanoi": Hanoi}


def env_class(name, env_cfg=None):
    """Class for a config entry; variants like sokoban_easy set `type: sokoban`."""
    return ENVS[(env_cfg or {}).get("type", name)]


def oracle_action(env):
    """One optimal action for the current state (used to sanity-check the loop)."""
    if isinstance(env, Sokoban):
        best = None
        for d in DIRS:
            res = env._move(env.player, frozenset(env.boxes), d)
            if res is None:
                continue
            dist = bfs((res[0], frozenset(res[1])), env._neighbors, env._goal)
            if dist is not None and (best is None or dist < best[0]):
                best = (dist, d)
        return f"Action: {best[1] if best else 'UP'}"
    if isinstance(env, Sliding):
        b = env.board.index(0)
        best = None
        for t in env._adjacent(env.board, b):
            s = list(env.board); i = s.index(t); s[b], s[i] = t, 0
            dist = goal_distance(env, tuple(s))
            if dist is not None and (best is None or dist < best[0]):
                best = (dist, t)
        return f"Action: MOVE {best[1]}"
    if isinstance(env, LightsOut):
        best = None
        for i in range(env.n * env.n):
            dist = goal_distance(env, env._press(env.state, i))
            if dist is not None and (best is None or dist < best[0]):
                best = (dist, i)
        r, c = divmod(best[1], env.n)
        return f"Action: PRESS {r + 1} {c + 1}"
    plan = optimal_plan(env, 1)
    return f"Action: {plan[0][0]}" if plan else "Action: none"


# --------------------------------------------------------------------------
# Solver hints (privileged future information for the hinted-teacher check)
# --------------------------------------------------------------------------
_DIST = {}


def get_state(env):
    if hasattr(env, "successors"):
        return env.state()
    if isinstance(env, Sokoban):
        return env.player, frozenset(env.boxes)
    if isinstance(env, Sliding):
        return tuple(env.board)
    return env.state


def state_ascii(env, s):
    """Text board for any state of this env (env itself is not changed)."""
    saved = get_state(env)
    _set_state(env, s)
    try:
        return env.ascii()
    finally:
        _set_state(env, saved)


def _set_state(env, s):
    if hasattr(env, "successors"):
        raise NotImplementedError(f"{env.name}: solver hints are only implemented for the first three puzzles")
    if isinstance(env, Sokoban):
        env.player, env.boxes = s[0], set(s[1])
    elif isinstance(env, Sliding):
        env.board = list(s)
    else:
        env.state = s


def _successors(env, s):
    if hasattr(env, "successors"):
        return env.successors(s)
    if isinstance(env, Sokoban):
        out = []
        for d in DIRS:
            res = env._move(s[0], s[1], d)
            if res:
                out.append((d, (res[0], frozenset(res[1]))))
        return out
    if isinstance(env, Sliding):
        b, out = s.index(0), []
        for t in env._adjacent(list(s), b):
            nxt = list(s)
            i = nxt.index(t)
            nxt[b], nxt[i] = t, 0
            out.append((f"MOVE {t}", tuple(nxt)))
        return out
    return [(f"PRESS {i // env.n + 1} {i % env.n + 1}", env._press(s, i)) for i in range(env.n * env.n)]


_LO_BASIS, _DCACHE = {}, {}


def _lo_min_presses(n, b):
    """Fewest presses that toggle exactly the lights in bitmask b on an n x n Lights Out board, or None.
    Presses commute and each is its own inverse, so this is a GF(2) linear system; among the solutions
    (particular + null space) take the lightest. Equals the BFS distance, but works for 5x5 and up."""
    if n not in _LO_BASIS:
        basis, null = [], []  # basis: (pivot bit, toggled-lights mask, presses mask), sorted by insertion
        for i in range(n * n):
            v, combo = 0, 1 << i
            r, c = divmod(i, n)
            for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    v ^= 1 << (rr * n + cc)
            for piv, bv, bc in basis:
                if v >> piv & 1:
                    v, combo = v ^ bv, combo ^ bc
            if v:
                basis.append((v.bit_length() - 1, v, combo))
            else:
                null.append(combo)
        _LO_BASIS[n] = (basis, null)
    basis, null = _LO_BASIS[n]
    combo = 0
    for piv, bv, bc in basis:
        if b >> piv & 1:
            b, combo = b ^ bv, combo ^ bc
    if b:
        return None
    best = None
    for mask in range(1 << len(null)):
        x = combo
        for j, nv in enumerate(null):
            if mask >> j & 1:
                x ^= nv
        w = bin(x).count("1")
        best = w if best is None or w < best else best
    return best


def _sliding_astar(env, s):
    """Exact moves to env.goal (A* with the Manhattan heuristic), for boards larger than 3x3."""
    n, goal = env.n, env.goal
    where = {t: divmod(i, n) for i, t in enumerate(goal)}

    def h(st):
        tot = 0
        for i, t in enumerate(st):
            if t:
                r, c = divmod(i, n)
                gr, gc = where[t]
                tot += abs(r - gr) + abs(c - gc)
        return tot

    import heapq

    start = tuple(s)
    g, frontier = {start: 0}, [(h(start), 0, start)]
    while frontier:
        f, d, st = heapq.heappop(frontier)
        if st == goal:
            return d
        if d > g.get(st, 10**9):
            continue
        for nxt in env._neighbors(st):
            if d + 1 < g.get(nxt, 10**9):
                g[nxt] = d + 1
                heapq.heappush(frontier, (d + 1 + h(nxt), d + 1, nxt))
        if len(g) > 3_000_000:
            return None
    return None


def goal_distance(env, s=None):
    """Exact number of moves from state s (default: the current state) to the goal; None if unsolvable
    (Sokoban dead end, unreachable Lights Out pattern)."""
    if s is None:
        s = get_state(env)
    if hasattr(env, "distance"):
        return env.distance(s)
    if isinstance(env, Sokoban):
        return bfs((s[0], frozenset(s[1])), env._neighbors, env._goal)
    if isinstance(env, LightsOut):
        key = ("lo", env.n, s ^ env.goal)
        if key not in _DCACHE:
            _DCACHE[key] = _lo_min_presses(env.n, s ^ env.goal)
        return _DCACHE[key]
    if env.n == 3:
        return _distance_table(env).get(dist_key(env, s))
    key = ("sl", env.goal, tuple(s))
    if key not in _DCACHE:
        if len(_DCACHE) > 2_000_000:
            _DCACHE.clear()
        _DCACHE[key] = _sliding_astar(env, s)
    return _DCACHE[key]


def puzzle_key(env):
    """Identity of the current puzzle up to the target picture: two levels with the same key need the same
    moves. Used to keep evaluation puzzles out of training and to split validation."""
    if hasattr(env, "pkey"):
        return env.pkey()
    s = get_state(env)
    if isinstance(env, Sokoban):
        return ("sokoban", env.n, tuple(sorted(env.walls)), tuple(sorted(env.targets)), s[0], tuple(sorted(s[1])))
    if isinstance(env, Sliding):
        return ("sliding", env.n, env.relabel(s))
    return ("lightsout", env.n, s ^ env.goal)


def dist_key(env, s):
    """Key of state s in _distance_table: goal-conditioned levels map to the standard goal."""
    return env.relabel(s) if isinstance(env, Sliding) else s ^ env.goal


def _distance_table(env):
    """Exact distance to the standard goal for every state (sliding / lights out; moves are reversible).
    Look states up with dist_key(env, s)."""
    key = (type(env).__name__, env.n)
    if key not in _DIST:
        goal = env.std_goal if isinstance(env, Sliding) else 0
        dist, q = {goal: 0}, deque([goal])
        while q:
            s = q.popleft()
            for t in env._neighbors(s):
                if t not in dist:
                    dist[t] = dist[s] + 1
                    q.append(t)
        _DIST[key] = dist
    return _DIST[key]


def optimal_plan(env, k):
    """Up to k (action, next_state) pairs of an optimal solution from the current state.
    [] if already solved, None if the puzzle can no longer be solved (Sokoban deadlock)."""
    s = get_state(env)
    if isinstance(env, Sokoban):
        if env._goal(s):
            return []
        parent, q = {s: None}, deque([s])
        while q:
            cur = q.popleft()
            if env._goal(cur):
                path = []
                while parent[cur] is not None:
                    prev, a = parent[cur]
                    path.append((a, cur))
                    cur = prev
                return path[::-1][:k]
            for a, nxt in _successors(env, cur):
                if nxt not in parent:
                    parent[nxt] = (cur, a)
                    q.append(nxt)
        return None
    d = lambda x: goal_distance(env, x)
    if d(s) is None:
        return None
    plan = []
    while len(plan) < k and d(s) > 0:
        a, s = next((a, t) for a, t in _successors(env, s) if d(t) == d(s) - 1)
        plan.append((a, s))
    return plan


def hint_text(env, hint):
    """Privileged hint shown only to the teacher: 'next-action' or 'subgoal-K' (board K optimal moves ahead)."""
    if hint == "none":
        return None
    k = 1 if hint == "next-action" else int(hint.split("-")[1])
    plan = optimal_plan(env, k)
    head = "Hint (from a perfect solver): "
    if plan is None:
        return head + "this board can no longer be solved; no sequence of moves reaches the goal."
    if not plan:
        return None
    if hint == "next-action":
        return head + f"the best next move is {plan[0][0]}."
    n, last = len(plan), plan[-1][1]
    solved = (env._goal(last) if isinstance(env, Sokoban) else
              last == env.goal)
    return (head + f"playing optimally, this is the board {n} move{'s' if n > 1 else ''} from now"
            + (" (the puzzle is solved there)" if solved else "") + ":\n" + state_ascii(env, last)
            + "\nThe moves themselves are not given. Use this to plan your next move, reason about the "
              "board yourself, and do not mention this hint.")


# --------------------------------------------------------------------------
# Symbolic grids: privileged world-model targets (class index per board cell)
# --------------------------------------------------------------------------
def grid_classes(env):
    """Number of cell classes in state_grid for this env."""
    if hasattr(env, "n_classes"):
        return env.n_classes()
    if isinstance(env, Sokoban):
        return 7  # floor, wall, target, box, box on target, player, player on target
    if isinstance(env, Sliding):
        return env.n * env.n  # tile number, 0 = empty
    return 2  # light off / on


def state_grid(env, s):
    """Board as a list of rows of cell-class indices (see grid_classes)."""
    if hasattr(env, "grid"):
        return env.grid(s)
    if isinstance(env, Sokoban):
        player, boxes = s
        rows = []
        for r in range(env.n):
            row = []
            for c in range(env.n):
                p = (r, c)
                if p in env.walls:
                    row.append(1)
                elif p == player:
                    row.append(6 if p in env.targets else 5)
                elif p in boxes:
                    row.append(4 if p in env.targets else 3)
                else:
                    row.append(2 if p in env.targets else 0)
            rows.append(row)
        return rows
    if isinstance(env, Sliding):
        return [list(s[r * env.n:(r + 1) * env.n]) for r in range(env.n)]
    return [[(s >> (r * env.n + c)) & 1 for c in range(env.n)] for r in range(env.n)]
