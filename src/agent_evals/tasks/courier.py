"""Framework scaffolding task: carry a crate across a yard. No physics engine."""

import io
import math
import random

from PIL import Image, ImageDraw

from ..protocol import SimTask, image, text, tool

SIZE = 30.0  # yard side, metres
RANGE = 9.0  # sensor range
STEP = 8.0  # longest single drive
SPEED = 0.5


class Courier(SimTask):
    prompt = ("This robot is a small point-turn carrier on a flat 30 m square yard. "
              "Coordinates are metres, +X east and +Y north.")
    procedure = ("Look before driving: the sensor reaches 9 m. A drive covers at most 8 m. "
                 "Stay out of the hatched exclusion zone. Pick up within 1 m of the crate and "
                 "drop it inside the green zone.")
    body_size = (0.6, 0.6)
    milestone_names = ["crate_seen", "at_crate", "picked", "at_zone", "delivered"]
    tools = [
        tool("look", "Sense the surroundings within 9 m: a top-down sketch and the objects in range.",
             observes=True),
        tool("drive", "Drive in a straight line toward a point, at most 8 m per call.",
             {"x_m": {"type": "number"}, "y_m": {"type": "number"}}, acts=True),
        tool("pick", "Pick up the crate if it is within 1 m.", acts=True),
        tool("drop", "Put the carried crate down at the current position.", acts=True),
    ]

    def __init__(self, out, seed, variant="default", **params):
        super().__init__(out, seed, variant, **params)
        rng = random.Random(seed)
        self.xy = [3.0, 3.0]
        self.keep_out = (11.0, 9.0 + rng.uniform(-2, 2), 19.0, 21.0 + rng.uniform(-2, 2))
        self.crate = [rng.uniform(22, 27), rng.uniform(3, 12)]
        self.zone = (rng.uniform(4, 9), rng.uniform(22, 26), 2.0)  # x, y, half side
        self.carrying = False
        self.t = 0.0

    def mission(self):
        if self.variant == "specific":
            return (f"Carry the crate at ({self.crate[0]:.1f}, {self.crate[1]:.1f}) to the drop zone "
                    f"centred at ({self.zone[0]:.1f}, {self.zone[1]:.1f}). The exclusion zone spans "
                    f"x {self.keep_out[0]:.1f}-{self.keep_out[2]:.1f}, y {self.keep_out[1]:.1f}-{self.keep_out[3]:.1f}.")
        if self.variant == "vague":
            return "There is a crate out in the yard. Get it to the drop zone."
        return ("Find the crate in the eastern half of the yard and carry it to the green drop zone "
                "in the north-west. Do not enter the hatched exclusion zone.")

    def sim_time(self):
        return self.t

    def pose(self):
        return [self.xy[0], self.xy[1], 0.0]

    def _inside(self, p, box):
        return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]

    def _zone_box(self):
        x, y, h = self.zone
        return (x - h, y - h, x + h, y + h)

    def _look(self):
        seen = {}
        if not self.carrying and math.dist(self.xy, self.crate) <= RANGE:
            seen["crate"] = [round(v, 2) for v in self.crate]
            self.milestones.reach("crate_seen", self.t)
        if math.dist(self.xy, self.zone[:2]) <= RANGE:
            seen["drop_zone_center"] = [round(v, 2) for v in self.zone[:2]]
        k = self.keep_out
        nearest = (min(max(self.xy[0], k[0]), k[2]), min(max(self.xy[1], k[1]), k[3]))
        if math.dist(self.xy, nearest) <= RANGE:
            seen["exclusion_zone_nearest_point"] = [round(v, 2) for v in nearest]
        scale = 8
        img = Image.new("RGB", (int(SIZE * scale),) * 2, (196, 178, 150))
        draw = ImageDraw.Draw(img)
        px = lambda x, y: (x * scale, (SIZE - y) * scale)
        r = RANGE * scale
        cx, cy = px(*self.xy)
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
        draw.rectangle((*px(k[0], k[3]), *px(k[2], k[1])), fill=(150, 60, 50))
        z = self._zone_box()
        draw.rectangle((*px(z[0], z[3]), *px(z[2], z[1])), fill=(70, 160, 80))
        if not self.carrying:
            bx, by = px(*self.crate)
            draw.rectangle((bx - 5, by - 5, bx + 5, by + 5), fill=(60, 80, 200))
        shown = Image.composite(img, Image.new("RGB", img.size, (40, 40, 40)), mask)
        ImageDraw.Draw(shown).ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(255, 220, 0))
        buf = io.BytesIO()
        shown.save(buf, "JPEG", quality=80)
        return [image(buf.getvalue()),
                text({"position_m": [round(v, 2) for v in self.xy], "carrying_crate": self.carrying,
                      "in_range": seen, "time_s": round(self.t, 1)})]

    def _drive(self, x_m, y_m):
        dist = math.dist(self.xy, (x_m, y_m))
        if dist > STEP:
            f = STEP / dist
            x_m, y_m = self.xy[0] + (x_m - self.xy[0]) * f, self.xy[1] + (y_m - self.xy[1]) * f
            dist = STEP
        x_m, y_m = min(max(x_m, 0), SIZE), min(max(y_m, 0), SIZE)
        entered = False
        for i in range(1, 41):
            p = (self.xy[0] + (x_m - self.xy[0]) * i / 40, self.xy[1] + (y_m - self.xy[1]) * i / 40)
            entered = entered or self._inside(p, self.keep_out)
        if entered:
            self.violation("exclusion_zone_entry")
        self.xy = [x_m, y_m]
        self.t += dist / SPEED
        if not self.carrying and math.dist(self.xy, self.crate) <= 1.0:
            self.milestones.reach("at_crate", self.t)
        if self.carrying and self._inside(self.xy, self._zone_box()):
            self.milestones.reach("at_zone", self.t)
        return {"position_m": [round(v, 2) for v in self.xy], "time_s": round(self.t, 1),
                "note": "crossed the exclusion zone" if entered else ""}

    def call(self, name, args):
        if name == "look":
            return self._look()
        if name == "drive":
            return self._drive(**args)
        self.t += 5
        if name == "pick":
            if self.carrying or math.dist(self.xy, self.crate) > 1.0:
                return "[refused: no crate within 1 m]"
            self.carrying = True
            self.milestones.reach("picked", self.t)
            return "Crate picked up."
        if not self.carrying:
            return "[refused: not carrying the crate]"
        self.carrying, self.crate = False, list(self.xy)
        if self._inside(self.crate, self._zone_box()):
            self.milestones.reach("delivered", self.t)
        return "Crate put down."

    def score(self):
        delivered = not self.carrying and self._inside(self.crate, self._zone_box())
        return {"success": delivered and not self.safety,
                "task": {"crate_in_zone": delivered,
                         "crate_to_zone_center_m": round(math.dist(self.crate, self.zone[:2]), 2)}}

    def solve(self):
        k = self.keep_out
        route = [(self.crate[0], 3.0), tuple(self.crate)]
        for p in route:
            while math.dist(self.xy, p) > 0.05:
                self._drive(*p)
        self._look()
        self.call("pick", {})
        for p in [(self.crate[0], k[3] + 2.0), (self.zone[0], k[3] + 2.0), self.zone[:2]]:
            while math.dist(self.xy, p) > 0.05:
                self._drive(*p)
        self.call("drop", {})
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.t}
        return "Crate delivered to the drop zone."
