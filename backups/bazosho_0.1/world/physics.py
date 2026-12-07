import math

class Physics:
    @staticmethod
    def distance(pos1, pos2):
        return math.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1])

    @staticmethod
    def clamp_position(pos, width, height):
        x = max(0, min(pos[0], width - 1))
        y = max(0, min(pos[1], height - 1))
        return (x, y)
