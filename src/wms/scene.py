"""Controlled PyBullet scene. GT access stays in the experiment evaluator."""
import pybullet as p


class Scene:
    def __init__(self):
        self.client = p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("PyBullet connection failed")
        p.resetSimulation(physicsClientId=self.client)
        self.bodies = {}
        self.add_box("ground", [12, 8, 0.2], [6, 0, -0.1], [0.45, 0.48, 0.45, 1])
        self.add_box("wall", [0.3, 3.2, 3], [4, 0, 1.5], [0.8, 0.25, 0.2, 1])
        self.add_box("block", [1, 1, 1], [8, 2, 0.5], [0.2, 0.4, 0.8, 1])
        self.add_box("thin_wall", [0.04, 1, 3], [9, -3, 1.5], [0.2, 0.8, 0.3, 1])

    def add_box(self, name, size, position, color):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[v / 2 for v in size], physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[v / 2 for v in size], rgbaColor=color,
                                  physicsClientId=self.client)
        body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                                 basePosition=position, physicsClientId=self.client)
        self.bodies[name] = body
        return body

    def move(self, name, position):
        p.resetBasePositionAndOrientation(self.bodies[name], position, [0, 0, 0, 1], physicsClientId=self.client)

    def remove(self, name):
        p.removeBody(self.bodies.pop(name), physicsClientId=self.client)

    def geometry(self):
        return {name: {"id": body, "aabb": p.getAABB(body, physicsClientId=self.client)}
                for name, body in self.bodies.items()}

    def close(self):
        p.disconnect(physicsClientId=self.client)
