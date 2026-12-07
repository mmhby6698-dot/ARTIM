from entity.organism import Organism

class GodController:
    def __init__(self, engine):
        self.engine = engine

    def spawn_organism(self, x, y):
        org = Organism(x=x, y=y, energy=120, generation=1)
        self.engine.organisms.append(org)
        return org

    def add_resources(self, x, y, amount):
        self.engine.env.add_resource((x, y), amount)

    def set_world_law(self, key, value):
        return self.engine.laws.set_law(key, value)

    def kill_organism(self, org_id):
        for org in self.engine.organisms:
            if org.id == org_id:
                org.alive = False
                return True
        return False
