import random

class CognitiveNode:
    def __init__(self, node_id, node_type, config=None):
        self.node_id = node_id
        self.node_type = node_type  # 'sensor', 'memory', 'processor', 'motor'
        self.config = config or {}
        self.value = 0.0

    def compute(self, inputs):
        if self.node_type == 'sensor':
            # inputs is sensor data dict
            self.value = inputs.get(self.config.get('target', 'nearest_resource_dist'), 0.0)
        elif self.node_type == 'memory':
            # Long-term / short-term persistent memory node
            weight = self.config.get('retention', 0.5)
            in_val = sum(inputs) if inputs else 0.0
            self.value = self.value * weight + in_val * (1.0 - weight)
        elif self.node_type == 'processor':
            # Logical or arithmetic node
            op = self.config.get('operation', 'sum')
            in_vals = inputs if isinstance(inputs, list) else [inputs]
            if op == 'sum':
                self.value = sum(in_vals)
            elif op == 'max':
                self.value = max(in_vals) if in_vals else 0.0
            elif op == 'threshold':
                thresh = self.config.get('threshold', 0.5)
                self.value = 1.0 if (in_vals and in_vals[0] > thresh) else 0.0
            else:
                self.value = sum(in_vals) / len(in_vals) if in_vals else 0.0
        elif self.node_type == 'motor':
            in_val = inputs[0] if inputs else 0.0
            self.value = in_val
        return self.value

    def to_dict(self):
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "config": self.config,
            "value": self.value
        }

    @classmethod
    def from_dict(cls, data):
        node = cls(data["node_id"], data["node_type"], data["config"])
        node.value = data.get("value", 0.0)
        return node


class CognitiveArchitecture:
    def __init__(self):
        self.nodes = {}  # id -> CognitiveNode
        self.edges = []  # list of (from_id, to_id, weight)
        self.build_default_architecture()

    def build_default_architecture(self):
        # Create a default flexible cognitive graph
        s_node = CognitiveNode("s1", "sensor", {"target": "nearest_resource_dist"})
        m_node = CognitiveNode("m1", "memory", {"retention": 0.8})
        p_node = CognitiveNode("p1", "processor", {"operation": "threshold", "threshold": 5.0})
        motor_x = CognitiveNode("motor_move_x", "motor", {})
        motor_y = CognitiveNode("motor_move_y", "motor", {})
        motor_act = CognitiveNode("motor_action", "motor", {})

        for n in [s_node, m_node, p_node, motor_x, motor_y, motor_act]:
            self.nodes[n.node_id] = n

        self.edges = [
            ("s1", "m1", 1.0),
            ("m1", "p1", 1.0),
            ("p1", "motor_move_x", 1.0),
            ("p1", "motor_move_y", 0.5),
            ("p1", "motor_action", 1.0)
        ]

    def process(self, sensor_data):
        # Reset node inputs evaluation or compute graph topological order
        # For simplicity in v0.1, evaluate sensors, then memory/processors, then motors
        for node in self.nodes.values():
            if node.node_type == 'sensor':
                node.compute(sensor_data)

        # Compute memory & processors
        for node in self.nodes.values():
            if node.node_type in ['memory', 'processor']:
                # gather inputs from incoming edges
                incoming = [self.nodes[e[0]].value * e[2] for e in self.edges if e[1] == node.node_id]
                node.compute(incoming)

        # Compute motors
        motor_outputs = {}
        for node in self.nodes.values():
            if node.node_type == 'motor':
                incoming = [self.nodes[e[0]].value * e[2] for e in self.edges if e[1] == node.node_id]
                node.compute(incoming)
                motor_outputs[node.node_id] = node.value

        return motor_outputs

    def mutate(self, mutation_rate=0.2):
        # Mutate architecture: add/remove node or edge, change weights
        if random.random() < mutation_rate:
            # Add a random processor or memory node
            new_id = f"node_{random.randint(1000, 9999)}"
            ntype = random.choice(['processor', 'memory'])
            config = {"operation": random.choice(['sum', 'max', 'threshold']), "retention": random.random()}
            self.nodes[new_id] = CognitiveNode(new_id, ntype, config)
            # Add an edge
            existing_ids = list(self.nodes.keys())
            if len(existing_ids) > 1:
                from_id = random.choice(existing_ids)
                to_id = new_id
                if from_id != to_id:
                    self.edges.append((from_id, to_id, random.uniform(-1.0, 1.0)))

        # Mutate edge weights
        for i in range(len(self.edges)):
            if random.random() < mutation_rate:
                u, v, w = self.edges[i]
                self.edges[i] = (u, v, w + random.uniform(-0.5, 0.5))

    def to_dict(self):
        return {
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "edges": self.edges
        }

    @classmethod
    def from_dict(cls, data):
        arch = cls()
        arch.nodes = {nid: CognitiveNode.from_dict(ndata) for nid, ndata in data.get("nodes", {}).items()}
        arch.edges = [tuple(e) for e in data.get("edges", [])]
        return arch
