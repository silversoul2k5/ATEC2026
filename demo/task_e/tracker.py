class ObjectTracker:

    def __init__(self):
        self.objects = {}

    def update(self, detections):

        for det in detections:
            self.objects[det["name"]] = det

    def get(self, name):
        return self.objects.get(name)

    def all(self):
        return self.objects