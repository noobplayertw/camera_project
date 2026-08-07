class ICamera:
    def __init__(self):
        pass

    def detect(self):
        raise NotImplemented


class Camera:
    def __init__(self, ICamera):
        self.Camera = ICamera

    def detect(self):
        self.Camera.detect()

    def run(self):
        self.Camera.run()

