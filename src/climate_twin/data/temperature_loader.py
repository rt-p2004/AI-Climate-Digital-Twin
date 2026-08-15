from climate_twin.data.imd_base import IMDBaseLoader


class TemperatureLoader(IMDBaseLoader):

    def __init__(self, variable):
        self.VARIABLE_NAME = variable
        super().__init__()

    def handle_missing(self, data):
        # IMD temperature uses 99.9 as the fill value. Compare with a
        # threshold, not equality, so float rounding (e.g. 99.90000153
        # from float32 storage) doesn't leak sentinels through.
        # Temporal interpolation is applied centrally after concat.
        return data.where(data < 99)