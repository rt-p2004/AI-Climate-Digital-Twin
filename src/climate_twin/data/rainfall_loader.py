from climate_twin.data.imd_base import IMDBaseLoader


class RainfallLoader(IMDBaseLoader):

    VARIABLE_NAME = "rainfall"

    def handle_missing(self, data):
        # IMD rainfall uses -999.0 as the fill value.
        # Temporal interpolation is applied centrally after concat.
        return data.where(data > -900)