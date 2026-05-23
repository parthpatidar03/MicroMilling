"""
Maps ML prediction output → paper protocol labels.
Every output field is traceable to Alhadeff et al. 2019.
"""

from ml.config.config import ProtocolConfig


class ProtocolMapper:
    """
    Maps binary prediction + confidence to protocol-backed labels.
    Source: Alhadeff et al. 2019, Sections 3.7, 3.9, Table 1
    """

    def get_protocol_info(self, usable: bool, confidence: float) -> dict:
        if usable:
            if confidence >= 0.90:
                wear_zone = ProtocolConfig.ZONE_LABELS[1]
                wear_type = ProtocolConfig.WEAR_TYPE_LABELS["VB1"]
            else:
                wear_zone = ProtocolConfig.ZONE_LABELS[2]
                wear_type = ProtocolConfig.WEAR_TYPE_LABELS["VB1+KT1"]
        else:
            if confidence >= 0.95:
                wear_zone = ProtocolConfig.ZONE_LABELS[3]
                wear_type = ProtocolConfig.WEAR_TYPE_LABELS["CH"]
            else:
                wear_zone = ProtocolConfig.ZONE_LABELS[3]
                wear_type = ProtocolConfig.WEAR_TYPE_LABELS["KT2+CH"]

        return {
            "wear_zone": wear_zone,
            "wear_type": wear_type,
            "recommendation": ProtocolConfig.RECOMMENDATIONS[int(usable)]
        }
