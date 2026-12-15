from experiments.ram_insertion.config import TrainConfig as RAMInsertionTrainConfig
from experiments.usb_pickup_insertion.config import (
    TrainConfig as USBPickupInsertionTrainConfig,
)
from experiments.object_handover.config import TrainConfig as ObjectHandoverTrainConfig
from experiments.egg_flip.config import TrainConfig as EggFlipTrainConfig
from experiments.Agile_usb.config import TrainConfig as AgileUSBTrainConfig
from experiments.Agile_charger.config import TrainConfig as AgileChargerTrainConfig
from experiments.Agile_tube.config import TrainConfig as AgileTubeTrainConfig
from experiments.Agile_hardware.config import TrainConfig as AgileHardwareTrainConfig

CONFIG_MAPPING = {
    "ram_insertion": RAMInsertionTrainConfig,
    "usb_pickup_insertion": USBPickupInsertionTrainConfig,
    "object_handover": ObjectHandoverTrainConfig,
    "egg_flip": EggFlipTrainConfig,
    "agile_usb": AgileUSBTrainConfig,
    "agile_charger": AgileChargerTrainConfig,
    "agile_tube": AgileTubeTrainConfig,
    "agile_hardware": AgileHardwareTrainConfig,
}
