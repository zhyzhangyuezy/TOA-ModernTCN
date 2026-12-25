"""Single source of ModernTCN training settings for the search and outer fits."""
EPOCHS = 32
CALCE_BATCH = 256
NASA_BATCH = 32
TRAIN_SEEDS = (0, 1, 2, 3, 4)
SCREEN = TRAIN_SEEDS[:2]
EXTRA = TRAIN_SEEDS[len(SCREEN):]
SMOKE_EPOCHS = 1

def training(dataset):
    batch = {"CALCE": CALCE_BATCH, "NASA": NASA_BATCH}[dataset]
    return dict(epochs=EPOCHS, batch=batch, weight_decay=.01, clip=1.,
                T_max=EPOCHS, eta_min=0., inference_batch=128, checkpoint="last",
                drop_last=False, seeds=list(TRAIN_SEEDS))

TRAIN = training("CALCE")
