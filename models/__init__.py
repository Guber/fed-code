from .registry import (
    create_model,
    list_models,
    validate_model_for_dataset,
    default_model_for_dataset,
    get_model_spec,
)

# Optional: export classes too (not required, but convenient)
from .mnist import SimpleNN, ImprovedNN, CNN_MNIST
from .cifar import VGG