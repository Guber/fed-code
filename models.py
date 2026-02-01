# Backwards-compatible shim.
# The project is migrating to models/ registry-based selection,
# but older imports (from models import ImprovedNN, VGG) should keep working.

from models.mnist import SimpleNN, ImprovedNN, CNN_MNIST
from models.cifar import VGG