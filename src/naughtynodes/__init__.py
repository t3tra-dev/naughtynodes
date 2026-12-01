"""General-purpose automata compiler infrastructure."""

from naughtynodes.properties import default_checkers
from naughtynodes.standard import install_checkers

# One host bootstrap. Builders and lowerings never install implicit checker state.
install_checkers(default_checkers())
