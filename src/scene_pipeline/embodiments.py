"""Vehicle factories shared by all Inicio field exporters."""
from importlib.metadata import entry_points

from .contracts import PipelineError
from sim_harness.vehicles import catalog
from sim_harness.adapters import load_factory


def _raptor(bundle, root):
    from .agriculture import build_robot
    return build_robot(bundle, root)


def _gen3(bundle, root):
    from .rhizome_gen3 import build
    return build()


def factories():
    registry = {name: load_factory(spec['field_factory']) for name, spec in catalog().items() if 'field_factory' in spec}
    for plugin in entry_points(group='alamin.embodiments'):
        if plugin.name in registry:
            raise PipelineError('EMBODIMENT_CONFLICT', plugin.name)
        registry[plugin.name] = plugin
    return registry


def assemble(name, bundle, root):
    registry = factories()
    if name not in registry:
        raise PipelineError('UNKNOWN_EMBODIMENT', f'{name!r}. Available: {", ".join(sorted(registry))}')
    factory = registry[name]
    if hasattr(factory, 'load'):
        factory = factory.load()
    spec, profile = factory(bundle, root)
    return spec, dict(profile, embodiment=name)
