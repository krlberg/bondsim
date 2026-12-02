from bondsim.core import model as m


def build(spec, conns, globals_=None):
    """spec: {name: (type, params)}, conns: [("A.port", "B.port"), ...]"""
    p = m.Project()
    ids = {}
    for i, (name, (typ, params)) in enumerate(spec.items()):
        c = m.new_component(p.main, typ, (i * 80, 0), name)
        c.params.update({k: str(v) for k, v in (params or {}).items()})
        ids[name] = c.id
    for a, b in conns:
        an, ap = a.split(".", 1)
        bn, bp = b.split(".", 1)
        m.connect(p.main, (ids[an], ap), (ids[bn], bp))
    p.globals = globals_ or []
    return p
