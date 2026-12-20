"""Read-only DXF inventory; counts do not prove full geometry coverage."""
import json
import sys
from collections import Counter
from pathlib import Path
import ezdxf
source = Path(sys.argv[1])
destination = Path(sys.argv[2])
doc = ezdxf.readfile(source)
model = list(doc.modelspace())
blocks = [e for block in doc.blocks for e in block]
database = [e for e in doc.entitydb.values() if e is not None and e.is_alive]
model_types = Counter(e.dxftype() for e in model)
block_types = Counter(e.dxftype() for e in blocks)
layer_types = Counter((e.dxf.get("layer", ""), e.dxftype()) for e in model)
block_layer_types = Counter((e.dxf.get("layer", ""), e.dxftype()) for e in blocks)
inserts = Counter(e.dxf.name for e in model if e.dxftype() == "INSERT")
proxies = Counter(e.dxftype() for e in database if "PROXY" in e.dxftype().upper() or e.dxftype().upper().startswith("TCH_"))
report = {"source": str(source), "dxf_version": doc.dxfversion, "insunits": doc.header.get("$INSUNITS"), "model_entities": len(model), "block_entities_including_layout": len(blocks), "database_entities": len(database)}
report["model_types"] = dict(model_types.most_common())
report["block_types_including_layout"] = dict(block_types.most_common())
report["model_layer_types"] = [{"layer": layer, "type": kind, "count": n} for (layer, kind), n in layer_types.most_common()]
report["block_layer_types_including_layout"] = [{"layer": layer, "type": kind, "count": n} for (layer, kind), n in block_layer_types.most_common()]
report["model_inserts"] = dict(inserts.most_common())
report["proxy_types_in_database"] = dict(proxies.most_common())
destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")