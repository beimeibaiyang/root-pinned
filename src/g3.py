"""Screen direct pulls using original sink capacitances, in fF."""
import math
def allow(pin_caps_ff, family_limit_ff):
    caps=list(pin_caps_ff)
    if not caps or any(v is None or not math.isfinite(v) or v<0 for v in caps+[family_limit_ff]):
        return False
    return math.fsum(caps)>family_limit_ff

if __name__=="__main__":
    import csv
    from pathlib import Path
    assert not allow([1,2],3) and not allow([None],1)
    path=Path(__file__).resolve().parents[1]/"data/a3_unseen4_hf85_audit.csv"
    with path.open() as f:
        items=list(csv.DictReader(f))
    assert len(items)==85
    for x in items:
        assert allow([float(x["Cpin_orig_ff"])],float(x["Cmax_family_ff"]))==(x["allow"]=="True")
    print("85 admission decisions verified")
