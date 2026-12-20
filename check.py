"""CPU-only algebra and import checks. No data or weights are downloaded."""
import torch
from passive_thermal.unified_radflow import projection
from passive_thermal.semantic_cross_expert_evidence import pair_evidence
from passive_thermal import unified_official, semantic_cross_expert_evidence_study

def main():
    torch.manual_seed(135)
    x = torch.rand(2, 1, 29, 37, dtype=torch.float64)
    r = torch.randn(2, 1, 29, 1, dtype=x.dtype)
    c = torch.randn(2, 1, 1, 37, dtype=x.dtype)
    y = x + (r - r.mean(-2, keepdim=True)) + (c - c.mean(-1, keepdim=True))
    torch.testing.assert_close(projection(y), projection(x), atol=1e-12, rtol=0)
    torch.testing.assert_close(projection(projection(x)), projection(x))
    a, b, v = [torch.tensor(t).view(1, 3, 1, 1) for t in
               ([3., 2., 1.], [1., 4., 2.], [0., 2., 7.])]
    old, new, change, _, margin = pair_evidence(a, b, v)
    assert old.item() == 0 and new.item() == 1 and change.item()
    torch.testing.assert_close(margin.squeeze(), torch.tensor(.5).tanh())
    assert not pair_evidence(a, a, v)[2].any()
    print("PASS: imports, centered offsets, idempotence, directed expert margin")

if __name__ == "__main__":
    main()
